"""Reader process for the HiCache file backend (SGLANG_HICACHE_FILE_READ_PROCESS).

Started by HiCacheFile with ``subprocess.Popen([sys.executable, "-I", <this
file>, <socket fd>, <parent pid>, <threads>])``. Imports the standard library
only: no torch, no sglang, so it starts fast and never touches CUDA.

Why a process: page-file reads on threads inside the scheduler compete with
the scheduler's own Python for the GIL; a separate process reads at disk speed
without slowing the scheduler.

Protocol: one AF_UNIX SOCK_SEQPACKET socket; every message is one JSON object
in one packet, so no framing is needed.
  {"op": "map", "size": S} + one fd (SCM_RIGHTS): staging buffer, a memfd of
      S bytes; replaces the previous one. Reply {"op": "map", "ok": true}.
  {"op": "read", "id": k, "items": [[path, offset, size], ...]}: read each
      file's first ``size`` bytes into staging[offset:offset + size] on the
      reader threads. Reply {"op": "read", "id": k, "status": [...],
      "errors": {index: text}, "read_s": seconds}; status 1 = read, 0 = no
      such file, 2 = a file of another size, a short read or another OS
      error (``errors`` says which).
  {"op": "ping", "id": k}: reply {"op": "ping", "id": k}.
The process ends when the socket closes (parent gone or closed it), on
{"op": "exit"}, or by PR_SET_PDEATHSIG when the parent dies.
"""

import concurrent.futures
import ctypes
import json
import mmap
import os
import signal
import socket
import sys
import time

MAX_PACKET = 1 << 22

STATUS_READ = 1
STATUS_MISSING = 0
STATUS_ERROR = 2


def _die_with_parent(parent_pid: int) -> None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)  # libc already loaded
        PR_SET_PDEATHSIG = 1
        libc.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)
    except Exception:
        pass  # socket EOF still ends the process
    if os.getppid() != parent_pid:  # parent died before prctl took effect
        os._exit(0)


def _read_one(staging, item):
    path, offset, size = item
    try:
        with open(path, "rb", buffering=0) as f:
            # Same check as HiCacheFile._get_file: a file of another size is
            # not this page (another layout or a torn write).
            actual = os.fstat(f.fileno()).st_size
            if actual != size:
                return STATUS_ERROR, f"incorrect object size {actual} of {size} bytes"
            n = f.readinto(staging[offset : offset + size])
    except FileNotFoundError:
        return STATUS_MISSING, None
    except OSError as e:
        return STATUS_ERROR, f"{type(e).__name__}: {e}"
    if n != size:
        return STATUS_ERROR, f"short read {n} of {size} bytes"
    return STATUS_READ, None


def main() -> None:
    sock_fd, parent_pid, threads = (int(x) for x in sys.argv[1:4])
    _die_with_parent(parent_pid)
    sock = socket.socket(fileno=sock_fd)
    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))
    mm = None
    staging = None
    while True:
        try:
            data, fds, _, _ = socket.recv_fds(sock, MAX_PACKET, 1)
        except (ConnectionError, OSError):
            break
        if not data:
            break
        msg = json.loads(data)
        op = msg.get("op")
        if op == "exit":
            break
        if op == "ping":
            sock.send(json.dumps({"op": "ping", "id": msg.get("id")}).encode())
        elif op == "map":
            if staging is not None:
                staging.release()
                staging = None
            if mm is not None:
                mm.close()
            mm = mmap.mmap(fds[0], msg["size"])
            os.close(fds[0])
            staging = memoryview(mm)
            sock.send(json.dumps({"op": "map", "ok": True}).encode())
        elif op == "read":
            t0 = time.perf_counter()
            items = msg["items"]
            if len(items) <= 1:
                results = [_read_one(staging, item) for item in items]
            else:
                results = list(pool.map(lambda item: _read_one(staging, item), items))
            reply = {
                "op": "read",
                "id": msg["id"],
                "status": [status for status, _ in results],
                "errors": {
                    str(i): err for i, (_, err) in enumerate(results) if err is not None
                },
                "read_s": time.perf_counter() - t0,
            }
            sock.send(json.dumps(reply).encode())
        for fd in fds if op != "map" else ():
            os.close(fd)
    pool.shutdown(wait=True)


if __name__ == "__main__":
    main()
