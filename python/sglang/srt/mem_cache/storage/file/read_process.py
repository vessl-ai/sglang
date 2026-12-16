"""Parent side of the HiCache file-backend reader process
(SGLANG_HICACHE_FILE_READ_PROCESS); the child is ``file_read_helper.py``.

One helper per HiCacheFile (one per rank), started when the backend is built;
FileReadProcessPool holds several when storage calls run at once.
The parent sends one read request per storage call (a batch of page files)
and waits for the reply; the helper reads into a shared staging buffer (a
memfd, so the container's /dev/shm size does not matter) and the parent
copies from there into the host pool.

Any failure (helper gone, bad reply, no reply within the time limit, or an
error while copying out of staging) logs one warning, kills the helper and
makes ``read`` return None from then on; the caller then reads in process
(which rewrites any page a failed copy left half done), so storage reads and
rank synchronization never wait on a broken helper.
"""

from __future__ import annotations

import json
import logging
import mmap
import os
import socket
import subprocess
import sys
import threading
import time
import weakref
from queue import Empty, Queue
from typing import Any, Callable, List, Optional, Sequence, Tuple

import torch

logger = logging.getLogger(__name__)

# Bound on waiting for a killed helper: one stuck in uninterruptible disk IO
# (D state) only dies when that IO returns, so it is left behind with a
# warning instead of holding the caller.
KILL_WAIT_S = 5.0

HELPER_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "file_read_helper.py"
)
MAX_PACKET = 1 << 22
STAGING_ALIGN = 1 << 20

STATUS_READ = 1
STATUS_MISSING = 0
STATUS_ERROR = 2


def _stop(proc: Optional[subprocess.Popen], sock: Optional[socket.socket]) -> None:
    """Close the socket (the helper exits on EOF), then make sure it is gone."""
    if sock is not None:
        try:
            sock.close()
        except OSError:
            pass
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                logger.warning(
                    "HiCache file reader process %d did not exit %.0f s after "
                    "SIGKILL (stuck in disk IO?); not waiting for it",
                    proc.pid,
                    KILL_WAIT_S,
                )


class ReadResult:
    __slots__ = (
        "status",
        "errors",
        "read_s",
        "staging",
        "offsets",
        "read_files",
        "read_bytes",
    )

    def __init__(self, status, errors, read_s, staging, offsets):
        self.status: List[int] = status
        self.errors: dict = errors
        self.read_s: float = read_s
        self.staging: torch.Tensor = staging  # uint8 view of the whole buffer
        self.offsets: List[int] = offsets
        # Filled in by the backend's bookkeeping.
        self.read_files = 0
        self.read_bytes = 0


class FileReadProcess:
    def __init__(self, threads: int, timeout_s: float, name: str = ""):
        self.threads = max(1, threads)
        self.timeout_s = timeout_s
        self.name = name
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self._sock: Optional[socket.socket] = None
        self._mm: Optional[mmap.mmap] = None
        self._staging: Optional[torch.Tensor] = None
        self._capacity = 0
        self._next_id = 0
        self.broken = False
        self._finalizer = None

    # ---- lifecycle ----

    def start(self) -> bool:
        """Start the helper and check it answers; False (with one warning)
        when this platform or the start fails."""
        if not hasattr(os, "memfd_create") or not hasattr(socket, "send_fds"):
            return self._fail("needs Linux memfd_create and socket.send_fds")
        try:
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            try:
                self._proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-I",
                        HELPER_PATH,
                        str(child.fileno()),
                        str(os.getpid()),
                        str(self.threads),
                    ],
                    pass_fds=(child.fileno(),),
                    stdin=subprocess.DEVNULL,
                    close_fds=True,
                )
            finally:
                child.close()
            # The helper ends on EOF of this socket. A component that the
            # scheduler forks without exec after this point would inherit the
            # socket and keep it open; PR_SET_PDEATHSIG still ends the helper.
            self._sock = parent
            self._finalizer = weakref.finalize(self, _stop, self._proc, self._sock)
            self._request({"op": "ping"})
        except Exception as e:
            return self._fail(f"start failed: {e!r}")
        logger.info(
            "HiCache file reader process %s started: pid %d, %d threads",
            self.name,
            self._proc.pid,
            self.threads,
        )
        return True

    def close(self) -> None:
        with self._lock:
            self._shutdown()

    def _shutdown(self) -> None:
        if self._finalizer is not None:
            self._finalizer()  # closes the socket and waits for the helper
            self._finalizer = None
        self._proc = None
        self._sock = None
        self._staging = None
        if self._mm is not None:
            try:
                self._mm.close()
            except BufferError:
                pass  # a tensor view still holds it; freed with the view
            self._mm = None
        self._capacity = 0

    def _fail(self, why: str) -> bool:
        if not self.broken:
            logger.warning(
                "HiCache file reader process %s disabled, reading in process: %s",
                self.name,
                why,
            )
        self.broken = True
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()
        self._shutdown()
        return False

    @property
    def pid(self) -> Optional[int]:
        return self._proc.pid if self._proc is not None else None

    # ---- messages ----

    def _request(self, msg: dict, fds: Sequence[int] = ()) -> dict:
        msg = dict(msg, id=self._next_id)
        self._next_id += 1
        data = json.dumps(msg).encode()
        self._sock.settimeout(self.timeout_s)
        if fds:
            socket.send_fds(self._sock, [data], list(fds))
        else:
            self._sock.send(data)
        deadline = time.monotonic() + self.timeout_s
        while True:
            self._sock.settimeout(max(0.001, deadline - time.monotonic()))
            reply_data = self._sock.recv(MAX_PACKET)
            if not reply_data:
                raise ConnectionError("helper closed the socket")
            reply = json.loads(reply_data)
            if msg["op"] == "map" or reply.get("id") == msg["id"]:
                if reply.get("op") != msg["op"]:
                    raise RuntimeError(f"unexpected reply {reply!r}")
                return reply

    def _ensure_capacity(self, nbytes: int) -> None:
        if nbytes <= self._capacity:
            return
        size = (nbytes + STAGING_ALIGN - 1) // STAGING_ALIGN * STAGING_ALIGN
        fd = os.memfd_create(f"hicache-read-{self.name}", os.MFD_CLOEXEC)
        try:
            os.ftruncate(fd, size)
            mm = mmap.mmap(fd, size)
            self._request({"op": "map", "size": size}, fds=[fd])
        finally:
            os.close(fd)
        old = self._mm
        self._staging = torch.frombuffer(mm, dtype=torch.uint8)
        self._mm = mm
        self._capacity = size
        if old is not None:
            try:
                old.close()
            except BufferError:
                pass

    def read(
        self,
        items: Sequence[Tuple[str, int]],
        consume: Callable[[ReadResult], Any],
    ) -> Optional[Tuple[Any]]:
        """Read each (path, size) into staging, packed in order, and return
        (consume(result),). consume runs under the same lock as the read, so
        no other read can overwrite staging while it copies out. None when the
        helper is (or just became) unusable, or consume raised; the caller
        then reads itself."""
        with self._lock:
            if self.broken or self._sock is None:
                return None
            offsets = []
            total = 0
            for _, size in items:
                offsets.append(total)
                total += size
            try:
                self._ensure_capacity(max(total, 1))
                reply = self._request(
                    {
                        "op": "read",
                        "items": [
                            [path, offset, size]
                            for (path, size), offset in zip(items, offsets)
                        ],
                    }
                )
                status = reply["status"]
                if len(status) != len(items):
                    raise RuntimeError(f"{len(status)} results for {len(items)} files")
            except Exception as e:
                self._fail(f"{type(e).__name__}: {e}")
                return None
            result = ReadResult(
                status,
                {int(k): v for k, v in reply.get("errors", {}).items()},
                float(reply.get("read_s", 0.0)),
                self._staging,
                offsets,
            )
            try:
                return (consume(result),)
            except Exception as e:
                self._fail(f"copy failed: {e!r}")
                return None


class FileReadProcessPool:
    """Several helpers, for storage calls that run at once
    (SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY > 1): a call takes an idle
    helper, so concurrent calls never share a staging buffer. One helper's
    failure disables the pool, as it disables a single helper, and reads go
    back to the in-process path."""

    def __init__(self, count: int, threads: int, timeout_s: float, name: str = ""):
        self.processes = [
            FileReadProcess(threads, timeout_s, name=f"{name}.{i}")
            for i in range(max(1, count))
        ]
        self.threads = self.processes[0].threads
        self.broken = False
        self._idle: Queue = Queue()
        # Guards broken together with putting a helper back into _idle.
        self._lock = threading.Lock()

    def start(self) -> bool:
        for process in self.processes:
            if not process.start():
                self.broken = True
                self.close()
                return False
            self._idle.put(process)
        return True

    def close(self) -> None:
        for process in self.processes:
            process.close()

    @property
    def pid(self) -> Optional[int]:
        return self.processes[0].pid

    def read(
        self,
        items: Sequence[Tuple[str, int]],
        consume: Callable[[ReadResult], Any],
    ) -> Optional[Tuple[Any]]:
        """FileReadProcess.read on an idle helper; None once the pool is
        disabled (a caller waiting for a helper then reads in process)."""
        while True:
            if self.broken:
                return None
            try:
                process = self._idle.get(timeout=0.1)
                break
            except Empty:
                continue
        try:
            return process.read(items, consume)
        finally:
            self._give_back(process)

    def _give_back(self, process: FileReadProcess) -> None:
        """Put a helper back after a read, or close it and every idle one once
        the pool is disabled. Marking the pool broken and putting a helper
        back happen under one lock, so no helper goes back into _idle after
        another thread emptied it (it would stay alive, unused)."""
        retired = []
        with self._lock:
            if process.broken:
                self.broken = True
            if not self.broken:
                self._idle.put(process)
                return
            retired.append(process)
            while True:
                try:
                    retired.append(self._idle.get_nowait())
                except Empty:
                    break
        for helper in retired:
            helper.close()
