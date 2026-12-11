"""Keep the HiCache host pool out of a process checkpoint.

With ``SGLANG_CHECKPOINT_RELEASE_HOST_POOL=1`` a prepared engine holds no host
pool pages: the checkpoint (CRIU) then writes nothing for the pool, and the
CUDA restore has no registered host memory of the pool to pin again. The
pool's virtual addresses stay mapped, so every tensor, pointer table and
allocator built over them is unchanged; only the pages and the CUDA
registration go away and come back.

Prepare (``before_release``, before the KV cache is released):

1. The GPU is synchronized, so no device-to-host copy into the pool is still
   running, and the cache is flushed (``Scheduler.flush_cache``): the radix
   tree, device and host, is empty, so nothing indexes a page that restore
   brings back as zeros.
2. Every registered host-pool buffer is unregistered from CUDA with exactly
   the (pointer, size) ranges it was registered with at boot. From here until
   a restore has registered the pool again, the L2 transfer engine's gate
   refuses every transfer, so a failed prepare or restore cannot copy into
   or out of the unregistered pool.
3. Its pages are returned: ``MADV_REMOVE`` on a shared mapping (the Mooncake
   allocator's memfd; this punches a hole in the file, which CRIU skips:
   criu/shmem.c ``do_dump_one_shmem`` dumps only the SEEK_DATA segments),
   ``MADV_DONTNEED`` on a private anonymous mapping (CRIU dumps only present
   pages). Any other mapping refuses the prepare.

Restore (``/checkpoint/restore``, before the L3 client is attached):

4. The pages are faulted in again in this process, several threads at once
   (``MADV_POPULATE_WRITE``). A restore step outside the process may fault
   the same pages in while the GPU state is restored; when the sampled
   residency shows them already present, this step is skipped. A private
   buffer of ``SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS`` first gets
   ``MADV_DONTFORK`` and ``MADV_HUGEPAGE`` again, as at boot: the pages come
   back huge, and the pinning does not depend on the checkpoint tool having
   restored the two flags.
5. The same ranges are registered with CUDA again, one thread per buffer, and
   the kernel pointer tables of the pools are checked to be unchanged.

Both use ``SGLANG_CHECKPOINT_HOST_POOL_THREADS`` threads. Each buffer's step 4
and 5 also log a ``HOST_POOL_TIMING`` line.

With ``SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND=1`` steps 4 and 5 run on a
thread that ``/checkpoint/restore`` does not wait for
(``HostPoolBackgroundRestore``), one piece of a buffer (about ``_PIECE_GIB``
GiB) and one registration at a time: the engine serves meanwhile, and a
transfer between the device and the host pool waits only until the pieces it
addresses are registered.

The L3 client (Mooncake store) registers the pool with its own transfer
engine when it is attached, so the pool must not be registered with an L3
client while it is released: the feature requires the deferred L3 client
(``SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE``) and refuses a prepare with an
attached one.
"""

from __future__ import annotations

import collections
import ctypes
import errno
import logging
import math
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.common import _CUDA_HOST_REGISTERED_RANGES_ATTR
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import log_host_pool_timing

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler import Scheduler

logger = logging.getLogger(__name__)

MADV_DONTNEED = 4
MADV_REMOVE = 9
MADV_DONTFORK = 10
MADV_HUGEPAGE = 14
MADV_POPULATE_WRITE = 23
PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
# A populate or register task covers at most this many bytes.
_CHUNK = 1 << 30
# Residency is sampled at this many pages per region (mincore of one page each).
_RESIDENCY_SAMPLES = 1024
# At or above this sampled residency the restore skips its own populate.
_POPULATED = 0.999
# A scheduler waiting for the background restore of the pool says so this often.
_WAIT_LOG_S = 5.0
# A transparent huge page of a private buffer.
_HUGE = 2 << 20
# A background restore brings a buffer back in pieces of about this many GiB,
# lowest address first; a transfer that needs a piece not yet registered has
# it done next and waits for that piece only (HostPoolBackgroundRestore).
_PIECE_GIB = 8
# The unit of _PIECE_GIB (tests shrink it).
_GIB = 1 << 30
# The background restore sleeps this long after each registered piece, so that
# a CUDA call another thread is waiting to make gets in before the next piece.
_PIECE_YIELD_S = 0.002


def releases_host_pool() -> bool:
    return bool(envs.SGLANG_CHECKPOINT_RELEASE_HOST_POOL.get())


def validate_host_pool_release(cfg: Any) -> None:
    """Refuse configurations the release does not cover."""
    if not envs.SGLANG_CHECKPOINT_RELEASE_HOST_POOL.get():
        if envs.SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND.get():
            logger.warning(
                "SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND=1 does nothing without "
                "SGLANG_CHECKPOINT_RELEASE_HOST_POOL=1: no host pool is released"
            )
        return
    flag = "SGLANG_CHECKPOINT_RELEASE_HOST_POOL"
    if not cfg.enable_hierarchical_cache:
        return  # no host pool: nothing to release, a no-op
    if not cfg.checkpoint_prepare_on_startup:
        raise ValueError(f"{flag}=1 requires --checkpoint-prepare-on-startup")
    if (
        cfg.hicache_storage_backend is not None
        and not envs.SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE.get()
    ):
        # An attached L3 client keeps its own registration of the pool pages.
        raise ValueError(
            f"{flag}=1 with an L3 storage backend requires "
            "SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE=1"
        )


# ---------------------------------------------------------------------------
# The operations that touch the OS and CUDA, behind one object so that tests
# can run the release/re-register cycle with a fake allocator.
# ---------------------------------------------------------------------------


class HostOps:
    """Real operations: libc madvise/mincore, /proc/self/maps, cudart."""

    def __init__(self) -> None:
        self._libc = ctypes.CDLL(None, use_errno=True)
        self._libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        self._libc.madvise.restype = ctypes.c_int
        self._libc.mincore.argtypes = (
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_ubyte),
        )
        self._libc.mincore.restype = ctypes.c_int

    def madvise(self, addr: int, length: int, advice: int) -> int:
        """0, or the errno."""
        if self._libc.madvise(addr, length, advice) == 0:
            return 0
        return ctypes.get_errno()

    def resident_fraction(self, addr: int, length: int) -> float:
        """Fraction of sampled pages of [addr, addr+length) that are resident."""
        npages = length // PAGE
        if npages <= 0:
            return 1.0
        step = max(1, npages // _RESIDENCY_SAMPLES)
        vec = (ctypes.c_ubyte * 1)()
        seen = hit = 0
        for i in range(0, npages, step):
            if self._libc.mincore(addr + i * PAGE, PAGE, vec) != 0:
                continue
            seen += 1
            hit += vec[0] & 1
        return hit / seen if seen else 0.0

    def mapping_kinds(self, addrs: list[int]) -> list[str]:
        """'shared', 'private_anon', 'private_file' or 'none' for the VMA at each
        address (one read of /proc/self/maps)."""
        vmas = []
        with open("/proc/self/maps") as f:
            for line in f:
                parts = line.split(None, 5)
                lo, hi = (int(x, 16) for x in parts[0].split("-"))
                path = parts[5].strip() if len(parts) > 5 else ""
                if parts[1][3] == "s":
                    kind = "shared"
                elif not path or path.startswith("["):
                    kind = "private_anon"
                else:
                    kind = "private_file"
                vmas.append((lo, hi, kind))
        out = []
        for addr in addrs:
            out.append(next((k for lo, hi, k in vmas if lo <= addr < hi), "none"))
        return out

    def mapping_kind(self, addr: int) -> str:
        return self.mapping_kinds([addr])[0]

    def cuda_register(self, ptr: int, size: int) -> int:
        return int(torch.cuda.cudart().cudaHostRegister(ptr, size, 0))

    def cuda_unregister(self, ptr: int) -> int:
        return int(torch.cuda.cudart().cudaHostUnregister(ptr))

    def cuda_error(self, rc: int) -> str:
        try:
            return str(torch.cuda.cudart().cudaGetErrorString(rc))
        except Exception:  # pragma: no cover - diagnostics only
            return "?"

    def synchronize(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def current_device(self) -> Optional[int]:
        return torch.cuda.current_device() if torch.cuda.is_available() else None

    def set_device(self, device: Optional[int]) -> None:
        if device is not None:
            torch.cuda.set_device(device)


_ops: HostOps | None = None


def get_ops() -> HostOps:
    global _ops
    if _ops is None:
        _ops = HostOps()
    return _ops


def set_ops(ops) -> None:
    """Tests only: replace the OS and CUDA operations."""
    global _ops
    _ops = ops


# ---------------------------------------------------------------------------
# What is released
# ---------------------------------------------------------------------------


@dataclass
class ReleasedBuffer:
    tensor: torch.Tensor  # keeps the buffer alive and carries its ranges again
    ranges: list[tuple[int, int]]  # its CUDA registration at boot, in order
    start: int  # the page-aligned span whose pages were returned
    end: int
    kind: str  # mapping kind: shared | private_anon

    @property
    def nbytes(self) -> int:
        return self.end - self.start


@dataclass
class ReleasedHostPool:
    buffers: list[ReleasedBuffer] = field(default_factory=list)

    @property
    def nbytes(self) -> int:
        return sum(b.nbytes for b in self.buffers)


def host_pools(tree_cache) -> list:
    """The host pools of a HiCache tree: the group's entries, else the one pool."""
    controller = getattr(tree_cache, "cache_controller", None)
    root = getattr(controller, "mem_pool_host", None)
    if root is None:
        return []
    entries = getattr(root, "entries", None)
    if entries is not None:
        return [e.host_pool for e in entries]
    return [root]


def _registered(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and bool(
        getattr(t, _CUDA_HOST_REGISTERED_RANGES_ATTR, None)
    )


def registered_host_tensors(pools: list) -> list[torch.Tensor]:
    """Every CUDA-registered host tensor a pool holds (attributes and lists of
    them), once each. Registration ranges identify a buffer: data_refs alias
    kv_buffer elements, and two pools may share one domain."""
    out, seen = [], set()
    for pool in pools:
        for value in vars(pool).values():
            items = value if isinstance(value, (list, tuple)) else [value]
            for t in items:
                if not _registered(t):
                    continue
                key = tuple(getattr(t, _CUDA_HOST_REGISTERED_RANGES_ATTR))
                if key in seen:
                    continue
                seen.add(key)
                out.append(t)
    return out


def _page_span(t: torch.Tensor, ranges: list[tuple[int, int]]) -> tuple[int, int]:
    """The whole pages inside the buffer's registered bytes."""
    lo = min(p for p, _ in ranges)
    hi = max(p + s for p, s in ranges)
    start = (lo + PAGE - 1) // PAGE * PAGE
    end = hi // PAGE * PAGE
    return start, max(start, end)


def _advise_private_buffers(released: ReleasedHostPool) -> None:
    """Set MADV_DONTFORK and MADV_HUGEPAGE again on the private buffers of
    SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS > 0, over the pages that hold
    their registered bytes (the mapping the allocator advised at boot).

    Shared buffers never had the flags and are left alone, and so is every
    buffer when the variable is 0. A private mapping may only be pinned with
    MADV_DONTFORK (mmap_allocator._mmap_private_parallel_prefaulted), so a
    failure of that call fails the restore; MADV_HUGEPAGE is best effort, as
    at boot.
    """
    if envs.SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS.get() <= 0:
        return
    ops = get_ops()
    nbytes, buffers, huge_errors = 0, 0, set()
    for buf in released.buffers:
        if buf.kind != "private_anon" or not buf.ranges:
            continue
        lo = min(p for p, _ in buf.ranges) // PAGE * PAGE
        hi = -(-max(p + s for p, s in buf.ranges) // PAGE) * PAGE
        err = ops.madvise(lo, hi - lo, MADV_DONTFORK)
        if err:
            raise RuntimeError(
                f"madvise({lo:#x}, {hi - lo}, MADV_DONTFORK) failed: "
                f"{os.strerror(err)}; a private host pool buffer cannot be "
                "registered without it"
            )
        err = ops.madvise(lo, hi - lo, MADV_HUGEPAGE)
        if err:
            huge_errors.add(os.strerror(err))
        buffers += 1
        nbytes += hi - lo
    if buffers:
        logger.info(
            f"Checkpoint restore: MADV_DONTFORK and MADV_HUGEPAGE set again on "
            f"{buffers} private host pool buffers ({nbytes} bytes), "
            f"hugepage_errno={','.join(sorted(huge_errors)) or '-'}"
        )


def _log(stage: str, phase: str, seconds: float, **fields: Any) -> None:
    extra = "".join(f" {k}={v}" for k, v in fields.items())
    logger.info(f"Checkpoint {stage} phase={phase} seconds={seconds:.3f}{extra}")


def host_pool_release_refusal(scheduler: Scheduler) -> Optional[str]:
    """Why release_host_pool would refuse before releasing anything, or None.
    Reads state only. Covers the attached L3 client (a prepare after a restore
    attached it, or one attached at runtime); the mapping kind is fixed at boot
    and already refuses the startup prepare, and a failed flush depends on the
    drain, so neither is checked here."""
    if not releases_host_pool():
        return None
    tree_cache = getattr(scheduler, "tree_cache", None)
    if not host_pools(tree_cache):
        return None
    if getattr(tree_cache.cache_controller, "enable_storage", False):
        return (
            "SGLANG_CHECKPOINT_RELEASE_HOST_POOL: an L3 storage client is attached "
            "and holds the host pool registered; only the deferred L3 client "
            "(first prepare of a --checkpoint-prepare-on-startup boot) is covered"
        )
    return None


def _refuse_unregistered_host_pool(operation: str, transfers=None) -> None:
    """The L2 transfer engine's gate from the moment a prepare starts to
    unregister the pool until a restore has registered it again: a transfer
    would copy between the device and host memory that is not registered.
    Only a prepare or restore that failed leaves it in place, and then every
    transfer raises, which ends the scheduler."""
    raise RuntimeError(
        f"{operation}: the HiCache host pool released for a process checkpoint "
        "is not registered again (a prepare or restore failed)"
    )


def _set_host_pool_fence(scheduler: Scheduler, fenced: bool) -> None:
    # A controller without an L2 transfer engine runs no transfer to hold back.
    engine = getattr(scheduler.tree_cache.cache_controller, "l2_transfer_engine", None)
    if engine is None:
        return
    if fenced:
        engine.host_pool_gate = _refuse_unregistered_host_pool
    elif engine.host_pool_gate is _refuse_unregistered_host_pool:
        engine.host_pool_gate = None


def release_host_pool(scheduler: Scheduler) -> Optional[ReleasedHostPool]:
    """Prepare side; see the module docstring. Raises on anything that would
    leave the pool half released (the prepare then fails)."""
    if not releases_host_pool():
        return None
    # A pool the last restore is still bringing back is registered first.
    wait_for_host_pool_background(scheduler, "prepare")
    tree_cache = scheduler.tree_cache
    pools = host_pools(tree_cache)
    if not pools:
        logger.info("Checkpoint prepare: no HiCache host pool to release")
        return None
    controller = tree_cache.cache_controller
    if getattr(controller, "enable_storage", False):
        raise RuntimeError(
            "SGLANG_CHECKPOINT_RELEASE_HOST_POOL: an L3 storage client is attached "
            "and holds the host pool registered; only the deferred L3 client "
            "(first prepare of a --checkpoint-prepare-on-startup boot) is covered"
        )
    ops = get_ops()
    tic = time.perf_counter()
    # No device-to-host copy (write-through) may still be writing into the pool.
    ops.synchronize()
    if not scheduler.flush_cache(empty_cache=False):
        raise RuntimeError("could not flush the cache before releasing the host pool")
    flushed = time.perf_counter() - tic

    tensors = registered_host_tensors(pools)
    released = ReleasedHostPool()
    spans = []
    for t in tensors:
        ranges = list(getattr(t, _CUDA_HOST_REGISTERED_RANGES_ATTR))
        spans.append((t, ranges, *_page_span(t, ranges)))
    kinds = ops.mapping_kinds([start for _, _, start, _ in spans])
    for (t, ranges, start, end), kind in zip(spans, kinds):
        if kind not in ("shared", "private_anon"):
            raise RuntimeError(
                f"host pool buffer at {start:#x} is a {kind} mapping; its pages "
                "cannot be returned without losing the mapping's meaning"
            )
        released.buffers.append(ReleasedBuffer(t, ranges, start, end, kind))

    # Held until a restore registers the pool again, also when this prepare
    # fails after the first buffer is unregistered.
    _set_host_pool_fence(scheduler, True)
    for buf in released.buffers:
        for ptr, size in reversed(buf.ranges):
            rc = ops.cuda_unregister(ptr)
            if rc != 0:
                raise RuntimeError(
                    f"cudaHostUnregister({ptr:#x}, size={size}) returned {rc} "
                    f"({ops.cuda_error(rc)})"
                )
        setattr(buf.tensor, _CUDA_HOST_REGISTERED_RANGES_ATTR, [])
    unregistered = time.perf_counter() - tic

    for buf in released.buffers:
        if buf.nbytes == 0:
            continue
        advice = MADV_REMOVE if buf.kind == "shared" else MADV_DONTNEED
        err = ops.madvise(buf.start, buf.nbytes, advice)
        if err:
            raise RuntimeError(
                f"madvise({buf.start:#x}, {buf.nbytes}, "
                f"{'MADV_REMOVE' if advice == MADV_REMOVE else 'MADV_DONTNEED'}) "
                f"failed: {os.strerror(err)}"
            )
    resident = [ops.resident_fraction(b.start, b.nbytes) for b in released.buffers]
    left = max(resident) if resident else 0.0
    _log(
        "prepare",
        "host_pool_release",
        time.perf_counter() - tic,
        buffers=len(released.buffers),
        bytes=released.nbytes,
        kinds=",".join(sorted({b.kind for b in released.buffers})) or "-",
        flush_s=f"{flushed:.3f}",
        unregister_s=f"{unregistered - flushed:.3f}",
        max_resident_after=f"{left:.4f}",
    )
    if left > 0.01:
        raise RuntimeError(
            f"host pool pages still resident after release ({left:.1%} of a "
            "buffer): the checkpoint would carry them"
        )
    scheduler.released_host_pool = released
    return released


def _parallel(tasks: list[Callable[[], Any]], threads: int, device) -> list:
    ops = get_ops()

    def run(fn):
        ops.set_device(device)
        return fn()

    if threads <= 1 or len(tasks) <= 1:
        return [run(fn) for fn in tasks]
    with ThreadPoolExecutor(max_workers=min(threads, len(tasks))) as pool:
        return list(pool.map(run, tasks))


class _Spans:
    """Wall-clock span of each buffer's tasks and the threads that ran them,
    for the HOST_POOL_TIMING lines."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.spans: dict[int, list[float]] = {}
        self.idents: dict[int, set[int]] = {}

    def timed(self, index: int, fn: Callable[[], Any]) -> Callable[[], Any]:
        def run():
            tic = time.perf_counter()
            try:
                return fn()
            finally:
                toc = time.perf_counter()
                with self.lock:
                    span = self.spans.setdefault(index, [tic, toc])
                    span[0], span[1] = min(span[0], tic), max(span[1], toc)
                    self.idents.setdefault(index, set()).add(threading.get_ident())

        return run

    def seconds(self, index: int) -> float:
        span = self.spans.get(index)
        return span[1] - span[0] if span else 0.0

    def threads(self, index: int) -> int:
        """How many threads ran a task of this buffer (0 when none ran)."""
        return len(self.idents.get(index, ()))


def restore_host_pool(scheduler: Scheduler, *, may_defer: bool = False) -> None:
    """Restore side; see the module docstring. A no-op when nothing was
    released. Raises (the restore then fails) on any registration failure or a
    pointer table that changed.

    `may_defer` says that nothing later in this restore needs the pool
    registered. With SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND, and no
    background_refusal, the populate and the registration then run on a
    thread that outlives this call (HostPoolBackgroundRestore), and their
    failure ends the scheduler instead of failing the restore."""
    released: Optional[ReleasedHostPool] = getattr(
        scheduler, "released_host_pool", None
    )
    if released is None:
        return
    if getattr(scheduler, "host_pool_background", None) is not None:
        return  # a redelivered restore: the pool is already on its way back
    ops = get_ops()
    threads = max(1, envs.SGLANG_CHECKPOINT_HOST_POOL_THREADS.get())
    device = ops.current_device()
    if may_defer and envs.SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND.get():
        refusal = background_refusal(scheduler)
        if refusal is None:
            HostPoolBackgroundRestore(scheduler, released, threads, device).start()
            return
        logger.warning(
            "Checkpoint restore: SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND not "
            f"used: {refusal}"
        )

    tic = time.perf_counter()
    _advise_private_buffers(released)
    before = [ops.resident_fraction(b.start, b.nbytes) for b in released.buffers]
    # Already populated from outside the process while the GPU state was
    # restored: walking the full page tables again would only cost time.
    skip = bool(before) and min(before) >= _POPULATED
    tasks, errors = [], []
    lock = threading.Lock()
    spans = _Spans()
    for i, buf in enumerate([] if skip else released.buffers):
        for a in range(buf.start, buf.end, _CHUNK):
            n = min(_CHUNK, buf.end - a)

            def populate(a=a, n=n):
                err = ops.madvise(a, n, MADV_POPULATE_WRITE)
                if err:
                    with lock:
                        errors.append(err)

            tasks.append(spans.timed(i, populate))
    _parallel(tasks, threads, device)
    # A kernel without MADV_POPULATE_WRITE (EINVAL) only costs speed:
    # cudaHostRegister faults the pages in itself.
    _log(
        "restore",
        "host_pool_populate",
        time.perf_counter() - tic,
        bytes=released.nbytes,
        resident_before=f"{min(before) if before else 1.0:.4f}",
        skipped=int(skip),
        threads=threads,
        errno=",".join(sorted({os.strerror(e) for e in errors})) or "-",
    )
    for i, buf in enumerate(released.buffers):
        log_host_pool_timing(
            "restore",
            "populate",
            buf.start,
            buf.nbytes,
            spans.seconds(i),
            spans.threads(i),
            skipped=int(skip),
        )

    tic = time.perf_counter()
    spans = _Spans()

    def register(buf: ReleasedBuffer):
        done = []
        for ptr, size in buf.ranges:
            rc = ops.cuda_register(ptr, size)
            if rc != 0:
                for p, _ in reversed(done):
                    ops.cuda_unregister(p)
                return f"cudaHostRegister({ptr:#x}, {size}) returned {rc} ({ops.cuda_error(rc)})"
            done.append((ptr, size))
        setattr(buf.tensor, _CUDA_HOST_REGISTERED_RANGES_ATTR, list(buf.ranges))
        return None

    failures = [
        f
        for f in _parallel(
            [
                spans.timed(i, lambda b=b: register(b))
                for i, b in enumerate(released.buffers)
            ],
            threads,
            device,
        )
        if f
    ]
    if failures:
        raise RuntimeError(
            "re-registering the host pool failed: " + "; ".join(failures)
        )
    for i, buf in enumerate(released.buffers):
        log_host_pool_timing(
            "restore",
            "register",
            buf.start,
            buf.nbytes,
            spans.seconds(i),
            spans.threads(i),
            chunks=len(buf.ranges),
        )
    checked = _check_pointer_tables(host_pools(scheduler.tree_cache))
    scheduler.released_host_pool = None
    _set_host_pool_fence(scheduler, False)
    _log(
        "restore",
        "host_pool_register",
        time.perf_counter() - tic,
        buffers=len(released.buffers),
        bytes=released.nbytes,
        ranges=sum(len(b.ranges) for b in released.buffers),
        ptr_tables_checked=checked,
    )


def background_refusal(scheduler: Scheduler) -> Optional[str]:
    """Why the pool of this scheduler cannot be brought back in the
    background, or None. The L2 transfer engine is where transfers are held
    back: an L3 client registers the pool with its own transfer engine, and
    HiSparse copies without that engine."""
    controller = getattr(
        getattr(scheduler, "tree_cache", None), "cache_controller", None
    )
    if getattr(controller, "l2_transfer_engine", None) is None:
        return "the cache controller has no L2 transfer engine to hold transfers back"
    if getattr(controller, "enable_storage", False) or getattr(
        scheduler, "hicache_storage_deferred", False
    ):
        return "an L3 storage client registers the host pool"
    if getattr(scheduler, "enable_hisparse", False):
        # Not checked: whether its host pool is one host_pools() returns.
        return "HiSparse copies to and from a host pool outside the L2 transfer engine"
    return None


def _index_geometry(pool: Any, tensor: torch.Tensor) -> Optional[tuple[int, int]]:
    """How the transfers of `pool` address `tensor`, for the pools whose
    transfer code was read for it: (host indices per first-dimension row, rows
    one copy may write). None for anything else: the buffer is then not split
    and a transfer of its pool waits for all of it.

    Every kernel and memcpy of these three pools, page_first layout, stays
    inside the rows of one host index, except the MLA device-to-host copy,
    which writes the `page_size` rows of a KV page in one cudaMemcpy
    (kernels/jit/csrc/kvcacheio/staged_write_back.cuh)."""
    if getattr(pool, "layout", None) != "page_first":
        return None
    try:
        from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
    except ImportError:
        return None
    if isinstance(pool, MLATokenToKVPoolHost):
        if getattr(pool, "dcp_size", 1) == 1 and tensor is pool.kv_buffer:
            return 1, pool.page_size
    elif isinstance(pool, MambaPoolHost):
        if tensor is pool.temporal_buffer or any(tensor is t for t in pool.conv_buffer):
            return 1, 1
    elif isinstance(pool, DSAIndexerPoolHost):
        if tensor is pool.index_k_with_scale_buffer:
            return pool.page_size, 1
    return None


def _host_page_bytes() -> int:
    """The page size of a host pool mapping: the SGLANG_HUGEPAGE_SIZE that
    alloc_mmap maps with, else the base page. A hugepage request that fell back
    to a plain mapping still gets the larger size, a multiple of the base page."""
    hugepage_size = (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip().upper()
    return {"2MB": 2 * 1024 * 1024, "1GB": 1024 * 1024 * 1024}.get(hugepage_size, PAGE)


def _split_buffer(
    buf: ReleasedBuffer, geometry: Optional[tuple[int, int]], chunk_bytes: int
) -> tuple[list[tuple[int, int]], int, int]:
    """The (pointer, size) pieces a background restore registers `buf` in,
    the bytes of a full piece and the bytes of a first-dimension row.

    A piece ends on a copy unit of the pool and on a page of the mapping, the
    rule of pool_host.common._cuda_host_register, so no copy and no page is
    shared by two registrations; on a private buffer that starts on a huge
    page it also ends on one. The boot ranges, 0 and 0 when the buffer is not
    split: no geometry, no chunk size, or a buffer that is not one tensor
    registered whole from a page boundary."""
    keep = (list(buf.ranges), 0, 0)
    t = buf.tensor
    if geometry is None or chunk_bytes <= 0 or not buf.ranges or t.dim() == 0:
        return keep
    ranges = sorted(buf.ranges)
    lo, total = ranges[0][0], sum(size for _, size in ranges)
    rows = t.shape[0]
    if (
        any(p + n != q for (p, n), (q, _) in zip(ranges, ranges[1:]))
        or lo != t.data_ptr()
        or total != t.numel() * t.element_size()
        or rows == 0
        or total % rows
        or lo % PAGE
    ):
        return keep
    row_bytes = total // rows
    unit = math.lcm(geometry[1] * row_bytes, _host_page_bytes())
    if buf.kind == "private_anon" and lo % _HUGE == 0:
        huge = math.lcm(unit, _HUGE)
        if huge <= chunk_bytes:
            unit = huge
    piece = max(1, chunk_bytes // unit) * unit
    return (
        [(lo + off, min(piece, total - off)) for off in range(0, total, piece)],
        piece,
        row_bytes,
    )


_PENDING, _RUNNING, _DONE = range(3)


@dataclass
class _Piece:
    """A range of a released buffer, populated and registered as one."""

    buffer: int  # index of its ReleasedBuffer
    ptr: int
    size: int
    state: int = _PENDING
    asked: bool = False  # a transfer waits for it


@dataclass
class _BufferPlan:
    """The pieces of one released buffer, lowest address first, and how the
    host indices of a transfer name them. `piece_bytes` 0: the buffer keeps
    its boot ranges and a transfer of its pool needs every one of them."""

    pieces: list[int]  # indices into HostPoolBackgroundRestore.pieces
    piece_bytes: int = 0
    row_bytes: int = 0
    slots_per_row: int = 1
    unit_rows: int = 1

    def pieces_of(self, host_indices: Optional[torch.Tensor]) -> set[int]:
        """The pieces a transfer of these host indices reads or writes: the
        piece of every row, and of the `unit_rows` rows a copy writes from the
        first index of each group of `unit_rows` indices (how the staged MLA
        write addresses a KV page: dst_indices[page * page_size]). Pieces end
        on a copy unit, so for the groups the allocator hands out, whole pages
        in order, both name the same piece."""
        if self.piece_bytes == 0:
            return set(self.pieces)
        if host_indices is None or host_indices.numel() == 0:
            return set()
        rows = host_indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        if self.slots_per_row > 1:
            rows = torch.div(rows, self.slots_per_row, rounding_mode="floor")
        named = [
            torch.div(rows * self.row_bytes, self.piece_bytes, rounding_mode="floor")
        ]
        if self.unit_rows > 1:
            ends = (rows[:: self.unit_rows] + self.unit_rows) * self.row_bytes - 1
            named.append(torch.div(ends, self.piece_bytes, rounding_mode="floor"))
        named = torch.unique(torch.cat(named)).clamp_(0, len(self.pieces) - 1)
        return {self.pieces[i] for i in named.tolist()}


class _StageTimes:
    """Seconds a stage spent on each buffer, summed over the batches that
    held one of its pieces, and the threads that ran them."""

    def __init__(self, buffers: int) -> None:
        self.wall = 0.0
        self.seconds = [0.0] * buffers
        self.idents: list[set[int]] = [set() for _ in range(buffers)]

    def add(self, spans: _Spans, wall: float) -> None:
        self.wall += wall
        for i in spans.spans:
            self.seconds[i] += spans.seconds(i)
            self.idents[i] |= spans.idents.get(i, set())


class HostPoolBackgroundRestore:
    """A released host pool populated and registered on a thread that
    /checkpoint/restore does not wait for (SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND).

    The pool's addresses, slot allocators and pointer tables never changed and
    the radix tree is empty since the prepare, so the engine can serve without
    the pool until something has to copy into it or out of it. Every such copy
    is submitted through the L2 transfer engine, whose gate is `wait`. The
    pool is never treated as absent: a transfer is only ever delayed, so the
    slots it gets and the tree it leaves are those of a restore that
    registered the pool first, and the TP ranks need no agreement (each waits
    for its own thread, at the same transfer of the same scheduler iteration).

    A buffer comes back in pieces (about _PIECE_GIB GiB, see _split_buffer),
    lowest address first, which is the order the host slot allocators hand
    rows out after a flush (free_slots is a torch.arange). A batch is at most
    one piece per buffer: populated together, then registered one
    piece after another on the thread, which sleeps _PIECE_YIELD_S after each.
    No two registrations run at once, so a CUDA call of another thread (the
    scheduler's, the PD transport's) waits behind one piece at most. A
    transfer names the pieces its host indices fall into (_BufferPlan.pieces_of);
    those not yet registered go to the front of the order and the transfer
    waits for them only. A prepare and an L3 attach wait for the thread to end.

    The thread touches the OS, CUDA and, once every piece of a buffer is
    registered, that buffer's registration attribute. The pointer tables are
    checked on the scheduler thread, before the thread starts (a mismatch
    fails the restore, as does a private buffer that _advise_private_buffers
    cannot advise again) and again in `finish`, which runs from the gate or
    the scheduler's poll once the thread has ended. A failure of the thread is
    raised there, on every call, which ends the scheduler: the restore has
    already answered. Pieces registered before a failure stay registered until
    the process ends."""

    def __init__(
        self,
        scheduler: Scheduler,
        released: ReleasedHostPool,
        threads: int,
        device: Optional[int],
    ) -> None:
        self.scheduler = scheduler
        self.released = released
        self.threads = threads
        self.device = device
        self.engine = scheduler.tree_cache.cache_controller.l2_transfer_engine
        self.cond = threading.Condition()
        self.started = time.perf_counter()
        # When the restore finished its own work on this rank (mark_ready).
        self.ready_at: Optional[float] = None
        self.first_at: Optional[float] = None  # the first batch was registered
        self.done_at: Optional[float] = None  # the thread ended
        self.error: Optional[BaseException] = None
        self.finished = False
        self.chunk_bytes = _GIB * _PIECE_GIB

        # The pools that hold each released buffer. A buffer two pools share
        # is indexed two ways, so it is not split.
        pools = host_pools(scheduler.tree_cache)
        index = {id(b.tensor): i for i, b in enumerate(released.buffers)}
        members: dict[int, list[int]] = {id(pool): [] for pool in pools}
        geometry: dict[int, list[Optional[tuple[int, int]]]] = {}
        for pool in pools:
            for value in vars(pool).values():
                for t in value if isinstance(value, (list, tuple)) else [value]:
                    i = index.get(id(t))
                    if i is None or i in members[id(pool)]:
                        continue
                    members[id(pool)].append(i)
                    geometry.setdefault(i, []).append(_index_geometry(pool, t))
        self.pieces: list[_Piece] = []
        self.plans: list[_BufferPlan] = []
        for i, buf in enumerate(released.buffers):
            owners = geometry.get(i, [])
            ranges, piece_bytes, row_bytes = _split_buffer(
                buf, owners[0] if len(owners) == 1 else None, self.chunk_bytes
            )
            plan = _BufferPlan(
                list(range(len(self.pieces), len(self.pieces) + len(ranges))),
                piece_bytes,
                row_bytes,
                *(owners[0] if piece_bytes else (1, 1)),
            )
            self.pieces.extend(_Piece(i, ptr, size) for ptr, size in ranges)
            self.plans.append(plan)
        self.by_pool = {
            key: [self.plans[i] for i in buffers] for key, buffers in members.items()
        }

        self.width = max(1, min(threads, len(self.plans)))  # pieces of a batch
        self.cursor = [0] * len(self.plans)  # each buffer's next piece in order
        self.turn = 0  # the buffer the next batch starts its round with
        self.demand: collections.deque[int] = collections.deque()
        self.done_pieces = 0
        self.demand_pieces = 0  # pieces a waiting transfer moved to the front
        self.skip = False
        self.resident_before = 1.0
        self.populate = _StageTimes(len(self.plans))
        self.register = _StageTimes(len(self.plans))
        self.populate_errors: set[int] = set()
        # Operations that found pieces they need not registered, and their wait.
        self.waits: dict[str, int] = {}
        self.wait_seconds = 0.0
        self.wait_max = 0.0
        self.thread = threading.Thread(
            target=self._run, name="checkpoint-host-pool", daemon=True
        )

    def start(self) -> None:
        # The tables name host addresses, which neither the release nor the
        # registration changes: checked before a transfer can pass the gate,
        # while a mismatch can still fail the restore.
        _check_pointer_tables(host_pools(self.scheduler.tree_cache))
        # Two madvise calls per private buffer: here, so that a failure fails
        # the restore instead of the thread.
        _advise_private_buffers(self.released)
        # Logged first, so that the thread's own lines always follow it.
        _log(
            "restore",
            "host_pool_background_start",
            time.perf_counter() - self.started,
            buffers=len(self.released.buffers),
            bytes=self.released.nbytes,
            threads=self.threads,
            chunks=len(self.pieces),
            chunk_bytes=self.chunk_bytes,
        )
        self.engine.host_pool_gate = self.wait
        self.scheduler.host_pool_background = self
        try:
            self.thread.start()
        except BaseException:
            # The pool is still unregistered: hold transfers back as before.
            self.engine.host_pool_gate = _refuse_unregistered_host_pool
            self.scheduler.host_pool_background = None
            raise

    def mark_ready(self) -> None:
        self.ready_at = time.perf_counter()

    # -- the thread

    def _run(self) -> None:
        workers: Optional[ThreadPoolExecutor] = None
        try:
            ops = get_ops()
            before = [
                ops.resident_fraction(b.start, b.nbytes) for b in self.released.buffers
            ]
            # Already populated from outside the process: see restore_host_pool.
            self.resident_before = min(before) if before else 1.0
            self.skip = bool(before) and min(before) >= _POPULATED
            if self.threads > 1:
                workers = ThreadPoolExecutor(
                    max_workers=self.threads, thread_name_prefix="checkpoint-host-pool"
                )
            while True:
                with self.cond:
                    batch = self._next_batch()
                if not batch:
                    break
                self._bring_back(batch, workers)
                with self.cond:
                    for piece in batch:
                        piece.state = _DONE
                        plan = self.plans[piece.buffer]
                        if all(self.pieces[i].state == _DONE for i in plan.pieces):
                            setattr(
                                self.released.buffers[piece.buffer].tensor,
                                _CUDA_HOST_REGISTERED_RANGES_ATTR,
                                [
                                    (self.pieces[i].ptr, self.pieces[i].size)
                                    for i in plan.pieces
                                ],
                            )
                    self.done_pieces += len(batch)
                    first = self.first_at is None
                    if first:
                        self.first_at = time.perf_counter()
                    self.cond.notify_all()
                if first:
                    _log(
                        "restore",
                        "host_pool_background_first",
                        self.first_at - self.started,
                        chunks=len(batch),
                        bytes=sum(piece.size for piece in batch),
                    )
            self._log_stages()
        except BaseException as e:  # raised on the scheduler thread by finish
            logger.exception(
                "Checkpoint restore: the background populate and registration "
                "of the host pool failed; the scheduler stops at its next check"
            )
            with self.cond:
                self.error = e
        finally:
            if workers is not None:
                workers.shutdown(wait=False)
            with self.cond:
                self.done_at = time.perf_counter()
                self.cond.notify_all()

    def _next_batch(self) -> list[_Piece]:
        """At most one piece per buffer (holding self.cond): the pieces a
        transfer waits for, oldest request first, then each other buffer's
        next piece by address."""
        batch: list[_Piece] = []
        taken: set[int] = set()
        for i in list(self.demand):
            piece = self.pieces[i]
            if piece.state != _PENDING:
                self.demand.remove(i)
            elif piece.buffer not in taken and len(batch) < self.width:
                self.demand.remove(i)
                self.demand_pieces += 1
                batch.append(piece)
                taken.add(piece.buffer)
        turn = self.turn
        for k in range(len(self.plans)):
            b = (turn + k) % len(self.plans)
            if len(batch) >= self.width:
                break
            if b in taken:
                continue
            order = self.plans[b].pieces
            while (
                self.cursor[b] < len(order)
                and self.pieces[order[self.cursor[b]]].state != _PENDING
            ):
                self.cursor[b] += 1
            if self.cursor[b] < len(order):
                batch.append(self.pieces[order[self.cursor[b]]])
                taken.add(b)
                self.turn = (b + 1) % len(self.plans)
        for piece in batch:
            piece.state = _RUNNING
        return batch

    def _tasks(
        self,
        tasks: list[Callable[[], Any]],
        workers: Optional[ThreadPoolExecutor],
    ) -> list:
        ops = get_ops()

        def run(fn):
            ops.set_device(self.device)
            return fn()

        if workers is None or len(tasks) <= 1:
            return [run(fn) for fn in tasks]
        return list(workers.map(run, tasks))

    def _bring_back(
        self, batch: list[_Piece], workers: Optional[ThreadPoolExecutor]
    ) -> None:
        """Steps 4 and 5 of the module docstring for the pieces of a batch."""
        ops = get_ops()
        tic = time.perf_counter()
        spans, tasks, errors = _Spans(), [], []
        lock = threading.Lock()
        for piece in [] if self.skip else batch:
            # The whole pages of the piece that the release returned.
            buf = self.released.buffers[piece.buffer]
            lo = max(buf.start, piece.ptr // PAGE * PAGE)
            hi = min(buf.end, -(-(piece.ptr + piece.size) // PAGE) * PAGE)
            for a in range(lo, hi, _CHUNK):
                n = min(_CHUNK, hi - a)

                def populate(a=a, n=n):
                    err = ops.madvise(a, n, MADV_POPULATE_WRITE)
                    if err:
                        with lock:
                            errors.append(err)

                tasks.append(spans.timed(piece.buffer, populate))
        self._tasks(tasks, workers)
        self.populate.add(spans, time.perf_counter() - tic)
        self.populate_errors.update(errors)
        # As in restore_host_pool, a kernel without MADV_POPULATE_WRITE
        # (EINVAL) only costs speed. Any other failure ends the scheduler.
        fatal = sorted({os.strerror(e) for e in errors if e != errno.EINVAL})
        if fatal:
            raise RuntimeError(
                "populating the host pool failed: MADV_POPULATE_WRITE: "
                + ", ".join(fatal)
            )

        spans = _Spans()

        def register(piece: _Piece):
            rc = ops.cuda_register(piece.ptr, piece.size)
            if rc == 0:
                return None
            return (
                f"cudaHostRegister({piece.ptr:#x}, {piece.size}) returned {rc} "
                f"({ops.cuda_error(rc)})"
            )

        # One cudaHostRegister at a time, on this thread: see the class
        # docstring. The pause is not counted in the register stage.
        failures, wall = [], 0.0
        for piece in batch:
            tic = time.perf_counter()
            failure = self._tasks(
                [spans.timed(piece.buffer, lambda p=piece: register(p))], None
            )[0]
            wall += time.perf_counter() - tic
            if failure:
                failures.append(failure)
            time.sleep(_PIECE_YIELD_S)
        self.register.add(spans, wall)
        if failures:
            raise RuntimeError(
                "re-registering the host pool failed: " + "; ".join(failures)
            )

    def _log_stages(self) -> None:
        """The lines of the synchronous restore's populate, and each buffer's
        HOST_POOL_TIMING lines: seconds are summed over the buffer's pieces."""
        _log(
            "restore",
            "host_pool_populate",
            self.populate.wall,
            bytes=self.released.nbytes,
            resident_before=f"{self.resident_before:.4f}",
            skipped=int(self.skip),
            threads=self.threads,
            errno=",".join(sorted({os.strerror(e) for e in self.populate_errors}))
            or "-",
        )
        for stage, times in (("populate", self.populate), ("register", self.register)):
            for i, buf in enumerate(self.released.buffers):
                extra = (
                    {"skipped": int(self.skip)}
                    if stage == "populate"
                    else {"chunks": len(self.plans[i].pieces)}
                )
                log_host_pool_timing(
                    "restore",
                    stage,
                    buf.start,
                    buf.nbytes,
                    times.seconds[i],
                    len(times.idents[i]),
                    **extra,
                )

    # -- the scheduler thread

    def _needed(self, transfers: list) -> set[int]:
        """The pieces the host indices of `transfers` fall into; every piece
        when a transfer names a pool this restore does not know."""
        need: set[int] = set()
        for transfer in transfers:
            plans = self.by_pool.get(id(transfer.host_pool))
            if plans is None:
                return set(range(len(self.pieces)))
            for plan in plans:
                need |= plan.pieces_of(transfer.host_indices)
        return need

    def wait(self, operation: str, transfers: Optional[list] = None) -> None:
        """Block until the pieces `transfers` address are registered, then
        `finish` if the thread has ended. The gate of the L2 transfer engine.

        Without transfers (a prepare, an L3 attach) block until the thread
        has ended, not only until every piece is registered: the thread still
        logs after its last piece, and `finish` must run here, before the
        caller goes on. A prepare that went on without it would leave its new
        release record to the next poll's `finish`, which would clear it."""
        whole = transfers is None
        need = range(len(self.pieces)) if whole else self._needed(transfers)
        waited = None
        with self.cond:
            missing = [i for i in need if self.pieces[i].state != _DONE]
            if (missing or whole) and self.error is None and self.done_at is None:
                asked = 0
                if transfers is not None:
                    for i in missing:
                        piece = self.pieces[i]
                        if piece.state == _PENDING and not piece.asked:
                            piece.asked = True
                            self.demand.append(i)
                            asked += 1
                tic = said = time.perf_counter()
                while (
                    self.error is None
                    and self.done_at is None
                    and (whole or any(self.pieces[i].state != _DONE for i in missing))
                ):
                    self.cond.wait(timeout=_WAIT_LOG_S)
                    now = time.perf_counter()
                    if now - said >= _WAIT_LOG_S:
                        said = now
                        logger.warning(
                            f"Checkpoint restore: {operation} has waited "
                            f"{now - tic:.1f}s for the host pool populate and "
                            "registration"
                        )
                waited = time.perf_counter() - tic
                self.waits[operation] = self.waits.get(operation, 0) + 1
                self.wait_seconds += waited
                self.wait_max = max(self.wait_max, waited)
        if waited is not None:
            _log(
                "restore",
                "host_pool_background_wait",
                waited,
                op=operation,
                chunks=len(missing),
                demanded=asked,
            )
        if self.done_at is not None:
            self.finish()
        else:
            self._raise_failure()

    def poll(self) -> None:
        """Every scheduler iteration: `finish` once the thread has ended."""
        if self.done_at is not None:
            self.finish()

    def _raise_failure(self) -> None:
        error = self.error
        if (
            error is None
            and self.done_at is not None
            and self.done_pieces < len(self.pieces)
        ):
            error = RuntimeError("its thread ended with pieces not registered")
        if error is not None:
            raise RuntimeError(
                "bringing the HiCache host pool back in the background "
                f"failed after /checkpoint/restore answered: {error}"
            ) from error

    def finish(self) -> None:
        with self.cond:
            if self.finished:
                return
            self._raise_failure()
            tic = time.perf_counter()
            checked = _check_pointer_tables(host_pools(self.scheduler.tree_cache))
            # Only what this restore owns: never a later release's record.
            if self.scheduler.released_host_pool is self.released:
                self.scheduler.released_host_pool = None
            self.finished = True
            if self.engine.host_pool_gate == self.wait:
                self.engine.host_pool_gate = None
            if self.scheduler.host_pool_background is self:
                self.scheduler.host_pool_background = None
            now = time.perf_counter()
            _log(
                "restore",
                "host_pool_register",
                self.register.wall + now - tic,
                buffers=len(self.released.buffers),
                bytes=self.released.nbytes,
                ranges=len(self.pieces),
                ptr_tables_checked=checked,
            )
            ready = self.ready_at

            def after_ready(at: Optional[float]) -> str:
                return "-" if ready is None or at is None else f"{at - ready:.3f}"

            _log(
                "restore",
                "host_pool_background",
                self.done_at - self.started,
                chunks=len(self.pieces),
                first_chunk_after_ready_s=after_ready(self.first_at),
                done_after_ready_s=after_ready(self.done_at),
                usable_after_ready_s=after_ready(now),
                demand_chunks=self.demand_pieces,
                waited_ops=sum(self.waits.values()),
                waited_s=f"{self.wait_seconds:.3f}",
                waited_max_s=f"{self.wait_max:.3f}",
                waits=",".join(f"{k}:{v}" for k, v in sorted(self.waits.items()))
                or "-",
            )


def wait_for_host_pool_background(scheduler: Scheduler, operation: str) -> None:
    """Before `operation` uses the host pool outside the L2 transfer engine:
    wait for a background restore of the pool. A no-op without one."""
    background = getattr(scheduler, "host_pool_background", None)
    if background is not None:
        background.wait(operation)


def _check_pointer_tables(pools: list) -> int:
    """The device-side pointer tables built over the pool at boot must name the
    same addresses after the registration is redone (CUDA UVA keeps the host
    address as the device address; this verifies it instead of assuming it)."""
    n = 0
    for pool in pools:
        table = getattr(pool, "data_ptrs", None)
        refs = getattr(pool, "data_refs", None)
        if not isinstance(table, torch.Tensor) or not refs:
            continue
        # This tree builds the table from the raw host addresses
        # (pool_host/mla.py); it has no make_kernel_ptr_table.
        fresh = torch.tensor(
            [t.data_ptr() for t in refs], dtype=torch.uint64, device=table.device
        )
        # As int64 views: comparison kernels do not cover uint64 everywhere.
        if not torch.equal(
            fresh.cpu().view(torch.int64), table.cpu().view(torch.int64)
        ):
            raise RuntimeError(
                f"host pool {getattr(pool, 'pool_name', pool)!r}: the kernel pointer "
                "table differs after re-registration"
            )
        n += 1
    return n
