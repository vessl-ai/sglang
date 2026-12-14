"""One host copy of the rank-replicated KV for all TP ranks of a server.

``SGLANG_HICACHE_SHARED_HOST_KV=1`` replaces the per-rank host buffers of the
MLA KV host pool and the DSA index-K host pool -- whose bytes are identical on
every TP rank -- with one memfd that TP rank 0 creates and the other ranks map
through ``/proc/<pid>/fd/<fd>``. The rest of HiCache keeps running per rank:

* every rank runs its own host allocator; the shared buffer is correct only
  while all ranks hand out the same host slots in the same order. Each rank
  folds its KV host allocator's alloc/free results into a running digest that
  rides on the per-step ready-count sync and stops the server on a mismatch.
* only TP rank 0 copies device KV and index-K into the shared buffer; the other
  ranks drop those transfers from their write submissions but still queue one
  write ack per submission, so the ack count MIN-sync passes on "rank 0's copy
  finished" to every rank before any of them may load the slots.
* every rank still loads from the shared buffer into its own GPU.
* a per-page generation word in a second small memfd checks the protocol at
  run time: the writer makes a page's word odd when it submits a backup and
  even once its copy has finished (before the ack count leaves the rank); a
  loading rank records the words when it submits a load and compares them when
  its copy has finished (again before its ack count leaves the rank). A changed
  or odd word is a torn read, counted in ``torn_reads`` and logged; with
  ``SGLANG_HICACHE_SHARED_HOST_KV_STRICT=1`` it raises.

Per-rank pools (the Mamba/KDA state pool, which is TP-sharded) are untouched.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import itertools
import logging
import math
import mmap
import os
import platform
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator

logger = logging.getLogger(__name__)

SHARED_HOST_KV_ALLOCATOR = "shared_host_kv"
SHARED_HOST_KV_ENV = "SGLANG_HICACHE_SHARED_HOST_KV"

_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MPOL_INTERLEAVE = 3
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}

_MASK62 = (1 << 62) - 1
_MASK64 = (1 << 64) - 1


class SharedHostKVError(RuntimeError):
    """The shared host KV buffer could not be set up or lost rank agreement."""


def shared_host_kv_enabled() -> bool:
    return bool(envs.SGLANG_HICACHE_SHARED_HOST_KV.get())


# ---------------------------------------------------------------------------
# The ranks that share one buffer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SharingGroup:
    """Ranks that share one host buffer: the attention-TP group."""

    cpu_group: Any  # a gloo ProcessGroup
    ranks: tuple[int, ...]  # global ranks, group rank order
    rank_in_group: int

    @property
    def world_size(self) -> int:
        return len(self.ranks)

    @property
    def is_owner(self) -> bool:
        """Group rank 0 creates the buffer and writes every backup into it."""
        return self.rank_in_group == 0

    @property
    def src(self) -> int:
        return self.ranks[0]


_GROUP_OVERRIDE: Optional[SharingGroup] = None


def set_sharing_group_override(group: Optional[SharingGroup]) -> None:
    """Use ``group`` instead of the runtime attention-TP group (tests)."""
    global _GROUP_OVERRIDE
    _GROUP_OVERRIDE = group


def sharing_group() -> SharingGroup:
    if _GROUP_OVERRIDE is not None:
        return _GROUP_OVERRIDE
    from sglang.srt.runtime_context import get_parallel

    coordinator = get_parallel().attn_tp_group
    return SharingGroup(
        cpu_group=coordinator.cpu_group,
        ranks=tuple(coordinator.ranks),
        rank_in_group=coordinator.rank_in_group,
    )


# ---------------------------------------------------------------------------
# Start-up conditions
# ---------------------------------------------------------------------------


def validate_shared_host_kv_server_args(cfg: Any) -> None:
    """Refuse to start when the flag is on and a static condition fails.

    The conditions that need the built device pools (MLA KV, no DCP, no
    layer or page sharding, attention-TP width) are checked again when the
    host pools are built (``check_shared_host_kv_pool``).
    """
    if not shared_host_kv_enabled():
        return
    problems = []
    if not cfg.enable_hierarchical_cache:
        problems.append("--enable-hierarchical-cache is not set")
    if getattr(cfg, "enable_unified_cache_external_linker", False):
        problems.append("--enable-unified-cache-external-linker is set")
    if cfg.pp_size != 1:
        problems.append(f"--pp-size is {cfg.pp_size}, not 1")
    if cfg.tp_size <= 1:
        problems.append(f"--tp-size is {cfg.tp_size}; sharing needs TP > 1")
    if cfg.hicache_write_policy != "write_through":
        problems.append(
            f"--hicache-write-policy is {cfg.hicache_write_policy!r}, not 'write_through'"
        )
    if (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip():
        problems.append("SGLANG_HUGEPAGE_SIZE is set (hugetlb host pools)")
    if getattr(cfg, "enable_kv_cache_sharding", False):
        problems.append("--enable-kv-cache-sharding is set")
    device = getattr(cfg, "device", None)
    if device not in (None, "cuda"):
        problems.append(f"--device is {device!r}, not cuda")
    if getattr(cfg, "hicache_host_memory_mode", "cache") != "cache":
        problems.append(
            f"--hicache-host-memory-mode is {cfg.hicache_host_memory_mode!r}, not 'cache'"
        )
    if problems:
        raise ValueError(
            f"{SHARED_HOST_KV_ENV}=1 cannot be used with this configuration: "
            + "; ".join(problems)
            + ". Unset it or fix the configuration."
        )


def check_shared_host_kv_pool(*, kv_pool: Any, use_mla: bool, allocator_type: str):
    """Conditions that need the built device KV pool; raises if one fails."""
    from sglang.srt.mem_cache.pool_host.common import get_allocator_class_from_storage
    from sglang.srt.runtime_context import get_memory, get_parallel
    from sglang.srt.utils import is_cuda

    parallel = get_parallel()
    memory = get_memory()
    problems = []
    if not is_cuda():
        problems.append("the platform is not CUDA")
    if not use_mla:
        problems.append("the KV pool is not an MLA pool (its KV is not rank-replicated)")
    if parallel.pp_size != 1:
        problems.append(f"pp_size is {parallel.pp_size}")
    if parallel.attn_cp_size != 1:
        problems.append(f"attn_cp_size is {parallel.attn_cp_size}")
    if parallel.attn_tp_size <= 1:
        problems.append(f"attn_tp_size is {parallel.attn_tp_size}; nothing to share")
    if parallel.dcp_enabled:
        problems.append("decode context parallel (DCP) is enabled")
    if getattr(kv_pool, "layer_shard_enabled", False):
        problems.append("the device KV pool is layer-sharded")
    from sglang.srt.mem_cache.page_interleave_pool import PageInterleaveKVPoolMixin

    if isinstance(kv_pool, PageInterleaveKVPoolMixin):
        problems.append("the device KV pool is page-interleaved (KV cache sharding)")
    if memory.hicache_write_policy != "write_through":
        problems.append(f"hicache_write_policy is {memory.hicache_write_policy!r}")
    if memory.hicache_host_memory_mode != "cache":
        problems.append(
            f"hicache_host_memory_mode is {memory.hicache_host_memory_mode!r}"
        )
    if memory.hicache_mem_layout not in (
        "layer_first",
        "page_first",
        "page_first_direct",
        "page_unified",
    ):
        problems.append(f"hicache_mem_layout is {memory.hicache_mem_layout!r}")
    if get_allocator_class_from_storage(allocator_type) is not HostTensorAllocator:
        problems.append(
            f"the storage backend brings its own host allocator ({allocator_type!r})"
        )
    if (envs.SGLANG_HUGEPAGE_SIZE.get() or "").strip():
        problems.append("SGLANG_HUGEPAGE_SIZE is set (hugetlb host pools)")
    if problems:
        raise ValueError(
            f"{SHARED_HOST_KV_ENV}=1 cannot share this HiCache host pool: "
            + "; ".join(problems)
            + "."
        )


# ---------------------------------------------------------------------------
# memfd rendezvous
# ---------------------------------------------------------------------------


def _host_identity() -> tuple[str, int]:
    """(boot id, pid namespace inode): a /proc/<pid> path names the same process
    only for ranks on the same boot of the same host in the same pid namespace."""
    with open("/proc/sys/kernel/random/boot_id") as f:
        boot_id = f.read().strip()
    return boot_id, os.stat("/proc/self/ns/pid").st_ino


def _online_numa_nodes() -> list[int]:
    try:
        with open("/sys/devices/system/node/online") as f:
            spec = f.read().strip()
    except OSError:
        return [0]
    nodes = []
    for part in spec.split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        nodes.extend(range(int(lo), int(hi or lo) + 1))
    return nodes or [0]


def _mm_address(mm: mmap.mmap) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(mm))


def interleave_mapping(mm: mmap.mmap, nbytes: int) -> str:
    """mbind(MPOL_INTERLEAVE) the mapping over all online NUMA nodes.

    Must run before the pages are faulted in. Returns what happened, for the
    attach log line; never raises (the buffer still works without it).
    """
    nodes = _online_numa_nodes()
    if len(nodes) <= 1:
        return f"skipped (nodes={nodes})"
    sysno = _SYS_MBIND.get(platform.machine())
    if sysno is None:
        return f"skipped (no mbind syscall number for {platform.machine()})"
    words = max(nodes) // 64 + 1
    mask = (ctypes.c_ulong * words)()
    for node in nodes:
        mask[node // 64] |= 1 << (node % 64)
    libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
    libc.syscall.restype = ctypes.c_long
    rc = libc.syscall(
        ctypes.c_long(sysno),
        ctypes.c_void_p(_mm_address(mm)),
        ctypes.c_ulong(nbytes),
        ctypes.c_ulong(_MPOL_INTERLEAVE),
        mask,
        ctypes.c_ulong(words * 64 + 1),
        ctypes.c_uint(0),
    )
    if rc != 0:
        err = ctypes.get_errno()
        logger.warning(
            "Shared host KV: mbind(MPOL_INTERLEAVE, nodes=%s) failed: errno %d (%s); "
            "pages will follow the creating rank's NUMA policy.",
            nodes,
            err,
            os.strerror(err),
        )
        return f"failed (errno {err})"
    return f"interleave nodes={nodes}"


def _populate(fd: int, mm: mmap.mmap, nbytes: int) -> mmap.mmap:
    """Fault every page of a MAP_SHARED mapping in, writable.

    cudaHostRegister must pin real pages. On the creating rank this allocates
    the shmem pages; on an attaching rank it only maps pages that exist.
    """
    try:
        mm.madvise(_MADV_POPULATE_WRITE)
        return mm
    except (OSError, ValueError, AttributeError):
        pass
    # Kernels without MADV_POPULATE_WRITE (< 5.14): map again with MAP_POPULATE.
    # The shmem object keeps any mbind policy set on the first mapping.
    populated = mmap.mmap(fd, nbytes, flags=mmap.MAP_SHARED | _MAP_POPULATE, prot=_PROT_RW)
    mm.close()
    return populated


@dataclass
class SharedMapping:
    mm: mmap.mmap
    nbytes: int
    is_owner: bool
    owner_pid: int
    owner_fd: int
    # Kept open by the owner for its lifetime; None on attaching ranks.
    fd: Optional[int]
    numa: str

    def close_fd(self) -> None:
        if self.fd is not None:
            try:
                os.close(self.fd)
            except OSError:
                pass
            self.fd = None


def rendezvous_memfd(
    *,
    nbytes: int,
    fingerprint: tuple,
    name: str,
    group: Optional[SharingGroup] = None,
    interleave: bool = False,
    owner_precheck=None,
) -> SharedMapping:
    """Create (group rank 0) or attach (the others) one shared memfd mapping.

    Every rank of ``group`` must call this at the same point with the same
    ``nbytes`` and ``fingerprint``; it issues one broadcast and one all-reduce
    on the group's gloo group, so a failure on any rank fails all of them.
    """
    group = group or sharing_group()
    alloc_bytes = max(math.ceil(nbytes / mmap.PAGESIZE), 1) * mmap.PAGESIZE
    local_error: Optional[BaseException] = None
    mapping: Optional[SharedMapping] = None
    payload: dict
    if group.is_owner:
        fd = None
        try:
            if owner_precheck is not None:
                owner_precheck(alloc_bytes)
            fd = os.memfd_create(name, getattr(os, "MFD_CLOEXEC", 1))
            os.ftruncate(fd, alloc_bytes)
            mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
            numa = interleave_mapping(mm, alloc_bytes) if interleave else "default"
            mm = _populate(fd, mm, alloc_bytes)
            mapping = SharedMapping(
                mm=mm,
                nbytes=alloc_bytes,
                is_owner=True,
                owner_pid=os.getpid(),
                owner_fd=fd,
                fd=fd,
                numa=numa,
            )
            payload = {
                "ok": True,
                "pid": os.getpid(),
                "fd": fd,
                "nbytes": alloc_bytes,
                "fingerprint": fingerprint,
                "identity": _host_identity(),
            }
        except BaseException as error:  # reported to the peers, then raised
            local_error = error
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            payload = {"ok": False, "error": repr(error)}
    else:
        payload = {}
    box = [payload]
    torch.distributed.broadcast_object_list(box, src=group.src, group=group.cpu_group)
    payload = box[0]
    if not group.is_owner:
        try:
            if not payload.get("ok"):
                raise SharedHostKVError(
                    f"TP rank 0 failed to create shared host buffer {name!r}: "
                    f"{payload.get('error')}"
                )
            if payload["identity"] != _host_identity():
                raise SharedHostKVError(
                    f"shared host buffer {name!r}: this rank is not on the same "
                    f"host boot and pid namespace as TP rank 0 "
                    f"(rank 0 {payload['identity']}, here {_host_identity()})"
                )
            if payload["fingerprint"] != fingerprint or payload["nbytes"] != alloc_bytes:
                raise SharedHostKVError(
                    f"shared host buffer {name!r}: layout differs from TP rank 0 "
                    f"(rank 0 {payload['fingerprint']} {payload['nbytes']} B, "
                    f"here {fingerprint} {alloc_bytes} B)"
                )
            path = f"/proc/{payload['pid']}/fd/{payload['fd']}"
            fd = os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
            try:
                size = os.fstat(fd).st_size
                if size != alloc_bytes:
                    raise SharedHostKVError(
                        f"shared host buffer {name!r}: {path} has {size} B, "
                        f"expected {alloc_bytes} B"
                    )
                mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
                mm = _populate(fd, mm, alloc_bytes)
            finally:
                os.close(fd)
            mapping = SharedMapping(
                mm=mm,
                nbytes=alloc_bytes,
                is_owner=False,
                owner_pid=payload["pid"],
                owner_fd=payload["fd"],
                fd=None,
                numa="owner's",
            )
        except BaseException as error:
            local_error = error
    status = torch.tensor([0 if local_error is not None else 1], dtype=torch.int32)
    torch.distributed.all_reduce(
        status, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    if local_error is not None:
        if mapping is not None:
            mapping.close_fd()
        raise SharedHostKVError(
            f"shared host buffer {name!r} setup failed on group rank "
            f"{group.rank_in_group}: {local_error!r}"
        ) from local_error
    if int(status.item()) == 0:
        assert mapping is not None
        mapping.close_fd()
        raise SharedHostKVError(
            f"shared host buffer {name!r}: another TP rank failed to create or "
            "attach it (see that rank's log)"
        )
    assert mapping is not None
    return mapping


# ---------------------------------------------------------------------------
# The allocator the shared pools use
# ---------------------------------------------------------------------------


class SharedHostKVTensorAllocator(HostTensorAllocator):
    """Allocates host tensors in a memfd shared by the attention-TP group.

    ``alloc_with_host_register`` then cudaHostRegisters and mlocks each rank's
    own mapping, exactly as for a private buffer.
    """

    def __init__(self):
        super().__init__()
        self.group = sharing_group()
        # Read by host_memory_preflight: the owner books the whole buffer
        # against the host, the attaching ranks book nothing.
        self.shared_host_kv_owner = self.group.is_owner
        # Set by the pool before allocate(); it joins the layout fingerprint.
        self.layout_tag: tuple = ()
        self.mappings: list[SharedMapping] = []
        # (bytes, available bytes) of each budget charge this rank made.
        self.budget_checks: list[tuple[int, int]] = []

    def _budget_check(self, nbytes: int) -> None:
        self.budget_checks.append((nbytes, owner_budget_check(nbytes)))

    @property
    def is_owner(self) -> bool:
        return self.group.is_owner

    def allocate(self, dims: tuple, dtype: torch.dtype, device: str) -> torch.Tensor:
        assert device == "cpu", (
            f"SharedHostKVTensorAllocator only supports CPU allocations; got {device!r}"
        )
        self.dtype = dtype
        self.dims = dims
        numel = math.prod(dims)
        nbytes = numel * torch.empty([], dtype=dtype).element_size()
        fingerprint = (tuple(self.layout_tag), tuple(dims), str(dtype), nbytes)
        label = str(self.layout_tag[0]) if self.layout_tag else "pool"
        start = time.perf_counter()
        mapping = rendezvous_memfd(
            nbytes=nbytes,
            fingerprint=fingerprint,
            name=f"sglang_shared_host_kv_{label}",
            group=self.group,
            interleave=bool(envs.SGLANG_HICACHE_SHARED_HOST_KV_INTERLEAVE.get()),
            owner_precheck=self._budget_check,
        )
        self.mappings.append(mapping)
        logger.info(
            "SHARED-HOST-KV attach pool=%s role=%s group_rank=%d/%d bytes=%d "
            "owner_pid=%d owner_fd=%d numa=%s seconds=%.2f",
            label,
            "owner" if mapping.is_owner else "attached",
            self.group.rank_in_group,
            self.group.world_size,
            mapping.nbytes,
            mapping.owner_pid,
            mapping.owner_fd,
            mapping.numa,
            time.perf_counter() - start,
        )
        return torch.frombuffer(mapping.mm, dtype=dtype, count=numel).reshape(dims)


def is_shared_host_pool(pool: Any) -> bool:
    return isinstance(getattr(pool, "allocator", None), SharedHostKVTensorAllocator)


def shared_host_kv_preflight(mapping_lengths: Iterable[int], *, owner: bool):
    """What ``host_memory_preflight`` reports for a shared pool: nothing.

    No rank may fail before the rendezvous, or its peers would wait in the
    broadcast until the gloo timeout. The owner charges the whole buffer once
    against the host inside the rendezvous (``owner_budget_check``) and every
    rank stops together when it does not fit; the other ranks charge 0.
    """
    from sglang.srt.mem_cache.pool_host.base import HostMemoryPreflight

    return HostMemoryPreflight(0, 0)


def owner_budget_check(nbytes: int) -> int:
    """Charge the shared buffer once against the host's available memory (not
    divided by the local rank count); returns the available bytes."""
    from sglang.srt.mem_cache.host_memory import available_host_memory_bytes
    from sglang.srt.mem_cache.pool_host.base import HICACHE_HOST_MEMORY_RESERVE_BYTES

    available = (
        available_host_memory_bytes(allow_cgroup_fallback=True)
        - HICACHE_HOST_MEMORY_RESERVE_BYTES
    )
    if nbytes > available:
        raise SharedHostKVError(
            f"Not enough host memory for the shared host KV buffer: requesting "
            f"{nbytes / 1e9:.2f} GB (charged once for the whole TP group) but only "
            f"{available / 1e9:.2f} GB free. Please reduce the size of the "
            "hierarchical cache."
        )
    return available


# ---------------------------------------------------------------------------
# Allocation digest
# ---------------------------------------------------------------------------

_OP_ALLOC = 0xA11C
_OP_FREE = 0xF4EE
_OP_CLEAR = 0xC1EA


def _mix64(x: int) -> int:
    """splitmix64 finalizer."""
    x &= _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def fold_alloc_digest(state: int, op: int, indices: Optional[torch.Tensor]) -> int:
    """Fold one allocator result (op, slots in order) into a 64-bit digest."""
    import zlib

    if indices is None or indices.numel() == 0:
        crc, n = 0, 0
    else:
        array = indices.detach().to("cpu", torch.int64).contiguous().numpy()
        crc, n = zlib.crc32(array.tobytes()), int(array.size)
    return _mix64(state ^ _mix64((op << 48) ^ (n << 16) ^ crc))


def combine_digest(base: int, alloc_digest: int) -> int:
    """A non-negative 62-bit value equal on all ranks iff both inputs are."""
    return ((base & _MASK62) * 0x9E3779B97F4A7C15 ^ alloc_digest) & _MASK62


# ---------------------------------------------------------------------------
# Per-server state: single writer, generation words, counters
# ---------------------------------------------------------------------------


class _SharedAckInfo:
    """Rides on a HiCacheAck; ``done`` makes each ack handled once."""

    __slots__ = ("pages", "snapshot", "done")

    def __init__(self, pages: np.ndarray, snapshot: Optional[np.ndarray] = None):
        self.pages = pages
        self.snapshot = snapshot
        self.done = False


class SharedHostKVState:
    """Shared-host bookkeeping that one HiCache controller carries."""

    def __init__(
        self,
        *,
        group: SharingGroup,
        anchor_pool: Any,
        shared_pools: Sequence[Any],
        gens_mapping: SharedMapping,
        page_size: int,
        page_num: int,
        strict: bool = False,
        log_interval_s: float = 60.0,
    ):
        self.group = group
        self.is_writer = group.is_owner
        self.anchor_pool = anchor_pool
        self._shared_pool_ids = frozenset(id(pool) for pool in shared_pools)
        self.shared_pool_labels = [
            str(getattr(pool, "pool_label", type(pool).__name__)) for pool in shared_pools
        ]
        self.page_size = page_size
        self.page_num = page_num
        self._gens_mapping = gens_mapping
        self.gens = np.frombuffer(gens_mapping.mm, dtype=np.uint32, count=page_num)
        self.strict = strict
        self.log_interval_s = log_interval_s
        self._last_log = time.monotonic()
        # Counters (cumulative).
        self.torn_reads = 0  # pages
        self.torn_events = 0  # load acks with at least one torn page
        self.digest_checks = 0
        self.write_submits = 0
        self.skipped_transfers = 0
        self.released_writes = 0
        self.checked_loads = 0

    @classmethod
    def create(
        cls,
        *,
        anchor_pool: Any,
        shared_pools: Sequence[Any],
        group: Optional[SharingGroup] = None,
    ) -> "SharedHostKVState":
        """Collective over the sharing group: every rank must call it."""
        group = group or sharing_group()
        page_size = int(anchor_pool.page_size)
        page_num = int(anchor_pool.size) // page_size + 1
        mapping = rendezvous_memfd(
            nbytes=page_num * 4,
            fingerprint=("generation", page_num, page_size),
            name="sglang_shared_host_kv_gens",
            group=group,
        )
        anchor_pool.enable_alloc_digest()
        state = cls(
            group=group,
            anchor_pool=anchor_pool,
            shared_pools=shared_pools,
            gens_mapping=mapping,
            page_size=page_size,
            page_num=page_num,
            strict=bool(envs.SGLANG_HICACHE_SHARED_HOST_KV_STRICT.get()),
            log_interval_s=float(envs.SGLANG_HICACHE_SHARED_HOST_KV_LOG_INTERVAL_S.get()),
        )
        logger.info(
            "SHARED-HOST-KV ready role=%s group_rank=%d/%d shared_pools=%s "
            "pages=%d page_size=%d strict=%s",
            "writer" if state.is_writer else "reader",
            group.rank_in_group,
            group.world_size,
            state.shared_pool_labels,
            page_num,
            page_size,
            state.strict,
        )
        return state

    # -- helpers ------------------------------------------------------------

    def is_shared_pool(self, pool: Any) -> bool:
        return id(pool) in self._shared_pool_ids

    def _pages(self, host_indices: Optional[torch.Tensor]) -> Optional[np.ndarray]:
        if host_indices is None or host_indices.numel() == 0:
            return None
        array = host_indices.detach().to("cpu", torch.int64).numpy()
        return np.unique(array // self.page_size)

    # -- write side ---------------------------------------------------------

    def on_write_submit(
        self, transfers: list, host_indices: Optional[torch.Tensor]
    ) -> tuple[list, Optional[_SharedAckInfo]]:
        """Filter one write submission; returns (transfers to run, ack info).

        The writer runs every transfer and marks the anchor pages odd. Every
        other rank drops the shared pools' transfers and keeps the rest (the
        per-rank state pool); its ack is still queued by the caller.
        """
        self.write_submits += 1
        if self.is_writer:
            pages = self._pages(host_indices)
            if pages is None:
                return transfers, None
            current = self.gens[pages]
            self.gens[pages] = (current + 1) | 1
            return transfers, _SharedAckInfo(pages)
        kept = [t for t in transfers if id(t.host_pool) not in self._shared_pool_ids]
        self.skipped_transfers += len(transfers) - len(kept)
        return kept, None

    def _release(self, info: _SharedAckInfo) -> None:
        current = self.gens[info.pages]
        self.gens[info.pages] = current + (current & 1)
        info.done = True
        self.released_writes += 1

    # -- load side ----------------------------------------------------------

    def on_load_submit(
        self, host_indices: Optional[torch.Tensor]
    ) -> Optional[_SharedAckInfo]:
        pages = self._pages(host_indices)
        if pages is None:
            return None
        return _SharedAckInfo(pages, self.gens[pages].copy())

    def _check(self, info: _SharedAckInfo) -> None:
        info.done = True
        self.checked_loads += 1
        now = self.gens[info.pages]
        bad = (now != info.snapshot) | ((info.snapshot & 1) == 1)
        torn = int(np.count_nonzero(bad))
        if not torn:
            return
        self.torn_reads += torn
        self.torn_events += 1
        sample = info.pages[bad][:8].tolist()
        message = (
            f"SHARED-HOST-KV torn read: {torn} of {info.pages.size} host pages "
            f"changed or were mid-write while this rank (group rank "
            f"{self.group.rank_in_group}) loaded them; sample pages {sample}, "
            f"generation at submit {info.snapshot[bad][:8].tolist()}, "
            f"now {now[bad][:8].tolist()}"
        )
        if self.strict:
            raise SharedHostKVError(message)
        logger.warning(message)

    # -- per-step hook --------------------------------------------------------

    def on_ready_counts(
        self, write_acks: Sequence, n_write: int, load_acks: Sequence, n_load: int
    ) -> None:
        """Run on each rank after it counted its finished acks, before the
        counts are reduced across ranks: no peer can act on these acks yet."""
        if self.is_writer:
            for ack in itertools.islice(write_acks, n_write):
                info = getattr(ack, "shared_host", None)
                if info is not None and not info.done:
                    self._release(info)
        for ack in itertools.islice(load_acks, n_load):
            info = getattr(ack, "shared_host", None)
            if info is not None and not info.done:
                self._check(info)
        self.maybe_log()

    # -- digest -------------------------------------------------------------

    def combine_digest(self, base: int) -> int:
        self.digest_checks += 1
        return combine_digest(base, self.anchor_pool.alloc_digest)

    def raise_digest_mismatch(self, detail: str) -> None:
        raise SharedHostKVError(
            "SHARED-HOST-KV host allocation digest diverged across TP ranks "
            f"(group rank {self.group.rank_in_group}, local alloc digest "
            f"{self.anchor_pool.alloc_digest:#018x}, {detail}). The ranks no longer "
            "hand out the same host KV slots, so the shared host buffer would "
            "serve another prefix's KV; stopping. (This value also covers the "
            "write_back reclaim order and the live storage prefetch set.)"
        )

    # -- reporting ----------------------------------------------------------

    def stats(self) -> dict:
        return {
            "torn": self.torn_reads,
            "torn_events": self.torn_events,
            "digest_checks": self.digest_checks,
            "write_submits": self.write_submits,
            "skipped_transfers": self.skipped_transfers,
            "released_writes": self.released_writes,
            "checked_loads": self.checked_loads,
        }

    def maybe_log(self, now: Optional[float] = None) -> bool:
        if self.log_interval_s <= 0:
            return False
        now = time.monotonic() if now is None else now
        if now - self._last_log < self.log_interval_s:
            return False
        self._last_log = now
        logger.info(
            "SHARED-HOST-KV role=%s group_rank=%d %s",
            "writer" if self.is_writer else "reader",
            self.group.rank_in_group,
            " ".join(f"{key}={value}" for key, value in self.stats().items()),
        )
        return True


def shared_host_kv_state(controller: Any) -> Optional[SharedHostKVState]:
    """The controller's SharedHostKVState, or None (flag off, or a stand-in
    controller that does not carry one)."""
    state = getattr(controller, "shared_host_kv", None)
    return state if isinstance(state, SharedHostKVState) else None


def attach_shared_host_kv(host_pool_group: Any, cache_controller: Any) -> None:
    """Build the shared-host state for a freshly built HiCache stack.

    Collective over the sharing group. Raises when the flag is on but the
    stack has no shareable anchor pool, instead of silently running unshared.
    """
    anchor = host_pool_group.anchor_entry.host_pool
    if not is_shared_host_pool(anchor):
        raise ValueError(
            f"{SHARED_HOST_KV_ENV}=1, but this model's HiCache stack has no "
            f"rank-replicated MLA KV host pool to share (anchor host pool: "
            f"{type(anchor).__name__}). Unset {SHARED_HOST_KV_ENV}."
        )
    shared_pools = [
        entry.host_pool
        for entry in host_pool_group.entry_map.values()
        if is_shared_host_pool(entry.host_pool)
    ]
    cache_controller.shared_host_kv = SharedHostKVState.create(
        anchor_pool=anchor, shared_pools=shared_pools
    )
