"""One host copy of the rank-replicated KV for all TP ranks of a server.

"Shared" here means shared across the TP ranks of a server. It is not the
per-rank shared host layout (``uses_shared_host_layout``), in which one rank's
KV and side pools share one allocation domain.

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
  or odd word is a torn read. The rank that finds it sets a flag bit in its
  digest on the same per-step sync, and after that exchange every rank raises
  ``SharedHostKVError`` and the server stops, like a digest mismatch.
  ``SGLANG_HICACHE_SHARED_HOST_KV_STRICT=0`` only counts it in ``torn_reads``
  and logs it.

Per-rank pools (the Mamba/KDA state pool, which is TP-sharded) are untouched.

Sizing. ``--hicache-size`` (GB) sizes the host pools as without the flag: on
a hybrid stack it is split over the KV and state pools in proportion to their
device sizes; on a plain KV stack it sizes the MLA KV pool, and the DSA index-K
pool is added on top with the same page count. ``--hicache-ratio`` sizes each
pool from its device pool. With the flag the MLA KV and index-K pools sized
this way are each held once by the TP group instead of once per rank; the
per-rank state pool keeps its size on every rank. Each data-parallel replica
(``--dp-size`` > 1) is its own group with its own buffer. The default
auto-sizing (neither flag given) budgets one copy of every pool per rank, so it
is refused with the flag.

The flag is for a prefill (or non-disaggregated) server only: a PD decode
server is refused, since its retraction backup and host receive paths write
host KV without the single-writer protocol. So is ``--enable-pd-role-switch``,
which can turn a prefill server into a decode server at run time, after the
start-up checks have passed. Attention DP is refused too: each attention-TP
group would hold its own buffer, each charged against the whole host.

Page placement (``SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT``). A shmem page lands
on the NUMA node of the task that first touches it, unless an mbind policy is
set. Without a shared buffer every rank first-touches its own pool on its GPU's
node (sglang binds each scheduler's CPUs to that node with numactl). ``ranks``
(the default) keeps that balance: TP rank 0 only creates and sizes the memfd,
then every rank write-faults its own 2 MiB chunks (chunk i belongs to group
rank i % world) from its scheduler thread, a barrier follows, and only then
does each rank map the whole buffer. ``owner`` has TP rank 0 fault the whole
buffer (every page on rank 0's node). ``interleave`` mbinds the buffer over the
NUMA nodes of the group's CPU bindings, which needs CAP_SYS_NICE; the group
falls back to ``ranks``, with a warning, when the bindings cover at most one
node, the CPU architecture has no known mbind syscall number (only x86_64 and
aarch64 have one), or the kernel refuses the call.

Only the ``file`` storage backend (or none) is allowed with the flag: the
proof that late L3 reads cannot land in a reused shared page covers its
synchronous read path only.
"""

from __future__ import annotations

import copy
import ctypes
import ctypes.util
import errno
import itertools
import logging
import math
import mmap
import os
import platform
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.pool_host.common import HostTensorAllocator

logger = logging.getLogger(__name__)

SHARED_HOST_KV_ALLOCATOR = "shared_host_kv"
SHARED_HOST_KV_ENV = "SGLANG_HICACHE_SHARED_HOST_KV"
SHARED_HOST_KV_PLACEMENT_ENV = "SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT"
PLACEMENT_RANKS = "ranks"
PLACEMENT_OWNER = "owner"
PLACEMENT_INTERLEAVE = "interleave"
PLACEMENTS = (PLACEMENT_RANKS, PLACEMENT_OWNER, PLACEMENT_INTERLEAVE)
# The unit of the per-rank first touch. 2 MiB is the PMD size with 4 KiB base
# pages (x86-64), so where shmem THP is on there (shmem_enabled is "never" by
# default) a huge page does not straddle two ranks' chunks; with 64 KiB base
# pages (some aarch64 kernels) the PMD size is 512 MiB and it may.
PLACEMENT_CHUNK_BYTES = 2 << 20
# Storage backends whose L3 reads are proven safe with a shared host buffer.
SHARED_HOST_KV_STORAGE_BACKENDS = ("file",)

_PROT_RW = mmap.PROT_READ | mmap.PROT_WRITE
_MAP_POPULATE = getattr(mmap, "MAP_POPULATE", 0x08000)
_MADV_POPULATE_WRITE = getattr(mmap, "MADV_POPULATE_WRITE", 23)
_MPOL_INTERLEAVE = 3
_SYS_MBIND = {"x86_64": 237, "aarch64": 235}

_MASK62 = (1 << 62) - 1
_MASK64 = (1 << 64) - 1
# Set in this rank's per-step sync digest when it found a torn read in strict
# mode; the combined digest itself stays below it (``combine_digest``).
TORN_DIGEST_FLAG = 1 << 62


class SharedHostKVError(RuntimeError):
    """The shared host KV buffer could not be set up or lost rank agreement."""


def shared_host_kv_enabled() -> bool:
    return bool(envs.SGLANG_HICACHE_SHARED_HOST_KV.get())


def parse_placement(value: Optional[str]) -> str:
    """One of PLACEMENTS (case and surrounding spaces ignored); raises otherwise."""
    text = (value or "").strip().lower()
    if text not in PLACEMENTS:
        raise ValueError(
            f"{SHARED_HOST_KV_PLACEMENT_ENV} is {value!r}; expected one of "
            + ", ".join(PLACEMENTS)
        )
    return text


def shared_host_kv_placement() -> str:
    return parse_placement(envs.SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT.get())


def shared_host_kv_storage_problem(
    storage_backend: Optional[str], name: str = "the storage backend"
) -> Optional[str]:
    """Why ``storage_backend`` may not run with a shared host buffer, or None.

    ``name`` is what the message calls the backend: the CLI argument at
    argument resolution; the default for an attach, which also serves the
    admin API (``PUT /hicache/storage-backend``)."""
    if storage_backend is None or storage_backend in SHARED_HOST_KV_STORAGE_BACKENDS:
        return None
    return (
        f"{name} is {storage_backend!r}; only the 'file' backend "
        "is verified with a shared host buffer"
    )


def check_shared_host_kv_storage_backend(storage_backend: str) -> None:
    """Refuse a storage backend attach (at start-up or at run time) that the
    shared host buffer does not support.

    The flag alone decides: the start-up attach runs before the controller
    carries its shared state, and that state exists only with the flag."""
    if not shared_host_kv_enabled():
        return
    problem = shared_host_kv_storage_problem(storage_backend)
    if problem is not None:
        raise ValueError(
            f"{SHARED_HOST_KV_ENV}=1 cannot attach this storage backend: {problem}. "
            f"Use the 'file' backend, or unset {SHARED_HOST_KV_ENV}."
        )


def shared_host_kv_write_policy_problem(
    controller: Any, write_policy: Optional[str]
) -> Optional[str]:
    """Why a run-time switch to ``write_policy`` (the admin storage-backend
    API) is refused for a controller with a shared host buffer, or None.

    Start-up allows write_through only; any other policy releases or backs up
    host pages outside the single-writer protocol."""
    if write_policy is None or write_policy == "write_through":
        return None
    if shared_host_kv_state(controller) is None:
        return None
    return (
        f"{SHARED_HOST_KV_ENV}=1 cannot switch the HiCache write policy: "
        f"hicache_write_policy is {write_policy!r}, not 'write_through'. "
        f"Keep write_through, or restart without {SHARED_HOST_KV_ENV}."
    )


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


def validate_shared_host_kv_server_args(
    cfg: Any, is_mla_model: Optional[Callable[[], Optional[bool]]] = None
) -> None:
    """Refuse to start when the flag is on and a static condition fails.

    ``is_mla_model`` says whether the model uses MLA attention (None when the
    model config is not available at argument resolution). When the host
    pools are built, ``check_shared_host_kv_pool`` checks the platform, the
    parallel layout, MLA KV, page sharding and the HiCache settings again from
    the runtime values, and also what only the built pools show (a
    layer-sharded device KV pool).
    """
    if not shared_host_kv_enabled():
        return
    problems = []
    if not cfg.enable_hierarchical_cache:
        problems.append("--enable-hierarchical-cache is not set")
    if is_mla_model is not None and is_mla_model() is False:
        problems.append(
            "the model does not use MLA attention (its KV is not rank-replicated)"
        )
    if getattr(cfg, "disaggregation_mode", None) == "decode":
        problems.append(
            "--disaggregation-mode is 'decode'; the flag is for a prefill or "
            "non-disaggregated server only"
        )
    if getattr(cfg, "enable_pd_role_switch", False):
        problems.append(
            "--enable-pd-role-switch is set; the server may switch to decode at "
            "run time, and the flag is for a prefill or non-disaggregated server "
            "only"
        )
    if getattr(cfg, "hicache_host_memory_fraction", None) is not None:
        # Resolved to None by an explicit --hicache-ratio or --hicache-size.
        problems.append(
            "HiCache auto-sizing is on (neither --hicache-ratio nor --hicache-size "
            "is set) and it assumes one host copy per rank; pass --hicache-ratio "
            "or --hicache-size (with the flag the shared pools are held once, "
            "not per rank)"
        )
    if getattr(cfg, "enable_unified_cache_external_linker", False):
        problems.append("--enable-unified-cache-external-linker is set")
    if cfg.pp_size != 1:
        problems.append(f"--pp-size is {cfg.pp_size}, not 1")
    if cfg.tp_size <= 1:
        problems.append(f"--tp-size is {cfg.tp_size}; sharing needs TP > 1")
    if cfg.nnodes > 1:
        problems.append(f"--nnodes is {cfg.nnodes}; the TP ranks must share one host")
    if cfg.dcp_size > 1:
        problems.append(f"--dcp-size is {cfg.dcp_size}, not 1")
    if cfg.attn_cp_size > 1:
        problems.append(f"--attn-cp-size is {cfg.attn_cp_size}, not 1")
    if cfg.attn_dp_size > 1:
        problems.append(
            f"--attn-dp-size is {cfg.attn_dp_size}; attention DP is not supported "
            "(each attention-TP group would hold its own buffer)"
        )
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
    storage_problem = shared_host_kv_storage_problem(
        getattr(cfg, "hicache_storage_backend", None), name="--hicache-storage-backend"
    )
    if storage_problem is not None:
        problems.append(storage_problem)
    try:
        shared_host_kv_placement()
    except ValueError as error:
        problems.append(str(error))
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
        problems.append(
            "the KV pool is not an MLA pool (its KV is not rank-replicated)"
        )
    if parallel.pp_size != 1:
        problems.append(f"pp_size is {parallel.pp_size}")
    if parallel.attn_cp_size != 1:
        problems.append(f"attn_cp_size is {parallel.attn_cp_size}")
    if parallel.attn_dp_size != 1:
        problems.append(f"attn_dp_size is {parallel.attn_dp_size} (attention DP)")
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


def _parse_id_list(spec: str) -> list[int]:
    """'0-3,8,10-11' -> [0, 1, 2, 3, 8, 10, 11] (sysfs cpulist / nodelist)."""
    ids = []
    for part in spec.strip().split(","):
        if not part:
            continue
        lo, _, hi = part.partition("-")
        ids.extend(range(int(lo), int(hi or lo) + 1))
    return ids


def _online_numa_nodes() -> list[int]:
    try:
        with open("/sys/devices/system/node/online") as f:
            return _parse_id_list(f.read()) or [0]
    except OSError:
        return [0]


def cpu_numa_nodes(cpus: Optional[set] = None) -> list[int]:
    """NUMA nodes of ``cpus`` (default: the CPUs this thread may run on, i.e.
    the scheduler's numactl binding to its GPU's node)."""
    cpus = os.sched_getaffinity(0) if cpus is None else set(cpus)
    nodes = []
    for node in _online_numa_nodes():
        try:
            with open(f"/sys/devices/system/node/node{node}/cpulist") as f:
                node_cpus = set(_parse_id_list(f.read()))
        except OSError:
            continue
        if node_cpus & cpus:
            nodes.append(node)
    return nodes


def own_chunk_ranges(
    nbytes: int, rank: int, world: int, chunk: int = PLACEMENT_CHUNK_BYTES
) -> list[tuple[int, int]]:
    """(offset, length) of the chunks group rank ``rank`` first-touches under
    the ``ranks`` placement: chunk i belongs to rank i % world.

    Round robin rather than one contiguous range per rank: the host allocator
    hands out the lowest free slots first, so contiguous ranges would put all
    early traffic on rank 0's node.
    """
    return [
        (offset, min(chunk, nbytes - offset))
        for offset in range(rank * chunk, nbytes, world * chunk)
    ]


def _populate_write(
    mm: mmap.mmap, offset: int = 0, length: Optional[int] = None
) -> bool:
    """MADV_POPULATE_WRITE ``length`` bytes of ``mm`` from ``offset`` (default:
    the whole mapping). False when the kernel does not support it (EINVAL,
    kernels < 5.14) or this Python's mmap has no madvise; the caller then
    faults the pages another way.

    Any other error (ENOMEM, EFAULT, EINTR, EHWPOISON, ...) is raised, and
    the rendezvous stops every rank on it: the other ways cannot report it
    (an mmap with MAP_POPULATE succeeds without the pages it could not fault
    in, and a memset has no error to return).
    """
    try:
        if length is None:
            mm.madvise(_MADV_POPULATE_WRITE)
        else:
            mm.madvise(_MADV_POPULATE_WRITE, offset, length)
        return True
    except AttributeError:
        return False
    except OSError as error:
        if error.errno == errno.EINVAL:
            return False
        raise SharedHostKVError(
            f"MADV_POPULATE_WRITE failed with errno {error.errno} "
            f"({errno.errorcode.get(error.errno, '?')}: {error.strerror})"
        ) from error


def prefault_ranges(mm: mmap.mmap, ranges: Sequence[tuple[int, int]]) -> None:
    """Write-fault the pages of ``ranges`` in this thread.

    The first touch allocates each shmem page, and with no mbind policy it
    lands on this thread's NUMA node. Writing makes the touch an allocating,
    writable fault, the same kind cudaHostRegister and the D2H copies need.
    """
    use_madvise = True
    base_address = None
    for offset, length in ranges:
        if use_madvise:
            if _populate_write(mm, offset, length):
                continue
            # Kernels without MADV_POPULATE_WRITE (< 5.14): write zeros.
            use_madvise = False
        if base_address is None:
            base_address = _mm_address(mm)
        ctypes.memset(base_address + offset, 0, length)


def parse_numa_maps(text: str, address: int, nbytes: int) -> Optional[dict]:
    """Per-node page counts of the mapping [address, address + nbytes) from
    ``/proc/<pid>/numa_maps`` text, summed over the VMAs it may be split into.

    Returns None when no line starts inside the range. ``pages`` is in units
    of ``page_kb`` KiB (numa_maps counts base pages for THP-backed shmem).
    """
    nodes: dict[int, int] = {}
    policies = []
    page_kb = None
    found = False
    for line in text.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        try:
            start = int(fields[0], 16)
        except ValueError:
            continue
        if not (address <= start < address + nbytes):
            continue
        found = True
        if fields[1] not in policies:
            policies.append(fields[1])
        for field in fields[2:]:
            key, _, value = field.partition("=")
            if len(key) > 1 and key[0] == "N" and key[1:].isdigit() and value.isdigit():
                node = int(key[1:])
                nodes[node] = nodes.get(node, 0) + int(value)
            elif key == "kernelpagesize_kB" and value.isdigit():
                page_kb = int(value)
    if not found:
        return None
    return {
        "nodes": dict(sorted(nodes.items())),
        "policy": ",".join(policies),
        "page_kb": page_kb,
    }


def format_numa_pages(nodes: dict) -> str:
    """{0: 12, 1: 34} -> 'N0:12,N1:34' ('none' when no page is mapped)."""
    return (
        ",".join(f"N{node}:{pages}" for node, pages in sorted(nodes.items())) or "none"
    )


def _mm_address(mm: mmap.mmap) -> int:
    return ctypes.addressof(ctypes.c_char.from_buffer(mm))


def interleave_mapping(
    mm: mmap.mmap, nbytes: int, nodes: Optional[Sequence[int]] = None
) -> tuple[bool, str]:
    """mbind(MPOL_INTERLEAVE) the mapping over ``nodes`` (default: all online).

    Must run before the pages are faulted in. Returns (applied, note) for the
    attach log line; never raises (the buffer still works without it).
    """
    nodes = sorted(set(_online_numa_nodes() if nodes is None else nodes))
    if len(nodes) <= 1:
        return False, f"skipped (nodes={nodes})"
    sysno = _SYS_MBIND.get(platform.machine())
    if sysno is None:
        return False, f"skipped (no mbind syscall number for {platform.machine()})"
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
        return False, f"failed (errno {err}: {os.strerror(err)})"
    return True, f"interleave nodes={nodes}"


def _populate(fd: int, mm: mmap.mmap, nbytes: int) -> mmap.mmap:
    """Fault every page of a MAP_SHARED mapping in, writable.

    cudaHostRegister must pin real pages. Where a page does not exist yet this
    allocates it (on this thread's node); where it exists (another rank faulted
    it) this only fills this process's page tables.
    """
    if _populate_write(mm):
        return mm
    # Kernels without MADV_POPULATE_WRITE (< 5.14): map again with MAP_POPULATE.
    # The shmem object keeps any mbind policy set on the first mapping.
    populated = mmap.mmap(
        fd, nbytes, flags=mmap.MAP_SHARED | _MAP_POPULATE, prot=_PROT_RW
    )
    mm.close()
    return populated


@dataclass
class SharedMapping:
    mm: Optional[mmap.mmap]  # None only while an attaching rank sets it up
    nbytes: int
    is_owner: bool
    owner_pid: int
    owner_fd: int
    # Kept open by the owner for its lifetime; attaching ranks close theirs at
    # the end of the rendezvous (None afterwards).
    fd: Optional[int]
    numa: str
    # The placement the group used (ranks, owner, or interleave).
    placement: str = PLACEMENT_OWNER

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
    placement: str = PLACEMENT_OWNER,
    owner_precheck=None,
    pool_label: Optional[str] = None,
) -> SharedMapping:
    """Create (group rank 0) or attach (the others) one shared memfd mapping.

    Every rank of ``group`` must call this at the same point with the same
    ``nbytes``, ``fingerprint`` and ``placement``. It issues one all-gather,
    one broadcast and one all-reduce on the group's gloo group, so a failure
    on any rank fails all of them. With ``ranks`` the all-reduce is also the
    barrier after the per-rank prefault, and a second all-reduce follows once
    every rank has mapped the whole buffer.
    """
    group = group or sharing_group()
    label = pool_label or name
    alloc_bytes = max(math.ceil(nbytes / mmap.PAGESIZE), 1) * mmap.PAGESIZE
    local_error: Optional[BaseException] = None
    mapping: Optional[SharedMapping] = None
    payload: dict
    # The first collective carries every rank's placement and the NUMA nodes
    # of its CPU binding (its GPU's node), so the ranks agree on the placement
    # before any step that depends on it, and interleave covers their union
    # only (all online nodes would put pages on other GPUs' nodes).
    gathered: list = [None] * group.world_size
    torch.distributed.all_gather_object(
        gathered,
        (str(placement).strip().lower(), cpu_numa_nodes()),
        group=group.cpu_group,
    )
    placements = [rank_placement for rank_placement, _ in gathered]
    if any(rank_placement != placements[0] for rank_placement in placements):
        raise SharedHostKVError(
            f"shared host buffer {name!r}: the TP ranks disagree on "
            f"{SHARED_HOST_KV_PLACEMENT_ENV} (per group rank: {placements})"
        )
    placement = parse_placement(placements[0])
    interleave_nodes: Optional[list[int]] = None
    if placement == PLACEMENT_INTERLEAVE:
        interleave_nodes = sorted({node for _, nodes in gathered for node in nodes})
    if group.is_owner:
        fd = None
        try:
            if owner_precheck is not None:
                owner_precheck(alloc_bytes)
            fd = os.memfd_create(name, getattr(os, "MFD_CLOEXEC", 1))
            os.ftruncate(fd, alloc_bytes)
            mm = mmap.mmap(fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW)
            effective = placement
            numa = "default"
            if placement == PLACEMENT_INTERLEAVE:
                applied, numa = interleave_mapping(mm, alloc_bytes, interleave_nodes)
                if not applied:
                    effective = PLACEMENT_RANKS
                    logger.warning(
                        "SHARED-HOST-KV pool=%s placement=interleave not applied: "
                        "mbind(MPOL_INTERLEAVE, nodes=%s) %s; falling back to "
                        "placement=ranks (each rank first-touches its own chunks).",
                        label,
                        interleave_nodes,
                        numa,
                    )
            if effective != PLACEMENT_RANKS:
                mm = _populate(fd, mm, alloc_bytes)
            mapping = SharedMapping(
                mm=mm,
                nbytes=alloc_bytes,
                is_owner=True,
                owner_pid=os.getpid(),
                owner_fd=fd,
                fd=fd,
                numa=numa,
                placement=effective,
            )
            payload = {
                "ok": True,
                "pid": os.getpid(),
                "fd": fd,
                "nbytes": alloc_bytes,
                "fingerprint": fingerprint,
                "identity": _host_identity(),
                "placement": effective,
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
    # The owner decides the placement (an interleave it could not apply turns
    # into ranks); every rank follows it so the extra barrier matches up.
    effective = payload.get("placement", placement) if payload.get("ok") else placement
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
            if (
                payload["fingerprint"] != fingerprint
                or payload["nbytes"] != alloc_bytes
            ):
                raise SharedHostKVError(
                    f"shared host buffer {name!r}: layout differs from TP rank 0 "
                    f"(rank 0 {payload['fingerprint']} {payload['nbytes']} B, "
                    f"here {fingerprint} {alloc_bytes} B)"
                )
            path = f"/proc/{payload['pid']}/fd/{payload['fd']}"
            fd = os.open(path, os.O_RDWR | getattr(os, "O_CLOEXEC", 0))
            # Kept until the end of the rendezvous: the second populate pass of
            # the ranks placement may need it (MAP_POPULATE fallback).
            mapping = SharedMapping(
                mm=None,
                nbytes=alloc_bytes,
                is_owner=False,
                owner_pid=payload["pid"],
                owner_fd=payload["fd"],
                fd=fd,
                numa="owner's",
                placement=effective,
            )
            size = os.fstat(fd).st_size
            if size != alloc_bytes:
                raise SharedHostKVError(
                    f"shared host buffer {name!r}: {path} has {size} B, "
                    f"expected {alloc_bytes} B"
                )
            mapping.mm = mmap.mmap(
                fd, alloc_bytes, flags=mmap.MAP_SHARED, prot=_PROT_RW
            )
            if effective != PLACEMENT_RANKS:
                mapping.mm = _populate(fd, mapping.mm, alloc_bytes)
        except BaseException as error:
            local_error = error
    if effective == PLACEMENT_RANKS and local_error is None and payload.get("ok"):
        try:
            _prefault_own_chunks(mapping, group, label)
        except BaseException as error:
            local_error = error
    _agree(group, local_error, mapping, name, "create or attach")
    assert mapping is not None
    if effective == PLACEMENT_RANKS:
        # Every chunk has its page now (the all-reduce above was the barrier),
        # so this only fills this rank's page tables; faulting the whole
        # mapping before the barrier would have placed other ranks' chunks.
        try:
            mapping.mm = _populate(mapping.fd, mapping.mm, alloc_bytes)
        except BaseException as error:
            local_error = error
        _agree(group, local_error, mapping, name, "map")
    if not mapping.is_owner:
        mapping.close_fd()
    if group.is_owner:
        _log_numa_pages(mapping, label)
    return mapping


def _prefault_own_chunks(
    mapping: SharedMapping, group: SharingGroup, label: str
) -> None:
    """The ranks placement: write-fault this rank's chunks from this thread,
    which runs under the scheduler's CPU binding to its GPU's NUMA node."""
    ranges = own_chunk_ranges(mapping.nbytes, group.rank_in_group, group.world_size)
    start = time.perf_counter()
    prefault_ranges(mapping.mm, ranges)
    logger.info(
        "SHARED-HOST-KV prefault placement=ranks pool=%s group_rank=%d/%d chunks=%d "
        "bytes=%d cpu_nodes=%s seconds=%.2f",
        label,
        group.rank_in_group,
        group.world_size,
        len(ranges),
        sum(length for _, length in ranges),
        cpu_numa_nodes(),
        time.perf_counter() - start,
    )


def _agree(
    group: SharingGroup,
    local_error: Optional[BaseException],
    mapping: Optional[SharedMapping],
    name: str,
    step: str,
) -> None:
    """All-reduce this rank's status; raise on every rank if any rank failed."""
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
            f"shared host buffer {name!r}: another TP rank failed to {step} it "
            "(see that rank's log)"
        )


def _log_numa_pages(mapping: SharedMapping, label: str) -> None:
    """Log where the shared buffer's pages are, from /proc/self/numa_maps.

    Runs on the owner after every rank faulted its pages in, so the counts
    cover the whole buffer. Never raises.
    """
    start = time.perf_counter()
    try:
        with open("/proc/self/numa_maps") as f:
            summary = parse_numa_maps(f.read(), _mm_address(mapping.mm), mapping.nbytes)
    except OSError as error:
        logger.info(
            "SHARED-HOST-KV placement=%s pool=%s numa_pages=unavailable (%s)",
            mapping.placement,
            label,
            error,
        )
        return
    if summary is None:
        logger.info(
            "SHARED-HOST-KV placement=%s pool=%s numa_pages=unavailable (mapping not "
            "found in numa_maps)",
            mapping.placement,
            label,
        )
        return
    page_kb = summary["page_kb"] or mmap.PAGESIZE // 1024
    logger.info(
        "SHARED-HOST-KV placement=%s pool=%s numa_pages=%s page_kb=%d "
        "mapped_pages=%d expected_pages=%d policy=%s seconds=%.2f",
        mapping.placement,
        label,
        format_numa_pages(summary["nodes"]),
        page_kb,
        sum(summary["nodes"].values()),
        mapping.nbytes // (page_kb * 1024),
        summary["policy"],
        time.perf_counter() - start,
    )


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
        # Read once; rendezvous_memfd checks that every rank has the same value.
        self.placement = envs.SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT.get()
        # Set by the pool before allocate(); it joins the layout fingerprint.
        self.layout_tag: tuple = ()
        self.mappings: list[SharedMapping] = []

    def _budget_check(self, nbytes: int) -> None:
        charged = nbytes + shared_page_table_bytes(nbytes, self.group.world_size)
        owner_budget_check(charged)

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
            placement=self.placement,
            owner_precheck=self._budget_check,
            pool_label=label,
        )
        self.mappings.append(mapping)
        logger.info(
            "SHARED-HOST-KV attach pool=%s role=%s group_rank=%d/%d bytes=%d "
            "owner_pid=%d owner_fd=%d placement=%s numa=%s seconds=%.2f",
            label,
            "owner" if mapping.is_owner else "attached",
            self.group.rank_in_group,
            self.group.world_size,
            mapping.nbytes,
            mapping.owner_pid,
            mapping.owner_fd,
            mapping.placement,
            mapping.numa,
            time.perf_counter() - start,
        )
        return torch.frombuffer(mapping.mm, dtype=dtype, count=numel).reshape(dims)


def is_shared_host_pool(pool: Any) -> bool:
    return isinstance(getattr(pool, "allocator", None), SharedHostKVTensorAllocator)


SHARED_POOL_LOG_NOTE = " (one buffer shared by the TP ranks, charged once by TP rank 0)"


def host_pool_log_size(pool: Any, allocation_bytes: int) -> tuple[int, str]:
    """(bytes, note) for a host pool's allocation log line. A shared pool's
    preflight books 0 bytes on every rank, so its line reports the size of the
    shared buffer instead and says that it is shared."""
    if not is_shared_host_pool(pool):
        return allocation_bytes, ""
    return sum(pool.get_mapping_lengths()), SHARED_POOL_LOG_NOTE


def shared_page_table_bytes(nbytes: int, world_size: int) -> int:
    """Last-level page tables of ``world_size`` processes that each map all of
    an ``nbytes`` buffer with base pages: 8 B per page per process (about 0.2%
    of the buffer per rank with 4 KiB pages; less where huge pages map it)."""
    return world_size * (nbytes // mmap.PAGESIZE) * 8


def owner_budget_check(nbytes: int) -> int:
    """Charge the shared buffer once against the host's available memory (not
    divided by the local rank count); returns the available bytes.

    No rank may fail before the rendezvous, or its peers would wait in the
    rendezvous's first collective (the all-gather) until the gloo timeout, so
    every rank reports nothing for a shared pool in ``host_memory_preflight``
    and the owner charges here, inside the rendezvous, where a refusal stops
    every rank together.
    """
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

# Op tags that HostKVCache folds into its allocation digest.
OP_ALLOC = 0xA11C
OP_FREE = 0xF4EE
OP_CLEAR = 0xC1EA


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
    """A non-negative 62-bit value: equal on all ranks when both inputs are,
    and different with high probability when either differs (a hash: it can
    collide, and the top two bits of ``base`` are dropped)."""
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
        strict: bool = True,
        log_interval_s: float = 60.0,
    ):
        self.group = group
        self.is_writer = group.is_owner
        self.anchor_pool = anchor_pool
        self._shared_pool_ids = frozenset(id(pool) for pool in shared_pools)
        self.shared_pool_labels = [
            str(getattr(pool, "pool_label", type(pool).__name__))
            for pool in shared_pools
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
        # This step's first torn read in strict mode, raised by raise_if_torn.
        self._torn_message: Optional[str] = None

    @classmethod
    def create(
        cls,
        *,
        anchor_pool: Any,
        shared_pools: Sequence[Any],
        group: Optional[SharingGroup] = None,
    ) -> SharedHostKVState:
        """Collective over the sharing group: every rank must call it."""
        group = group or sharing_group()
        page_size = int(anchor_pool.page_size)
        page_num = int(anchor_pool.size) // page_size + 1
        mapping = rendezvous_memfd(
            nbytes=page_num * 4,
            fingerprint=("generation", page_num, page_size),
            name="sglang_shared_host_kv_gens",
            group=group,
            pool_label="gens",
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
            log_interval_s=float(
                envs.SGLANG_HICACHE_SHARED_HOST_KV_LOG_INTERVAL_S.get()
            ),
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

    def reader_write_op(self, op: Any, host_pool_group: Any) -> Any:
        """The part of a write ``op`` that a reader rank copies, for the token
        and byte counts of its ack: ``on_write_submit`` drops the shared pools'
        transfers, so the reader counts the per-rank pools' transfers only.

        The anchor (KV) pool is always shared (``attach_shared_host_kv``
        refuses a stack whose anchor is not), and so is every sidecar that
        rides its slots (the DSA index-K follows its root's allocator, and the
        QSA index-key pool is refused), so leaving out the anchor's slots
        leaves out nothing a reader copies.
        """
        entry_map = getattr(host_pool_group, "entry_map", {})
        # A shallow copy, not a new CacheOperation: the constructor would take
        # an id (and with it the default priority) from the shared counter.
        part = copy.copy(op)
        part.host_indices = op.host_indices[:0]
        part.device_indices = op.device_indices[:0]
        part.pool_transfers = [
            t
            for t in op.pool_transfers or []
            if id(entry_map[t.name].host_pool) not in self._shared_pool_ids
        ] or None
        return part

    def _release(self, info: _SharedAckInfo) -> None:
        current = self.gens[info.pages]
        self.gens[info.pages] = current + (current & 1)
        info.done = True
        self.released_writes += 1

    def on_write_failed(self, info: Optional[_SharedAckInfo]) -> None:
        """The submission that ``on_write_submit`` marked raised: make its pages
        even again. They move to a new value rather than back to the old one,
        since copies queued before the raise may have changed bytes, so a load
        that overlapped is still caught."""
        if info is not None and not info.done:
            self._release(info)

    def on_reset(self) -> None:
        """The controller dropped its pending acks (``HiCacheController.reset``):
        the writer makes every odd word even, since no ack is left to release
        it and a later load of that page would read as torn."""
        if self.is_writer:
            odd = (self.gens & 1) == 1
            self.gens[odd] += 1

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
        if not self.strict:
            logger.warning(message)
            return
        # Not raised here: the other ranks would wait for this rank in the
        # step's ready-count exchange, and a rank that read the words after
        # the rewrite has nothing to detect. combine_digest sends a flag on the
        # same exchange instead, and every rank raises after it.
        if self._torn_message is None:
            self._torn_message = message

    # -- per-step hook --------------------------------------------------------

    def on_ready_counts(
        self, write_acks: Sequence, n_write: int, load_acks: Sequence, n_load: int
    ) -> None:
        """Run on each rank after it counted its finished acks, before the
        counts are reduced across ranks: no peer can act on these acks yet.
        A torn read found here (strict mode) is raised after the exchange, on
        every rank, by raise_if_torn."""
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
        """This rank's per-step sync digest. Bit 62 (``TORN_DIGEST_FLAG``) is
        set when on_ready_counts found a torn read in strict mode."""
        self.digest_checks += 1
        digest = combine_digest(base, self.anchor_pool.alloc_digest)
        if self._torn_message is not None:
            digest |= TORN_DIGEST_FLAG
        return digest

    def raise_if_torn(self, max_digest: int) -> None:
        """After the ready-count exchange, on every rank: stop when the largest
        sync digest of the step carries ``TORN_DIGEST_FLAG``, so every rank
        raises at the same point whichever rank found the torn read."""
        if not max_digest & TORN_DIGEST_FLAG:
            return
        message = self._torn_message
        self._torn_message = None
        if message is None:
            message = (
                "SHARED-HOST-KV torn read on another TP rank in this step; this "
                f"rank (group rank {self.group.rank_in_group}) found none, the "
                "rank that found it names the pages in its error"
            )
        raise SharedHostKVError(
            message
            + f"; stopping every TP rank ({SHARED_HOST_KV_ENV}_STRICT=0 only logs it)"
        )

    def raise_digest_mismatch(self, detail: str) -> None:
        raise SharedHostKVError(
            "SHARED-HOST-KV per-step sync digest diverged across TP ranks "
            f"(group rank {self.group.rank_in_group}, local alloc digest "
            f"{self.anchor_pool.alloc_digest:#018x}, {detail}). The digest folds "
            "three inputs and the mismatch is in one of them: the host KV "
            "allocation order (the shared host buffer would then serve another "
            "prefix's KV), the live storage prefetch set (only with a storage "
            "backend and the timeout prefetch policy), or the write_back "
            "duplicate-reclaim order (only changes under write_back, which the "
            "flag refuses); stopping."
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
            f"{SHARED_HOST_KV_ENV}=1, but this HiCache stack type does not wire "
            "the shared host buffer (only the KV stack and the hybrid Mamba "
            "stack, with an MLA KV pool and an optional DSA index-K pool, do; "
            f"anchor host pool: {type(anchor).__name__}). "
            f"Unset {SHARED_HOST_KV_ENV}."
        )
    shared_pools = [
        entry.host_pool
        for entry in host_pool_group.entry_map.values()
        if is_shared_host_pool(entry.host_pool)
    ]
    cache_controller.shared_host_kv = SharedHostKVState.create(
        anchor_pool=anchor, shared_pools=shared_pools
    )
