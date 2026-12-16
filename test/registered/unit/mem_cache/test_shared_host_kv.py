"""SGLANG_HICACHE_SHARED_HOST_KV: one host KV buffer for all TP ranks.

CPU only. cudaHostRegister/mlock (``common._cuda_host_register``), the host's
available memory (``host_memory.available_host_memory_bytes``), the L2 copy
engine and CUDA events are replaced by fakes; the multi-rank cases spawn a
gloo world of four processes.
"""

import contextlib
import datetime
import mmap
import os
import socket
import traceback
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as torch_mp

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import (
    CacheOperation,
    HiCacheAck,
    HiCacheController,
)
from sglang.srt.mem_cache.device_pool_info import (
    IndexKeyBufferInfo,
    IndexKeyLayout,
    MLABufferInfo,
)
from sglang.srt.mem_cache.l2_transfer import L2Transfer
from sglang.srt.mem_cache.pool_host import base, common
from sglang.srt.mem_cache.pool_host import dsa as dsa_module
from sglang.srt.mem_cache.pool_host import shared_host_kv as shk
from sglang.srt.mem_cache.pool_host.dsa import DSAIndexerPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLAHostAllocation, MLATokenToKVPoolHost
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

WORLD = 4
PAGE = 4
MLA_WIDTH = 512
GiB = 1024**3


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _dummy_mla_pool(size_tokens: int = 64) -> MLATokenToKVPoolHost:
    """Allocator-only MLA host pool (no buffer), PAGE-token pages."""
    return MLATokenToKVPoolHost(
        MLAHostAllocation(
            dtype=torch.float16,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
            kv_cache_dim=6,
            size_per_token=6 * 2 * 2,
        ),
        device_capacity_tokens=size_tokens,
        start_layer=0,
        end_layer=2,
        target_layer_num=2,
        host_to_device_ratio=1,
        host_size=0,
        page_size=PAGE,
        layout="page_first",
        pin_memory=False,
    )


def _real_mla_pool(*, allocator_type: str, tokens: int = 32, layers: int = 2):
    """MLA host pool with a real host buffer built from CPU 'device' rows."""
    width = MLA_WIDTH
    buffers = tuple(
        torch.zeros((tokens, 1, width), dtype=torch.float16) for _ in range(layers)
    )
    info = MLABufferInfo(
        buffers=buffers,
        data_ptrs=torch.tensor([b.data_ptr() for b in buffers], dtype=torch.uint64),
        layer_indices=tuple(range(layers)),
        device_layer_num=layers,
        page_size=PAGE,
        kv_lora_rank=width - 64,
        qk_rope_head_dim=64,
        kv_cache_dim=width,
        dtype=torch.float16,
        device=torch.device("cpu"),
    )
    return MLATokenToKVPoolHost(
        info,
        host_to_device_ratio=1,
        host_size=0,
        page_size=PAGE,
        layout="page_first",
        pin_memory=True,
        device="cpu",
        allocator_type=allocator_type,
        device_capacity_tokens=tokens,
        start_layer=0,
        end_layer=layers,
        target_layer_num=layers,
    )


def _real_indexer_pool(anchor, *, allocator_type: str, layers: int = 2):
    page_bytes = IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES.page_bytes(PAGE)
    buffers = tuple(
        torch.zeros((8, page_bytes), dtype=torch.uint8) for _ in range(layers)
    )
    info = IndexKeyBufferInfo(
        page_size=PAGE,
        buffers=buffers,
        compress_ratio=1,
        key_layout=IndexKeyLayout.PAGED_FP8_KEYS_WITH_SCALES,
    )
    return DSAIndexerPoolHost(
        info,
        layer_mapping={i: i for i in range(layers)},
        target_device_layer_num=layers,
        num_host_pages=anchor.page_num,
        transfer_page_size=anchor.page_size,
        layout="page_first",
        buffer_device="cpu",
        dtype=torch.float16,
        pin_memory=True,
        device="cpu",
        allocator_type=allocator_type,
    )


class _FakeGroup:
    def __init__(self, rank_in_group: int, world: int = WORLD):
        self.rank_in_group = rank_in_group
        self.ranks = tuple(range(world))
        self.world_size = world
        self.is_owner = rank_in_group == 0


def _local_state(*, writer: bool, anchor=None, shared_pools=(), strict=False):
    """SharedHostKVState on a private anonymous mapping (single process)."""
    anchor = anchor or _dummy_mla_pool()
    page_num = anchor.size // anchor.page_size + 1
    mm = mmap.mmap(-1, max(page_num * 4, mmap.PAGESIZE))
    mapping = shk.SharedMapping(
        mm=mm,
        nbytes=len(mm),
        is_owner=writer,
        owner_pid=os.getpid(),
        owner_fd=-1,
        fd=None,
        numa="test",
    )
    anchor.enable_alloc_digest()
    return shk.SharedHostKVState(
        group=_FakeGroup(0 if writer else 1),
        anchor_pool=anchor,
        shared_pools=shared_pools,
        gens_mapping=mapping,
        page_size=anchor.page_size,
        page_num=page_num,
        strict=strict,
        log_interval_s=0,
    )


def _pages_to_tokens(pages) -> torch.Tensor:
    return torch.cat([torch.arange(p * PAGE, (p + 1) * PAGE) for p in pages]).to(
        torch.int64
    )


class _FakeEvent:
    def record(self, *a, **k):
        pass

    def query(self):
        return True

    def synchronize(self):
        pass


class _FakeEngine:
    def __init__(self):
        self.d2h = []
        self.h2d = []

    def submit_device_to_host(self, transfers):
        self.d2h.append(list(transfers))
        return SimpleNamespace(
            start_event=_FakeEvent(), finish_event=_FakeEvent(), timing_enabled=False
        )

    def submit_host_to_device(self, transfers, **kwargs):
        self.h2d.append(list(transfers))
        return SimpleNamespace(
            start_event=_FakeEvent(), finish_event=_FakeEvent(), timing_enabled=False
        )


def _controller(transfers, shared_state):
    """A HiCacheController with only what start_writing/start_loading read."""
    cc = object.__new__(HiCacheController)
    cc.write_queue = []
    cc.load_queue = []
    cc.ack_write_queue = []
    cc.ack_load_queue = []
    cc.write_fence_stream = None
    cc.load_fence_stream = None
    cc.kv_storage = None
    cc.transfer_layer_id_max = 2
    cc.l2_transfer_engine = _FakeEngine()
    cc.shared_host_kv = shared_state
    cc._move_write_operation = lambda op: (
        op.host_indices,
        op.device_indices,
        op.pool_transfers,
    )
    cc._move_op_indices = lambda op: (
        op.host_indices,
        op.device_indices,
        op.pool_transfers,
    )
    cc._l2_transfers = lambda h, d, p=None: list(transfers)
    cc._l2_load_transfers = lambda h, d, p=None: list(transfers)
    cc._num_tokens_by_pool = lambda op: {}
    cc._transfer_num_bytes = lambda op: 0
    producer = SimpleNamespace(start_event=_FakeEvent(), complete=lambda layer: None)
    cc.layer_done_counter = SimpleNamespace(
        update_producer=lambda: 0, events=[producer]
    )
    return cc


def _transfers(kv_pool, index_pool, mamba_pool):
    idx = torch.arange(PAGE, dtype=torch.int64)
    return [
        L2Transfer(
            host_pool=kv_pool, device_pool=None, host_indices=idx, device_indices=idx
        ),
        L2Transfer(
            host_pool=index_pool, device_pool=None, host_indices=idx, device_indices=idx
        ),
        L2Transfer(
            host_pool=mamba_pool, device_pool=None, host_indices=idx, device_indices=idx
        ),
    ]


def _radix_stub(cc):
    """A UnifiedRadixCache with only what _sync_hicache_ready_counts reads."""
    cache = object.__new__(UnifiedRadixCache)
    cache.cache_controller = cc
    cache.pp_rank = 0
    cache.pp_size = 1
    cache.pp_group = None
    cache.host_memory_mode = "cache"
    # enable_storage is a property backed by the tree core.
    cache.tree_core = SimpleNamespace(
        write_back_duplicate_reclaim_digest=0, enable_storage=False
    )
    cache.prefetch_stop_policy = "best_effort"
    cache.ongoing_prefetch = {}
    cache.attn_cp_group = None
    cache.attn_tp_group = None
    cache.tp_group = None
    cache.tp_world_size = 1
    return cache


# ---------------------------------------------------------------------------
# multi-process plumbing
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _worker(rank, world, port, target, args, queue):
    try:
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=world,
            init_method=f"tcp://127.0.0.1:{port}",
            timeout=datetime.timedelta(seconds=300),
        )
        group = shk.SharingGroup(
            cpu_group=dist.group.WORLD, ranks=tuple(range(world)), rank_in_group=rank
        )
        shk.set_sharing_group_override(group)
        try:
            queue.put((rank, True, target(rank, world, group, *args)))
        finally:
            dist.destroy_process_group()
    except BaseException:
        queue.put((rank, False, traceback.format_exc()))


def _run_world(target, *args, world=WORLD, timeout=120):
    ctx = torch_mp.get_context("spawn")
    queue = ctx.Queue()
    port = _free_port()
    procs = [
        ctx.Process(target=_worker, args=(r, world, port, target, args, queue))
        for r in range(world)
    ]
    for p in procs:
        p.start()
    results = {}
    try:
        for _ in range(world):
            rank, ok, value = queue.get(timeout=timeout)
            results[rank] = (ok, value)
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
    return results


def _assert_all_ok(test, results):
    for rank, (ok, value) in sorted(results.items()):
        test.assertTrue(ok, f"rank {rank} failed:\n{value}")
    return {rank: value for rank, (ok, value) in results.items()}


# --- targets (module level so spawn can pickle them) ------------------------


def _t_shared_buffer(rank, world, group):
    allocator = shk.SharedHostKVTensorAllocator()
    allocator.layout_tag = ("kv", "test")
    with mock.patch.object(common, "_cuda_host_register") as register:
        tensor = common.alloc_with_host_register(
            (world, 1024),
            torch.int32,
            "cpu",
            True,
            allocator,
            registration_granularity_bytes=4096,
        )
        assert register.call_count == 1 and register.call_args[0][0] is tensor
    if rank == 0:
        tensor[0] = torch.arange(1024, dtype=torch.int32)
    dist.barrier()
    assert torch.equal(tensor[0], torch.arange(1024, dtype=torch.int32)), (
        "rank 0 write not visible"
    )
    tensor[rank] = rank * 100000 + torch.arange(1024, dtype=torch.int32)
    dist.barrier()
    for r in range(1, world):
        assert torch.equal(
            tensor[r], r * 100000 + torch.arange(1024, dtype=torch.int32)
        ), f"row {r}"
    mapping = allocator.mappings[0]
    assert mapping.is_owner == (rank == 0)
    # The default placement: no rank keeps the attach fd once it is mapped.
    assert mapping.placement == shk.PLACEMENT_RANKS, mapping.placement
    assert (mapping.fd is not None) == (rank == 0)
    return {
        "owner_pid": mapping.owner_pid,
        "pid": os.getpid(),
        "pages": _mapped_pages(mapping),
    }


def _t_layout_mismatch(rank, world, group, bad_rank, mode):
    nbytes = 8192 if (mode == "size" and rank == bad_rank) else 4096
    fingerprint = (
        ("other",) if (mode == "fingerprint" and rank == bad_rank) else ("same",)
    )
    patch = (
        mock.patch.object(shk.os, "memfd_create", side_effect=OSError(24, "no fds"))
        if (mode == "owner" and rank == 0)
        else mock.patch.object(shk, "_mix64", shk._mix64)
    )
    with patch:
        try:
            shk.rendezvous_memfd(
                nbytes=nbytes, fingerprint=fingerprint, name="t", group=group
            )
        except shk.SharedHostKVError as error:
            return ("raised", str(error))
    return ("no error", "")


def _t_real_pools(rank, world, group):
    """MLA + DSA host pools built with the shared allocator: budget and bytes."""
    tokens = 32
    fake_avail = {"bytes": 0}

    def available(**kwargs):
        return fake_avail["bytes"]

    seen = []
    real_preflight = base.host_memory_preflight

    def recording_preflight(lengths, allocator=None, device=None, **kwargs):
        result = real_preflight(lengths, allocator, device, **kwargs)
        seen.append((type(allocator).__name__, tuple(result)))
        return result

    with (
        mock.patch.object(common, "_cuda_host_register") as register,
        mock.patch(
            "sglang.srt.mem_cache.host_memory.available_host_memory_bytes",
            side_effect=available,
        ),
        mock.patch.object(base, "available_host_memory_bytes", side_effect=available),
        mock.patch.object(base, "ranks_per_host", return_value=world),
        mock.patch.object(
            base, "host_memory_preflight", side_effect=recording_preflight
        ),
        mock.patch.object(
            dsa_module, "host_memory_preflight", side_effect=recording_preflight
        ),
    ):
        kv_bytes = (tokens // PAGE + 1) * PAGE * MLA_WIDTH * 2 * 2
        # Enough for the KV and index-K buffers once, not for a quarter share
        # of the KV buffer alone.
        fake_avail["bytes"] = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 2 * kv_bytes
        kv = _real_mla_pool(allocator_type=shk.SHARED_HOST_KV_ALLOCATOR, tokens=tokens)
        assert shk.is_shared_host_pool(kv)
        index = _real_indexer_pool(kv, allocator_type=shk.SHARED_HOST_KV_ALLOCATOR)
        assert shk.is_shared_host_pool(index)
        # A per-rank pool of the same size is still held to the rank share.
        private_refused = False
        try:
            _real_mla_pool(allocator_type="default", tokens=tokens)
        except ValueError:
            private_refused = True
        registered = register.call_count
    state = shk.SharedHostKVState.create(
        anchor_pool=kv, shared_pools=[kv, index], group=group
    )
    if rank == 0:
        kv.kv_buffer.copy_(
            torch.arange(kv.kv_buffer.numel())
            .reshape(kv.kv_buffer.shape)
            .to(kv.kv_buffer.dtype)
        )
        index.index_k_with_scale_buffer.fill_(7)
        state.gens[3] = 11
    dist.barrier()
    expected = (
        torch.arange(kv.kv_buffer.numel())
        .reshape(kv.kv_buffer.shape)
        .to(kv.kv_buffer.dtype)
    )
    assert torch.equal(kv.kv_buffer, expected), "KV host bytes differ"
    assert bool((index.index_k_with_scale_buffer == 7).all()), (
        "index-K host bytes differ"
    )
    assert int(state.gens[3]) == 11, "generation words are not shared"
    return {
        "seen": seen,
        "private_refused": private_refused,
        "registered": registered,
        "kv_bytes": kv_bytes,
        "kv_budget": kv.allocator.budget_checks,
        "index_budget": index.allocator.budget_checks,
    }


def _t_budget_refused(rank, world, group):
    """The owner's charge does not fit: every rank stops at the rendezvous."""
    avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 4096
    with (
        mock.patch.object(common, "_cuda_host_register"),
        mock.patch(
            "sglang.srt.mem_cache.host_memory.available_host_memory_bytes",
            return_value=avail,
        ),
    ):
        try:
            _real_mla_pool(allocator_type=shk.SHARED_HOST_KV_ALLOCATOR, tokens=32)
        except shk.SharedHostKVError as error:
            return ("raised", str(error))
    return ("no error", "")


def _t_digest_sync(rank, world, group, divergent_rank):
    anchor = _dummy_mla_pool()
    state = shk.SharedHostKVState.create(
        anchor_pool=anchor, shared_pools=[anchor], group=group
    )
    cc = SimpleNamespace(ack_write_queue=[], ack_load_queue=[], shared_host_kv=state)
    cache = _radix_stub(cc)
    cache.attn_tp_group = group.cpu_group
    cache.tp_group = group.cpu_group
    cache.tp_world_size = world
    outcomes = []
    with mock.patch.object(UnifiedRadixCache, "_shm_count_exchange", return_value=None):
        a = anchor.alloc(2 * PAGE)
        b = anchor.alloc(PAGE)
        anchor.free(a)
        cache._sync_hicache_ready_counts()
        outcomes.append("sync1 ok")
        if rank == divergent_rank:
            anchor.alloc(PAGE)  # one extra allocation on one rank only
        try:
            cache._sync_hicache_ready_counts()
            outcomes.append("sync2 ok")
        except shk.SharedHostKVError as error:
            outcomes.append("sync2 raised")
            outcomes.append(str(error)[:80])
    return {"outcomes": outcomes, "checks": state.digest_checks, "b": b.tolist()}


def _t_generations(rank, world, group, scenario, strict):
    anchor = _dummy_mla_pool()
    state = shk.SharedHostKVState.create(
        anchor_pool=anchor, shared_pools=[anchor], group=group
    )
    state.strict = strict
    tokens = _pages_to_tokens([1, 2, 3])
    write_ack = None
    load_ack = None
    if scenario == "normal":
        if rank == 0:
            _, info = state.on_write_submit([], tokens)
            write_ack = SimpleNamespace(shared_host=info)
            # Writer's copy done; it counts the ack before the reduce.
            state.on_ready_counts([write_ack], 1, [], 0)
        dist.barrier()  # stands in for the ready-count all-reduce
        load_ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        dist.barrier()
        state.on_ready_counts([], 0, [load_ack], 1)
    elif scenario == "overwrite_during_load":
        load_ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        dist.barrier()
        if rank == 0:
            state.on_write_submit([], tokens)  # protocol violation
        dist.barrier()
        try:
            state.on_ready_counts([], 0, [load_ack], 1)
        except shk.SharedHostKVError:
            return {"torn": state.torn_reads, "raised": True}
    elif scenario == "load_before_write_ack":
        if rank == 0:
            state.on_write_submit([], tokens)  # copy submitted, never released
        dist.barrier()
        load_ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        try:
            state.on_ready_counts([], 0, [load_ack], 1)
        except shk.SharedHostKVError:
            return {"torn": state.torn_reads, "raised": True}
    return {"torn": state.torn_reads, "raised": False, "gens": state.gens[1:4].tolist()}


# --- NUMA placement helpers -------------------------------------------------

CHUNK = shk.PLACEMENT_CHUNK_BYTES
CHUNK_PAGES = CHUNK // mmap.PAGESIZE
_SYS_SET_MEMPOLICY = {"x86_64": 238, "aarch64": 237}
_MPOL_DEFAULT, _MPOL_PREFERRED = 0, 1


def _mapped_pages(mapping):
    """Per-node pages this process has mapped of ``mapping`` (None without numa_maps)."""
    try:
        with open("/proc/self/numa_maps") as f:
            text = f.read()
    except OSError:
        return None
    summary = shk.parse_numa_maps(text, shk._mm_address(mapping.mm), mapping.nbytes)
    return None if summary is None else summary["nodes"]


def _node_free_bytes(node):
    try:
        with open(f"/sys/devices/system/node/node{node}/meminfo") as f:
            for line in f:
                if "MemFree:" in line:
                    return int(line.split()[-2]) * 1024
    except (OSError, ValueError):
        pass
    return 0


# A node with less free memory than this may be below its watermark, and the
# kernel then places a preferred or interleaved page elsewhere: exact
# per-node counts are only asserted when both test nodes have this much.
ROOMY_NODE_BYTES = 64 * GiB


def _test_nodes():
    """Two NUMA nodes to stand in for the GPU nodes of TP0/1 and TP2/3 (the
    two with the most free memory, in node order), or None on one node."""
    nodes = shk._online_numa_nodes()
    if len(nodes) < 2:
        return None
    return sorted(sorted(nodes, key=_node_free_bytes, reverse=True)[:2])


def _nodes_are_roomy(nodes):
    return nodes is not None and all(
        _node_free_bytes(n) >= ROOMY_NODE_BYTES for n in nodes
    )


def _set_preferred_node(node):
    """Prefer ``node`` for this thread's new pages (stands in for a CPU binding
    to that node without running on its CPUs). None resets. True if applied."""
    import ctypes
    import platform

    sysno = _SYS_SET_MEMPOLICY.get(platform.machine())
    if sysno is None:
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    libc.syscall.restype = ctypes.c_long
    if node is None:
        return (
            libc.syscall(
                ctypes.c_long(sysno),
                ctypes.c_long(_MPOL_DEFAULT),
                None,
                ctypes.c_ulong(0),
            )
            == 0
        )
    mask = (ctypes.c_ulong * (node // 64 + 1))()
    mask[node // 64] |= 1 << (node % 64)
    rc = libc.syscall(
        ctypes.c_long(sysno),
        ctypes.c_long(_MPOL_PREFERRED),
        mask,
        ctypes.c_ulong(len(mask) * 64 + 1),
    )
    return rc == 0


class _ListHandler:
    """Collects shk.logger records in a worker process."""

    def __init__(self):
        import logging

        self.lines = []
        handler = logging.Handler()
        handler.emit = lambda record: self.lines.append(record.getMessage())
        self.handler = handler
        self.logger = shk.logger
        self.level = shk.logger.level

    def __enter__(self):
        import logging

        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.INFO)
        return self

    def __exit__(self, *exc):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.level)


def _t_placement(rank, world, group, placement, refuse_mbind):
    """Rendezvous a 32-chunk buffer with ``placement``. Each rank prefers the
    node its TP rank's GPU would sit on (ranks 0/1 the first test node, 2/3
    the second); records what this rank mapped right after its own prefault
    (before the barrier) and, on the owner, the final per-node pages."""
    nodes = _test_nodes()
    roomy = _nodes_are_roomy(nodes)
    my_node = nodes[rank * len(nodes) // world] if nodes else None
    policy_applied = my_node is not None and _set_preferred_node(my_node)
    before_barrier = {}
    real_prefault = shk._prefault_own_chunks

    def recording_prefault(mapping, grp, label):
        real_prefault(mapping, grp, label)
        before_barrier["pages"] = _mapped_pages(mapping)

    with contextlib.ExitStack() as stack:
        logs = stack.enter_context(_ListHandler())
        stack.enter_context(
            mock.patch.object(
                shk, "_prefault_own_chunks", side_effect=recording_prefault
            )
        )
        stack.enter_context(
            mock.patch.object(
                shk,
                "cpu_numa_nodes",
                return_value=[my_node] if my_node is not None else [0],
            )
        )
        if refuse_mbind:
            stack.enter_context(
                mock.patch.object(
                    shk,
                    "interleave_mapping",
                    return_value=(False, "failed (errno 1: Operation not permitted)"),
                )
            )
        try:
            mapping = shk.rendezvous_memfd(
                nbytes=32 * CHUNK,
                fingerprint=("p",),
                name="t_place",
                group=group,
                placement=placement,
                pool_label="t",
            )
        finally:
            if policy_applied:
                _set_preferred_node(None)
    final = _mapped_pages(mapping)
    numa_maps_policy = None
    if rank == 0:
        with open("/proc/self/numa_maps") as f:
            summary = shk.parse_numa_maps(
                f.read(), shk._mm_address(mapping.mm), mapping.nbytes
            )
        numa_maps_policy = summary["policy"]
    return {
        "placement": mapping.placement,
        "numa": mapping.numa,
        "nodes": nodes,
        "my_node": my_node,
        "policy_applied": policy_applied,
        "roomy": roomy,
        "before_barrier": before_barrier.get("pages"),
        "final": final,
        "numa_maps_policy": numa_maps_policy,
        "logs": [l for l in logs.lines if "SHARED-HOST-KV" in l],
    }


# Every multi-rank scenario runs in one spawned world (importing SGLang in four
# fresh processes dominates the run time); each test reads its own scenario.
_SCENARIOS = [
    ("shared_buffer", _t_shared_buffer, ()),
    ("mismatch_fingerprint", _t_layout_mismatch, (2, "fingerprint")),
    ("mismatch_size", _t_layout_mismatch, (3, "size")),
    ("mismatch_owner", _t_layout_mismatch, (0, "owner")),
    ("real_pools", _t_real_pools, ()),
    ("budget_refused", _t_budget_refused, ()),
    ("digest_same", _t_digest_sync, (-1,)),
    ("digest_divergent", _t_digest_sync, (2,)),
    ("gens_normal", _t_generations, ("normal", False)),
    ("gens_overwrite", _t_generations, ("overwrite_during_load", False)),
    ("gens_overwrite_strict", _t_generations, ("overwrite_during_load", True)),
    ("gens_load_before_ack", _t_generations, ("load_before_write_ack", False)),
    ("placement_ranks", _t_placement, ("ranks", False)),
    ("placement_owner", _t_placement, ("owner", False)),
    ("placement_interleave", _t_placement, ("interleave", False)),
    ("placement_interleave_refused", _t_placement, ("interleave", True)),
]


def _t_all(rank, world, group):
    out = {}
    for key, target, args in _SCENARIOS:
        try:
            out[key] = (True, target(rank, world, group, *args))
        except BaseException:
            out[key] = (False, traceback.format_exc())
        dist.barrier()
    return out


_WORLD_CACHE: dict = {}


def _scenario(key):
    if "all" not in _WORLD_CACHE:
        _WORLD_CACHE["all"] = _run_world(_t_all, timeout=600)
    per_rank = {}
    for rank, (ok, value) in _WORLD_CACHE["all"].items():
        per_rank[rank] = value[key] if ok else (False, value)
    return per_rank


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


class TestSharedBufferAcrossRanks(unittest.TestCase):
    def test_rank0_buffer_is_visible_to_all_ranks(self):
        values = _assert_all_ok(self, _scenario("shared_buffer"))
        owner = values[0]["pid"]
        self.assertTrue(all(v["owner_pid"] == owner for v in values.values()))
        for rank, value in values.items():
            if value["pages"] is not None:  # every rank maps the whole buffer
                self.assertEqual(
                    sum(value["pages"].values()),
                    4 * 1024 * 4 // mmap.PAGESIZE,
                    f"rank {rank}",
                )

    def test_owner_budget_refusal_stops_every_rank(self):
        values = _assert_all_ok(self, _scenario("budget_refused"))
        for rank, (outcome, message) in values.items():
            self.assertEqual(outcome, "raised", f"rank {rank} did not stop")
        self.assertIn(
            "Not enough host memory for the shared host KV buffer", values[0][1]
        )

    def test_layout_mismatch_stops_every_rank(self):
        for mode, bad_rank in (("fingerprint", 2), ("size", 3), ("owner", 0)):
            with self.subTest(mode=mode):
                values = _assert_all_ok(self, _scenario(f"mismatch_{mode}"))
                for rank, (outcome, message) in values.items():
                    self.assertEqual(
                        outcome, "raised", f"rank {rank} did not stop ({mode})"
                    )
                if mode in ("fingerprint", "size"):
                    self.assertIn("layout differs", values[bad_rank][1])

    def test_real_pools_share_bytes_and_count_the_budget_once(self):
        values = _assert_all_ok(self, _scenario("real_pools"))
        for rank, value in values.items():
            shared = [
                r for name, r in value["seen"] if name == "SharedHostKVTensorAllocator"
            ]
            # No rank can fail the per-pool check before the rendezvous.
            self.assertEqual(shared, [(0, 0), (0, 0)], value["seen"])
            if rank == 0:
                # Charged once against the whole host, not a quarter share.
                self.assertEqual(
                    value["kv_budget"], [(value["kv_bytes"], 2 * value["kv_bytes"])]
                )
                self.assertEqual(len(value["index_budget"]), 1)
            else:
                self.assertEqual((value["kv_budget"], value["index_budget"]), ([], []))
            self.assertTrue(
                value["private_refused"], "per-rank pool was not held to its share"
            )
            self.assertEqual(value["registered"], 2)  # each rank pins its own mapping


class TestAllocationDigest(unittest.TestCase):
    def test_same_sequence_passes_and_one_divergent_rank_stops_all(self):
        values = _assert_all_ok(self, _scenario("digest_same"))
        for value in values.values():
            self.assertEqual(value["outcomes"], ["sync1 ok", "sync2 ok"])
            self.assertEqual(value["checks"], 2)
        values = _assert_all_ok(self, _scenario("digest_divergent"))
        for rank, value in values.items():
            self.assertEqual(
                value["outcomes"][:2], ["sync1 ok", "sync2 raised"], f"rank {rank}"
            )
            self.assertIn("SHARED-HOST-KV", value["outcomes"][2])

    def test_digest_tracks_order_and_ops(self):
        p1, p2, p3 = _dummy_mla_pool(), _dummy_mla_pool(), _dummy_mla_pool()
        for p in (p1, p2, p3):
            p.enable_alloc_digest()
        for p in (p1, p2):
            x = p.alloc(PAGE)
            y = p.alloc(PAGE)
            p.free(torch.cat([x, y]))
        x = p3.alloc(PAGE)
        y = p3.alloc(PAGE)
        p3.free(torch.cat([y, x]))  # same slots, other order
        self.assertEqual(p1.alloc_digest, p2.alloc_digest)
        self.assertNotEqual(p1.alloc_digest, p3.alloc_digest)
        before = p1.alloc_digest
        p1.clear()
        self.assertNotEqual(p1.alloc_digest, before)

    def test_flag_off_pool_keeps_no_digest_and_same_slots(self):
        off, on = _dummy_mla_pool(), _dummy_mla_pool()
        on.enable_alloc_digest()
        self.assertIsNone(off.alloc_digest)
        for _ in range(3):
            self.assertTrue(torch.equal(off.alloc(PAGE), on.alloc(PAGE)))
        self.assertIsNone(off.alloc_digest)

    def test_shm_exchange_path_raises_on_mismatch(self):
        state = _local_state(writer=True)
        cc = SimpleNamespace(
            ack_write_queue=[], ack_load_queue=[], shared_host_kv=state
        )
        cache = _radix_stub(cc)

        class _Exchange:
            width = 8

            def __init__(self, other):
                self.other = other

            def allgather(self, values):
                row = list(values)
                other = list(values)
                other[-2:] = self.other
                return [row, other]

        digest = cache._hicache_sync_digest()
        from sglang.srt.managers.scheduler_components.shm_tag_exchange import fold_u64

        with mock.patch.object(
            UnifiedRadixCache,
            "_shm_count_exchange",
            return_value=_Exchange(fold_u64(digest)),
        ):
            cache._sync_hicache_ready_counts()
        with mock.patch.object(
            UnifiedRadixCache, "_shm_count_exchange", return_value=_Exchange([1, 2])
        ):
            with self.assertRaises(shk.SharedHostKVError):
                cache._sync_hicache_ready_counts()

    def test_ready_count_sync_releases_writes_and_checks_loads(self):
        state = _local_state(writer=True)
        tokens = _pages_to_tokens([1, 2])
        _, winfo = state.on_write_submit([], tokens)
        lstate_info = state.on_load_submit(_pages_to_tokens([5]))
        done = _FakeEvent()
        write_ack = HiCacheAck(done, done, [1], shared_host=winfo)
        load_ack = HiCacheAck(done, done, [2], shared_host=lstate_info)
        cc = SimpleNamespace(
            ack_write_queue=[write_ack], ack_load_queue=[load_ack], shared_host_kv=state
        )
        cache = _radix_stub(cc)
        with mock.patch.object(
            UnifiedRadixCache, "_shm_count_exchange", return_value=None
        ):
            counts = cache._sync_hicache_ready_counts()
        self.assertEqual(counts[:2], (1, 1))
        self.assertEqual(
            state.gens[[1, 2]].tolist(), [2, 2]
        )  # released before the reduce
        self.assertEqual(
            (state.released_writes, state.checked_loads, state.torn_reads), (1, 1, 0)
        )

    def test_flag_off_sync_digest_unchanged(self):
        cc = SimpleNamespace(ack_write_queue=[], ack_load_queue=[], shared_host_kv=None)
        cache = _radix_stub(cc)
        cache.tree_core = SimpleNamespace(
            write_back_duplicate_reclaim_digest=12345, enable_storage=False
        )
        self.assertEqual(cache._hicache_sync_digest(), 12345)


class TestSingleWriter(unittest.TestCase):
    def setUp(self):
        self.kv, self.index, self.mamba = object(), object(), object()

    def _run_write(self, writer: bool):
        state = _local_state(writer=writer, shared_pools=[self.kv, self.index])
        cc = _controller(_transfers(self.kv, self.index, self.mamba), state)
        host = _pages_to_tokens([2, 5])
        cc.write_queue.append(CacheOperation(host, host.clone(), 7, 0))
        cc.start_writing()
        return state, cc

    def test_reader_skips_shared_transfers_keeps_state_and_ack(self):
        state, cc = self._run_write(writer=False)
        submitted = cc.l2_transfer_engine.d2h[0]
        self.assertEqual([t.host_pool for t in submitted], [self.mamba])
        self.assertEqual(len(cc.ack_write_queue), 1)
        self.assertIsNone(cc.ack_write_queue[0].shared_host)
        self.assertEqual(state.skipped_transfers, 2)
        self.assertTrue((state.gens == 0).all())

    def test_writer_runs_all_transfers_and_marks_pages(self):
        state, cc = self._run_write(writer=True)
        submitted = cc.l2_transfer_engine.d2h[0]
        self.assertEqual(
            [t.host_pool for t in submitted], [self.kv, self.index, self.mamba]
        )
        self.assertEqual(len(cc.ack_write_queue), 1)
        info = cc.ack_write_queue[0].shared_host
        self.assertEqual(info.pages.tolist(), [2, 5])
        self.assertEqual(state.gens[[2, 5]].tolist(), [1, 1])
        state.on_ready_counts(cc.ack_write_queue, 1, [], 0)
        self.assertEqual(state.gens[[2, 5]].tolist(), [2, 2])
        state.on_ready_counts(cc.ack_write_queue, 1, [], 0)  # handled once
        self.assertEqual(state.gens[[2, 5]].tolist(), [2, 2])
        self.assertEqual(state.released_writes, 1)

    def test_ack_counts_match_between_writer_and_reader(self):
        _, writer = self._run_write(writer=True)
        _, reader = self._run_write(writer=False)
        self.assertEqual(len(writer.ack_write_queue), len(reader.ack_write_queue))
        self.assertEqual(
            writer.ack_write_queue[0].node_ids, reader.ack_write_queue[0].node_ids
        )

    def test_flag_off_controller_submits_everything(self):
        cc = _controller(_transfers(self.kv, self.index, self.mamba), None)
        host = _pages_to_tokens([1])
        cc.write_queue.append(CacheOperation(host, host.clone(), 3, 0))
        cc.start_writing()
        self.assertEqual(len(cc.l2_transfer_engine.d2h[0]), 3)
        self.assertIsNone(cc.ack_write_queue[0].shared_host)
        cc.load_queue.append(CacheOperation(host, host.clone(), 3, 0))
        cc.start_loading()
        self.assertEqual(len(cc.l2_transfer_engine.h2d[0]), 3)
        self.assertIsNone(cc.ack_load_queue[0].shared_host)
        self.assertEqual(HiCacheAck(None, None, []).shared_host, None)

    def test_load_records_generations(self):
        state = _local_state(writer=False, shared_pools=[self.kv, self.index])
        state.gens[4] = 6
        cc = _controller(_transfers(self.kv, self.index, self.mamba), state)
        host = _pages_to_tokens([4])
        cc.load_queue.append(CacheOperation(host, host.clone(), 9, 0))
        cc.start_loading()
        self.assertEqual(len(cc.l2_transfer_engine.h2d[0]), 3)  # loads are unchanged
        info = cc.ack_load_queue[0].shared_host
        self.assertEqual(info.pages.tolist(), [4])
        self.assertEqual(info.snapshot.tolist(), [6])


class TestTornReads(unittest.TestCase):
    def test_cross_process_scenarios(self):
        values = _assert_all_ok(self, _scenario("gens_normal"))
        for value in values.values():
            self.assertEqual(value["torn"], 0)
            self.assertEqual(value["gens"], [2, 2, 2])
        values = _assert_all_ok(self, _scenario("gens_overwrite"))
        for rank, value in values.items():
            self.assertEqual(value["torn"], 3, f"rank {rank}")
        values = _assert_all_ok(self, _scenario("gens_overwrite_strict"))
        for value in values.values():
            self.assertTrue(value["raised"])
        values = _assert_all_ok(self, _scenario("gens_load_before_ack"))
        for rank, value in values.items():
            self.assertEqual(value["torn"], 3, f"rank {rank}")

    def test_local_normal_and_torn(self):
        state = _local_state(writer=True)
        tokens = _pages_to_tokens([0, 1])
        _, winfo = state.on_write_submit([], tokens)
        state.on_ready_counts([SimpleNamespace(shared_host=winfo)], 1, [], 0)
        ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        state.on_ready_counts([], 0, [ack], 1)
        self.assertEqual(state.torn_reads, 0)
        ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        state.gens[1] += 2  # rewritten while loading
        state.on_ready_counts([], 0, [ack], 1)
        self.assertEqual(state.torn_reads, 1)
        self.assertEqual(state.torn_events, 1)
        state.on_ready_counts([], 0, [ack], 1)  # checked once
        self.assertEqual(state.torn_reads, 1)

    def test_strict_raises(self):
        state = _local_state(writer=False, strict=True)
        tokens = _pages_to_tokens([3])
        ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        state.gens[3] = 5
        with self.assertRaises(shk.SharedHostKVError):
            state.on_ready_counts([], 0, [ack], 1)

    def test_unfinished_acks_are_not_touched(self):
        state = _local_state(writer=True)
        tokens = _pages_to_tokens([2])
        _, winfo = state.on_write_submit([], tokens)
        state.on_ready_counts([SimpleNamespace(shared_host=winfo)], 0, [], 0)
        self.assertEqual(int(state.gens[2]), 1)  # still mid-write

    def test_log_line(self):
        state = _local_state(writer=True)
        state.log_interval_s = 60
        state._last_log = 0.0
        with self.assertLogs(shk.logger, level="INFO") as logs:
            self.assertTrue(state.maybe_log(now=100.0))
        self.assertIn("SHARED-HOST-KV role=writer", logs.output[0])
        self.assertIn("torn=0", logs.output[0])
        self.assertFalse(state.maybe_log(now=110.0))


class TestBudgetAndConditions(unittest.TestCase):
    def test_shared_pools_report_nothing_and_the_owner_charges_once(self):
        owner = object.__new__(shk.SharedHostKVTensorAllocator)
        owner.shared_host_kv_owner = True
        other = object.__new__(shk.SharedHostKVTensorAllocator)
        other.shared_host_kv_owner = False
        avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 100 * GiB
        with (
            mock.patch(
                "sglang.srt.mem_cache.host_memory.available_host_memory_bytes",
                return_value=avail,
            ),
            mock.patch.object(base, "ranks_per_host", return_value=4),
        ):
            self.assertEqual(
                tuple(base.host_memory_preflight([60 * GiB], owner, "cpu")), (0, 0)
            )
            self.assertEqual(
                tuple(base.host_memory_preflight([60 * GiB], other, "cpu")), (0, 0)
            )
            self.assertEqual(shk.owner_budget_check(60 * GiB), 100 * GiB)  # not 25 GiB
            with self.assertRaisesRegex(
                shk.SharedHostKVError, "Not enough host memory"
            ):
                shk.owner_budget_check(101 * GiB)

    def test_stand_in_allocators_keep_the_per_rank_path(self):
        # A mock or another allocator that happens to answer any attribute
        # must not be taken for a shared one.
        avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 100 * GiB
        with (
            mock.patch.object(base, "available_host_memory_bytes", return_value=avail),
            mock.patch.object(base, "ranks_per_host", return_value=4),
        ):
            stand_in = mock.MagicMock(spec=common.HostTensorAllocator)
            stand_in.supports_hugetlb.return_value = False
            result = base.host_memory_preflight([10 * GiB], stand_in, "cpu")
        self.assertEqual(tuple(result), (10 * GiB, 25 * GiB))
        self.assertIsNone(shk.shared_host_kv_state(mock.MagicMock()))

    def test_flag_off_preflight_still_divides_by_ranks(self):
        avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 100 * GiB
        with (
            mock.patch.object(base, "available_host_memory_bytes", return_value=avail),
            mock.patch.object(base, "ranks_per_host", return_value=4),
        ):
            result = base.host_memory_preflight(
                [10 * GiB], common.HostTensorAllocator(), "cpu"
            )
        self.assertEqual(tuple(result), (10 * GiB, 25 * GiB))

    def test_server_arg_conditions(self):
        good = SimpleNamespace(
            enable_hierarchical_cache=True,
            enable_unified_cache_external_linker=False,
            pp_size=1,
            tp_size=4,
            hicache_write_policy="write_through",
            enable_kv_cache_sharding=False,
            device="cuda",
            hicache_host_memory_mode="cache",
        )
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(False):
            shk.validate_shared_host_kv_server_args(
                SimpleNamespace()
            )  # flag off: no-op
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(True):
            shk.validate_shared_host_kv_server_args(good)
            for field, value, needle in (
                ("pp_size", 2, "--pp-size"),
                ("tp_size", 1, "--tp-size"),
                ("hicache_write_policy", "write_back", "write-policy"),
                ("enable_hierarchical_cache", False, "hierarchical"),
                ("enable_kv_cache_sharding", True, "sharding"),
            ):
                bad = SimpleNamespace(**{**vars(good), field: value})
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, needle):
                        shk.validate_shared_host_kv_server_args(bad)
            with envs.SGLANG_HUGEPAGE_SIZE.override("2MB"):
                with self.assertRaisesRegex(ValueError, "HUGEPAGE"):
                    shk.validate_shared_host_kv_server_args(good)
            for backend in (None, "file"):
                shk.validate_shared_host_kv_server_args(
                    SimpleNamespace(
                        **{**vars(good), "hicache_storage_backend": backend}
                    )
                )
            for backend in ("hf3fs", "mooncake", "nixl", "fast_file"):
                with self.subTest(backend=backend):
                    with self.assertRaisesRegex(ValueError, "only the 'file' backend"):
                        shk.validate_shared_host_kv_server_args(
                            SimpleNamespace(
                                **{**vars(good), "hicache_storage_backend": backend}
                            )
                        )
            with envs.SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT.override("everywhere"):
                with self.assertRaisesRegex(
                    ValueError, "SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT"
                ):
                    shk.validate_shared_host_kv_server_args(good)

    def test_pool_conditions(self):
        parallel = SimpleNamespace(
            pp_size=1, attn_cp_size=1, attn_tp_size=4, dcp_enabled=False
        )
        memory = SimpleNamespace(
            hicache_write_policy="write_through",
            hicache_host_memory_mode="cache",
            hicache_mem_layout="page_first",
        )
        kv_pool = SimpleNamespace(layer_shard_enabled=False)

        def check(**overrides):
            p = SimpleNamespace(**{**vars(parallel), **overrides.get("parallel", {})})
            m = SimpleNamespace(**{**vars(memory), **overrides.get("memory", {})})
            with (
                mock.patch("sglang.srt.runtime_context.get_parallel", return_value=p),
                mock.patch("sglang.srt.runtime_context.get_memory", return_value=m),
                mock.patch(
                    "sglang.srt.utils.is_cuda", return_value=overrides.get("cuda", True)
                ),
            ):
                shk.check_shared_host_kv_pool(
                    kv_pool=kv_pool,
                    use_mla=overrides.get("use_mla", True),
                    allocator_type=overrides.get("allocator", "default"),
                )

        check()
        for overrides, needle in (
            ({"use_mla": False}, "not an MLA pool"),
            ({"cuda": False}, "not CUDA"),
            ({"parallel": {"attn_tp_size": 1}}, "attn_tp_size"),
            ({"parallel": {"dcp_enabled": True}}, "DCP"),
            ({"parallel": {"attn_cp_size": 2}}, "attn_cp_size"),
            ({"memory": {"hicache_write_policy": "write_back"}}, "write_policy"),
            ({"allocator": "shm"}, "own host allocator"),
        ):
            with self.subTest(needle=needle):
                with self.assertRaisesRegex(ValueError, needle):
                    check(**overrides)

    def test_attach_refuses_unshareable_stack(self):
        pool = _dummy_mla_pool()
        group = SimpleNamespace(
            anchor_entry=SimpleNamespace(host_pool=pool), entry_map={}
        )
        with self.assertRaisesRegex(ValueError, "no rank-replicated MLA KV host pool"):
            shk.attach_shared_host_kv(group, SimpleNamespace())

    def test_interleave_policy_is_applied_to_the_given_nodes_only(self):
        nodes = _test_nodes()
        mm = mmap.mmap(-1, 64 * mmap.PAGESIZE)
        applied, note = shk.interleave_mapping(mm, len(mm), nodes or [0])
        if nodes is None:
            self.assertFalse(applied)
            self.assertTrue(note.startswith("skipped"), note)
            return
        if not applied:
            self.skipTest(f"mbind not permitted here: {note}")
        self.assertEqual(note, f"interleave nodes={nodes}")
        mm.madvise(shk._MADV_POPULATE_WRITE)
        with open("/proc/self/numa_maps") as f:
            summary = shk.parse_numa_maps(f.read(), shk._mm_address(mm), len(mm))
        expected = "interleave:" + (
            f"{nodes[0]}-{nodes[1]}"
            if nodes[1] == nodes[0] + 1
            else f"{nodes[0]},{nodes[1]}"
        )
        self.assertEqual(summary["policy"], expected)
        self.assertEqual(sum(summary["nodes"].values()), 64)
        if _nodes_are_roomy(nodes):
            self.assertEqual(summary["nodes"], {nodes[0]: 32, nodes[1]: 32})

    def test_one_node_is_not_interleaved(self):
        mm = mmap.mmap(-1, 4 * mmap.PAGESIZE)
        self.assertEqual(
            shk.interleave_mapping(mm, len(mm), [3, 3]), (False, "skipped (nodes=[3])")
        )

    def test_storage_backend_refused_at_attach(self):
        """Both start-up and run-time attaches go through attach_storage_backend."""
        cc = object.__new__(HiCacheController)
        cc.enable_storage = False
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(True):
            for backend in ("hf3fs", "mooncake", "nixl"):
                with self.subTest(backend=backend):
                    with self.assertRaisesRegex(ValueError, "only the 'file' backend"):
                        cc.attach_storage_backend(storage_backend=backend)
        # Flag off, but the controller carries shared state (run-time attach).
        cc.shared_host_kv = _local_state(writer=True)
        with self.assertRaisesRegex(
            ValueError, "SGLANG_HICACHE_SHARED_HOST_KV=1 cannot attach"
        ):
            cc.attach_storage_backend(storage_backend="hf3fs")
        shk.check_shared_host_kv_storage_backend(cc, "file")  # allowed

    def test_storage_backend_check_is_off_without_the_flag(self):
        cc = object.__new__(HiCacheController)
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(False):
            shk.check_shared_host_kv_storage_backend(cc, "mooncake")
        self.assertIsNone(shk.shared_host_kv_storage_problem(None))
        self.assertIsNone(shk.shared_host_kv_storage_problem("file"))
        self.assertIn(
            "only the 'file' backend", shk.shared_host_kv_storage_problem("hf3fs")
        )


class TestPlacementUnits(unittest.TestCase):
    def test_chunk_assignment_is_round_robin_and_covers_the_buffer(self):
        nbytes = 9 * CHUNK + 4096
        per_rank = {r: shk.own_chunk_ranges(nbytes, r, 4) for r in range(4)}
        self.assertEqual([o // CHUNK for o, _ in per_rank[0]], [0, 4, 8])
        self.assertEqual(
            per_rank[1], [(CHUNK, CHUNK), (5 * CHUNK, CHUNK), (9 * CHUNK, 4096)]
        )
        self.assertEqual([o // CHUNK for o, _ in per_rank[2]], [2, 6])
        self.assertEqual([o // CHUNK for o, _ in per_rank[3]], [3, 7])
        # Every chunk i belongs to rank i % 4, once; together they cover [0, nbytes).
        covered = sorted(r for ranges in per_rank.values() for r in ranges)
        self.assertEqual(covered[0][0], 0)
        for (o1, l1), (o2, _) in zip(covered, covered[1:]):
            self.assertEqual(o1 + l1, o2)
        self.assertEqual(sum(l for _, l in covered), nbytes)
        for rank, ranges in per_rank.items():
            self.assertTrue(all((o // CHUNK) % 4 == rank for o, _ in ranges))

    def test_chunk_assignment_edges(self):
        self.assertEqual(
            shk.own_chunk_ranges(3 * CHUNK, 0, 1),
            [(0, CHUNK), (CHUNK, CHUNK), (2 * CHUNK, CHUNK)],
        )
        self.assertEqual(shk.own_chunk_ranges(8192, 0, 4), [(0, 8192)])
        self.assertEqual(shk.own_chunk_ranges(8192, 3, 4), [])
        self.assertEqual(CHUNK, 2 * 1024 * 1024)

    def test_placement_env_parsing(self):
        for value, expected in (
            ("ranks", "ranks"),
            ("owner", "owner"),
            (" Interleave ", "interleave"),
            ("RANKS", "ranks"),
        ):
            self.assertEqual(shk.parse_placement(value), expected)
        for value in ("", None, "interleaved", "rank", "0"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(
                    ValueError, "SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT"
                ):
                    shk.parse_placement(value)
        self.assertEqual(shk.shared_host_kv_placement(), "ranks")  # default
        with envs.SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT.override("owner"):
            self.assertEqual(shk.shared_host_kv_placement(), "owner")

    def test_numa_maps_parsing(self):
        base_address = 0x7F0000000000
        text = "\n".join(
            [
                "55d0c0000000 default file=/usr/bin/python3 mapped=10 N0=10 kernelpagesize_kB=4",
                f"{base_address:x} default file=/memfd:sglang_shared_host_kv_kv\\040(deleted) dirty=512 N2=300 N3=212 kernelpagesize_kB=4",
                # The same mapping split into a second VMA (e.g. by a partial mlock).
                f"{base_address + 2 * CHUNK:x} default file=/memfd:sglang_shared_host_kv_kv\\040(deleted) dirty=512 N3=512 kernelpagesize_kB=4",
                f"{base_address + 4 * CHUNK:x} interleave:0-3 anon=4 N1=4 kernelpagesize_kB=4",
                "garbage line",
            ]
        )
        summary = shk.parse_numa_maps(text, base_address, 4 * CHUNK)
        self.assertEqual(summary["nodes"], {2: 300, 3: 724})
        self.assertEqual(summary["policy"], "default")
        self.assertEqual(summary["page_kb"], 4)
        self.assertEqual(shk.format_numa_pages(summary["nodes"]), "N2:300,N3:724")
        self.assertIsNone(shk.parse_numa_maps(text, 0x1000, 4096))
        unmapped = shk.parse_numa_maps(
            f"{base_address:x} default file=/memfd:x\n", base_address, CHUNK
        )
        self.assertEqual(
            (unmapped["nodes"], shk.format_numa_pages(unmapped["nodes"])), ({}, "none")
        )

    def test_cpu_numa_nodes(self):
        self.assertEqual(shk.cpu_numa_nodes(set()), [])
        mine = shk.cpu_numa_nodes()
        self.assertTrue(set(mine) <= set(shk._online_numa_nodes()), mine)
        self.assertEqual(shk._parse_id_list("0-2,5,7-8\n"), [0, 1, 2, 5, 7, 8])

    def _own_chunk_pages(self, mm_class):
        fd = os.memfd_create("t_prefault")
        try:
            os.ftruncate(fd, 8 * CHUNK)
            mm = mm_class(
                fd,
                8 * CHUNK,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        finally:
            os.close(fd)
        shk.prefault_ranges(mm, shk.own_chunk_ranges(8 * CHUNK, 1, 4))
        mapping = SimpleNamespace(mm=mm, nbytes=8 * CHUNK)
        return mm, _mapped_pages(mapping)

    def test_prefault_write_faults_only_the_given_chunks(self):
        mm, pages = self._own_chunk_pages(mmap.mmap)
        if pages is None:
            self.skipTest("no /proc/self/numa_maps")
        self.assertEqual(sum(pages.values()), 2 * CHUNK_PAGES)  # chunks 1 and 5 of 8

    def test_prefault_falls_back_to_writing_zeros(self):
        class NoPopulate(mmap.mmap):
            def madvise(self, *args):
                raise OSError(22, "Invalid argument")

        mm, pages = self._own_chunk_pages(NoPopulate)
        self.assertEqual(mm[CHUNK : CHUNK + 16], bytes(16))
        if pages is not None:
            self.assertEqual(sum(pages.values()), 2 * CHUNK_PAGES)


class TestPlacementAcrossRanks(unittest.TestCase):
    """Each rank prefers its 'GPU node' through its task memory policy (ranks
    0/1 the first test node, 2/3 the second), standing in for the numactl CPU
    binding without leaving the cores the test runs on."""

    def _values(self, key):
        values = _assert_all_ok(self, _scenario(key))
        if values[0]["nodes"] is None:
            self.skipTest("one NUMA node")
        return values

    @staticmethod
    def _exact(values):
        """Per-node counts are deterministic: every rank's preference took and
        both nodes have room (else the kernel may place pages elsewhere)."""
        return all(v["policy_applied"] and v["roomy"] for v in values.values())

    def _expect_split(self, values):
        a, b = values[0]["nodes"]
        if self._exact(values):
            self.assertEqual(
                values[0]["final"], {a: 16 * CHUNK_PAGES, b: 16 * CHUNK_PAGES}
            )
        else:
            self.assertEqual(sum(values[0]["final"].values()), 32 * CHUNK_PAGES)

    def test_ranks_placement_first_touches_own_chunks_on_own_node(self):
        values = self._values("placement_ranks")
        a, b = values[0]["nodes"]
        for rank, value in values.items():
            self.assertEqual(value["placement"], "ranks")
            # Before the barrier a rank has mapped its 8 chunks only.
            if self._exact(values):
                self.assertEqual(
                    value["before_barrier"],
                    {value["my_node"]: 8 * CHUNK_PAGES},
                    f"rank {rank}",
                )
            else:
                self.assertEqual(
                    sum(value["before_barrier"].values()),
                    8 * CHUNK_PAGES,
                    f"rank {rank}",
                )
            self.assertEqual(
                sum(value["final"].values()), 32 * CHUNK_PAGES, f"rank {rank}"
            )
            prefault = [
                l
                for l in value["logs"]
                if "SHARED-HOST-KV prefault placement=ranks pool=t" in l
            ]
            self.assertEqual(len(prefault), 1, value["logs"])
            self.assertIn(
                f"group_rank={rank}/4 chunks=8 bytes={8 * CHUNK}", prefault[0]
            )
        self._expect_split(values)
        owner_lines = [l for l in values[0]["logs"] if "numa_pages=" in l]
        self.assertEqual(len(owner_lines), 1, values[0]["logs"])
        self.assertIn(
            "SHARED-HOST-KV placement=ranks pool=t numa_pages=N", owner_lines[0]
        )
        self.assertIn(
            f"mapped_pages={32 * CHUNK_PAGES} expected_pages={32 * CHUNK_PAGES}",
            owner_lines[0],
        )
        if self._exact(values):
            self.assertIn(
                f"numa_pages=N{a}:{16 * CHUNK_PAGES},N{b}:{16 * CHUNK_PAGES}",
                owner_lines[0],
            )
        for rank in range(1, WORLD):  # only the owner reads numa_maps
            self.assertFalse(
                any("numa_pages=" in l for l in values[rank]["logs"]), f"rank {rank}"
            )

    def test_owner_placement_puts_every_page_on_rank0s_node(self):
        values = self._values("placement_owner")
        for value in values.values():
            self.assertEqual(value["placement"], "owner")
            self.assertIsNone(value["before_barrier"])  # no per-rank prefault
            self.assertFalse(any("prefault" in l for l in value["logs"]))
        if self._exact(values):
            self.assertEqual(
                values[0]["final"], {values[0]["my_node"]: 32 * CHUNK_PAGES}
            )
        else:
            self.assertEqual(sum(values[0]["final"].values()), 32 * CHUNK_PAGES)
        self.assertIn(
            "SHARED-HOST-KV placement=owner pool=t numa_pages=",
            " ".join(values[0]["logs"]),
        )

    def test_interleave_uses_the_ranks_nodes_only(self):
        values = self._values("placement_interleave")
        a, b = values[0]["nodes"]
        placements = {v["placement"] for v in values.values()}
        self.assertEqual(len(placements), 1, placements)
        if placements == {"ranks"}:
            self.skipTest(f"mbind not permitted here: {values[0]['numa']}")
        self.assertEqual(placements, {"interleave"})
        self.assertEqual(values[0]["numa"], f"interleave nodes={[a, b]}")
        self.assertTrue(
            values[0]["numa_maps_policy"].startswith("interleave:"),
            values[0]["numa_maps_policy"],
        )
        if values[0]["roomy"]:
            self.assertEqual(
                values[0]["final"], {a: 16 * CHUNK_PAGES, b: 16 * CHUNK_PAGES}
            )
        else:
            self.assertEqual(sum(values[0]["final"].values()), 32 * CHUNK_PAGES)

    def test_refused_interleave_falls_back_to_ranks_on_every_rank(self):
        values = self._values("placement_interleave_refused")
        for value in values.values():
            self.assertEqual(value["placement"], "ranks")
            self.assertEqual(sum(value["before_barrier"].values()), 8 * CHUNK_PAGES)
        warning = [
            l for l in values[0]["logs"] if "falling back to placement=ranks" in l
        ]
        self.assertEqual(len(warning), 1, values[0]["logs"])
        self.assertIn("errno 1", warning[0])
        self._expect_split(values)


if __name__ == "__main__":
    unittest.main()
