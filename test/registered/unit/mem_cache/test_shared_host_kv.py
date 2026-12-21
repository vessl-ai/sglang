"""SGLANG_HICACHE_SHARED_HOST_KV: one host KV buffer for all TP ranks.

CPU only, Linux only (memfd_create, /proc/<pid>/fd, /proc/self/numa_maps).
cudaHostRegister/mlock (``common._cuda_host_register``), the host's available
memory (``host_memory.available_host_memory_bytes``), the L2 copy engine and
CUDA events are replaced by fakes; the multi-rank cases spawn gloo worlds of
four processes.
"""

import contextlib
import datetime
import errno
import mmap
import os
import queue as queue_module
import socket
import sys
import time
import traceback
import unittest
from collections import deque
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

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

_LINUX_ONLY = unittest.skipUnless(
    sys.platform == "linux"
    and hasattr(os, "memfd_create")
    and os.path.isdir("/proc/self/fd"),
    "needs Linux memfd_create and /proc",
)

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
    def __init__(self, ready=True):
        self.ready = ready

    def record(self, *a, **k):
        pass

    def query(self):
        return self.ready

    def synchronize(self):
        pass


class _FakeEngine:
    def __init__(self):
        self.d2h = []
        self.h2d = []
        # Set to make the next D2H submission raise, or finish later.
        self.fail_next_d2h = False
        self.pending_next_d2h = False

    def submit_device_to_host(self, transfers):
        if self.fail_next_d2h:
            self.fail_next_d2h = False
            raise RuntimeError("submit failed")
        self.d2h.append(list(transfers))
        finish = _FakeEvent(ready=not self.pending_next_d2h)
        self.pending_next_d2h = False
        return SimpleNamespace(
            start_event=_FakeEvent(), finish_event=finish, timing_enabled=False
        )

    def submit_host_to_device(self, transfers, **kwargs):
        self.h2d.append(list(transfers))
        return SimpleNamespace(
            start_event=_FakeEvent(), finish_event=_FakeEvent(), timing_enabled=False
        )


def _controller(transfers, shared_state, cls=HiCacheController):
    """A HiCacheController with only what start_writing/start_loading read.
    ``transfers`` None keeps the class's own _l2_transfers/_l2_load_transfers."""
    cc = object.__new__(cls)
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
    if transfers is not None:
        cc._l2_transfers = lambda h, d, p=None: list(transfers)
        cc._l2_load_transfers = lambda h, d, p=None: list(transfers)
    cc._num_tokens_by_pool = lambda op, skipped_pool_ids=frozenset(): {}
    cc._transfer_num_bytes = lambda op, skipped_pool_ids=frozenset(): 0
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
    # writing_check first logs the stream-fenced write-back acks (write_back
    # only, so always empty here).
    cache._fenced_write_acks = deque()
    return cache


# ---------------------------------------------------------------------------
# multi-process plumbing
# ---------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# A collective whose peers never arrive fails after this long, so a scenario
# that breaks on some ranks only does not hang its world for long.
GLOO_TIMEOUT_S = 60

# Set in each worker: reports the scenario a rank starts, for timeout messages.
_progress = None


def _worker(rank, world, port, target, args, queue):
    global _progress

    def _progress(key):
        queue.put((rank, "start", key))

    try:
        dist.init_process_group(
            "gloo",
            rank=rank,
            world_size=world,
            init_method=f"tcp://127.0.0.1:{port}",
            timeout=datetime.timedelta(seconds=GLOO_TIMEOUT_S),
        )
        group = shk.SharingGroup(
            cpu_group=dist.group.WORLD, ranks=tuple(range(world)), rank_in_group=rank
        )
        shk.set_sharing_group_override(group)
        try:
            queue.put((rank, "ok", target(rank, world, group, *args)))
        finally:
            dist.destroy_process_group()
    except BaseException:
        queue.put((rank, "error", traceback.format_exc()))


def _run_world(target, *args, world=WORLD, timeout=240):
    """Run ``target`` on every rank of a fresh gloo world; {rank: (ok, value)}.
    A rank with no result after ``timeout`` seconds is reported with the
    scenario it started last, and the world is killed."""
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
    started = {}
    deadline = time.monotonic() + timeout
    try:
        while len(results) < world:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                rank, kind, value = queue.get(timeout=remaining)
            except queue_module.Empty:
                break
            if kind == "start":
                started[rank] = value
            else:
                results[rank] = (kind == "ok", value)
    finally:
        for p in procs:
            p.join(timeout=10)
            if p.is_alive():
                p.kill()
    for rank in range(world):
        if rank not in results:
            results[rank] = (
                False,
                f"no result within {timeout} s; last scenario started: {started.get(rank)}",
            )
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

    budget = []
    real_budget_check = shk.owner_budget_check

    def recording_budget_check(nbytes):
        available = real_budget_check(nbytes)
        budget.append((nbytes, available))
        return available

    with (
        mock.patch.object(common, "_cuda_host_register") as register,
        mock.patch.object(
            shk, "owner_budget_check", side_effect=recording_budget_check
        ),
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
        _ListHandler(base.logger) as kv_logs,
        _ListHandler(dsa_module.logger) as index_logs,
    ):
        kv_bytes = (tokens // PAGE + 1) * PAGE * MLA_WIDTH * 2 * 2
        # Enough for the KV and index-K buffers once, not for a quarter share
        # of the KV buffer alone.
        fake_avail["bytes"] = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 2 * kv_bytes
        kv = _real_mla_pool(allocator_type=shk.SHARED_HOST_KV_ALLOCATOR, tokens=tokens)
        assert shk.is_shared_host_pool(kv)
        kv_budget = list(budget)
        index = _real_indexer_pool(kv, allocator_type=shk.SHARED_HOST_KV_ALLOCATOR)
        assert shk.is_shared_host_pool(index)
        index_budget = budget[len(kv_budget) :]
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
        "kv_budget": kv_budget,
        "index_budget": index_budget,
        "alloc_logs": [
            line for line in kv_logs.lines + index_logs.lines if "Allocating" in line
        ],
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


def _sync_loads(state, group, world, load_acks):
    """The real ready-count sync (gloo path) on a stub cache holding
    ``load_acks`` (finished): a torn read in strict mode raises after it."""
    done = _FakeEvent()
    cc = SimpleNamespace(
        ack_write_queue=[],
        ack_load_queue=[
            HiCacheAck(done, done, [i], shared_host=ack.shared_host)
            for i, ack in enumerate(load_acks)
        ],
        shared_host_kv=state,
    )
    cache = _radix_stub(cc)
    cache.attn_tp_group = group.cpu_group
    cache.tp_group = group.cpu_group
    cache.tp_world_size = world
    with mock.patch.object(UnifiedRadixCache, "_shm_count_exchange", return_value=None):
        cache._sync_hicache_ready_counts()


def _t_generations(rank, world, group, scenario, strict):
    """``strict`` None keeps the default that SharedHostKVState.create reads."""
    anchor = _dummy_mla_pool()
    state = shk.SharedHostKVState.create(
        anchor_pool=anchor, shared_pools=[anchor], group=group
    )
    if strict is not None:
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
            _sync_loads(state, group, world, [load_ack])
        except shk.SharedHostKVError:
            return {"torn": state.torn_reads, "raised": True}
    elif scenario == "load_before_write_ack":
        if rank == 0:
            state.on_write_submit([], tokens)  # copy submitted, never released
        dist.barrier()
        load_ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        try:
            _sync_loads(state, group, world, [load_ack])
        except shk.SharedHostKVError:
            return {"torn": state.torn_reads, "raised": True}
    return {"torn": state.torn_reads, "raised": False, "gens": state.gens[1:4].tolist()}


def _wiring_cache(cc, group, world):
    """A UnifiedRadixCache stub on which the real check_hicache_events,
    _sync_hicache_ready_counts, writing_check and loading_check run; the tree
    bookkeeping they call is recorded, not modelled."""
    cache = _radix_stub(cc)
    cache.attn_tp_group = group.cpu_group
    cache.tp_group = group.cpu_group
    cache.tp_world_size = world
    cache.linker = None
    cache.enable_storage_metrics = False
    cache.buffer_pipeline = None
    cache.metrics_collector = None
    cache.components = {}
    cache.ongoing_write_through = {}
    cache.ongoing_load_back = {}
    cache.finished = []
    cache._bound_async_work = lambda: None
    cache.flush_pending_backups = lambda: None
    cache.dec_lock_ref = lambda *a, **k: None
    cache.dec_host_lock_ref = lambda *a, **k: None
    cache.tree_core.finish_write_through = lambda ids, ack_id: cache.finished.append(
        ("write", ack_id)
    )
    cache.tree_core.finish_load_back = lambda node: cache.finished.append(
        ("load", node)
    )
    return cache


def _shared_pool_group(state_pool: bool = False, draft_pool: bool = False):
    """Real MLA KV and DSA index-K host pools on the shared allocator (a
    collective: every rank calls it) in a HostPoolGroup. ``state_pool`` adds a
    per-rank pool on the default allocator under the Mamba entry name, and
    ``draft_pool`` one under the DRAFT entry name (one layer, so its token
    size differs from the state pool's). Returns (kv, index, state pool or
    None, group); the draft pool is the group's "draft" entry."""
    from sglang.srt.mem_cache.pool_host import HostPoolGroup, PoolEntry

    avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 64 * GiB
    with (
        mock.patch.object(common, "_cuda_host_register"),
        mock.patch(
            "sglang.srt.mem_cache.host_memory.available_host_memory_bytes",
            return_value=avail,
        ),
    ):
        kv = _real_mla_pool(allocator_type=shk.SHARED_HOST_KV_ALLOCATOR, tokens=32)
        index = _real_indexer_pool(kv, allocator_type=shk.SHARED_HOST_KV_ALLOCATOR)
        state = (
            _real_mla_pool(allocator_type="default", tokens=32) if state_pool else None
        )
        draft = (
            _real_mla_pool(allocator_type="default", tokens=32, layers=1)
            if draft_pool
            else None
        )
    entries = [
        PoolEntry(
            name="kv",
            host_pool=kv,
            device_pool=None,
            layer_mapper=lambda i: i,
            is_primary_index_anchor=True,
        ),
        PoolEntry(
            name="indexer",
            host_pool=index,
            device_pool=None,
            layer_mapper=lambda i: i,
        ),
    ]
    if state is not None:
        entries.append(
            PoolEntry(
                name="mamba",
                host_pool=state,
                device_pool=None,
                layer_mapper=lambda i: i,
            )
        )
    if draft is not None:
        entries.append(
            PoolEntry(
                name="draft",
                host_pool=draft,
                device_pool=None,
                layer_mapper=lambda i: i,
            )
        )
    return kv, index, state, HostPoolGroup(entries)


def _t_wiring(rank, world, group):
    """The shared state through the real wiring on every rank:
    _apply_stack_result attaches it, HiCacheController.write/start_writing
    submit, the scheduler tick (check_hicache_events) runs the ready-count
    sync and pops the acks, HiCacheController.load/start_loading load. The
    copies themselves are fakes (no GPU); the host pools, the memfd buffers
    and the gloo collectives are real."""
    from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as assembler

    kv, index, _, pool_group = _shared_pool_group()
    mamba = object()  # the per-rank state pool's place in the transfers
    cc = _controller(_transfers(kv, index, mamba), None)
    cc.mem_pool_host = kv
    cc.mem_pool_device_allocator = SimpleNamespace(
        alloc=lambda n: torch.arange(n, dtype=torch.int64)
    )
    cache = _wiring_cache(cc, group, world)
    result = SimpleNamespace(
        host_pool_group=pool_group,
        cache_controller=cc,
        component_host_pools={},
        sidecars=[],
        loads_state_layer_wise=False,
        pools_desc="test",
    )
    kvcache = SimpleNamespace(register_layer_transfer_counter=lambda counter: None)
    with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(True):
        assembler._apply_stack_result(cache, kvcache, None, result)
    state = shk.shared_host_kv_state(cc)
    assert state is not None, "_apply_stack_result did not attach the shared state"
    assert len(state.shared_pool_labels) == 2, state.shared_pool_labels

    trace = {}
    with mock.patch.object(UnifiedRadixCache, "_shm_count_exchange", return_value=None):
        hosts = []
        for step in range(2):
            write_id, load_id = 100 + step, 200 + step
            if step == 0 and rank == 0:
                cc.l2_transfer_engine.pending_next_d2h = True  # rank 0's copy lags
            host = cc.write(torch.arange(2 * PAGE, dtype=torch.int64), node_id=write_id)
            hosts.append(host)
            cache.ongoing_write_through[write_id] = (None, None, [write_id])
            cache.check_hicache_events()
            if step == 0:
                # The readers' acks were ready, rank 0's was not: no rank may
                # pop the write ack (or load its slots) yet.
                trace["held"] = (
                    len(cc.ack_write_queue),
                    write_id in cache.ongoing_write_through,
                )
                trace["odd_while_held"] = int(state.gens[int(host[0]) // PAGE]) % 2
                cc.ack_write_queue[0].finish_event.ready = True
                cache.check_hicache_events()
            assert (
                not cc.ack_write_queue and write_id not in cache.ongoing_write_through
            ), step
            device = cc.load(host, node_id=load_id)
            cache.ongoing_load_back[load_id] = (load_id, None, None)
            cc.start_loading()
            cache.check_hicache_events()
            assert not cc.ack_load_queue and load_id not in cache.ongoing_load_back, (
                step
            )
            assert device is not None
        written_pages = sorted({int(i) // PAGE for host in hosts for i in host})
        trace["gens"] = [int(state.gens[p]) for p in written_pages]
        trace["stats"] = state.stats()
        trace["finished"] = list(cache.finished)
        trace["d2h_pools"] = [
            [type(t.host_pool).__name__ for t in sub]
            for sub in cc.l2_transfer_engine.d2h
        ]
        # A protocol violation through the same path: rank 0 rewrites the
        # slots of a load in flight. The default (strict) stops every rank.
        cc.load(hosts[0], node_id=300)
        cache.ongoing_load_back[300] = (300, None, None)
        cc.start_loading()
        # Test staging: every rank's load is submitted before rank 0's write,
        # and every rank checks after it.
        dist.barrier()
        if rank == 0:
            cc.write_queue.append(CacheOperation(hosts[0], hosts[0].clone(), 301, 0))
            cc.start_writing()
        dist.barrier()
        try:
            cache.check_hicache_events()
            trace["violation"] = "not raised"
        except shk.SharedHostKVError as error:
            trace["violation"] = "raised: " + str(error)[:60]
    return trace


def _t_real_transfers(rank, world, group):
    """The reader's filter on the transfers that the real
    HybridCacheController._l2_transfers builds from the HostPoolGroup that
    attach_shared_host_kv reads (_t_wiring replaces _l2_transfers with a fixed
    list): the readers submit the per-rank pool's transfer only, rank 0 all.
    The write ack's token and byte counts come from the real
    HybridCacheController methods, next to a flag-off controller's for the
    same op. A second op adds a DRAFT sidecar (a draft model that does not
    pack into the target's KV) that rides the KV slots on a per-rank pool,
    next to an index-K sidecar on the shared pool, as the real stack builds
    them: the readers copy and count the DRAFT sidecar."""
    from sglang.srt.mem_cache.hicache_storage import PoolTransfer
    from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
        HybridCacheController,
    )

    kv, index, state_pool, pool_group = _shared_pool_group(
        state_pool=True, draft_pool=True
    )
    draft = pool_group.entry_map["draft"].host_pool

    def controller():
        cc = _controller(None, None, cls=HybridCacheController)
        cc.mem_pool_host = pool_group
        cc.is_kv_sharded = False
        # The class's own count methods, not _controller's stand-ins.
        del cc._num_tokens_by_pool, cc._transfer_num_bytes
        return cc

    cc = controller()
    with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(True):
        shk.attach_shared_host_kv(pool_group, cc)
    state = shk.shared_host_kv_state(cc)
    host = torch.arange(2 * PAGE, dtype=torch.int64)

    def write_op():
        pool_transfers = [
            PoolTransfer(
                name="indexer", host_indices=host, device_indices=host.clone()
            ),
            PoolTransfer(
                name="mamba",
                host_indices=torch.tensor([1], dtype=torch.int64),
                device_indices=torch.tensor([3], dtype=torch.int64),
            ),
        ]
        return CacheOperation(host, host.clone(), 7, 0, pool_transfers=pool_transfers)

    def draft_op():
        pool_transfers = [
            PoolTransfer(
                name="indexer",
                host_indices=host,
                device_indices=host.clone(),
                indices_from_pool="kv",
            ),
            PoolTransfer(
                name="mamba",
                host_indices=torch.tensor([1], dtype=torch.int64),
                device_indices=torch.tensor([3], dtype=torch.int64),
            ),
            PoolTransfer(
                name="draft",
                host_indices=host,
                device_indices=host.clone(),
                indices_from_pool="kv",
            ),
        ]
        return CacheOperation(host, host.clone(), 8, 0, pool_transfers=pool_transfers)

    names = {
        id(kv): "kv",
        id(index): "indexer",
        id(state_pool): "state",
        id(draft): "draft",
    }

    def label(transfer):
        pool = transfer.host_pool
        return names.get(id(pool), f"other {type(pool).__name__}")

    def counts(ack):
        return ack.num_bytes, dict(ack.num_tokens_by_pool), ack.num_tokens

    op = write_op()
    built = [
        label(t)
        for t in cc._l2_transfers(op.host_indices, op.device_indices, op.pool_transfers)
    ]
    cc.write_queue.append(op)
    cc.start_writing()
    flag_off = controller()
    flag_off.write_queue.append(write_op())
    flag_off.start_writing()
    out = {
        "built": built,
        "submitted": [[label(t) for t in sub] for sub in cc.l2_transfer_engine.d2h],
        "acks": len(cc.ack_write_queue),
        "skipped": state.skipped_transfers,
        "counts": counts(cc.ack_write_queue[0]),
        "flag_off_counts": counts(flag_off.ack_write_queue[0]),
        "flag_off_submitted": [
            [label(t) for t in sub] for sub in flag_off.l2_transfer_engine.d2h
        ],
        "size_per_token": {
            "kv": kv.size_per_token,
            "indexer": index.size_per_token,
            "state": state_pool.size_per_token,
            "draft": draft.size_per_token,
        },
    }

    op = draft_op()
    out["draft_built"] = [
        label(t)
        for t in cc._l2_transfers(op.host_indices, op.device_indices, op.pool_transfers)
    ]
    cc.write_queue.append(op)
    cc.start_writing()
    flag_off = controller()
    flag_off.write_queue.append(draft_op())
    flag_off.start_writing()
    out["draft_submitted"] = [label(t) for t in cc.l2_transfer_engine.d2h[1]]
    out["draft_counts"] = counts(cc.ack_write_queue[1])
    out["draft_flag_off_submitted"] = [
        [label(t) for t in sub] for sub in flag_off.l2_transfer_engine.d2h
    ]
    out["draft_flag_off_counts"] = counts(flag_off.ack_write_queue[0])
    return out


class _GlooRowExchange:
    """Stands in for ShmTagExchange across a gloo world: every rank gets every
    rank's row, in rank order."""

    width = 8

    def allgather(self, values):
        rows = [None] * dist.get_world_size()
        dist.all_gather_object(rows, list(values))
        return rows


def _t_torn_one_rank(rank, world, group, torn_rank, path):
    """Only ``torn_rank`` sees its load's generation words change (its
    snapshot predates a rewrite that the other ranks' snapshots postdate).
    Strict mode: every rank leaves the same ready-count sync with the same
    torn-read error, on the gloo all-reduce and on the shm row exchange."""
    anchor = _dummy_mla_pool()
    state = shk.SharedHostKVState.create(
        anchor_pool=anchor, shared_pools=[anchor], group=group
    )
    state.strict = True
    info = state.on_load_submit(_pages_to_tokens([1, 2]))
    if rank == torn_rank:
        info.snapshot = info.snapshot + 2
    done = _FakeEvent()
    cc = SimpleNamespace(
        ack_write_queue=[],
        ack_load_queue=[HiCacheAck(done, done, [9], shared_host=info)],
        shared_host_kv=state,
    )
    cache = _radix_stub(cc)
    cache.attn_tp_group = group.cpu_group
    cache.tp_group = group.cpu_group
    cache.tp_world_size = world
    exchange = _GlooRowExchange() if path == "shm" else None
    with mock.patch.object(
        UnifiedRadixCache, "_shm_count_exchange", return_value=exchange
    ):
        try:
            cache._sync_hicache_ready_counts()
        except shk.SharedHostKVError as error:
            return {"raised": True, "message": str(error), "torn": state.torn_reads}
    return {"raised": False, "message": "", "torn": state.torn_reads}


def _t_placement_disagree(rank, world, group):
    """One rank reads another placement: every rank stops at the first
    collective instead of issuing different ones."""
    placement = "owner" if rank == 3 else "ranks"
    try:
        shk.rendezvous_memfd(
            nbytes=4096,
            fingerprint=("d",),
            name="t_disagree",
            group=group,
            placement=placement,
        )
    except shk.SharedHostKVError as error:
        return ("raised", str(error))
    return ("no error", "")


class _NoMemPopulate(mmap.mmap):
    """A mapping whose MADV_POPULATE_WRITE fails with ENOMEM (memory taken by
    another consumer after the owner's budget check)."""

    def madvise(self, option, *args):
        if option == shk._MADV_POPULATE_WRITE:
            raise OSError(errno.ENOMEM, os.strerror(errno.ENOMEM))
        return super().madvise(option, *args)


def _t_populate_error(rank, world, group, placement, bad_rank):
    """MADV_POPULATE_WRITE fails with ENOMEM on one rank: no rank falls back
    to faulting the pages another way; every rank stops at the rendezvous."""
    patch = (
        mock.patch.object(shk.mmap, "mmap", _NoMemPopulate)
        if rank == bad_rank
        else contextlib.nullcontext()
    )
    with patch:
        try:
            shk.rendezvous_memfd(
                nbytes=world * shk.PLACEMENT_CHUNK_BYTES,
                fingerprint=("enomem",),
                name=f"t_enomem_{placement}",
                group=group,
                placement=placement,
            )
        except shk.SharedHostKVError as error:
            return ("raised", str(error))
    return ("no error", "")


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

    def __init__(self, logger=None):
        import logging

        self.lines = []
        handler = logging.Handler()
        handler.emit = lambda record: self.lines.append(record.getMessage())
        self.handler = handler
        self.logger = logger or shk.logger
        self.level = self.logger.level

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


# The multi-rank scenarios run in a few spawned worlds, each scenario after
# the other (importing SGLang in four fresh processes dominates the run time);
# each test reads its own scenario. After an unexpected error on any rank a
# world runs no further scenario, since its ranks may no longer issue matching
# collectives.
_WORLDS = {
    "buffer": [
        ("shared_buffer", _t_shared_buffer, ()),
        ("mismatch_fingerprint", _t_layout_mismatch, (2, "fingerprint")),
        ("mismatch_size", _t_layout_mismatch, (3, "size")),
        ("mismatch_owner", _t_layout_mismatch, (0, "owner")),
        ("real_pools", _t_real_pools, ()),
        ("budget_refused", _t_budget_refused, ()),
        ("placement_disagree", _t_placement_disagree, ()),
        ("populate_enomem_ranks", _t_populate_error, ("ranks", 2)),
        ("populate_enomem_owner", _t_populate_error, ("owner", 0)),
    ],
    "sync": [
        ("digest_same", _t_digest_sync, (-1,)),
        ("digest_divergent", _t_digest_sync, (2,)),
        ("gens_normal", _t_generations, ("normal", None)),
        ("gens_overwrite_default", _t_generations, ("overwrite_during_load", None)),
        ("gens_overwrite_lenient", _t_generations, ("overwrite_during_load", False)),
        ("gens_load_before_ack", _t_generations, ("load_before_write_ack", False)),
        ("torn_one_rank_gloo", _t_torn_one_rank, (2, "gloo")),
        ("torn_one_rank_shm", _t_torn_one_rank, (1, "shm")),
        ("real_transfers", _t_real_transfers, ()),
        ("wiring", _t_wiring, ()),
    ],
    "placement": [
        ("placement_ranks", _t_placement, ("ranks", False)),
        ("placement_owner", _t_placement, ("owner", False)),
        ("placement_interleave", _t_placement, ("interleave", False)),
        ("placement_interleave_refused", _t_placement, ("interleave", True)),
    ],
}
_SCENARIO_WORLD = {
    key: world for world, items in _WORLDS.items() for key, _, _ in items
}


def _t_all(rank, world, group, world_key):
    out = {}
    stopped = None
    for key, target, args in _WORLDS[world_key]:
        if stopped is not None:
            out[key] = (False, f"not run: scenario {stopped!r} failed on some rank")
            continue
        _progress(key)
        try:
            out[key] = (True, target(rank, world, group, *args))
        except BaseException:
            out[key] = (False, traceback.format_exc())
        status = torch.tensor([1 if out[key][0] else 0], dtype=torch.int32)
        dist.all_reduce(status, op=dist.ReduceOp.MIN)
        if int(status.item()) == 0:
            stopped = key
    return out


_WORLD_CACHE: dict = {}


def _scenario(key):
    world_key = _SCENARIO_WORLD[key]
    if world_key not in _WORLD_CACHE:
        _WORLD_CACHE[world_key] = _run_world(_t_all, world_key)
    per_rank = {}
    for rank, (ok, value) in _WORLD_CACHE[world_key].items():
        per_rank[rank] = value[key] if ok else (False, value)
    return per_rank


# ---------------------------------------------------------------------------
# tests
# ---------------------------------------------------------------------------


@_LINUX_ONLY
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

    def test_placement_disagreement_stops_every_rank(self):
        values = _assert_all_ok(self, _scenario("placement_disagree"))
        for rank, (outcome, message) in values.items():
            self.assertEqual(outcome, "raised", f"rank {rank} did not stop")
            self.assertIn(
                "disagree on SGLANG_HICACHE_SHARED_HOST_KV_PLACEMENT", message
            )
            self.assertIn("['ranks', 'ranks', 'ranks', 'owner']", message)

    def test_populate_error_stops_every_rank(self):
        enomem = f"errno {errno.ENOMEM} (ENOMEM"
        # ranks: rank 2 fails to prefault its own chunks.
        values = _assert_all_ok(self, _scenario("populate_enomem_ranks"))
        for rank, (outcome, message) in values.items():
            self.assertEqual(outcome, "raised", f"rank {rank} did not stop")
            if rank == 2:
                self.assertIn(enomem, message)
            else:
                self.assertIn("another TP rank failed to create or attach", message)
        # owner: rank 0 fails to populate the buffer; every rank reports its errno.
        values = _assert_all_ok(self, _scenario("populate_enomem_owner"))
        for rank, (outcome, message) in values.items():
            self.assertEqual(outcome, "raised", f"rank {rank} did not stop")
            self.assertIn(enomem, message, f"rank {rank}")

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
                # Charged once against the whole host, not a quarter share,
                # with the page tables of every rank's mapping of it.
                kv_charge = value["kv_bytes"] + shk.shared_page_table_bytes(
                    value["kv_bytes"], WORLD
                )
                self.assertEqual(
                    value["kv_budget"], [(kv_charge, 2 * value["kv_bytes"])]
                )
                self.assertEqual(len(value["index_budget"]), 1)
            else:
                self.assertEqual((value["kv_budget"], value["index_budget"]), ([], []))
            self.assertTrue(
                value["private_refused"], "per-rank pool was not held to its share"
            )
            self.assertEqual(value["registered"], 2)  # each rank pins its own mapping
            # Every rank logs both shared pools as shared (their preflight is 0).
            logs = value["alloc_logs"]
            self.assertEqual(
                [shk.SHARED_POOL_LOG_NOTE in line for line in logs],
                [True, True],
                logs,
            )


@_LINUX_ONLY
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
            self.assertIn("SHARED-HOST-KV per-step sync digest", value["outcomes"][2])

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
        """The writer releases its finished backups and the rank checks its
        finished loads before the counts leave the rank: when the exchange
        runs (the gloo MIN reduce or the shm allgather), the written pages'
        generation words are already even and the load is already checked.
        A peer acts on the counts only after the exchange, so a load it
        submits then never snapshots a page still marked mid-write."""
        for path in ("gloo", "shm"):
            with self.subTest(path=path):
                state = _local_state(writer=True)
                _, winfo = state.on_write_submit([], _pages_to_tokens([1, 2]))
                linfo = state.on_load_submit(_pages_to_tokens([5]))
                self.assertEqual(state.gens[[1, 2]].tolist(), [1, 1])
                done = _FakeEvent()
                cc = SimpleNamespace(
                    ack_write_queue=[HiCacheAck(done, done, [1], shared_host=winfo)],
                    ack_load_queue=[HiCacheAck(done, done, [2], shared_host=linfo)],
                    shared_host_kv=state,
                )
                cache = _radix_stub(cc)
                at_exchange = []

                def record(*_):
                    at_exchange.append(
                        (state.gens[[1, 2]].tolist(), state.checked_loads)
                    )

                class _Exchange:
                    width = 8

                    def allgather(self, values):
                        record()
                        return [list(values)]

                with (
                    mock.patch.object(
                        UnifiedRadixCache,
                        "_shm_count_exchange",
                        return_value=_Exchange() if path == "shm" else None,
                    ),
                    mock.patch.object(
                        UnifiedRadixCache, "_all_reduce", side_effect=record
                    ),
                ):
                    counts = cache._sync_hicache_ready_counts()
                self.assertEqual(at_exchange, [([2, 2], 1)])
                self.assertEqual(counts[:2], (1, 1))
                self.assertEqual(
                    (state.released_writes, state.checked_loads, state.torn_reads),
                    (1, 1, 0),
                )

    def test_flag_off_sync_digest_unchanged(self):
        cc = SimpleNamespace(ack_write_queue=[], ack_load_queue=[], shared_host_kv=None)
        cache = _radix_stub(cc)
        cache.tree_core = SimpleNamespace(
            write_back_duplicate_reclaim_digest=12345, enable_storage=False
        )
        self.assertEqual(cache._hicache_sync_digest(), 12345)


@_LINUX_ONLY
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

    def test_base_controller_ack_counts_what_the_rank_copied(self):
        """The base controller's write ack counts the KV this rank copied.
        A reader copies none of it, while the writer and a flag-off
        controller copy all of it."""
        host = _pages_to_tokens([2, 5])
        # The base controller's host pool is the (shared) KV pool itself.
        kv = SimpleNamespace(size_per_token=10)

        def counts(state):
            cc = _controller(_transfers(kv, self.index, self.mamba), state)
            # The class's own count methods, not _controller's stand-ins.
            del cc._num_tokens_by_pool, cc._transfer_num_bytes
            cc.mem_pool_host = kv
            cc.write_queue.append(CacheOperation(host, host.clone(), 7, 0))
            cc.start_writing()
            ack = cc.ack_write_queue[0]
            return ack.num_bytes, ack.num_tokens_by_pool, ack.num_tokens

        shared = [kv, self.index]
        full = (2 * PAGE * 10, {"kv": 2 * PAGE}, 2 * PAGE)
        self.assertEqual(counts(None), full)
        self.assertEqual(counts(_local_state(writer=True, shared_pools=shared)), full)
        self.assertEqual(
            counts(_local_state(writer=False, shared_pools=shared)),
            (0, {"kv": 0}, 2 * PAGE),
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

    def test_failed_submit_leaves_no_page_mid_write(self):
        state, cc = self._run_write(writer=True)
        state.on_ready_counts(cc.ack_write_queue, 1, [], 0)
        cc.ack_write_queue.clear()
        self.assertEqual(state.gens[[2, 5]].tolist(), [2, 2])
        cc.l2_transfer_engine.fail_next_d2h = True
        host = _pages_to_tokens([2, 5])
        cc.write_queue.append(CacheOperation(host, host.clone(), 8, 0))
        with self.assertRaisesRegex(RuntimeError, "submit failed"):
            cc.start_writing()
        self.assertEqual(cc.ack_write_queue, [])
        # Even again, and not the value a load before the failed write saw.
        self.assertEqual(state.gens[[2, 5]].tolist(), [4, 4])
        load = SimpleNamespace(shared_host=state.on_load_submit(host))
        state.on_ready_counts([], 0, [load], 1)
        self.assertEqual(state.torn_reads, 0)

    def test_count_less_checks_refuse_the_shared_state(self):
        """writing_check()/loading_check() without counts would pop acks past
        the generation words and the allocation digest; shared mode never may."""
        cache = _radix_stub(_controller([], _local_state(writer=True)))
        with self.assertRaisesRegex(
            AssertionError, "writing_check without finish_count"
        ):
            cache.writing_check()
        with self.assertRaisesRegex(
            AssertionError, "loading_check without finish_count"
        ):
            cache.loading_check()

    def test_reset_leaves_every_generation_even(self):
        state, cc = self._run_write(writer=True)
        self.assertEqual(state.gens[[2, 5]].tolist(), [1, 1])  # ack still pending
        cc.enable_storage = False
        cc._stop_storage_threads = lambda: None
        cc.storage_stop_event = SimpleNamespace(clear=lambda: None)
        cc.reset()
        self.assertEqual(cc.ack_write_queue, [])
        self.assertEqual(state.gens[[2, 5]].tolist(), [2, 2])
        self.assertTrue(((state.gens & 1) == 0).all())
        # A later load of those pages (refilled without a backup, e.g. by an
        # L3 prefetch) is not a torn read.
        load = SimpleNamespace(shared_host=state.on_load_submit(_pages_to_tokens([2])))
        state.on_ready_counts([], 0, [load], 1)
        self.assertEqual(state.torn_reads, 0)
        # A reader never writes the words.
        reader = _local_state(writer=False)
        reader.gens[3] = 5
        reader.on_reset()
        self.assertEqual(int(reader.gens[3]), 5)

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


@_LINUX_ONLY
class TestTornReads(unittest.TestCase):
    def test_cross_process_scenarios(self):
        values = _assert_all_ok(self, _scenario("gens_normal"))
        for value in values.values():
            self.assertEqual(value["torn"], 0)
            self.assertEqual(value["gens"], [2, 2, 2])
        # The default stops at a torn read (fail-closed).
        values = _assert_all_ok(self, _scenario("gens_overwrite_default"))
        for rank, value in values.items():
            self.assertTrue(value["raised"], f"rank {rank}")
        # STRICT=0 only counts and logs.
        values = _assert_all_ok(self, _scenario("gens_overwrite_lenient"))
        for rank, value in values.items():
            self.assertEqual(
                (value["torn"], value["raised"]), (3, False), f"rank {rank}"
            )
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

    def test_strict_is_the_default(self):
        self.assertTrue(envs.SGLANG_HICACHE_SHARED_HOST_KV_STRICT.get())
        anchor = _dummy_mla_pool()
        mm = mmap.mmap(-1, mmap.PAGESIZE)
        mapping = shk.SharedMapping(
            mm=mm,
            nbytes=len(mm),
            is_owner=True,
            owner_pid=os.getpid(),
            owner_fd=-1,
            fd=None,
            numa="test",
        )
        state = shk.SharedHostKVState(
            group=_FakeGroup(1),
            anchor_pool=anchor,
            shared_pools=(),
            gens_mapping=mapping,
            page_size=PAGE,
            page_num=8,
        )
        self.assertTrue(state.strict)

    def test_strict_raises_after_the_exchange(self):
        state = _local_state(writer=False, strict=True)
        tokens = _pages_to_tokens([3])
        ack = SimpleNamespace(shared_host=state.on_load_submit(tokens))
        state.gens[3] = 5
        state.on_ready_counts([], 0, [ack], 1)  # found, not raised yet
        self.assertEqual(state.torn_reads, 1)
        digest = state.combine_digest(0)
        self.assertTrue(digest & shk.TORN_DIGEST_FLAG)
        self.assertLess(digest, 1 << 63)  # -digest still fits the int64 reduce
        with self.assertRaisesRegex(
            shk.SharedHostKVError, r"torn read: 1 of 1 host pages.*stopping every"
        ):
            state.raise_if_torn(digest)
        # A step whose largest digest has no flag raises nothing.
        clean = _local_state(writer=False, strict=True)
        clean.raise_if_torn(clean.combine_digest(0))
        self.assertFalse(clean.combine_digest(0) & shk.TORN_DIGEST_FLAG)

    def test_torn_read_on_one_rank_stops_every_rank_at_the_sync(self):
        for key, torn_rank in (("torn_one_rank_gloo", 2), ("torn_one_rank_shm", 1)):
            values = _assert_all_ok(self, _scenario(key))
            for rank, value in values.items():
                with self.subTest(path=key, rank=rank):
                    self.assertTrue(value["raised"], value)
                    self.assertIn("stopping every TP rank", value["message"])
                    if rank == torn_rank:
                        self.assertEqual(value["torn"], 2)
                        self.assertTrue(
                            value["message"].startswith(
                                "SHARED-HOST-KV torn read: 2 of 2 host pages"
                            ),
                            value["message"],
                        )
                    else:
                        self.assertEqual(value["torn"], 0)
                        self.assertTrue(
                            value["message"].startswith(
                                "SHARED-HOST-KV torn read on another TP rank"
                            ),
                            value["message"],
                        )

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


@_LINUX_ONLY
class TestRealWiring(unittest.TestCase):
    def test_write_sync_pop_load_through_the_real_calls(self):
        values = _assert_all_ok(self, _scenario("wiring"))
        for rank, value in values.items():
            with self.subTest(rank=rank):
                # Rank 0's late copy held every rank's ack and kept its pages
                # odd (read on rank 0 only: a reader may read after rank 0
                # already released them in the next tick).
                self.assertEqual(value["held"], (1, True))
                if rank == 0:
                    self.assertEqual(value["odd_while_held"], 1)
                self.assertEqual(
                    value["finished"],
                    [("write", 100), ("load", 200), ("write", 101), ("load", 201)],
                )
                self.assertTrue(
                    value["gens"] and all(g == 2 for g in value["gens"]), value["gens"]
                )
                stats = value["stats"]
                self.assertEqual(
                    (stats["torn"], stats["checked_loads"], stats["write_submits"]),
                    (0, 2, 2),
                )
                self.assertGreaterEqual(stats["digest_checks"], 5)
                if rank == 0:
                    self.assertEqual(
                        (stats["released_writes"], stats["skipped_transfers"]), (2, 0)
                    )
                    pools = ["MLATokenToKVPoolHost", "DSAIndexerPoolHost", "object"]
                else:
                    self.assertEqual(
                        (stats["released_writes"], stats["skipped_transfers"]), (0, 4)
                    )
                    pools = ["object"]
                self.assertEqual(value["d2h_pools"], [pools, pools])
                self.assertTrue(
                    value["violation"].startswith("raised: SHARED-HOST-KV torn read"),
                    value["violation"],
                )

    def test_reader_filter_holds_on_the_real_transfer_builder(self):
        values = _assert_all_ok(self, _scenario("real_transfers"))
        for rank, value in values.items():
            with self.subTest(rank=rank):
                self.assertEqual(value["acks"], 1)
                if rank == 0:
                    self.assertEqual(value["submitted"], [value["built"]])
                    self.assertEqual(value["skipped"], 0)
                else:
                    self.assertEqual(value["submitted"], [["state"]])
                    self.assertEqual(value["skipped"], 2)
                self.assertEqual(value["built"], ["kv", "indexer", "state"])

    def test_write_ack_counts_what_each_rank_copied(self):
        """A reader's write ack counts only the per-rank state transfer it
        submitted, not the KV and index-K rank 0 copied for it. Rank 0's
        counts are those of a flag-off controller for the same op."""
        values = _assert_all_ok(self, _scenario("real_transfers"))
        for rank, value in values.items():
            with self.subTest(rank=rank):
                size = value["size_per_token"]
                full = (
                    2 * PAGE * (size["kv"] + size["indexer"]) + size["state"],
                    {"kv": 2 * PAGE, "indexer": 2 * PAGE, "mamba": 1},
                    2 * PAGE,
                )
                self.assertEqual(value["flag_off_counts"], full)
                self.assertEqual(value["flag_off_submitted"], [value["built"]])
                if rank == 0:
                    self.assertEqual(value["counts"], full)
                else:
                    self.assertEqual(
                        value["counts"],
                        (size["state"], {"kv": 0, "mamba": 1}, 2 * PAGE),
                    )

    def test_reader_copies_and_counts_a_draft_sidecar(self):
        """A DRAFT sidecar rides the KV slots on a per-rank pool. A reader
        still submits its transfer, and its write ack counts the DRAFT bytes
        over those slots (with the state transfer), while it leaves out the
        KV and the index-K sidecar that rank 0 copies. Rank 0 submits and
        counts what a flag-off controller does for the same op. Sidecars stay
        out of the per-pool token counts on every rank."""
        values = _assert_all_ok(self, _scenario("real_transfers"))
        for rank, value in values.items():
            with self.subTest(rank=rank):
                size = value["size_per_token"]
                self.assertNotEqual(size["draft"], size["state"])
                self.assertEqual(
                    value["draft_built"], ["kv", "indexer", "state", "draft"]
                )
                full = (
                    2 * PAGE * (size["kv"] + size["indexer"] + size["draft"])
                    + size["state"],
                    {"kv": 2 * PAGE, "mamba": 1},
                    2 * PAGE,
                )
                self.assertEqual(value["draft_flag_off_counts"], full)
                self.assertEqual(
                    value["draft_flag_off_submitted"], [value["draft_built"]]
                )
                if rank == 0:
                    self.assertEqual(value["draft_submitted"], value["draft_built"])
                    self.assertEqual(value["draft_counts"], full)
                else:
                    self.assertEqual(value["draft_submitted"], ["state", "draft"])
                    self.assertEqual(
                        value["draft_counts"],
                        (
                            2 * PAGE * size["draft"] + size["state"],
                            {"kv": 0, "mamba": 1},
                            2 * PAGE,
                        ),
                    )


@_LINUX_ONLY
class TestBudgetAndConditions(unittest.TestCase):
    def test_shared_pools_report_nothing_and_the_owner_charges_once(self):
        shared = object.__new__(shk.SharedHostKVTensorAllocator)
        avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 100 * GiB
        with (
            mock.patch(
                "sglang.srt.mem_cache.host_memory.available_host_memory_bytes",
                return_value=avail,
            ),
            mock.patch.object(base, "ranks_per_host", return_value=4),
        ):
            self.assertEqual(
                tuple(base.host_memory_preflight([60 * GiB], shared, "cpu")), (0, 0)
            )
            self.assertEqual(shk.owner_budget_check(60 * GiB), 100 * GiB)  # not 25 GiB
            with self.assertRaisesRegex(
                shk.SharedHostKVError, "Not enough host memory"
            ):
                shk.owner_budget_check(101 * GiB)

    def test_owner_charge_includes_every_ranks_page_tables(self):
        # 8 B per base page per rank that maps the whole buffer.
        self.assertEqual(
            shk.shared_page_table_bytes(64 * GiB, 4),
            4 * (64 * GiB // mmap.PAGESIZE) * 8,
        )
        allocator = object.__new__(shk.SharedHostKVTensorAllocator)
        allocator.group = _FakeGroup(0)
        page_tables = shk.shared_page_table_bytes(64 * GiB, WORLD)
        avail = base.HICACHE_HOST_MEMORY_RESERVE_BYTES + 64 * GiB + page_tables
        charges = []
        real_budget_check = shk.owner_budget_check

        def recording_budget_check(nbytes):
            available = real_budget_check(nbytes)
            charges.append((nbytes, available))
            return available

        with (
            mock.patch(
                "sglang.srt.mem_cache.host_memory.available_host_memory_bytes",
                return_value=avail,
            ),
            mock.patch.object(
                shk, "owner_budget_check", side_effect=recording_budget_check
            ),
        ):
            allocator._budget_check(64 * GiB)
            # Exactly the buffer and its page tables fit.
            self.assertEqual(
                charges, [(64 * GiB + page_tables, 64 * GiB + page_tables)]
            )
            with self.assertRaisesRegex(
                shk.SharedHostKVError, "Not enough host memory"
            ):
                allocator._budget_check(64 * GiB + mmap.PAGESIZE)

    def test_allocation_log_reports_the_shared_buffer(self):
        shared = SimpleNamespace(
            allocator=object.__new__(shk.SharedHostKVTensorAllocator),
            get_mapping_lengths=lambda: [3 * GiB, GiB],
        )
        self.assertEqual(
            shk.host_pool_log_size(shared, 0), (4 * GiB, shk.SHARED_POOL_LOG_NOTE)
        )
        private = SimpleNamespace(
            allocator=common.HostTensorAllocator(),
            get_mapping_lengths=lambda: [3 * GiB],
        )
        self.assertEqual(shk.host_pool_log_size(private, 5 * GiB), (5 * GiB, ""))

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
            nnodes=1,
            dcp_size=1,
            attn_cp_size=1,
            attn_dp_size=1,
            hicache_write_policy="write_through",
            enable_kv_cache_sharding=False,
            device="cuda",
            hicache_host_memory_mode="cache",
            disaggregation_mode="prefill",
            hicache_host_memory_fraction=None,  # resolved so by --hicache-ratio/--hicache-size
        )
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(False):
            shk.validate_shared_host_kv_server_args(
                SimpleNamespace()
            )  # flag off: no-op
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(True):
            shk.validate_shared_host_kv_server_args(good)
            shk.validate_shared_host_kv_server_args(
                SimpleNamespace(**{**vars(good), "disaggregation_mode": "null"})
            )
            for field, value, needle in (
                ("pp_size", 2, "--pp-size"),
                ("tp_size", 1, "--tp-size"),
                ("nnodes", 2, "--nnodes is 2; the TP ranks must share one host"),
                ("dcp_size", 2, "--dcp-size is 2"),
                ("attn_cp_size", 2, "--attn-cp-size is 2"),
                ("attn_dp_size", 2, "--attn-dp-size is 2; attention DP"),
                ("hicache_write_policy", "write_back", "write-policy"),
                ("enable_hierarchical_cache", False, "hierarchical"),
                ("enable_kv_cache_sharding", True, "sharding"),
                (
                    "disaggregation_mode",
                    "decode",
                    "'decode'; the flag is for a prefill or non-disaggregated "
                    "server only",
                ),
                (
                    "enable_pd_role_switch",
                    True,
                    "--enable-pd-role-switch is set; the server may switch to "
                    "decode at run time",
                ),
                (
                    "hicache_host_memory_fraction",
                    0.8,
                    "auto-sizing is on .* pass --hicache-ratio or --hicache-size",
                ),
            ):
                bad = SimpleNamespace(**{**vars(good), field: value})
                with self.subTest(field=field):
                    with self.assertRaisesRegex(ValueError, needle):
                        shk.validate_shared_host_kv_server_args(bad)
            with envs.SGLANG_HUGEPAGE_SIZE.override("2MB"):
                with self.assertRaisesRegex(ValueError, "HUGEPAGE"):
                    shk.validate_shared_host_kv_server_args(good)
            # The model's attention, when the config is known at this point.
            for is_mla in (True, None):
                shk.validate_shared_host_kv_server_args(
                    good, is_mla_model=lambda: is_mla
                )
            with self.assertRaisesRegex(ValueError, "does not use MLA attention"):
                shk.validate_shared_host_kv_server_args(
                    good, is_mla_model=lambda: False
                )
            for backend in (None, "file"):
                shk.validate_shared_host_kv_server_args(
                    SimpleNamespace(
                        **{**vars(good), "hicache_storage_backend": backend}
                    )
                )
            for backend in ("hf3fs", "mooncake", "nixl", "fast_file"):
                with self.subTest(backend=backend):
                    with self.assertRaisesRegex(
                        ValueError,
                        f"--hicache-storage-backend is '{backend}'; "
                        "only the 'file' backend",
                    ):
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
            pp_size=1, attn_cp_size=1, attn_dp_size=1, attn_tp_size=4, dcp_enabled=False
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
            ({"parallel": {"attn_dp_size": 2, "attn_tp_size": 2}}, "attention DP"),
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
        with self.assertRaisesRegex(
            ValueError,
            "this HiCache stack type does not wire the shared host buffer .*"
            "anchor host pool: MLATokenToKVPoolHost",
        ):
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
                    with self.assertRaisesRegex(
                        ValueError,
                        f"the storage backend is '{backend}'; only the 'file' backend",
                    ) as caught:
                        cc.attach_storage_backend(storage_backend=backend)
                    # The admin API attaches here too: no CLI argument names.
                    self.assertNotIn("--hicache-storage-backend", str(caught.exception))
            # A run-time attach: the controller now carries its shared state.
            cc.shared_host_kv = _local_state(writer=True)
            with self.assertRaisesRegex(
                ValueError, "SGLANG_HICACHE_SHARED_HOST_KV=1 cannot attach"
            ):
                cc.attach_storage_backend(storage_backend="hf3fs")
            shk.check_shared_host_kv_storage_backend("file")  # allowed

    def test_storage_backend_check_is_off_without_the_flag(self):
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(False):
            shk.check_shared_host_kv_storage_backend("mooncake")
        self.assertIsNone(shk.shared_host_kv_storage_problem(None))
        self.assertIsNone(shk.shared_host_kv_storage_problem("file"))
        self.assertEqual(
            shk.shared_host_kv_storage_problem("hf3fs"),
            "the storage backend is 'hf3fs'; only the 'file' backend is verified "
            "with a shared host buffer",
        )

    def test_run_time_write_policy_change_is_refused(self):
        """The admin storage-backend API may not leave write_through, neither
        on a new attach nor on a same-backend policy update."""
        from sglang.srt.mem_cache.unified_cache.storage_attachment import (
            StorageAttachment,
        )

        def cache(state, enable_storage):
            controller = SimpleNamespace(
                shared_host_kv=state,
                storage_backend_type="file",
                write_policy="write_through",
            )
            return SimpleNamespace(
                cache_controller=controller,
                host_memory_mode="cache",
                is_write_back=False,
                enable_storage=enable_storage,
                token_to_kv_pool_allocator=None,
                write_through_threshold=1,
                prefetch_stop_policy="best_effort",
            )

        state = _local_state(writer=True)
        for enable_storage in (True, False):  # policy update / new attach
            for policy in ("write_back", "write_through_selective"):
                with self.subTest(enable_storage=enable_storage, policy=policy):
                    c = cache(state, enable_storage)
                    ok, message = StorageAttachment(c).attach(
                        storage_backend="file", hicache_write_policy=policy
                    )
                    self.assertFalse(ok)
                    self.assertIn(
                        "SGLANG_HICACHE_SHARED_HOST_KV=1 cannot switch", message
                    )
                    self.assertIn(f"{policy!r}, not 'write_through'", message)
                    self.assertFalse(c.is_write_back)
                    self.assertEqual(c.cache_controller.write_policy, "write_through")
                    self.assertEqual(c.write_through_threshold, 1)
        for policy in (None, "write_through"):
            c = cache(state, True)
            ok, message = StorageAttachment(c).attach(
                storage_backend="file", hicache_write_policy=policy
            )
            self.assertTrue(ok, message)
            self.assertIn("policies updated", message)
        # Without shared state the policy update is unchanged.
        c = cache(None, True)
        ok, message = StorageAttachment(c).attach(
            storage_backend="file", hicache_write_policy="write_back"
        )
        self.assertTrue(ok, message)
        self.assertTrue(c.is_write_back)
        self.assertIsNone(
            shk.shared_host_kv_write_policy_problem(
                SimpleNamespace(shared_host_kv=state), "write_through"
            )
        )


@_LINUX_ONLY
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

    def test_populate_falls_back_only_when_unsupported(self):
        class Failing(mmap.mmap):
            code = errno.EINVAL

            def madvise(self, *args):
                raise OSError(self.code, os.strerror(self.code))

        mm = Failing(-1, 4 * mmap.PAGESIZE)
        self.assertFalse(shk._populate_write(mm))  # EINVAL: kernel < 5.14
        for code in (errno.ENOMEM, errno.EFAULT, errno.EINTR):
            with self.subTest(errno=errno.errorcode[code]):
                Failing.code = code
                with self.assertRaisesRegex(
                    shk.SharedHostKVError, f"errno {code} \\({errno.errorcode[code]}"
                ):
                    shk.prefault_ranges(mm, [(0, mmap.PAGESIZE)])
                with self.assertRaises(shk.SharedHostKVError):
                    shk._populate(-1, mm, len(mm))
        Failing.code = errno.EINVAL
        mm = Failing(-1, 4 * mmap.PAGESIZE)
        populated = shk._populate(-1, mm, len(mm))  # MAP_POPULATE fallback
        self.assertIsNot(populated, mm)
        self.assertTrue(mm.closed)

    def test_prefault_falls_back_to_writing_zeros(self):
        class NoPopulate(mmap.mmap):
            def madvise(self, *args):
                raise OSError(22, "Invalid argument")

        mm, pages = self._own_chunk_pages(NoPopulate)
        self.assertEqual(mm[CHUNK : CHUNK + 16], bytes(16))
        if pages is not None:
            self.assertEqual(sum(pages.values()), 2 * CHUNK_PAGES)


@_LINUX_ONLY
class TestPlacementAcrossRanks(unittest.TestCase):
    """Each rank prefers its 'GPU node' through its task memory policy (ranks
    0/1 the first test node, 2/3 the second), standing in for the numactl CPU
    binding without leaving the cores the test runs on. On a one-node host
    only the per-node counts are not checked; the page totals, the barrier,
    the logs and the placement agreement are."""

    def _values(self, key):
        return _assert_all_ok(self, _scenario(key))

    @staticmethod
    def _exact(values):
        """Per-node counts are deterministic: two test nodes, every rank's
        preference took and both nodes have room (else the kernel may place
        pages elsewhere)."""
        return values[0]["nodes"] is not None and all(
            v["policy_applied"] and v["roomy"] for v in values.values()
        )

    def _expect_split(self, values):
        if self._exact(values):
            a, b = values[0]["nodes"]
            self.assertEqual(
                values[0]["final"], {a: 16 * CHUNK_PAGES, b: 16 * CHUNK_PAGES}
            )
        else:
            self.assertEqual(sum(values[0]["final"].values()), 32 * CHUNK_PAGES)

    def test_ranks_placement_first_touches_own_chunks_on_own_node(self):
        values = self._values("placement_ranks")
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
            a, b = values[0]["nodes"]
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
        placements = {v["placement"] for v in values.values()}
        self.assertEqual(len(placements), 1, placements)
        if values[0]["nodes"] is None:
            # One node: nothing to interleave over; every rank falls back.
            self.assertEqual(placements, {"ranks"})
            self.assertTrue(values[0]["numa"].startswith("skipped"), values[0]["numa"])
            return
        a, b = values[0]["nodes"]
        if placements == {"ranks"}:
            # A refusal is legitimate only where this process cannot mbind either.
            probe = mmap.mmap(-1, 64 * mmap.PAGESIZE)
            applied, note = shk.interleave_mapping(probe, len(probe), [a, b])
            self.assertFalse(
                applied,
                f"mbind works here, but the group fell back: {values[0]['numa']}",
            )
            self.skipTest(f"mbind not permitted here: {note}")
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


# Real config.json files, so resolution runs past the dummy-model early return
# and reaches handle_hicache (test/registered/unit/server_args/test_attn_dp_size.py,
# test_resolution_is_reproducible.py): an MLA model, and one that is not.
_MLA_MINI_CONFIG = {
    "architectures": ["DeepseekV3ForCausalLM"],
    "model_type": "deepseek_v3",
    "hidden_size": 16,
    "intermediate_size": 32,
    "moe_intermediate_size": 32,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_hidden_layers": 2,
    "n_routed_experts": 8,
    "n_shared_experts": 1,
    "num_experts_per_tok": 2,
    "first_k_dense_replace": 1,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
    "kv_lora_rank": 8,
    "q_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "qk_rope_head_dim": 8,
    "v_head_dim": 8,
    "topk_method": "greedy",
    "scoring_func": "softmax",
}
_MHA_MINI_CONFIG = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 8,
    "num_key_value_heads": 8,
    "num_hidden_layers": 2,
    "vocab_size": 128,
    "max_position_embeddings": 2048,
}


class TestServerArgResolution(unittest.TestCase):
    """The start-up conditions through the real ServerArgs resolution pipeline:
    the auto-sizing check relies on handle_hicache_ratio_default having
    resolved --hicache-host-memory-fraction to None before handle_hicache."""

    def setUp(self):
        import json
        import shutil
        import tempfile

        self.paths = {}
        for name, config in (("mla", _MLA_MINI_CONFIG), ("mha", _MHA_MINI_CONFIG)):
            path = tempfile.mkdtemp(prefix=f"shared_host_kv_args_{name}_")
            self.addCleanup(shutil.rmtree, path, ignore_errors=True)
            with open(os.path.join(path, "config.json"), "w") as handle:
                json.dump(config, handle)
            self.paths[name] = path

    def resolve(self, flag, model="mla", **fields):
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(
            model_path=self.paths[model],
            device="cuda",
            random_seed=42,
            tp_size=4,
            enable_hierarchical_cache=True,
            **fields,
        )
        with envs.SGLANG_HICACHE_SHARED_HOST_KV.override(flag):
            server_args.resolve_once()
        return server_args

    def test_explicit_size_passes_and_auto_sizing_is_refused(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view

        for fields in ({"hicache_ratio": 3.0}, {"hicache_size": 64}):
            with self.subTest(**fields):
                view = resolving_view(self.resolve(True, **fields))
                self.assertIsNone(view.hicache_host_memory_fraction)
                self.assertEqual(view.hicache_write_policy, "write_through")
        with self.assertRaisesRegex(ValueError, "auto-sizing is on"):
            self.resolve(True)
        # The flag off keeps auto-sizing.
        view = resolving_view(self.resolve(False))
        self.assertIsNotNone(view.hicache_host_memory_fraction)

    def test_attention_dp_is_refused(self):
        with self.assertRaisesRegex(ValueError, "--attn-dp-size is 2; attention DP"):
            self.resolve(True, hicache_ratio=3.0, attn_dp_size=2)
        self.resolve(False, hicache_ratio=3.0, attn_dp_size=2)

    def test_non_mla_model_and_multi_node_are_refused(self):
        with self.assertRaisesRegex(ValueError, "does not use MLA attention"):
            self.resolve(True, model="mha", hicache_ratio=3.0)
        with self.assertRaisesRegex(ValueError, "--nnodes is 2"):
            self.resolve(True, hicache_ratio=3.0, nnodes=2)
        # The flag off resolves both as before.
        self.resolve(False, model="mha", hicache_ratio=3.0)
        self.resolve(False, hicache_ratio=3.0, nnodes=2)

    def test_pd_role_switch_is_refused(self):
        """A prefill server with --enable-pd-role-switch may become a decode
        server at run time, whatever its retraction backup backend."""
        prefill = {"hicache_ratio": 3.0, "disaggregation_mode": "prefill"}
        self.resolve(True, **prefill)
        for backup in (None, "cpu_tensor", "host_pool"):
            fields = {**prefill, "enable_pd_role_switch": True}
            if backup is not None:
                fields["disaggregation_decode_retraction_backup"] = backup
            with self.subTest(backup=backup):
                with self.assertRaisesRegex(
                    ValueError, "--enable-pd-role-switch is set"
                ):
                    self.resolve(True, **fields)
                if backup == "host_pool":
                    # Refused on a prefill server without the flag as well.
                    with self.assertRaisesRegex(
                        ValueError, "host_pool is only supported on a PD decode"
                    ):
                        self.resolve(False, **fields)
                else:
                    # The flag off resolves it as before.
                    self.resolve(False, **fields)


if __name__ == "__main__":
    unittest.main()
