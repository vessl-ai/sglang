"""SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY / _ORDER / _STATE_OVERLAP: several
L3 prefetch operations read at once per rank.

The stepped IO agrees every rank's progress in one MIN collective per step and
dispatches operations from rank-agreed values only. These tests run simulated
ranks as threads of one process with a recorded MIN collective, and check:
- the default (1, fifo) runs the serial worker with its per-batch ack protocol,
- K > 1 completes every operation with host pool bytes identical to K = 1,
  with at most K and at least 2 transfers at once,
- ranks with different arrival timing and skewed clocks issue the same
  collectives, publish the same acks and read in the same order; "edf" picks
  the earliest deadline from the rank-agreed (MIN) submit times, compared as
  wall clock when the ranks' monotonic clocks differ,
- with a queue much deeper than K each step has rows only for the
  dispatched operations and the next queued ones (2K keyed rows at most),
- an operation every rank has seen cut needs no IO slot; one only some ranks
  saw cut takes a slot, completes with the MIN tokens and frees the slot,
- a stop (detach, reset()) with operations in flight completes every
  operation on every rank and the threads restart; an exception escaping a
  transfer ends the IO worker and dead_storage_workers() names it, and a stop
  after that, with operations nothing will run, reports the failure promptly,
- the file backend's reader processes: K helpers read at the same time, a
  killed helper sends reads back to the in-process path, and once one helper
  fails every helper is closed (also one given back at that moment),
- the staging cap is the scheduler's and the stepped IO allocates nothing,
- the hybrid sidecar ack is MIN-reduced per pool; PP ticket operations,
  an agreed miss among them, are published to their PP state; in stepped
  mode a window tail the sidecar read trims is released by the sync thread
  before the agreed completion, in the same order on every rank; with the
  state overlap the state read runs beside the KV reads on a fixed set of
  reader threads, is dropped when the KV falls short (also when the operation is cut
  during the read, whose completion ack then waits for the read), and a host
  layout compaction during it does not hang,
- reads at once lease the host layout per storage batch, so a compaction
  waits for one batch; the serial path, and the stepped IO with one slot
  ("edf"), keep one lease per operation,
- with reads at once only reads whose host writes go by physical address
  (zero-copy, a backend without host_writes_lease_per_page) hold that lease;
  the file backend writes each page under its own lease, so a compaction
  runs during its batches,
- the file backend reading into a real shared host layout (KV growing up,
  SWA down) through the reader process and in process, with compactions
  between and inside its batches that move pages already written: every
  page holds its file's bytes at its logical index, other pages are
  untouched, and a shared layout gets no linear view,
- ranks with different IO settings (a serial and a stepped rank among
  them) fail at the sync thread's first collective, the settings agreement,
  before any other collective, instead of pairing different collectives;
  the agreement waits for the first operation (also one without pages,
  which gives the serial mode only a completion ack), so a stop with no
  work enters no collective (also when the peers' threads never started);
  ranks that dispatch differently all the same fail at the same step instead
  of waiting forever,
- IO concurrency above 1 or the state overlap (also at concurrency 1)
  refuses to start with a backend that does not declare
  supports_concurrent_reads,
- two processes with the real gloo collective issue the same steps.

No GPU. The reader-process tests need Linux (memfd_create).
"""

import os
import random
import shutil
import signal
import sys
import tempfile
import threading
import time
import traceback
import unittest
from contextlib import nullcontext
from queue import Empty, Queue
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers import cache_controller
from sglang.srt.managers.cache_controller import HiCacheController, PrefetchOperation
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorage,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
    PPPrefetchState,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    PrefetchOperation as HybridPrefetchOperation,
)
from sglang.srt.mem_cache.kv.memory.host_backing import (
    _SharedPageEnvelopeHostBacking,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=150, suite="base-a-test-cpu")

LINUX = sys.platform.startswith("linux") and hasattr(os, "memfd_create")
PS = 4  # tokens per page
LAYERS, DIM = 3, 8
NUM_PAGES = 40
BATCH = 2  # STORAGE_BATCH_SIZE in these tests: several acks per operation
# Page ranges [start, end) of the operations; page MISSING has no file, so
# its operation completes only the pages before it.
SPANS = [(0, 6), (6, 9), (9, 10), (10, 18), (18, 20), (20, 29), (29, 30), (30, 40)]
MISSING = 25


def _env(concurrency=1, order="fifo", overlap=False, **extra):
    env = {
        "SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY": str(concurrency),
        "SGLANG_HICACHE_PREFETCH_IO_ORDER": order,
        "SGLANG_HICACHE_PREFETCH_STATE_OVERLAP": "1" if overlap else "0",
        "SGLANG_HICACHE_FILE_READ_PROCESS": "0",
        "SGLANG_HICACHE_FILE_READ_WORKERS": "0",
        "SGLANG_HICACHE_FILE_READ_LOG": "0",
    }
    env.update(extra)
    return patch.dict(os.environ, env)


def _config() -> HiCacheStorageConfig:
    return HiCacheStorageConfig(
        tp_rank=0,
        tp_size=1,
        pp_rank=0,
        pp_size=1,
        attn_cp_rank=0,
        attn_cp_size=1,
        is_mla_model=True,
        enable_storage_metrics=False,
        is_page_first_layout=True,
        model_name="m",
        extra_config=None,
    )


class _PageFirstPool:
    page_size = PS

    def __init__(self, pages=NUM_PAGES):
        self.size = pages * PS
        self.buf = torch.zeros((self.size, LAYERS, DIM), dtype=torch.bfloat16)

    def get_data_page(self, index, flat=True):
        page = self.buf[index : index + PS]
        return page.flatten() if flat else page

    def get_dummy_flat_data_page(self):
        return torch.zeros(PS * LAYERS * DIM, dtype=torch.bfloat16)

    def set_from_flat_data_page(self, index, data_page):
        self.buf[index : index + PS] = data_page.reshape(PS, LAYERS, DIM)


def _page(seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(PS * LAYERS * DIM, generator=g).to(torch.bfloat16)


def _slots(start, end):
    # Reverse slot order, so a key-to-slot mix-up shows.
    pages = NUM_PAGES - 1 - torch.arange(start, end)
    return (pages[:, None] * PS + torch.arange(PS)).reshape(-1)


class _MinGroup:
    """MIN all-reduce between simulated ranks, one thread each. Every call's
    reduced values are recorded per rank; tensors of different shapes fail
    the call on every rank."""

    def __init__(self, ranks):
        self.barrier = threading.Barrier(ranks, timeout=30)
        self.slots = [None] * ranks
        self.calls = [[] for _ in range(ranks)]

    def all_reduce(self, rank, tensor):
        self.slots[rank] = tensor.clone()
        self.barrier.wait()
        try:
            shapes = {tuple(t.shape) for t in self.slots}
            if len(shapes) != 1:
                raise AssertionError(f"collective shapes differ: {shapes}")
            result = torch.stack(self.slots).min(dim=0).values
        finally:
            self.barrier.wait()
        tensor.copy_(result)
        self.calls[rank].append(tensor.tolist())


def _controller(rank, group, backend, cls=HiCacheController):
    """A controller with the state its prefetch IO and sync threads read."""
    cc = cls.__new__(cls)
    cc.page_size = PS
    cc.storage_stop_event = threading.Event()
    cc.prefetch_thread = cc.prefetch_io_aux_thread = None
    cc.prefetch_sync_thread = cc.backup_thread = None
    cc._storage_worker_failures = {}
    for name in (
        "prefetch_queue",
        "prefetch_buffer",
        "prefetch_sync_queue",
        "prefetch_hit_queue",
        "ack_prefetch_queue",
        "backup_queue",
        "ack_backup_queue",
        "host_mem_release_queue",
    ):
        setattr(cc, name, Queue())
    cc.prefetch_hits_sync_groups = []
    cc.prefetch_completion_sync_groups = [group]
    cc._all_reduce = lambda tensor, op, groups: group.all_reduce(rank, tensor)
    cc.storage_backend = backend
    cc.storage_host_pool = _PageFirstPool()
    cc.page_get_func = cc._generic_page_get
    return cc


class _RecordingQueue(Queue):
    """The dispatch queue, recording which operations the sync thread
    dispatched in which order."""

    def __init__(self):
        super().__init__()
        self.record = []

    def put(self, item, *args, **kwargs):
        if item is not None:
            self.record.append(item.request_id)
        super().put(item, *args, **kwargs)


def _start(cc, force_stepped=False):
    """Start the prefetch IO and sync threads. force_stepped runs the stepped
    IO also with concurrency 1 and order "fifo" (a test-only override: those
    knobs select the serial worker), so one slot can be held at will."""
    cc._read_prefetch_io_knobs()
    cc._prefetch_dispatch_queue = _RecordingQueue()
    if force_stepped:
        cc._prefetch_io_stepped = lambda: True
    cc.prefetch_io_aux_thread = threading.Thread(
        target=cc.prefetch_io_aux_func, daemon=True
    )
    cc.prefetch_io_aux_thread.start()
    cc.prefetch_sync_thread = threading.Thread(
        target=cc.prefetch_sync_thread_func, daemon=True
    )
    cc.prefetch_sync_thread.start()


def _stop(cc):
    cc.storage_stop_event.set()
    cc.prefetch_buffer.put(None)
    cc.prefetch_sync_queue.put(None)
    for thread in (cc.prefetch_io_aux_thread, cc.prefetch_sync_thread):
        thread.join(timeout=30)
        assert not thread.is_alive(), thread


def _wait_steps(group, steps, timeout=30):
    """Wait until every simulated rank has issued `steps` more collectives
    (sync steps), however slow the host is."""
    targets = [len(calls) + steps for calls in group.calls]
    deadline = time.monotonic() + timeout
    while any(len(calls) < t for calls, t in zip(group.calls, targets)):
        assert time.monotonic() < deadline, "the sync steps stalled"
        time.sleep(0.001)


def _acks_until_complete(cc, count, timeout=60):
    acks, done = [], 0
    while done < count:
        ack = cc.ack_prefetch_queue.get(timeout=timeout)
        acks.append(ack)
        done += bool(ack.completed_req)
    return acks


def _summary(acks):
    return [(a.rid, a.completed_tokens, a.pool_hits, a.completed_req) for a in acks]


def _operations(keys, spans=SPANS):
    ops = []
    for i, (start, end) in enumerate(spans):
        op = PrefetchOperation(f"r{i}", list(range((end - start) * PS)))
        op.hash_value = keys[start:end]
        op.host_indices = _slots(start, end)
        ops.append(op)
    return ops


def _final_tokens(acks):
    final = {}
    for ack in acks:
        if ack.completed_tokens is not None:
            final[ack.rid] = ack.completed_tokens
    return final


def _track_transfers(cc, delay, meet=0):
    """Count concurrent _page_transfer calls and record their start order.
    With meet, the first `meet` reading transfers wait for each other at a
    barrier, so at least that many run at once (or the barrier times out)."""
    state = {"now": 0, "max": 0, "order": [], "gated": 0}
    lock = threading.Lock()
    inner = cc._page_transfer
    barrier = threading.Barrier(meet, timeout=30) if meet else None

    def page_transfer(operation):
        with lock:
            state["now"] += 1
            state["max"] = max(state["max"], state["now"])
            state["order"].append(operation.request_id)
            gated = not operation.is_terminated() and state["gated"] < meet
            state["gated"] += gated
        try:
            if gated:
                barrier.wait()
            time.sleep(delay())
            return inner(operation)
        finally:
            with lock:
                state["now"] -= 1

    cc._page_transfer = page_transfer
    return state


class _Store(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="hicache-pf-io-")
        cls.keys = [f"k{i:03d}" for i in range(NUM_PAGES)]
        writer = cls._backend()
        for i, key in enumerate(cls.keys):
            if i != MISSING:
                writer.set(key, _page(i))
        writer.close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    @classmethod
    def _backend(cls, **env) -> HiCacheFile:
        with _env(**env):
            return HiCacheFile(_config(), file_path=cls.dir)

    def _run(
        self, ranks, concurrency, order="fifo", jitter=0.0, feed_delay=0.0, meet=0
    ):
        """Run every operation on `ranks` simulated ranks; return per rank
        (acks, host pool, transfer stats) and the collective log."""
        group = _MinGroup(ranks)
        ccs, stats = [], []
        for rank in range(ranks):
            cc = _controller(rank, group, self._backend())
            rng = random.Random(rank)
            stats.append(
                _track_transfers(
                    cc, lambda rng=rng: jitter * (0.5 + rng.random()), meet=meet
                )
            )
            ccs.append(cc)
        with (
            _env(concurrency, order),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
        ):
            for cc in ccs:
                _start(cc)

            def feed(cc, rank):
                rng = random.Random(100 + rank)
                for op in _operations(self.keys):
                    time.sleep(rng.random() * feed_delay)
                    cc.prefetch_buffer.put(op)

            feeders = [
                threading.Thread(target=feed, args=(cc, r)) for r, cc in enumerate(ccs)
            ]
            for feeder in feeders:
                feeder.start()
            for feeder in feeders:
                feeder.join()
            acks = [_acks_until_complete(cc, len(SPANS)) for cc in ccs]
            for cc in ccs:
                _stop(cc)
                self.assertEqual(cc.dead_storage_workers(), [])
        for cc, stat in zip(ccs, stats):
            stat["dispatched"] = cc._prefetch_dispatch_queue.record
        return acks, [cc.storage_host_pool.buf for cc in ccs], stats, group.calls


class TestDefaultIsSerial(_Store):
    def test_default_knobs_run_the_serial_worker(self):
        with patch.dict(os.environ):
            for name in (
                "SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY",
                "SGLANG_HICACHE_PREFETCH_IO_ORDER",
                "SGLANG_HICACHE_PREFETCH_STATE_OVERLAP",
            ):
                os.environ.pop(name, None)
            cc = _controller(0, _MinGroup(1), None)
            cc._read_prefetch_io_knobs()
        self.assertEqual(
            (cc.prefetch_io_concurrency, cc.prefetch_io_order), (1, "fifo")
        )
        self.assertFalse(cc.prefetch_state_overlap)
        self.assertFalse(cc._prefetch_io_stepped())

    def test_serial_ack_protocol_is_unchanged(self):
        group = _MinGroup(1)
        cc = _controller(0, group, self._backend())
        cc._prefetch_sync_steps = Mock(side_effect=AssertionError("stepped"))
        cc._prefetch_io_pool_func = Mock(side_effect=AssertionError("stepped"))
        with (
            _env(1, "fifo"),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
        ):
            _start(cc)
            for op in _operations(self.keys):
                cc.prefetch_buffer.put(op)
            acks = _acks_until_complete(cc, len(SPANS))
            _stop(cc)
        expected = []
        for i, (start, end) in enumerate(SPANS):
            done = 0
            ok = True
            for b in range(start, end, BATCH):
                batch = range(b, min(b + BATCH, end))
                if ok:
                    if MISSING in batch:
                        done += MISSING - b
                        ok = False
                    else:
                        done += len(batch)
                expected.append((f"r{i}", done * PS, None, None))
            expected.append((f"r{i}", None, None, True))
        self.assertEqual(_summary(acks), expected)
        # The settings agreement before the first ack, then one MIN per
        # progress ack, as before.
        self.assertEqual(group.calls[0][0], [1, 0, 0, -1, 0, 0])
        self.assertEqual(
            len(group.calls[0]), 1 + sum(a[1] is not None for a in expected)
        )


class TestConcurrentReads(_Store):
    def test_k3_matches_k1_bytes_and_overlaps(self):
        acks1, bufs1, _, _ = self._run(1, concurrency=1)
        # The first two transfers on each rank wait for each other.
        acks3, bufs3, stats3, calls = self._run(2, concurrency=3, jitter=0.03, meet=2)
        for rank in range(2):
            self.assertTrue(torch.equal(bufs3[rank], bufs1[0]))
            self.assertEqual(_final_tokens(acks3[rank]), _final_tokens(acks1[0]))
            self.assertLessEqual(stats3[rank]["max"], 3)
            self.assertGreaterEqual(stats3[rank]["max"], 2)
        self.assertGreater(int(bufs1[0].ne(0).sum()), 0)
        self.assertEqual(_final_tokens(acks1[0])["r5"], (MISSING - 20) * PS)
        # Same acks and collectives on both ranks.
        self.assertEqual(_summary(acks3[0]), _summary(acks3[1]))
        self.assertEqual(calls[0], calls[1])
        # Per operation: progress never decreases, completion comes last.
        for rid in {a.rid for a in acks3[0]}:
            mine = [a for a in acks3[0] if a.rid == rid]
            tokens = [
                a.completed_tokens for a in mine if a.completed_tokens is not None
            ]
            self.assertEqual(tokens, sorted(tokens))
            self.assertTrue(mine[-1].completed_req)
            self.assertEqual(sum(bool(a.completed_req) for a in mine), 1)

    def test_staggered_arrivals_keep_ranks_identical(self):
        for order in ("fifo", "edf"):
            with self.subTest(order=order):
                acks, bufs, stats, calls = self._run(
                    2, concurrency=2, order=order, jitter=0.02, feed_delay=0.02
                )
                self.assertEqual(_summary(acks[0]), _summary(acks[1]))
                self.assertEqual(calls[0], calls[1])
                self.assertEqual(stats[0]["dispatched"], stats[1]["dispatched"])
                self.assertEqual(
                    sorted(stats[0]["dispatched"]), sorted(f"r{i}" for i in range(8))
                )
                self.assertTrue(torch.equal(bufs[0], bufs[1]))


class TestOrder(_Store):
    # (pages requested, rank 0 submit s, rank 1 submit s): rank 1's clock is
    # skewed so its local EDF order differs; the MIN-agreed one must win.
    PLAN = [(16, 100.000, 100.900), (2, 100.700, 100.750), (1, 100.950, 101.500)]

    def _order_run(self, order, concurrency=1, clock_base=None):
        """clock_base: per rank, where its monotonic clock stands at wall time
        0; the wall offset maps each rank's start_time back to the PLAN."""
        group = _MinGroup(2)
        ccs = []
        for rank in range(2):
            cc = _controller(rank, group, self._backend())
            cc.prefetch_wait_budget_fn = lambda pages: 1.0 + pages * 0.0625
            base = 0.0
            if clock_base is not None:
                base = clock_base[rank]
                cc._prefetch_wall_offset = lambda base=base: -base
            for i, (pages, *submit) in enumerate(self.PLAN):
                op = PrefetchOperation(f"o{i}", list(range(pages * PS)))
                op.hash_value = self.keys[:1]
                op.host_indices = _slots(0, 1)
                op.start_time = submit[rank] + base
                cc.prefetch_buffer.put(op)
            ccs.append(cc)
        with _env(concurrency, order):
            for cc in ccs:
                _start(cc)
                self.assertTrue(cc._prefetch_io_stepped())
            for cc in ccs:
                _acks_until_complete(cc, len(self.PLAN))
                _stop(cc)
        self.assertEqual(group.calls[0], group.calls[1])
        return [cc._prefetch_dispatch_queue.record for cc in ccs]

    @staticmethod
    def _edf(submits):
        keys = [
            (int(s * 1000) + int((1.0 + p * 0.0625) * 1000), i)
            for i, (p, s) in enumerate(submits)
        ]
        return [f"o{i}" for _, i in sorted(keys)]

    def test_edf_uses_agreed_submit_times(self):
        agreed = self._edf([(p, min(s0, s1)) for p, s0, s1 in self.PLAN])
        rank1_local = self._edf([(p, s1) for p, _, s1 in self.PLAN])
        self.assertNotEqual(agreed, rank1_local)
        self.assertNotEqual(agreed, ["o0", "o1", "o2"])
        orders = self._order_run("edf")
        self.assertEqual(orders, [agreed, agreed])

    def test_edf_compares_submit_times_as_wall_clock(self):
        """Rank 0's monotonic clock reads 5000 s more than rank 1's (its host
        booted earlier). The ranks agree the wall-clock submit times; a MIN
        of the monotonic values would always take rank 1's and give its local
        order."""
        agreed = self._edf([(p, min(s0, s1)) for p, s0, s1 in self.PLAN])
        rank1_local = self._edf([(p, s1) for p, _, s1 in self.PLAN])
        self.assertNotEqual(agreed, rank1_local)
        orders = self._order_run("edf", clock_base=(5000.0, 0.0))
        self.assertEqual(orders, [agreed, agreed])

    def test_stepped_fifo_keeps_arrival_order(self):
        # (1, "fifo") would be the serial worker, which has no dispatch queue.
        self.assertEqual(
            self._order_run("fifo", concurrency=2), [["o0", "o1", "o2"]] * 2
        )

    def test_unknown_order_is_rejected(self):
        cc = _controller(0, _MinGroup(1), None)
        for env in (dict(order="edf_drop"), dict(concurrency=0)):
            with self.subTest(**env), _env(**env), self.assertRaises(ValueError):
                cc._read_prefetch_io_knobs()


class TestDeepQueue(_Store):
    def test_step_rows_are_bounded_by_the_concurrency(self):
        """A queue much deeper than K (30 operations, K = 2, paced reads):
        each step has rows only for the dispatched operations and the next
        queued ones, 2K keyed rows at most (with "edf", plus one step with a
        row for each operation still without an order key), not one per
        queued operation. Operations every rank has seen cut, deep in the
        queue, complete once they move up; both ranks issue the same steps,
        acks and dispatch."""
        n, k, cut = 30, 2, {12, 20}
        for order in ("fifo", "edf"):
            with self.subTest(order=order):
                group = _MinGroup(2)
                ccs = []
                for rank in range(2):
                    cc = _controller(rank, group, self._backend())
                    _track_transfers(cc, lambda: 0.005)
                    for i in range(n):
                        op = PrefetchOperation(f"r{i}", list(range(PS)))
                        op.hash_value = self.keys[i : i + 1]
                        op.host_indices = _slots(i, i + 1)
                        if i in cut:
                            op.mark_terminate()
                        cc.prefetch_buffer.put(op)
                    ccs.append(cc)
                with _env(k, order):
                    for cc in ccs:
                        _start(cc)
                    acks = [_acks_until_complete(cc, n) for cc in ccs]
                    for cc in ccs:
                        _stop(cc)
                self.assertEqual(_summary(acks[0]), _summary(acks[1]))
                self.assertEqual(group.calls[0], group.calls[1])
                self.assertEqual(
                    ccs[0]._prefetch_dispatch_queue.record,
                    ccs[1]._prefetch_dispatch_queue.record,
                )
                completed = [a.rid for a in acks[0] if a.completed_req]
                self.assertEqual(sorted(completed), sorted(f"r{i}" for i in range(n)))
                self.assertEqual(
                    _final_tokens(acks[0]),
                    {f"r{i}": PS for i in range(n) if i not in cut and i != MISSING},
                )
                # After the settings agreement: rows per step (8 values each).
                rows = [(len(call) - 1) // 8 for call in group.calls[0][1:]]
                keyed = [r for r in rows if r <= 2 * k]
                if order == "edf":
                    self.assertEqual(sorted(set(rows) - set(keyed)), [n])
                    self.assertEqual(rows.count(n), 1)
                else:
                    self.assertEqual(rows, keyed)
                self.assertLessEqual(ccs[0].prefetch_io_depths()["io_sync_rows"], 2 * k)


class TestCutOperations(_Store):
    def test_agreed_cut_operation_needs_no_slot(self):
        """One slot (stepped IO forced) with r0 reading (gated): r1, cut on
        both ranks before it arrived, completes while r0 still holds the
        slot; r2 waits for it."""
        group = _MinGroup(2)
        gate = threading.Event()
        ccs = []
        for rank in range(2):
            cc = _controller(rank, group, self._backend())
            inner = cc._page_transfer

            def page_transfer(op, inner=inner):
                if op.request_id == "r0":
                    assert gate.wait(30)
                return inner(op)

            cc._page_transfer = page_transfer
            ops = _operations(self.keys, SPANS[:3])
            ops[1].mark_terminate()
            for op in ops:
                cc.prefetch_buffer.put(op)
            ccs.append(cc)
        with _env(1, "fifo"):
            for cc in ccs:
                _start(cc, force_stepped=True)
            first = []
            for cc in ccs:
                ack = cc.ack_prefetch_queue.get(timeout=30)
                while not ack.completed_req:
                    ack = cc.ack_prefetch_queue.get(timeout=30)
                first.append((ack.rid, ack.completed_tokens))
            gate.set()
            rest = [_acks_until_complete(cc, 2) for cc in ccs]
            for cc in ccs:
                _stop(cc)
        self.assertEqual(first, [("r1", None)] * 2)
        self.assertEqual([a.rid for a in rest[0] if a.completed_req], ["r0", "r2"])
        self.assertEqual(_summary(rest[0]), _summary(rest[1]))

    def test_cut_seen_by_one_rank_only_takes_a_slot_and_frees_it(self):
        """One slot (stepped IO forced), r0 reading (gated). Rank 0 sees r1 cut
        before it arrives; rank 1 cuts it only after reading it in full. The
        MIN of the cut flag is 0 while r1 waits, so r1 takes the slot after r0
        on both ranks (not slot-free as an agreed cut), the MIN of its tokens
        is rank 0's 0, and its agreed completion frees the slot for r2."""
        group = _MinGroup(2)
        gate = threading.Event()
        ccs = []
        for rank in range(2):
            cc = _controller(rank, group, self._backend())
            inner = cc._page_transfer

            def page_transfer(op, inner=inner, rank=rank):
                if op.request_id == "r0":
                    assert gate.wait(30)
                result = inner(op)
                if rank == 1 and op.request_id == "r1":
                    op.mark_terminate()
                return result

            cc._page_transfer = page_transfer
            ops = _operations(self.keys, SPANS[:3])
            if rank == 0:
                ops[1].mark_terminate()
            for op in ops:
                cc.prefetch_buffer.put(op)
            ccs.append(cc)
        with (
            _env(1, "fifo"),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
        ):
            for cc in ccs:
                _start(cc, force_stepped=True)
            # Several steps pass while r0 holds the slot: r1 does not finish.
            # (The settings agreement, the step that agrees the arrivals, then
            # steps with r1's row.)
            _wait_steps(group, 8)
            for cc in ccs:
                early = list(cc.ack_prefetch_queue.queue)
                self.assertFalse(any(a.completed_req for a in early), early)
            gate.set()
            acks = [_acks_until_complete(cc, 3) for cc in ccs]
            for cc in ccs:
                _stop(cc)
        self.assertEqual(_summary(acks[0]), _summary(acks[1]))
        self.assertEqual(group.calls[0], group.calls[1])
        self.assertEqual(
            [a.rid for a in acks[0] if a.completed_req], ["r0", "r1", "r2"]
        )
        self.assertEqual(
            ccs[0]._prefetch_dispatch_queue.record,
            ccs[1]._prefetch_dispatch_queue.record,
        )
        final = _final_tokens(acks[0])
        self.assertNotIn("r1", final)  # MIN is 0: no progress ack, as agreed
        self.assertEqual(final["r0"], 6 * PS)
        self.assertEqual(final["r2"], 1 * PS)


class TestStopAndFailure(_Store):
    def test_stop_with_operations_in_flight_then_restart(self):
        """The stop of a detach or reset() on both ranks while K operations
        are reading and more wait for a slot: every operation still gets one
        completion on every rank (reads after the stop read nothing), the
        threads exit, and the restarted threads serve new operations."""
        group = _MinGroup(2)
        gate = threading.Event()
        started = [threading.Semaphore(0) for _ in range(2)]
        ccs = []
        for rank in range(2):
            cc = _controller(rank, group, self._backend())
            inner = cc._page_transfer

            def page_transfer(op, inner=inner, started=started[rank]):
                started.release()
                assert gate.wait(30)
                return inner(op)

            cc._page_transfer = page_transfer
            ccs.append(cc)
        errors = []

        def stop(cc):
            try:
                cc._stop_storage_threads()
            except BaseException as exc:
                errors.append(exc)

        with (
            _env(2),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
            patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 30),
        ):
            for cc in ccs:
                _start(cc)
                for op in _operations(self.keys):
                    cc.prefetch_buffer.put(op)
            for sem in started:
                for _ in range(2):
                    self.assertTrue(sem.acquire(timeout=30))
            stoppers = [threading.Thread(target=stop, args=(cc,)) for cc in ccs]
            for stopper in stoppers:
                stopper.start()
            deadline = time.monotonic() + 30
            while not all(cc.storage_stop_event.is_set() for cc in ccs):
                self.assertLess(time.monotonic(), deadline)
                time.sleep(0.001)
            gate.set()
            for stopper in stoppers:
                stopper.join(timeout=60)
                self.assertFalse(stopper.is_alive())
            self.assertEqual(errors, [])
            acks = [list(cc.ack_prefetch_queue.queue) for cc in ccs]
            self.assertEqual(_summary(acks[0]), _summary(acks[1]))
            self.assertEqual(group.calls[0], group.calls[1])
            completed = [a.rid for a in acks[0] if a.completed_req]
            self.assertEqual(sorted(completed), sorted(f"r{i}" for i in range(8)))
            self.assertEqual(_final_tokens(acks[0]), {})
            for cc in ccs:
                self.assertEqual(cc.dead_storage_workers(), [])
                self.assertIsNone(cc.prefetch_sync_thread)

            # Restart, as reset() does after the stop.
            for cc in ccs:
                cc.ack_prefetch_queue.queue.clear()
                cc.storage_stop_event.clear()
                _start(cc)
                for op in _operations(self.keys):
                    cc.prefetch_buffer.put(op)
            acks = [_acks_until_complete(cc, len(SPANS)) for cc in ccs]
            for cc in ccs:
                _stop(cc)
        expected = {}
        for i, (start, end) in enumerate(SPANS):
            stop_page = MISSING if start <= MISSING < end else end
            expected[f"r{i}"] = (stop_page - start) * PS
        for rank in range(2):
            self.assertEqual(_final_tokens(acks[rank]), expected)
        self.assertEqual(_summary(acks[0]), _summary(acks[1]))

    def test_transfer_exception_ends_the_io_worker(self):
        """An exception escaping one operation's transfer while another reads
        ends the IO worker after the neighbour finishes, as in the serial
        path: dead_storage_workers() names it, and both operations' completion
        acks still go out (the peers' collectives stay paired)."""
        cc = _controller(0, _MinGroup(1), self._backend())
        neighbour_reading = threading.Event()
        inner = cc._page_transfer

        def page_transfer(op):
            if op.request_id == "r0":
                assert neighbour_reading.wait(30)
                raise RuntimeError("injected transfer failure")
            neighbour_reading.set()
            return inner(op)

        cc._page_transfer = page_transfer
        for op in _operations(self.keys, SPANS[:2]):
            cc.prefetch_buffer.put(op)
        with _env(2), patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            cc._read_prefetch_io_knobs()
            with self.assertLogs(cache_controller.logger, level="ERROR"):
                cc.prefetch_io_aux_thread = cc._start_storage_worker(
                    "hicache-prefetch-io", cc.prefetch_io_aux_func
                )
                cc.prefetch_sync_thread = cc._start_storage_worker(
                    "hicache-prefetch-sync", cc.prefetch_sync_thread_func
                )
                acks = _acks_until_complete(cc, 2, timeout=30)
                cc.prefetch_io_aux_thread.join(timeout=30)
            self.assertFalse(cc.prefetch_io_aux_thread.is_alive())
            self.assertEqual(cc.dead_storage_workers(), ["hicache-prefetch-io"])
            self.assertIn(
                "injected transfer failure",
                cc._storage_worker_failures["hicache-prefetch-io"],
            )
            self.assertEqual(
                sorted(a.rid for a in acks if a.completed_req), ["r0", "r1"]
            )
            self.assertEqual(_final_tokens(acks), {"r1": 3 * PS})
            # Everything dispatched is agreed complete, so the sync thread
            # still exits on the stop.
            cc.storage_stop_event.set()
            cc.prefetch_buffer.put(None)
            cc.prefetch_sync_thread.join(timeout=30)
            self.assertFalse(cc.prefetch_sync_thread.is_alive())

    def test_stop_after_the_io_worker_died_with_operations_left(self):
        """The IO worker dies on a transfer exception while operations still
        wait for a slot or sit dispatched to it. Nothing runs them, so they
        never complete; on the stop the sync thread exits all the same, as the
        serial loop does once its IO worker is gone, and _stop_storage_threads
        promptly reports the worker's failure instead of hitting its join
        bound (15 s here, so a regression fails instead of hanging)."""
        cc = _controller(0, _MinGroup(1), self._backend())
        inner = cc._page_transfer

        def page_transfer(op):
            if op.request_id == "r0":
                raise RuntimeError("injected transfer failure")
            return inner(op)

        cc._page_transfer = page_transfer
        for op in _operations(self.keys):
            cc.prefetch_buffer.put(op)
        with (
            _env(2),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
            patch.object(cache_controller, "STORAGE_STOP_JOIN_S", 15),
        ):
            cc._read_prefetch_io_knobs()
            with self.assertLogs(cache_controller.logger, level="ERROR"):
                cc.prefetch_io_aux_thread = cc._start_storage_worker(
                    "hicache-prefetch-io", cc.prefetch_io_aux_func
                )
                cc.prefetch_sync_thread = cc._start_storage_worker(
                    "hicache-prefetch-sync", cc.prefetch_sync_thread_func
                )
                cc.prefetch_io_aux_thread.join(timeout=30)
            self.assertFalse(cc.prefetch_io_aux_thread.is_alive())
            start = time.monotonic()
            with self.assertRaisesRegex(RuntimeError, "exited on an exception"):
                cc._stop_storage_threads()
            self.assertLess(time.monotonic() - start, 10)
        self.assertFalse(cc.prefetch_sync_thread.is_alive())
        self.assertIn(
            "injected transfer failure",
            cc._storage_worker_failures["hicache-prefetch-io"],
        )
        completed = [a.rid for a in cc.ack_prefetch_queue.queue if a.completed_req]
        # Some operations never completed: the IO worker took no more.
        self.assertLess(len(completed), len(SPANS))


class TestStagingCap(unittest.TestCase):
    def test_cap_is_the_schedulers_and_stepped_io_allocates_nothing(self):
        for concurrency in (1, 4):
            cc = _controller(
                0, _MinGroup(1), SimpleNamespace(supports_concurrent_reads=True)
            )
            cc.host_memory_mode = "cache"
            cc.prefetch_capacity_limit = 100
            cc.mem_pool_host = Mock()
            with _env(concurrency):
                cc._read_prefetch_io_knobs()
            cc.prefetch_tokens_occupied = 99
            self.assertFalse(cc.prefetch_rate_limited())
            cc.prefetch_tokens_occupied = 100
            self.assertTrue(cc.prefetch_rate_limited())
            # The stepped transfer of an operation touches no host allocator.
            cc._page_transfer_kv_batch = lambda op, hashes, *_: len(hashes)
            with _env(concurrency):
                _start(cc)
                op = PrefetchOperation("r", list(range(2 * PS)))
                op.hash_value = ["a", "b"]
                op.host_indices = torch.arange(2 * PS)
                cc.prefetch_buffer.put(op)
                _acks_until_complete(cc, 1)
                _stop(cc)
            self.assertEqual(cc.mem_pool_host.mock_calls, [])


@unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
class TestReaderProcesses(_Store):
    def _pool_backend(self, concurrency=2, **env):
        backend = self._backend(
            concurrency=concurrency,
            SGLANG_HICACHE_FILE_READ_PROCESS="1",
            SGLANG_HICACHE_FILE_READ_WORKERS="2",
            **env,
        )
        self.addCleanup(backend.close)
        return backend

    def test_one_helper_per_concurrent_call(self):
        from sglang.srt.mem_cache.storage.file.read_process import (
            FileReadProcessPool,
        )

        backend = self._pool_backend(4)
        self.assertIsInstance(backend._read_process, FileReadProcessPool)
        self.assertEqual(len(backend._read_process.processes), 4)
        overlap = self._pool_backend(4, SGLANG_HICACHE_PREFETCH_STATE_OVERLAP="1")
        self.assertEqual(len(overlap._read_process.processes), 8)

    def test_concurrent_reads_run_in_parallel_with_their_own_staging(self):
        """Two reads meet inside their copy-out (which runs under the helper's
        lock): impossible if they were serialized on one helper."""
        backend = self._pool_backend(2)
        process = backend._read_process
        met = threading.Barrier(2, timeout=10)
        pages = {}

        size = _page(0).numel() * _page(0).element_size()

        def read(name, keys):
            paths = [
                (os.path.join(self.dir, f"{backend._get_suffixed_key(k)}.bin"), size)
                for k in keys
            ]

            def consume(result):
                met.wait()
                pages[name] = [
                    result.staging[o : o + size].clone() for o in result.offsets
                ]

            process.read(paths, consume)

        threads = [
            threading.Thread(target=read, args=("a", self.keys[0:3])),
            threading.Thread(target=read, args=("b", self.keys[3:6])),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        self.assertFalse(met.broken)
        for name, base in (("a", 0), ("b", 3)):
            for i, data in enumerate(pages[name]):
                self.assertTrue(torch.equal(data.view(torch.bfloat16), _page(base + i)))

    def test_killed_helper_falls_back_in_process(self):
        _, bufs1, _, _ = self._run(1, concurrency=1)
        group = _MinGroup(1)
        backend = self._pool_backend(2)
        os.kill(backend._read_process.processes[1].pid, signal.SIGKILL)
        time.sleep(0.2)
        cc = _controller(0, group, backend)
        with _env(2), patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            _start(cc)
            for op in _operations(self.keys):
                cc.prefetch_buffer.put(op)
            _acks_until_complete(cc, len(SPANS))
            _stop(cc)
        self.assertTrue(backend._read_process.broken)
        self.assertFalse(backend._process_usable())
        self.assertTrue(torch.equal(cc.storage_host_pool.buf, bufs1[0]))

    def test_one_failing_helper_retires_every_helper(self):
        """K = 3: one helper fails (its request to the helper process
        raises) while the other two are blocked inside their copy-out. Once
        their reads return, every helper process has exited. In this tree's
        reader process a copy-out error goes to the caller and leaves the
        helper usable, so the failure is injected in the request."""
        backend = self._pool_backend(3)
        pool = backend._read_process
        pids = [process.pid for process in pool.processes]
        size = _page(0).numel() * _page(0).element_size()
        inside = threading.Barrier(3, timeout=10)
        release = threading.Event()

        def paths(keys):
            return [
                (os.path.join(self.dir, f"{backend._get_suffixed_key(k)}.bin"), size)
                for k in keys
            ]

        def blocked(result):
            inside.wait()
            assert release.wait(10)

        def failing_request(msg, fds=()):
            raise OSError("injected request failure")

        readers = [
            threading.Thread(
                target=pool.read, args=(paths(self.keys[i : i + 1]), blocked)
            )
            for i in range(2)
        ]
        for reader in readers:
            reader.start()
        inside.wait()
        # The two blocked readers are past their requests; only the idle
        # third helper sends one now.
        for process in pool.processes:
            process._request = failing_request
        self.assertIsNone(pool.read(paths(self.keys[2:3]), lambda result: None))
        self.assertTrue(pool.broken)
        release.set()
        for reader in readers:
            reader.join(timeout=30)
            self.assertFalse(reader.is_alive())
        for pid in pids:
            with self.assertRaises(ProcessLookupError):
                os.kill(pid, 0)
        self.assertTrue(pool._idle.empty())


class _FakeHelper:
    """A reader process stand-in for FileReadProcessPool: read runs consume
    and reports broken like FileReadProcess.read."""

    def __init__(self, threads, timeout_s, name=""):
        self.threads = threads
        self.broken = False
        self.closed = False
        self.pid = None

    def start(self):
        return True

    def close(self):
        self.closed = True

    def read(self, items, consume):
        out = consume(self)
        return None if self.broken else (out,)


class TestReaderPoolRetire(unittest.TestCase):
    def test_no_helper_goes_back_after_the_pool_is_disabled(self):
        """Thread B gives its healthy helper back just as thread A's helper
        fails and A disables the pool. B's helper must not go back into the
        idle queue after A emptied it (it would stay alive, unused, for the
        backend's life): every helper ends up closed. The race is forced: B's
        put back first waits (up to 0.5 s) for A to finish."""
        from sglang.srt.mem_cache.storage.file import read_process

        with patch.object(read_process, "FileReadProcess", _FakeHelper):
            pool = read_process.FileReadProcessPool(2, threads=1, timeout_s=1)
        self.assertTrue(pool.start())
        b_has, a_has = threading.Event(), threading.Event()
        b_putting, a_done = threading.Event(), threading.Event()

        class HookedIdle(Queue):
            armed = False

            def put(self, item, *args, **kwargs):
                if self.armed:
                    self.armed = False
                    b_putting.set()
                    a_done.wait(0.5)
                super().put(item, *args, **kwargs)

        idle = HookedIdle()
        while not pool._idle.empty():
            idle.put(pool._idle.get_nowait())
        pool._idle = idle

        def consume_b(helper):
            b_has.set()
            assert a_has.wait(10)
            idle.armed = True

        def consume_a(helper):
            a_has.set()
            assert b_putting.wait(10)
            helper.broken = True

        def run_a():
            try:
                pool.read([], consume_a)
            finally:
                a_done.set()

        reader_b = threading.Thread(target=pool.read, args=([], consume_b))
        reader_b.start()
        self.assertTrue(b_has.wait(10))
        reader_a = threading.Thread(target=run_a)
        reader_a.start()
        for reader in (reader_a, reader_b):
            reader.join(timeout=10)
            self.assertFalse(reader.is_alive())
        self.assertTrue(pool.broken)
        self.assertEqual([helper.closed for helper in pool.processes], [True, True])
        self.assertTrue(pool._idle.empty())
        self.assertIsNone(pool.read([], lambda helper: None))


def _hybrid_controller(rank, group, batch_get_v2):
    cc = _controller(
        rank,
        group,
        SimpleNamespace(batch_get_v2=batch_get_v2, supports_concurrent_reads=True),
        cls=HybridCacheController,
    )
    cc.mem_pool_host = SimpleNamespace(
        layout_lease=nullcontext, entry_map={PoolName.KV: None, PoolName.SWA: None}
    )
    cc._host_pool_schemas = []
    cc._all_gather_object = lambda obj, g: [obj, obj]
    cc._sync_trailing_keys = lambda *_: None
    cc.pp_prefetch_command_thread = None
    cc.pp_prefetch_state_lock = threading.Lock()
    cc.pp_prefetch_states = {}
    return cc


def _hybrid_operation(rid, pages=2, key="h"):
    op = HybridPrefetchOperation(
        CacheRequestHandle(rid, 0),
        list(range(pages * PS)),
        pool_transfers=[
            PoolTransfer(name=PoolName.SWA, keys=[f"{key}{i}" for i in range(pages)])
        ],
    )
    op.hash_value = [f"{key}{i}" for i in range(pages)]
    op.host_indices = torch.arange(pages * PS)
    return op


class TestHybrid(unittest.TestCase):
    def test_stepped_sidecar_ack_is_min_reduced(self):
        group = _MinGroup(2)
        ccs = []
        for rank in range(2):

            def batch_get_v2(transfers, extra_info=None, rank=rank):
                # Rank 1 finds only the first window page.
                return {
                    str(t.name): [True] + [rank == 0] * (len(t.keys) - 1)
                    for t in transfers
                }

            cc = _hybrid_controller(rank, group, batch_get_v2)
            cc._page_transfer_kv_batch = lambda op, hashes, *_: len(hashes)
            cc.prefetch_buffer.put(_hybrid_operation("ok"))
            ccs.append(cc)
        with _env(2), patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            for cc in ccs:
                _start(cc)
            acks = [_acks_until_complete(cc, 1) for cc in ccs]
            for cc in ccs:
                _stop(cc)
        self.assertEqual(_summary(acks[0]), _summary(acks[1]))
        self.assertEqual(group.calls[0], group.calls[1])
        self.assertEqual(
            _summary(acks[0]),
            [
                ("ok", 2 * PS, None, None),
                ("ok", None, {str(PoolName.KV): 0, str(PoolName.SWA): 1}, None),
                ("ok", None, None, True),
            ],
        )

    def test_pp_ticket_miss_needs_no_slot_and_publishes_the_ticket(self):
        """PP ticket operations in the stepped IO (one slot, forced): the
        ticket thread's agreed miss (storage_hit_count 0, cut, no pages)
        completes while a hit holds the slot, and every ticket is published
        to its PP state, not to the scheduler's ack queue."""
        group = _MinGroup(2)
        gate = threading.Event()
        ccs, states = [], []

        def batch_get_v2(transfers, extra_info=None):
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        for rank in range(2):
            cc = _hybrid_controller(rank, group, batch_get_v2)

            def kv_batch(op, hashes, *_):
                if op.request_id == "hit0":
                    assert gate.wait(30)
                return len(hashes)

            cc._page_transfer_kv_batch = kv_batch
            mine = {}
            for rid in ("hit0", "miss", "hit1"):
                op = _hybrid_operation(rid)
                op.is_pp_broadcast = True
                if rid == "miss":
                    # As the ticket thread leaves an agreed miss.
                    op.hash_value = []
                    op.host_indices = torch.empty(0, dtype=torch.int64)
                    op.storage_hit_count = 0
                    op.mark_terminate()
                else:
                    op.storage_hit_count = 2 * PS
                state = PPPrefetchState(ticket=None, operation=op)
                cc.pp_prefetch_states[rid] = mine[rid] = state
                cc.prefetch_buffer.put(op)
            ccs.append(cc)
            states.append(mine)
        with (
            _env(1, "fifo"),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
        ):
            for cc in ccs:
                _start(cc, force_stepped=True)
            for mine in states:
                self.assertTrue(mine["miss"].ready_event.wait(30))
                self.assertFalse(mine["hit0"].ready_event.is_set())
                self.assertFalse(mine["hit1"].ready_event.is_set())
            gate.set()
            for mine in states:
                for state in mine.values():
                    self.assertTrue(state.ready_event.wait(30))
            for cc in ccs:
                _stop(cc)
        self.assertEqual(group.calls[0], group.calls[1])
        self.assertEqual(
            ccs[0]._prefetch_dispatch_queue.record,
            ccs[1]._prefetch_dispatch_queue.record,
        )
        for cc, mine in zip(ccs, states):
            self.assertTrue(cc.ack_prefetch_queue.empty())
            miss = mine["miss"].operation
            self.assertEqual((miss.storage_hit_count, miss.hash_value), (0, []))
            self.assertTrue(miss.pool_transfers_done)
            for rid in ("hit0", "hit1"):
                op = mine[rid].operation
                self.assertEqual(op.storage_hit_count, 2 * PS)
                self.assertEqual(op.hash_value, ["h0", "h1"])
                self.assertTrue(op.pool_transfers_done)

    def test_stepped_window_tails_are_released_in_agreed_order(self):
        """K = 2: two operations whose hit is shorter than their SWA window
        buffer, so each sidecar read trims the buffer, finish those reads in
        opposite orders on the two ranks. The sync thread releases each tail
        just before the operation's agreed completion, so both ranks enqueue
        the tails in the same order (the scheduler drains the release queues
        by a rank-MIN count), not in reader order."""
        group = _MinGroup(2)
        ccs, logs = [], []

        def batch_get_v2(transfers, extra_info=None):
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        def windowed(rid, base):
            # Two hit pages, a two-page window buffer for a one-page window.
            op = HybridPrefetchOperation(
                CacheRequestHandle(rid, 0),
                list(range(2 * PS)),
                pool_transfers=[
                    PoolTransfer(
                        name=PoolName.SWA,
                        keys=[f"{rid}1"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                        host_indices=torch.arange(2 * PS) + base,
                    )
                ],
            )
            op.hash_value = [f"{rid}0", f"{rid}1"]
            op.host_indices = torch.arange(2 * PS)
            return op

        for rank in range(2):
            log = []
            first = "b" if rank == 0 else "a"
            read_done = {rid: threading.Event() for rid in "ab"}
            cc = _hybrid_controller(rank, group, batch_get_v2)
            del cc._sync_trailing_keys  # the real one, which trims

            def release(host_indices=None, extra_pools=None, log=log):
                log.append(
                    (
                        "release",
                        [int(t.host_indices[0]) for t in extra_pools or []],
                        threading.current_thread(),
                    )
                )

            cc.append_host_mem_release = release

            class AckLog(Queue):
                def put(self, ack, *args, log=log, **kwargs):
                    if ack.completed_req:
                        log.append(("completed", ack.rid))
                    super().put(ack, *args, **kwargs)

            cc.ack_prefetch_queue = AckLog()
            inner_read = cc._read_sidecar_pools

            def read_sidecar_pools(op, pages, inner=inner_read, done=read_done):
                try:
                    return inner(op, pages)
                finally:
                    done[op.request_id].set()

            def kv_batch(op, hashes, *_, first=first, done=read_done):
                if op.request_id != first:
                    assert done[first].wait(30)
                return len(hashes)

            cc._read_sidecar_pools = read_sidecar_pools
            cc._page_transfer_kv_batch = kv_batch
            cc.prefetch_buffer.put(windowed("a", 0))
            cc.prefetch_buffer.put(windowed("b", 100))
            ccs.append(cc)
            logs.append(log)
        with _env(2), patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            for cc in ccs:
                _start(cc)
            for cc in ccs:
                _acks_until_complete(cc, 2)
                _stop(cc)
        self.assertEqual(group.calls[0], group.calls[1])
        for cc, log in zip(ccs, logs):
            released = [e for e in log if e[0] == "release"]
            self.assertEqual(len(released), 2)
            self.assertTrue(all(e[2] is cc.prefetch_sync_thread for e in released))
        shown = [[e[:2] for e in log] for log in logs]
        self.assertEqual(shown[0], shown[1])
        # Each tail (the second buffer page) right before its completion.
        tail = {"a": PS, "b": 100 + PS}
        for i in range(0, 4, 2):
            rid = shown[0][i + 1][1]
            self.assertEqual(
                shown[0][i : i + 2], [("release", [tail[rid]]), ("completed", rid)]
            )

    def _overlap_run(self, overlap, kv_pages_read, wait_s):
        started = threading.Event()
        seen = []

        def batch_get_v2(transfers, extra_info=None):
            started.set()
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        cc = _hybrid_controller(0, _MinGroup(1), batch_get_v2)
        cc.prefetch_state_overlap = overlap

        def kv_batch(op, hashes, *_):
            seen.append(started.wait(wait_s))
            return min(len(hashes), kv_pages_read)

        cc._page_transfer_kv_batch = kv_batch
        with (
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
            cc._prefetch_state_readers(),
        ):
            cc._page_transfer(_hybrid_operation("r"))
        acks = []
        while not cc.prefetch_sync_queue.empty():
            acks.append(cc.prefetch_sync_queue.get_nowait())
        return seen, started.is_set(), acks[-1].pool_hits

    def test_state_read_overlaps_the_kv_read(self):
        seen, read, hits = self._overlap_run(True, kv_pages_read=2, wait_s=10)
        self.assertEqual(seen, [True])
        self.assertTrue(read)
        self.assertEqual(hits, {str(PoolName.SWA): 2})

    def test_without_overlap_the_state_read_follows_the_kv(self):
        seen, read, hits = self._overlap_run(False, kv_pages_read=2, wait_s=0.3)
        self.assertEqual(seen, [False])
        self.assertTrue(read)
        self.assertEqual(hits, {str(PoolName.SWA): 2})

    def test_overlapped_state_read_is_dropped_when_kv_falls_short(self):
        seen, read, hits = self._overlap_run(True, kv_pages_read=1, wait_s=10)
        self.assertTrue(read)
        self.assertEqual(hits, {})
        # The serial path reads nothing in that case.
        seen, read, hits = self._overlap_run(False, kv_pages_read=1, wait_s=0.0)
        self.assertFalse(read)
        self.assertEqual(hits, {})

    def test_cut_during_the_overlapped_state_read_acks_after_the_read(self):
        """The state overlap with K = 2 (stepped): an operation is cut between
        its KV batches while its state read is still running. The read is
        dropped, and the operation's completion ack, after which the
        scheduler frees its host buffers (the state pools' among them), goes
        out only after the read finished; meanwhile the other operation
        completes in the second slot. The state reads run on reader threads
        registered for trace attribution once each."""
        state_gate = threading.Event()
        state_reading = threading.Event()
        state_done = threading.Event()
        cut_kv_done = threading.Event()
        state_threads = []
        registered = []

        def batch_get_v2(transfers, extra_info=None):
            state_threads.append(threading.current_thread().name)
            if transfers[0].keys[0].startswith("c"):
                state_reading.set()
                assert state_gate.wait(30)
                state_done.set()
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        group = _MinGroup(1)
        cc = _hybrid_controller(0, group, batch_get_v2)
        cc._register_thread_trace_info = lambda role: registered.append(
            threading.current_thread().name
        )

        def kv_batch(op, hashes, *_):
            if op.request_id == "cut":
                # The first of two batches; the cut skips the second.
                assert state_reading.wait(30)
                op.mark_terminate()
            return len(hashes)

        inner_sidecar = cc._page_transfer_sidecar

        def page_transfer_sidecar(op, kv_pages, wait_sidecar=None):
            if op.request_id == "cut":
                cut_kv_done.set()
            return inner_sidecar(op, kv_pages, wait_sidecar)

        cc._page_transfer_kv_batch = kv_batch
        cc._page_transfer_sidecar = page_transfer_sidecar
        cc.prefetch_buffer.put(_hybrid_operation("cut", pages=4, key="c"))
        cc.prefetch_buffer.put(_hybrid_operation("ok", key="o"))
        with (
            _env(2, overlap=True),
            patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
        ):
            _start(cc)
            try:
                self.assertTrue(cut_kv_done.wait(30))
                acks = _acks_until_complete(cc, 1, timeout=30)
                self.assertEqual([a.rid for a in acks if a.completed_req], ["ok"])
                # Steps go on every 10 ms; none may complete the cut operation
                # while its state read runs.
                _wait_steps(group, 10)
                while not cc.ack_prefetch_queue.empty():
                    acks.append(cc.ack_prefetch_queue.get_nowait())
                self.assertEqual([a.rid for a in acks if a.completed_req], ["ok"])
                self.assertFalse(state_done.is_set())
            finally:
                state_gate.set()
            ack = cc.ack_prefetch_queue.get(timeout=30)
            while not ack.completed_req:
                acks.append(ack)
                ack = cc.ack_prefetch_queue.get(timeout=30)
            self.assertTrue(state_done.is_set())
            self.assertEqual(ack.rid, "cut")
            acks.append(ack)
            _stop(cc)
        self.assertEqual(_final_tokens(acks), {"cut": 2 * PS, "ok": 2 * PS})
        cut_hits = [a.pool_hits for a in acks if a.rid == "cut" and a.pool_hits]
        self.assertEqual(
            [hits.get(str(PoolName.SWA), 0) for hits in cut_hits], [0] * len(cut_hits)
        )
        self.assertEqual(len(state_threads), 2)
        self.assertTrue(
            all(name.startswith("hicache-prefetch-state") for name in state_threads)
        )
        state_registered = [
            name for name in registered if name.startswith("hicache-prefetch-state")
        ]
        self.assertEqual(sorted(set(state_registered)), sorted(state_registered))
        self.assertEqual(set(state_registered), set(state_threads))


def _lease_backing() -> _SharedPageEnvelopeHostBacking:
    """A shared host backing with only its layout-lease and compaction state:
    the real acquire, release and compaction code without host memory."""
    backing = _SharedPageEnvelopeHostBacking.__new__(_SharedPageEnvelopeHostBacking)
    backing.lock = threading.RLock()
    backing._layout_condition = threading.Condition(backing.lock)
    backing._layout_users = 0
    backing._layout_lease_state = _SharedPageEnvelopeHostBacking._LayoutLeaseState()
    backing._compacting = False
    backing._pending_transfer_events = {}
    backing.sides = {}
    return backing


class TestStateOverlapCompaction(unittest.TestCase):
    def test_compaction_during_an_overlapped_read_does_not_hang(self):
        """SGLANG_HICACHE_PREFETCH_STATE_OVERLAP on a shared-layout host pool.
        While the IO thread reads the KV under its lease, an allocation on
        another thread compacts (blocking new leases until every lease is
        released), and only then does the state thread ask for its lease. The
        IO thread must not wait for the state thread while it holds its own
        lease; if it did, the three threads would hang, so this test bounds
        every join and fails instead."""
        backing = _lease_backing()
        compaction_pending = threading.Event()
        compaction_done = threading.Event()
        state_read_after_compaction = []

        def layout_lease():
            if threading.current_thread().name.startswith("hicache-prefetch-state"):
                assert compaction_pending.wait(10)
            return backing.layout_lease()

        def compact():
            # As alloc_many compacts: under the backing lock. Set the flag
            # before the lock is released, which a woken lease waiter needs.
            with backing.lock:
                backing._compact()
                compaction_done.set()

        def batch_get_v2(transfers, extra_info=None):
            state_read_after_compaction.append(compaction_done.is_set())
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        cc = _hybrid_controller(0, _MinGroup(1), batch_get_v2)
        cc.mem_pool_host.layout_lease = layout_lease
        cc.prefetch_state_overlap = True
        compactors = []

        def kv_batch(op, hashes, *_):
            compactor = threading.Thread(target=compact, daemon=True)
            compactor.start()
            compactors.append(compactor)
            deadline = time.monotonic() + 10
            while not backing._compacting:
                assert time.monotonic() < deadline
                time.sleep(0.001)
            compaction_pending.set()
            return len(hashes)

        cc._page_transfer_kv_batch = kv_batch

        def run():
            with cc._prefetch_state_readers():
                cc._page_transfer(_hybrid_operation("r"))

        runner = threading.Thread(target=run, daemon=True)
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            runner.start()
            runner.join(timeout=20)
        self.assertFalse(
            runner.is_alive(),
            "the IO thread waits for the state thread under its layout lease",
        )
        for compactor in compactors:
            compactor.join(timeout=20)
            self.assertFalse(compactor.is_alive())
        self.assertEqual(len(compactors), 1)
        self.assertEqual(state_read_after_compaction, [True])
        self.assertEqual((backing._layout_users, backing._compacting), (0, False))
        acks = list(cc.prefetch_sync_queue.queue)
        self.assertEqual(acks[-1].pool_hits, {str(PoolName.SWA): 2})


class TestLeasePerBatch(unittest.TestCase):
    def _batches_and_compaction(self, **knobs):
        """A 2-batch KV read on a shared-layout host pool, with the controller
        attributes `knobs` (prefetch_io_concurrency, ...); an allocation on
        another thread compacts during the first batch. Returns the order of
        the batches and the compaction."""
        backing = _lease_backing()
        events = []
        compactors = []

        def batch_get_v2(transfers, extra_info=None):
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        def compact():
            # As alloc_many compacts: under the backing lock.
            with backing.lock:
                backing._compact()
                events.append("compacted")

        def kv_batch(op, hashes, *_):
            events.append("batch")
            if not compactors:
                compactor = threading.Thread(target=compact, daemon=True)
                compactor.start()
                compactors.append(compactor)
                deadline = time.monotonic() + 10
                while not backing._compacting:
                    assert time.monotonic() < deadline
                    time.sleep(0.001)
            return len(hashes)

        cc = _hybrid_controller(0, _MinGroup(1), batch_get_v2)
        cc.mem_pool_host.layout_lease = backing.layout_lease
        for name, value in knobs.items():
            setattr(cc, name, value)
        cc._page_transfer_kv_batch = kv_batch
        runner = threading.Thread(
            target=cc._page_transfer,
            args=(_hybrid_operation("r", pages=4),),
            daemon=True,
        )
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            runner.start()
            runner.join(timeout=20)
        self.assertFalse(runner.is_alive())
        for compactor in compactors:
            compactor.join(timeout=20)
            self.assertFalse(compactor.is_alive())
        self.assertEqual((backing._layout_users, backing._compacting), (0, False))
        acks = list(cc.prefetch_sync_queue.queue)
        self.assertEqual(acks[-1].pool_hits, {str(PoolName.SWA): 4})
        return events

    def test_reads_at_once_let_a_compaction_in_between_batches(self):
        """Reads at once (IO concurrency 2, or the state overlap): the KV read
        leases the layout per storage batch, so a compaction (which blocks
        the allocating scheduler or PP ticket thread) waits for the batch in
        flight, not for the whole operation."""
        for knobs in (
            dict(prefetch_io_concurrency=2),
            dict(prefetch_io_concurrency=2, prefetch_io_order="edf"),
        ):
            with self.subTest(**knobs):
                self.assertEqual(
                    self._batches_and_compaction(**knobs),
                    ["batch", "compacted", "batch"],
                )

    def test_serial_path_keeps_one_lease_per_operation(self):
        self.assertEqual(
            self._batches_and_compaction(), ["batch", "batch", "compacted"]
        )

    def test_one_slot_edf_keeps_one_lease_per_operation(self):
        """Order "edf" with one slot is the stepped IO, but it reads one
        operation at a time, so it keeps the serial path's lease shape (and
        needs no supports_concurrent_reads; TestConcurrentReadCapability)."""
        cc = _hybrid_controller(0, _MinGroup(1), None)
        cc.prefetch_io_order = "edf"
        self.assertTrue(cc._prefetch_io_stepped())
        self.assertFalse(cc._prefetch_lease_per_batch())
        self.assertEqual(
            self._batches_and_compaction(prefetch_io_order="edf"),
            ["batch", "batch", "compacted"],
        )


class TestReadLeaseCapability(unittest.TestCase):
    """With reads at once, a storage read holds the host layout lease around
    it only when its host writes go by physical address; the file backend
    writes through set_from_flat_data_page, which leases each page itself."""

    def _cc(self, backend_leases_per_page):
        def batch_get_v2(transfers, extra_info=None):
            return {str(t.name): [True] * len(t.keys) for t in transfers}

        cc = _hybrid_controller(0, _MinGroup(1), batch_get_v2)
        if backend_leases_per_page is not None:
            cc.storage_backend.host_writes_lease_per_page = backend_leases_per_page
        return cc

    def test_which_reads_need_the_lease(self):
        self.assertFalse(HiCacheStorage.host_writes_lease_per_page)
        self.assertTrue(HiCacheFile.host_writes_lease_per_page)
        from sglang.srt.mem_cache.storage.fast_file.fast_file_store import (
            HiCacheFastFile,
        )

        self.assertFalse(HiCacheFastFile.host_writes_lease_per_page)
        self.assertTrue(self._cc(None)._prefetch_reads_need_layout_lease())
        self.assertTrue(self._cc(False)._prefetch_reads_need_layout_lease())
        self.assertFalse(self._cc(True)._prefetch_reads_need_layout_lease())
        zero_copy = self._cc(True)
        zero_copy.page_get_func = zero_copy._page_get_zero_copy
        self.assertTrue(zero_copy._prefetch_reads_need_layout_lease())

    def _compactions_during_batches(self, cc, join_s):
        """A 2-batch stepped KV read; each batch starts a compaction on another
        thread and waits up to join_s for it. Returns, per batch, whether the
        compaction finished during the batch."""
        backing = _lease_backing()
        cc.mem_pool_host.layout_lease = backing.layout_lease
        cc.prefetch_io_concurrency = 2
        finished = []
        compactors = []

        def compact():
            with backing.lock:
                backing._compact()

        def kv_batch(op, hashes, *_):
            compactor = threading.Thread(target=compact, daemon=True)
            compactor.start()
            compactors.append(compactor)
            compactor.join(timeout=join_s)
            finished.append(not compactor.is_alive())
            return len(hashes)

        cc._page_transfer_kv_batch = kv_batch
        runner = threading.Thread(
            target=cc._page_transfer,
            args=(_hybrid_operation("r", pages=4),),
            daemon=True,
        )
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            runner.start()
            runner.join(timeout=30)
        self.assertFalse(runner.is_alive())
        for compactor in compactors:
            compactor.join(timeout=30)
            self.assertFalse(compactor.is_alive())
        self.assertEqual((backing._layout_users, backing._compacting), (0, False))
        acks = list(cc.prefetch_sync_queue.queue)
        self.assertEqual(acks[-1].pool_hits, {str(PoolName.SWA): 4})
        return finished

    def test_self_leasing_backend_lets_a_compaction_run_during_a_batch(self):
        self.assertEqual(
            self._compactions_during_batches(self._cc(True), join_s=10),
            [True, True],
        )

    def test_zero_copy_reads_keep_the_batch_lease(self):
        cc = self._cc(True)
        cc.page_get_func = cc._page_get_zero_copy
        self.assertEqual(
            self._compactions_during_batches(cc, join_s=0.3), [False, False]
        )


# Bytes per page of the two sides of a shared host layout (PS tokens each).
SHARED_KV_PAGE_BYTES = PS * 48
SHARED_SWA_PAGE_BYTES = PS * 32


def _shared_host_pools(device_pages=12):
    """A real shared host layout on the CPU: a _SharedPageEnvelopeHostBacking
    whose KV side ("full") grows up and SWA side ("swa") grows down, and the
    two UnifiedPageEnvelopeHostPools over it."""
    from sglang.srt.mem_cache.device_pool_info import PageEnvelopeBufferInfo
    from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool

    region = torch.zeros(device_pages * SHARED_KV_PAGE_BYTES, dtype=torch.uint8)
    sides = (
        ("full", SHARED_KV_PAGE_BYTES, "up"),
        ("swa", SHARED_SWA_PAGE_BYTES, "down"),
    )
    devices, infos = [], []
    for _, page_bytes, grow in sides:
        pages = region.nbytes // page_bytes
        infos.append(
            PageEnvelopeBufferInfo(
                allocation=region,
                registration_bytes=region.nbytes,
                pages=region[: pages * page_bytes].view(pages, page_bytes),
                page_size=PS,
                grow_direction=grow,
            )
        )
        devices.append(
            SimpleNamespace(
                page_size=PS,
                host_capacity_tokens=None,
                size=device_pages * PS,
                start_layer=0,
                end_layer=1,
            )
        )
    backing = _SharedPageEnvelopeHostBacking(
        device_pools=devices,
        pool_names=[name for name, _, _ in sides],
        buffer_infos=infos,
        host_to_device_ratio=1.0,
        host_size=0,
        pin_memory=False,
        device="cpu",
        allocator_type="default",
    )
    pools = [
        UnifiedPageEnvelopeHostPool(
            device,
            1.0,
            0,
            PS,
            "page_first",
            pin_memory=False,
            device="cpu",
            allocator_type="default",
            pool_label=name,
            _shared_backing=backing,
            _buffer_info=info,
        )
        for device, info, (name, _, _) in zip(devices, infos, sides)
    ]
    return backing, pools[0], pools[1]


def _bytes(seed, size):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (size,), dtype=torch.uint8, generator=g)


def _compact_elsewhere(backing, failures, what, timeout=10):
    """Compact the shared layout on another thread, as an allocation on the
    scheduler thread does, and wait for it. A compaction waits for every
    layout lease, so a timeout means this thread holds one across storage IO;
    recorded, not raised (the prefetch path logs and swallows exceptions)."""

    def run():
        with backing.lock:
            backing._compact()

    compactor = threading.Thread(target=run, daemon=True)
    compactor.start()
    compactor.join(timeout=timeout)
    if compactor.is_alive():
        failures.append(f"{what}: the compaction waited for a held layout lease")


class TestSharedLayoutReads(unittest.TestCase):
    """The file backend reading into a shared host layout whose pages move:
    a compaction between the two storage batches of one stepped prefetch and
    another in the middle of the second batch move pages already written. The
    pages must still hold their files' bytes at their logical host indices,
    every other page must be untouched, and no read may hold the layout
    lease across its storage IO (a compaction from another thread finishes
    while the read waits for it)."""

    KEYS = [f"s{i}" for i in range(4)]

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="hicache-shared-layout-")
        with _env():
            writer = HiCacheFile(_config(), file_path=cls.dir)
        for i, key in enumerate(cls.KEYS):
            assert writer.set(key, _bytes(i, SHARED_KV_PAGE_BYTES))
        cls.suffixed = [writer._get_suffixed_key(key) for key in cls.KEYS]
        writer.close()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)

    def _file_bytes(self, i):
        with open(os.path.join(self.dir, f"{self.suffixed[i]}.bin"), "rb") as f:
            return torch.frombuffer(bytearray(f.read()), dtype=torch.uint8)

    def test_linear_view_is_refused_for_a_shared_layout(self):
        """Every KV page allocated, so logical page k sits at physical page k:
        the linear-view check alone would accept the pool."""
        backing, kv, swa = _shared_host_pools()
        self.addCleanup(swa.destroy)
        self.addCleanup(kv.destroy)
        self.assertIsNotNone(kv.alloc(kv.available_size()))
        self.assertIsNotNone(HiCacheFile._linear_host_view(kv, SHARED_KV_PAGE_BYTES))
        self.assertTrue(HiCacheFile._shared_host_layout(kv))
        with _env():
            backend = HiCacheFile(_config(), file_path=self.dir)
        self.addCleanup(backend.close)
        self.assertIsNone(backend._host_page(kv)[3])
        # A pool that only carries the backing (the rebased layout attribute).
        self.assertTrue(
            HiCacheFile._shared_host_layout(SimpleNamespace(_shared_backing=backing))
        )

    def _read_with_compactions(self, backend):
        backing, kv, swa = _shared_host_pools()
        self.addCleanup(swa.destroy)
        self.addCleanup(kv.destroy)
        lead1 = kv.alloc(PS)
        lead2 = kv.alloc(PS)
        target = kv.alloc(len(self.KEYS) * PS)
        other = kv.alloc(2 * PS)
        swa_gone = swa.alloc(2 * PS)
        swa_kept = swa.alloc(2 * PS)

        def firsts(indices):
            return [int(i) for i in indices[::PS]]

        def physical(name, index):
            return backing.translate_index(name, index)

        sentinels = {}
        for pool, name, indices, size in (
            (kv, "full", target, SHARED_KV_PAGE_BYTES),
            (kv, "full", other, SHARED_KV_PAGE_BYTES),
            (swa, "swa", swa_kept, SHARED_SWA_PAGE_BYTES),
        ):
            for index in firsts(indices):
                data = _bytes(1000 + len(sentinels), size)
                pool.set_from_flat_data_page(index, data)
                sentinels[(name, index)] = data
        # Holes below the target and at the SWA end, so both compactions move
        # pages the read has already written.
        kv.free(lead1)
        swa.free(swa_gone)

        failures, moved = [], []
        second_batch_first = firsts(target)[2]
        inner_set = kv.set_from_flat_data_page

        def set_from_flat_data_page(index, data_page):
            inner_set(index, data_page)
            if int(index) == second_batch_first:
                # In the middle of the second batch.
                kv.free(lead2)
                before = physical("full", firsts(target)[0])
                _compact_elsewhere(backing, failures, "mid-batch")
                moved.append(before != physical("full", firsts(target)[0]))

        kv.set_from_flat_data_page = set_from_flat_data_page

        def batch_get_v2(transfers, extra_info=None):
            raise AssertionError("no sidecar read here")

        cc = _hybrid_controller(0, _MinGroup(1), batch_get_v2)
        cc.storage_backend = backend
        cc.storage_host_pool = kv
        cc.mem_pool_host.layout_lease = backing.layout_lease
        cc.prefetch_io_concurrency = 2  # reads at once: no outer lease
        self.assertFalse(cc._prefetch_reads_need_layout_lease())
        inner_batch = cc._page_transfer_kv_batch
        batches = []

        def kv_batch(op, hashes, *args):
            if batches:
                # Between the batches.
                before = (
                    physical("full", firsts(target)[0]),
                    physical("swa", firsts(swa_kept)[0]),
                )
                _compact_elsewhere(backing, failures, "between batches")
                after = (
                    physical("full", firsts(target)[0]),
                    physical("swa", firsts(swa_kept)[0]),
                )
                moved.extend(b != a for b, a in zip(before, after))
            batches.append(list(hashes))
            return inner_batch(op, hashes, *args)

        cc._page_transfer_kv_batch = kv_batch
        read_calls = []
        inner_read = backend.read_pages_into_host

        def read_pages_into_host(*args, **kwargs):
            out = inner_read(*args, **kwargs)
            read_calls.append(out)
            return out

        backend.read_pages_into_host = read_pages_into_host
        op = HybridPrefetchOperation(
            CacheRequestHandle("r", 0), list(range(len(self.KEYS) * PS))
        )
        op.hash_value = list(self.KEYS)
        op.host_indices = target
        runner = threading.Thread(target=cc._page_transfer, args=(op,), daemon=True)
        with patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH):
            runner.start()
            runner.join(timeout=60)
        self.assertFalse(runner.is_alive())
        self.assertEqual(failures, [])
        self.assertEqual(batches, [self.KEYS[:2], self.KEYS[2:]])
        # Between the batches the KV and SWA pages moved, in the middle of the
        # second batch the KV pages moved again.
        self.assertEqual(moved, [True, True, True])
        acks = list(cc.prefetch_sync_queue.queue)
        self.assertEqual(acks[-1].completed_tokens, len(self.KEYS) * PS)
        self.assertIsNone(backend._host_page(kv)[3])
        for i, index in enumerate(firsts(target)):
            self.assertTrue(
                torch.equal(kv.get_data_page(index), self._file_bytes(i)), i
            )
        for (name, index), data in sentinels.items():
            if name == "full" and index in firsts(target):
                continue
            pool = kv if name == "full" else swa
            self.assertTrue(torch.equal(pool.get_data_page(index), data), name)
        self.assertEqual(backing._layout_users, 0)
        return read_calls

    @unittest.skipUnless(LINUX, "reader process needs Linux memfd_create")
    def test_reader_process_read_across_compactions(self):
        with _env(
            SGLANG_HICACHE_FILE_READ_PROCESS="1", SGLANG_HICACHE_FILE_READ_WORKERS="2"
        ):
            backend = HiCacheFile(_config(), file_path=self.dir)
        self.addCleanup(backend.close)
        self.assertTrue(backend._process_usable())
        # Both batches went through the reader process.
        self.assertEqual(self._read_with_compactions(backend), [2, 2])

    def test_in_process_read_across_compactions(self):
        with _env():
            backend = HiCacheFile(_config(), file_path=self.dir)
        self.addCleanup(backend.close)
        self.assertFalse(backend._process_usable())
        self.assertEqual(self._read_with_compactions(backend), [None, None])


class TestDispatchDivergence(_Store):
    def test_ranks_that_dispatch_differently_fail_instead_of_stalling(self):
        """Rank 0 runs two IO slots, rank 1 one (a misconfiguration): their
        dispatch differs, which would leave an operation that one rank never
        reads waiting forever. Both ranks' sync threads raise at the same step
        instead, before publishing anything for the diverged operation. The
        settings agreement before the first collective would catch this
        misconfiguration first (TestKnobAgreement), so it is skipped here to
        test the per-step check behind it."""
        group = _MinGroup(2)
        gate = threading.Event()
        ccs = []
        for rank in range(2):
            cc = _controller(rank, group, self._backend())
            inner = cc._page_transfer

            def page_transfer(op, inner=inner):
                assert gate.wait(30)
                return inner(op)

            cc._page_transfer = page_transfer
            for op in _operations(self.keys, SPANS[:3]):
                cc.prefetch_buffer.put(op)
            ccs.append(cc)
        try:
            with (
                _env(2),
                patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
                self.assertLogs(cache_controller.logger, level="ERROR"),
            ):
                for rank, cc in enumerate(ccs):
                    cc._read_prefetch_io_knobs()
                    cc._agree_prefetch_io_knobs = lambda: None
                    if rank == 1:
                        cc.prefetch_io_concurrency = 1
                        cc._prefetch_io_stepped = lambda: True
                    cc.prefetch_io_aux_thread = cc._start_storage_worker(
                        "hicache-prefetch-io", cc.prefetch_io_aux_func
                    )
                    cc.prefetch_sync_thread = cc._start_storage_worker(
                        "hicache-prefetch-sync", cc.prefetch_sync_thread_func
                    )
                for cc in ccs:
                    cc.prefetch_sync_thread.join(timeout=30)
                    self.assertFalse(cc.prefetch_sync_thread.is_alive())
        finally:
            gate.set()
        for cc in ccs:
            self.assertEqual(cc.dead_storage_workers(), ["hicache-prefetch-sync"])
            self.assertIn(
                "disagree on whether operation 1",
                cc._storage_worker_failures["hicache-prefetch-sync"],
            )
            published = [a.rid for a in cc.ack_prefetch_queue.queue]
            self.assertNotIn("r1", published)
            cc.storage_stop_event.set()
            cc.prefetch_io_aux_thread.join(timeout=30)
            self.assertFalse(cc.prefetch_io_aux_thread.is_alive())
        self.assertEqual(group.calls[0], group.calls[1])


def _pending_work(cc):
    """Give the sync thread work that, past the settings agreement, makes it
    issue its own mode's collective at once: an operation for the stepped
    mode, a progress ack for the serial one."""
    op = PrefetchOperation("r0", list(range(PS)))
    if cc._prefetch_io_stepped():
        cc.prefetch_buffer.put(op)
    else:
        cc.prefetch_sync_queue.put(
            cache_controller.PrefetchAck(rid="r0", operation=op, completed_tokens=PS)
        )


class TestKnobAgreement(unittest.TestCase):
    def test_stop_without_work_enters_no_collective(self):
        """Rank 0's threads start and stop with no operation while rank 1's
        never start (say its attach failed): the stop returns at once, with
        no collective, in the serial and the stepped mode."""
        for settings in (dict(), dict(concurrency=2), dict(order="edf")):
            with self.subTest(**settings):
                group = _MinGroup(2)
                cc = _controller(
                    0, group, SimpleNamespace(supports_concurrent_reads=True)
                )
                with _env(**settings):
                    _start(cc)
                cc.storage_stop_event.set()
                cc.prefetch_buffer.put(None)
                cc.prefetch_sync_queue.put(None)
                for thread in (cc.prefetch_io_aux_thread, cc.prefetch_sync_thread):
                    thread.join(timeout=5)
                    self.assertFalse(thread.is_alive())
                self.assertEqual(group.calls, [[], []])
                self.assertEqual(cc.dead_storage_workers(), [])

    # (rank 0 settings, rank 1 settings, the setting the error names)
    CASES = (
        (
            dict(concurrency=1),
            dict(concurrency=4),
            "SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY",
        ),
        (
            dict(concurrency=2, order="fifo"),
            dict(concurrency=2, order="edf"),
            "SGLANG_HICACHE_PREFETCH_IO_ORDER",
        ),
        (
            dict(overlap=False),
            dict(overlap=True),
            "SGLANG_HICACHE_PREFETCH_STATE_OVERLAP",
        ),
    )

    def test_different_settings_fail_at_the_first_collective(self):
        """A serial rank (1) and a stepped one (4), or ranks that differ in
        another setting: both sync threads raise at their first collective,
        the settings agreement, naming the setting; neither issues another
        collective or publishes an ack, and neither hangs."""
        for settings0, settings1, name in self.CASES:
            with self.subTest(setting=name):
                group = _MinGroup(2)
                ccs = []
                for rank, settings in enumerate((settings0, settings1)):
                    cc = _controller(
                        rank, group, SimpleNamespace(supports_concurrent_reads=True)
                    )
                    with _env(**settings):
                        cc._read_prefetch_io_knobs()
                    _pending_work(cc)
                    ccs.append(cc)
                with self.assertLogs(cache_controller.logger, level="ERROR"):
                    for cc in ccs:
                        cc.prefetch_sync_thread = cc._start_storage_worker(
                            "hicache-prefetch-sync", cc.prefetch_sync_thread_func
                        )
                    for cc in ccs:
                        cc.prefetch_sync_thread.join(timeout=30)
                        self.assertFalse(cc.prefetch_sync_thread.is_alive())
                for rank, cc in enumerate(ccs):
                    self.assertEqual(
                        cc.dead_storage_workers(), ["hicache-prefetch-sync"]
                    )
                    failure = cc._storage_worker_failures["hicache-prefetch-sync"]
                    self.assertIn("settings differ across ranks", failure)
                    self.assertIn(name, failure)
                    self.assertEqual(len(group.calls[rank]), 1)
                    self.assertTrue(cc.ack_prefetch_queue.empty())

    def test_first_operation_without_pages_still_meets_the_agreement(self):
        """A serial rank (1) and a stepped one (4) whose first operation has
        no pages and no sidecar pools (a PP ticket miss: no hash values,
        terminated): the serial IO worker gives it only a completion ack,
        which issues no collective. Both sync threads still raise the
        settings mismatch, with exactly one collective each, instead of the
        stepped rank waiting in the agreement for the serial one."""
        group = _MinGroup(2)
        ccs = []
        for rank, concurrency in enumerate((1, 4)):
            cc = _controller(
                rank, group, SimpleNamespace(supports_concurrent_reads=True)
            )
            with _env(concurrency):
                cc._read_prefetch_io_knobs()
            op = PrefetchOperation("miss", list(range(PS)))
            op.hash_value = []
            op.host_indices = torch.empty(0, dtype=torch.int64)
            op.mark_terminate()
            cc.prefetch_buffer.put(op)
            ccs.append(cc)
        serial = ccs[0]
        self.assertFalse(serial._prefetch_io_stepped())
        self.assertTrue(ccs[1]._prefetch_io_stepped())
        serial.prefetch_io_aux_thread = serial._start_storage_worker(
            "hicache-prefetch-io", serial.prefetch_io_aux_func
        )
        with self.assertLogs(cache_controller.logger, level="ERROR"):
            for cc in ccs:
                cc.prefetch_sync_thread = cc._start_storage_worker(
                    "hicache-prefetch-sync", cc.prefetch_sync_thread_func
                )
            for cc in ccs:
                cc.prefetch_sync_thread.join(timeout=30)
                self.assertFalse(cc.prefetch_sync_thread.is_alive())
        serial.storage_stop_event.set()
        serial.prefetch_io_aux_thread.join(timeout=30)
        self.assertFalse(serial.prefetch_io_aux_thread.is_alive())
        for rank, cc in enumerate(ccs):
            self.assertEqual(
                list(cc._storage_worker_failures), ["hicache-prefetch-sync"]
            )
            failure = cc._storage_worker_failures["hicache-prefetch-sync"]
            self.assertIn("settings differ across ranks", failure)
            self.assertIn("SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY", failure)
            self.assertEqual(len(group.calls[rank]), 1)
            self.assertTrue(cc.ack_prefetch_queue.empty())

    def test_same_settings_pass_the_agreement(self):
        group = _MinGroup(2)
        ccs = []
        for rank in range(2):
            cc = _controller(
                rank, group, SimpleNamespace(supports_concurrent_reads=True)
            )
            with _env(4, "edf", overlap=True):
                cc._read_prefetch_io_knobs()
            ccs.append(cc)
        threads = [threading.Thread(target=cc._agree_prefetch_io_knobs) for cc in ccs]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
            self.assertFalse(thread.is_alive())
        self.assertEqual(group.calls[0], [[4, 1, 1, -4, -1, -1]])
        self.assertEqual(group.calls[0], group.calls[1])


class TestConcurrentReadCapability(unittest.TestCase):
    def test_backends_declare_it(self):
        from sglang.srt.mem_cache.hicache_storage import (
            HiCacheStorageFailureInjector,
        )
        from sglang.srt.mem_cache.storage.fast_file.fast_file_store import (
            HiCacheFastFile,
        )

        self.assertFalse(HiCacheStorage.supports_concurrent_reads)
        self.assertTrue(HiCacheFile.supports_concurrent_reads)
        self.assertTrue(HiCacheFastFile.supports_concurrent_reads)
        for declared in (False, True):
            wrapped = SimpleNamespace(supports_concurrent_reads=declared)
            injector = HiCacheStorageFailureInjector(wrapped, 0.0, 0.0)
            self.assertIs(injector.supports_concurrent_reads, declared)
        injector = HiCacheStorageFailureInjector(SimpleNamespace(), 0.0, 0.0)
        self.assertFalse(injector.supports_concurrent_reads)

    def test_concurrent_reads_need_the_capability_at_startup(self):
        """Concurrency above 1, or the state overlap even at concurrency 1
        (a state read beside each KV read): the storage workers refuse to
        start (attach, reset) with a backend that does not declare
        concurrent reads, naming the setting. Concurrency 1 without the
        overlap starts, in either order."""
        for backend in (
            SimpleNamespace(),
            SimpleNamespace(supports_concurrent_reads=False),
        ):
            for settings, named in (
                (dict(concurrency=4), "SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY=4"),
                (
                    dict(concurrency=1, overlap=True),
                    "SGLANG_HICACHE_PREFETCH_STATE_OVERLAP=1",
                ),
            ):
                with self.subTest(backend=vars(backend), **settings):
                    cc = _controller(0, _MinGroup(1), backend)
                    with (
                        _env(**settings),
                        self.assertRaisesRegex(ValueError, "supports_concurrent_reads"),
                    ):
                        cc._start_storage_worker_threads()
                    self.assertEqual(cc._storage_worker_threads(), [])
                    with _env(**settings), self.assertRaisesRegex(ValueError, named):
                        cc._read_prefetch_io_knobs()
            for order in ("fifo", "edf"):
                # One reader at a time, also as the stepped IO ("edf").
                cc = _controller(0, _MinGroup(1), backend)
                with _env(1, order):
                    cc._read_prefetch_io_knobs()
                self.assertEqual(cc.prefetch_io_concurrency, 1)
                self.assertEqual(cc.prefetch_io_order, order)
                self.assertFalse(cc.prefetch_state_overlap)
        cc = _controller(
            0, _MinGroup(1), SimpleNamespace(supports_concurrent_reads=True)
        )
        with _env(1, overlap=True):
            cc._read_prefetch_io_knobs()
        self.assertTrue(cc.prefetch_state_overlap)


# The two-process gloo run: operations, IO concurrency and its bound.
GLOO_OPS = 20
GLOO_K = 4
GLOO_TIMEOUT_S = 90


def _gloo_spans(n_ops, seed=0):
    """The operation stream, identical on both ranks: random page ranges,
    some overlapping, some covering the missing page."""
    rng = random.Random(seed)
    spans = []
    for _ in range(n_ops):
        start = rng.randrange(0, NUM_PAGES - 1)
        spans.append((start, min(NUM_PAGES, start + rng.randint(1, 8))))
    return spans


def _rendezvous(directory):
    """A file rendezvous for the two ranks: unlike a TCP port picked in
    advance, no other process on the host can take it before rank 0
    binds it."""
    return "file://" + os.path.join(directory, "gloo-rendezvous")


def _gloo_rank(rank, init_method, store_dir, keys, spans, result_q):
    """One rank: the stepped IO with the controller's real _all_reduce over a
    gloo group, its own random arrival delays and read times, for each
    order; rank 0 reports both ranks' records."""
    import faulthandler

    faulthandler.dump_traceback_later(GLOO_TIMEOUT_S - 10, exit=False)
    try:
        torch.distributed.init_process_group(
            "gloo", init_method=init_method, rank=rank, world_size=2
        )
        # The completion group is a separate gloo group, as in the controller.
        group = torch.distributed.new_group(backend="gloo")
        runs = {}
        for order in ("fifo", "edf"):
            with _env():
                backend = HiCacheFile(_config(), file_path=store_dir)
            cc = _controller(rank, None, backend)
            calls = []

            def all_reduce(tensor, op, groups, cc=cc, calls=calls):
                HiCacheController._all_reduce(cc, tensor, op, groups)
                calls.append(tensor.tolist())

            cc._all_reduce = all_reduce
            cc.prefetch_completion_sync_groups = [group]
            io_rng = random.Random(1000 + rank)
            io_lock = threading.Lock()

            def slow_get(*args, inner=cc.page_get_func, rng=io_rng, lock=io_lock):
                with lock:
                    delay = rng.random() * 0.03
                time.sleep(delay)
                return inner(*args)

            cc.page_get_func = slow_get
            # The first two transfers wait for each other: two at once.
            stats = _track_transfers(cc, lambda: 0.0, meet=2)
            feed_rng = random.Random(100 + rank)
            with (
                _env(GLOO_K, order),
                patch.object(cache_controller, "STORAGE_BATCH_SIZE", BATCH),
            ):
                _start(cc)
                for op in _operations(keys, spans):
                    time.sleep(feed_rng.random() * 0.03)
                    op.start_time = time.monotonic()
                    cc.prefetch_buffer.put(op)
                acks = _acks_until_complete(cc, len(spans), timeout=60)
                _stop(cc)
            backend.close()
            runs[order] = {
                "acks": _summary(acks),
                "calls": calls,
                "dispatched": list(cc._prefetch_dispatch_queue.record),
                "max_inflight": stats["max"],
                "final": _final_tokens(acks),
                "buf": cc.storage_host_pool.buf.view(torch.int16).tolist(),
                "dead": cc.dead_storage_workers(),
            }
        gathered = [None, None]
        torch.distributed.all_gather_object(gathered, runs)
        torch.distributed.destroy_process_group()
        if rank == 0:
            result_q.put(("ok", gathered))
    except BaseException:
        result_q.put(("error", rank, traceback.format_exc()))
        raise


def _gloo_knob_rank(rank, init_method, concurrency, result_q):
    """One rank of the settings mismatch: the real _all_reduce over a gloo
    group, work pending for its mode; reports what its sync thread raised."""
    import faulthandler

    faulthandler.dump_traceback_later(GLOO_TIMEOUT_S - 10, exit=False)
    try:
        torch.distributed.init_process_group(
            "gloo", init_method=init_method, rank=rank, world_size=2
        )
        group = torch.distributed.new_group(backend="gloo")
        cc = _controller(rank, None, SimpleNamespace(supports_concurrent_reads=True))
        del cc._all_reduce  # the controller's own, over the gloo group
        cc.prefetch_completion_sync_groups = [group]
        with _env(concurrency):
            cc._read_prefetch_io_knobs()
        _pending_work(cc)
        try:
            cc.prefetch_sync_thread_func()
            outcome = "returned"
        except RuntimeError as exc:
            outcome = str(exc)
        torch.distributed.destroy_process_group()
        result_q.put(("ok", rank, outcome))
    except BaseException:
        result_q.put(("error", rank, traceback.format_exc()))
        raise


@unittest.skipUnless(
    torch.distributed.is_available() and torch.distributed.is_gloo_available(),
    "requires torch.distributed with gloo",
)
class TestTwoProcessGloo(_Store):
    def test_two_gloo_ranks_issue_the_same_steps(self):
        """Two processes on 127.0.0.1 with the real collective, K = 4, both
        orders: both complete every operation, publish identical acks,
        issue identical collectives, dispatch in the same order, read at
        most K and at least 2 operations at once, and end with identical
        host pool bytes and the expected token counts; no hang."""
        spans = _gloo_spans(GLOO_OPS)
        ctx = torch.multiprocessing.get_context("spawn")
        result_q = ctx.Queue()
        init_method = _rendezvous(tempfile.mkdtemp(dir=self.dir))
        procs = [
            ctx.Process(
                target=_gloo_rank,
                args=(rank, init_method, self.dir, self.keys, spans, result_q),
            )
            for rank in range(2)
        ]
        for proc in procs:
            proc.start()
        deadline = time.monotonic() + GLOO_TIMEOUT_S
        item = None
        try:
            while item is None and time.monotonic() < deadline:
                try:
                    item = result_q.get(timeout=1)
                except Empty:
                    if not any(proc.is_alive() for proc in procs):
                        try:
                            item = result_q.get(timeout=2)
                        except Empty:
                            pass
                        break
        finally:
            for proc in procs:
                proc.join(timeout=max(1.0, deadline - time.monotonic()))
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=5)
        self.assertIsNotNone(item, "no result: a rank hung or died")
        if item[0] != "ok":
            self.fail(f"rank {item[1]} raised:\n{item[2]}")
        gathered = item[1]

        expected = {}
        for i, (start, end) in enumerate(spans):
            stop_page = MISSING if start <= MISSING < end else end
            expected[f"r{i}"] = (stop_page - start) * PS
        for order in ("fifo", "edf"):
            with self.subTest(order=order):
                r0, r1 = (ranks[order] for ranks in gathered)
                self.assertEqual(r0["acks"], r1["acks"])
                self.assertEqual(r0["calls"], r1["calls"])
                self.assertEqual(r0["dispatched"], r1["dispatched"])
                self.assertEqual(
                    sorted(r0["dispatched"]), sorted(f"r{i}" for i in range(len(spans)))
                )
                self.assertEqual(r0["buf"], r1["buf"])
                for run in (r0, r1):
                    self.assertEqual(run["dead"], [])
                    self.assertTrue(
                        2 <= run["max_inflight"] <= GLOO_K, run["max_inflight"]
                    )
                    # An operation that read nothing has no progress ack in
                    # the stepped IO; its completed_tokens stays at 0.
                    self.assertEqual(
                        {rid: run["final"].get(rid, 0) for rid in expected}, expected
                    )
                    for rid in expected:
                        mine = [a for a in run["acks"] if a[0] == rid]
                        tokens = [a[1] for a in mine if a[1] is not None]
                        self.assertEqual(tokens, sorted(tokens))
                        self.assertEqual([bool(a[3]) for a in mine][-1:], [True])
                        self.assertEqual(sum(bool(a[3]) for a in mine), 1)

    def test_serial_and_stepped_ranks_fail_the_agreement_over_gloo(self):
        """One rank serial (1), one stepped (4), each with work that makes
        it issue its own mode's collective (they differ in size and dtype):
        with the real gloo collective both raise the settings mismatch at
        their first collective instead of a gloo error or a hang."""
        ctx = torch.multiprocessing.get_context("spawn")
        result_q = ctx.Queue()
        init_method = _rendezvous(tempfile.mkdtemp(dir=self.dir))
        procs = [
            ctx.Process(target=_gloo_knob_rank, args=(rank, init_method, k, result_q))
            for rank, k in enumerate((1, 4))
        ]
        for proc in procs:
            proc.start()
        results = {}
        deadline = time.monotonic() + GLOO_TIMEOUT_S
        try:
            while len(results) < 2 and time.monotonic() < deadline:
                exited = not any(proc.is_alive() for proc in procs)
                try:
                    # After both exited, a last wait for what they sent.
                    status, rank, outcome = result_q.get(timeout=2 if exited else 1)
                except Empty:
                    if exited:
                        break
                    continue
                if status != "ok":
                    self.fail(f"rank {rank} raised:\n{outcome}")
                results[rank] = outcome
        finally:
            for proc in procs:
                proc.join(timeout=max(1.0, deadline - time.monotonic()))
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=5)
        self.assertEqual(sorted(results), [0, 1], "a rank hung or died")
        for outcome in results.values():
            self.assertIn("settings differ across ranks", outcome)
            self.assertIn("SGLANG_HICACHE_PREFETCH_IO_CONCURRENCY", outcome)


if __name__ == "__main__":
    unittest.main()
