"""HiCache host pool released at checkpoint prepare and brought back at restore
(mem_cache/host_pool_checkpoint.py), in the restore or piece by piece on a
thread behind it (SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND), and the L3 attach
beside the PD transport build (disaggregation/checkpoint_transport.py,
overlap_l3).

GPU-free: a fake allocator stands in for the pages and the CUDA registration.
It keeps one residency bit per page and the set of registered (pointer, size)
ranges, and fails the way cudart does on a double register or unregister.
The real madvise/mincore/memfd behaviour is not covered by this suite; it
needs Linux. The one exception is TestPrivateThpRealPages (Linux only), which
runs the release and the restore on the real pages of a private THP buffer.
"""

import contextlib
import ctypes
import errno
import math
import mmap
import os
import sys
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation import checkpoint_transport as ct
from sglang.srt.disaggregation.utils import DisaggregationMode, TransferBackend
from sglang.srt.distributed.device_communicators import mooncake_transfer_engine as mte
from sglang.srt.managers.io_struct import (
    AttachHiCacheStorageReqOutput,
    CheckpointReqInput,
)
from sglang.srt.mem_cache import host_pool_checkpoint as hp
from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
from sglang.srt.mem_cache.pool_host.common import (
    _CUDA_HOST_REGISTERED_RANGES_ATTR as ATTR,
)
from sglang.srt.mem_cache.storage.mmap import alloc_mmap, mmap_allocator
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


# These tests build CPU tensors without naming the device. Another test in the
# same process may have left torch's default device set to cuda; pin it to CPU
# for this module and give the previous setting back afterwards.
_cpu_default_device = contextlib.ExitStack()


def setUpModule():
    _cpu_default_device.enter_context(torch.device("cpu"))


def tearDownModule():
    _cpu_default_device.close()


PAGE = hp.PAGE
_ENVS = (
    "SGLANG_CHECKPOINT_RELEASE_HOST_POOL",
    "SGLANG_CHECKPOINT_HOST_POOL_THREADS",
    "SGLANG_CHECKPOINT_RESTORE_OVERLAP_L3",
    "SGLANG_CHECKPOINT_DEFER_PD_TRANSPORT",
    "SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE",
    "SGLANG_HOST_IP",
    "MOONCAKE_LOCAL_HOSTNAME",
    "SGLANG_RUST_SERVER",
    "SGLANG_CHECKPOINT_RESTORE_KV_FILL",
    "SGLANG_CHECKPOINT_LOG_KV_REGIONS",
    "SGLANG_CHECKPOINT_KV_REGION_IMAGE",
    "SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS",
    "SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND",
)


class FakeOps:
    """Pages and CUDA registration of a fake allocator."""

    def __init__(self):
        self.lock = threading.Lock()
        self.resident = set()  # page addresses
        self.registered = {}  # ptr -> size
        self.kinds = {}  # (start, end) -> mapping kind
        self.calls = []
        self.fail_unregister = set()
        self.fail_register = set()
        self.fail_madvise = {}
        self.ignore_remove = False
        self.synced = 0
        self.devices = []

    def map(self, t: torch.Tensor, kind="shared"):
        lo = t.data_ptr() // PAGE * PAGE
        hi = (t.data_ptr() + t.nbytes + PAGE - 1) // PAGE * PAGE
        self.kinds[(lo, hi)] = kind
        for a in range(lo, hi, PAGE):
            self.resident.add(a)

    def register_like_boot(self, t: torch.Tensor, granularity=None):
        """What alloc_with_host_register leaves behind."""
        base, total = t.data_ptr(), t.nbytes
        step = total if granularity is None else granularity
        ranges = []
        for off in range(0, total, step):
            size = min(step, total - off)
            self.registered[base + off] = size
            ranges.append((base + off, size))
        setattr(t, ATTR, ranges)

    # -- HostOps interface
    def madvise(self, addr, length, advice):
        with self.lock:
            self.calls.append(("madvise", addr, length, advice))
            if advice in self.fail_madvise:
                return self.fail_madvise[advice]
            pages = range(addr, addr + length, PAGE)
            if advice in (hp.MADV_REMOVE, hp.MADV_DONTNEED):
                if not self.ignore_remove:
                    self.resident.difference_update(pages)
            elif advice == hp.MADV_POPULATE_WRITE:
                self.resident.update(pages)
            return 0

    def resident_fraction(self, addr, length):
        n = length // PAGE
        if n == 0:
            return 1.0
        with self.lock:
            return sum(a in self.resident for a in range(addr, addr + length, PAGE)) / n

    def mapping_kinds(self, addrs):
        out = []
        for addr in addrs:
            kind = "none"
            for (lo, hi), k in self.kinds.items():
                if lo <= addr < hi:
                    kind = k
            out.append(kind)
        return out

    def cuda_register(self, ptr, size):
        with self.lock:
            self.calls.append(("register", ptr, size))
            if ptr in self.fail_register:
                return 1
            if ptr in self.registered:
                return 712  # cudaErrorHostMemoryAlreadyRegistered
            # Pinning faults the pages in.
            self.resident.update(range(ptr // PAGE * PAGE, ptr + size, PAGE))
            self.registered[ptr] = size
            return 0

    def cuda_unregister(self, ptr):
        with self.lock:
            self.calls.append(("unregister", ptr))
            if ptr in self.fail_unregister:
                return 1
            if ptr not in self.registered:
                return 713  # cudaErrorHostMemoryNotRegistered
            del self.registered[ptr]
            return 0

    def cuda_error(self, rc):
        return f"err{rc}"

    def synchronize(self):
        self.synced += 1

    def current_device(self):
        return 5

    def set_device(self, device):
        with self.lock:
            self.devices.append(device)


def _page_aligned(nbytes: int) -> torch.Tensor:
    """A uint8 tensor that starts on a page boundary, nbytes long."""
    raw = torch.zeros(nbytes + PAGE, dtype=torch.uint8)
    off = (-raw.data_ptr()) % PAGE
    t = raw[off : off + nbytes]
    t._keep = raw  # the allocation outlives the view
    return t


class FakePool:
    """A host pool with the attributes the real ones carry."""

    def __init__(
        self, ops, name, layers, layer_bytes, *, layout="layer_first", kind="shared"
    ):
        self.pool_name = name
        self.pin_memory = True
        if layout == "layer_first":
            self.kv_buffer = [_page_aligned(layer_bytes) for _ in range(layers)]
            for t in self.kv_buffer:
                ops.map(t, kind)
                ops.register_like_boot(t)
            self.data_refs = [self.kv_buffer[i] for i in range(layers)]
            self.data_ptrs = torch.tensor(
                [x.data_ptr() for x in self.data_refs], dtype=torch.uint64
            )
        else:
            self.kv_buffer = _page_aligned(layers * layer_bytes)
            ops.map(self.kv_buffer, kind)
            ops.register_like_boot(self.kv_buffer, granularity=2 * layer_bytes)
            self.data_refs = []
            self.data_ptrs = None


class FakeScheduler:
    def __init__(self, pools, *, enable_storage=False, flush_ok=True):
        group = SimpleNamespace(entries=[SimpleNamespace(host_pool=p) for p in pools])
        self.tree_cache = SimpleNamespace(
            cache_controller=SimpleNamespace(
                mem_pool_host=group, enable_storage=enable_storage
            )
        )
        self.flush_ok = flush_ok
        self.flushes = []

    def flush_cache(self, empty_cache=True):
        self.flushes.append(empty_cache)
        return self.flush_ok


class _Case(unittest.TestCase):
    def setUp(self):
        saved = {k: os.environ.get(k) for k in _ENVS}

        def restore():
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        self.addCleanup(restore)
        for k in _ENVS:
            os.environ.pop(k, None)
        os.environ["SGLANG_CHECKPOINT_RELEASE_HOST_POOL"] = "1"
        os.environ["SGLANG_CHECKPOINT_HOST_POOL_THREADS"] = "4"
        self.ops = FakeOps()
        hp.set_ops(self.ops)
        self.addCleanup(hp.set_ops, None)

    def pools(self):
        # Two layer_first pools (one aliased through data_refs) and one page_first
        # pool registered in two chunks, as the DSv4 pools are.
        return [
            FakePool(self.ops, "swa", 3, 4 * PAGE),
            FakePool(self.ops, "c4", 2, 8 * PAGE),
            FakePool(self.ops, "c4_state", 4, 2 * PAGE, layout="page_first"),
        ]


class TestReleaseRestoreCycle(_Case):
    def test_cycle_returns_pages_and_restores_the_same_registration(self):
        pools = self.pools()
        s = FakeScheduler(pools)
        boot = dict(self.ops.registered)
        boot_attr = [list(getattr(t, ATTR)) for t in hp.registered_host_tensors(pools)]
        self.assertEqual(len(boot_attr), 6)  # 3 + 2 + 1; data_refs not counted twice

        with self.assertLogs(hp.logger, level="INFO") as logs:
            released = hp.release_host_pool(s)
        self.assertEqual(self.ops.synced, 1)
        self.assertEqual(s.flushes, [False])
        self.assertEqual(self.ops.registered, {})
        self.assertEqual(len(released.buffers), 6)
        self.assertEqual(released.nbytes, (3 * 4 + 2 * 8 + 4 * 2) * PAGE)
        for b in released.buffers:
            self.assertEqual(self.ops.resident_fraction(b.start, b.nbytes), 0.0)
            self.assertEqual(getattr(b.tensor, ATTR), [])
        self.assertIn("Checkpoint prepare phase=host_pool_release", logs.output[-1])
        self.assertIn("max_resident_after=0.0000", logs.output[-1])
        # Unregistered before any page was returned.
        kinds = [c[0] for c in self.ops.calls]
        self.assertLess(
            max(i for i, k in enumerate(kinds) if k == "unregister"),
            min(i for i, k in enumerate(kinds) if k == "madvise"),
        )
        self.assertTrue(
            all(c[3] == hp.MADV_REMOVE for c in self.ops.calls if c[0] == "madvise")
        )
        self.assertIs(s.released_host_pool, released)

        self.ops.calls.clear()
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.restore_host_pool(s)
        self.assertEqual(self.ops.registered, boot)
        self.assertEqual(
            [list(getattr(t, ATTR)) for t in hp.registered_host_tensors(pools)],
            boot_attr,
        )
        # Pages populated before the registration pins them; every task ran on
        # the scheduler's device.
        kinds = [c[0] for c in self.ops.calls]
        self.assertLess(
            max(i for i, k in enumerate(kinds) if k == "madvise"),
            min(i for i, k in enumerate(kinds) if k == "register"),
        )
        self.assertEqual(set(self.ops.devices), {5})
        lines = [l for l in logs.output if "phase=" in l]
        self.assertIn("phase=host_pool_populate", lines[0])
        self.assertIn("resident_before=0.0000", lines[0])
        self.assertIn("phase=host_pool_register", lines[1])
        self.assertIn("ptr_tables_checked=2", lines[1])
        self.assertIsNone(s.released_host_pool)

        # A second restore (redelivered request) changes nothing.
        self.ops.calls.clear()
        hp.restore_host_pool(s)
        self.assertEqual(self.ops.calls, [])

    def test_private_anonymous_buffers_use_dontneed(self):
        pool = FakePool(self.ops, "kv", 2, 4 * PAGE, kind="private_anon")
        hp.release_host_pool(FakeScheduler([pool]))
        advice = {c[3] for c in self.ops.calls if c[0] == "madvise"}
        self.assertEqual(advice, {hp.MADV_DONTNEED})

    def test_disabled_flag_touches_nothing(self):
        os.environ.pop("SGLANG_CHECKPOINT_RELEASE_HOST_POOL")
        pools = self.pools()
        s = FakeScheduler(pools)
        self.assertIsNone(hp.release_host_pool(s))
        self.assertEqual(s.flushes, [])
        self.assertEqual(self.ops.calls, [])
        self.assertEqual(len(self.ops.registered), 7)

    def test_two_pools_sharing_a_buffer_unregister_it_once(self):
        a = FakePool(self.ops, "a", 2, 4 * PAGE)
        b = SimpleNamespace(kv_buffer=a.kv_buffer[0], other=list(a.kv_buffer))
        released = hp.release_host_pool(FakeScheduler([a, b]))
        self.assertEqual(len(released.buffers), 2)
        self.assertEqual(sum(1 for c in self.ops.calls if c[0] == "unregister"), 2)


class TestReleaseRefusals(_Case):
    def assert_refused(self, s, pattern):
        with self.assertRaisesRegex(RuntimeError, pattern):
            hp.release_host_pool(s)

    def test_attached_l3_client_refuses(self):
        s = FakeScheduler(self.pools(), enable_storage=True)
        self.assert_refused(s, "L3 storage client is attached")
        self.assertEqual(s.flushes, [])
        self.assertEqual(len(self.ops.registered), 7)

    def test_flush_failure_refuses_before_anything_is_unregistered(self):
        s = FakeScheduler(self.pools(), flush_ok=False)
        self.assert_refused(s, "could not flush")
        self.assertEqual(len(self.ops.registered), 7)

    def test_file_backed_private_mapping_refuses_before_unregistering(self):
        pools = self.pools() + [
            FakePool(self.ops, "f", 1, 4 * PAGE, kind="private_file")
        ]
        self.assert_refused(FakeScheduler(pools), "private_file mapping")
        self.assertEqual(len(self.ops.registered), 8)
        self.assertNotIn("unregister", [c[0] for c in self.ops.calls])

    def test_unregister_failure_refuses(self):
        pools = self.pools()
        self.ops.fail_unregister.add(pools[1].kv_buffer[0].data_ptr())
        self.assert_refused(FakeScheduler(pools), "cudaHostUnregister")
        self.assertNotIn("madvise", [c[0] for c in self.ops.calls])

    def test_madvise_failure_refuses(self):
        self.ops.fail_madvise[hp.MADV_REMOVE] = 22
        self.assert_refused(FakeScheduler(self.pools()), "MADV_REMOVE")

    def test_pages_left_resident_refuse(self):
        self.ops.ignore_remove = True
        self.assert_refused(FakeScheduler(self.pools()), "still resident")


class TestRestoreFailures(_Case):
    def released(self):
        pools = self.pools()
        s = FakeScheduler(pools)
        hp.release_host_pool(s)
        self.ops.calls.clear()
        return pools, s

    def test_register_failure_fails_and_rolls_back_that_buffer(self):
        pools, s = self.released()
        bad = pools[2].kv_buffer  # two ranges; the second fails
        ranges = [
            r for b in s.released_host_pool.buffers if b.tensor is bad for r in b.ranges
        ]
        self.ops.fail_register.add(ranges[1][0])
        with self.assertRaisesRegex(
            RuntimeError, "re-registering the host pool failed"
        ):
            hp.restore_host_pool(s)
        self.assertNotIn(ranges[0][0], self.ops.registered)
        self.assertEqual(getattr(bad, ATTR), [])

    def test_changed_pointer_table_fails(self):
        pools, s = self.released()
        pools[0].data_ptrs.view(torch.int64)[1] += 4096
        with self.assertRaisesRegex(RuntimeError, "pointer table differs"):
            hp.restore_host_pool(s)

    def test_populated_from_outside_is_not_walked_again(self):
        pools, s = self.released()
        # What a restore helper that faulted the pages in from outside leaves.
        for b in s.released_host_pool.buffers:
            self.ops.resident.update(range(b.start, b.end, PAGE))
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.restore_host_pool(s)
        self.assertNotIn("madvise", [c[0] for c in self.ops.calls])
        self.assertIn("skipped=1", logs.output[0])
        self.assertEqual(len(self.ops.registered), 7)

    def test_missing_populate_only_costs_speed(self):
        pools, s = self.released()
        self.ops.fail_madvise[hp.MADV_POPULATE_WRITE] = 22  # EINVAL: kernel < 5.14
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.restore_host_pool(s)
        self.assertEqual(len(self.ops.registered), 7)
        self.assertIn("errno=Invalid argument", logs.output[0])


class TestUnregisteredPoolFence(_Case):
    """From the first unregistration at prepare until a restore registers the
    pool again, the L2 transfer engine refuses every transfer: a prepare or
    restore that failed must not leave the pool usable unregistered."""

    def scheduler(self, pools=None):
        s = FakeScheduler(self.pools() if pools is None else pools)
        self.engine = SimpleNamespace(host_pool_gate=None)
        s.tree_cache.cache_controller.l2_transfer_engine = self.engine
        return s

    def assert_refused(self):
        for operation in ("device_to_host", "host_to_device"):
            with self.assertRaisesRegex(RuntimeError, "not registered again"):
                self.engine.host_pool_gate(operation, [])

    def test_held_from_release_until_restore(self):
        s = self.scheduler()
        hp.release_host_pool(s)
        self.assert_refused()
        hp.restore_host_pool(s)
        self.assertIsNone(self.engine.host_pool_gate)

    def test_a_prepare_refused_before_unregistering_holds_nothing(self):
        pools = self.pools() + [
            FakePool(self.ops, "f", 1, 4 * PAGE, kind="private_file")
        ]
        s = self.scheduler(pools)
        with self.assertRaisesRegex(RuntimeError, "private_file mapping"):
            hp.release_host_pool(s)
        self.assertIsNone(self.engine.host_pool_gate)

    def test_a_prepare_that_failed_while_unregistering_keeps_it(self):
        pools = self.pools()
        self.ops.fail_unregister.add(pools[1].kv_buffer[0].data_ptr())
        s = self.scheduler(pools)
        with self.assertRaisesRegex(RuntimeError, "cudaHostUnregister"):
            hp.release_host_pool(s)
        self.assert_refused()

    def test_a_failed_synchronous_restore_keeps_it(self):
        for name in ("register", "pointer_table", "dontfork"):
            with self.subTest(name):
                self.ops = FakeOps()
                hp.set_ops(self.ops)
                pools = self.pools()
                if name == "dontfork":
                    # Restored by _Case with the other variables.
                    os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "2"
                    pools.append(
                        FakePool(self.ops, "p", 2, 4 * PAGE, kind="private_anon")
                    )
                s = self.scheduler(pools)
                hp.release_host_pool(s)
                if name == "register":
                    first = s.released_host_pool.buffers[0].ranges[0][0]
                    self.ops.fail_register.add(first)
                    pattern = "re-registering"
                elif name == "pointer_table":
                    pools[0].data_ptrs.view(torch.int64)[1] += 4096
                    pattern = "pointer table differs"
                else:
                    self.ops.fail_madvise = {hp.MADV_DONTFORK: errno.EINVAL}
                    pattern = "MADV_DONTFORK"
                with self.assertRaisesRegex(RuntimeError, pattern):
                    hp.restore_host_pool(s)
                self.assert_refused()
                self.assertIsNotNone(s.released_host_pool)

    def test_a_restore_that_failed_before_the_pool_keeps_it(self):
        """A restore can fail before it reaches the pool (here: the PD
        transport cannot get an IP); the pool stays unregistered and held."""
        s = self.scheduler()
        hp.release_host_pool(s)
        s.pd_transport_deferred = True
        s.hicache_storage_deferred = False
        with self.assertRaises(ValueError):
            ct.build_transport_on_restore(s, "not-an-ip")
        self.assert_refused()
        self.assertIsNotNone(s.released_host_pool)


class TestRestoreTiming(_Case):
    """The HOST_POOL_TIMING lines of the restore: one per buffer and stage."""

    def test_each_buffer_logs_its_populate_and_register(self):
        pools = self.pools()
        s = FakeScheduler(pools)
        boot = dict(self.ops.registered)
        hp.release_host_pool(s)
        buffers = list(s.released_host_pool.buffers)
        with (
            self.assertLogs(hp.logger, level="INFO") as logs,
            self.assertLogs(mmap_allocator.logger, level="INFO") as timing,
        ):
            hp.restore_host_pool(s)
        self.assertEqual(self.ops.registered, boot)
        lines = [l for l in logs.output if "phase=" in l]
        self.assertIn("threads=4", lines[0])
        populate = [l for l in timing.output if "path=restore stage=populate" in l]
        register = [l for l in timing.output if "path=restore stage=register " in l]
        self.assertEqual(len(populate), len(buffers))
        self.assertEqual(len(register), len(buffers))
        # threads= is the number of threads that ran that buffer's tasks: each
        # buffer here is one populate task and one register task.
        self.assertTrue(all("threads=1 " in l for l in populate + register))
        # The page_first buffer keeps its two boot ranges.
        self.assertEqual(sum("chunks=2" in l for l in register), 1)
        for b in buffers:
            self.assertTrue(any(f"addr={b.start:#x}" in l for l in populate))


class _HeldOps(FakeOps):
    """cudaHostRegister waits for the test: `allow(n)` lets n calls through,
    `go()` every one from then on. `entered` lists the pointers in call order."""

    def __init__(self):
        super().__init__()
        self.permits = threading.Semaphore(0)
        self.free = threading.Event()
        self.entered = []

    def allow(self, n=1):
        for _ in range(n):
            self.permits.release()

    def go(self):
        self.free.set()
        self.allow(256)

    def wait_entered(self, n, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            with self.lock:
                if len(self.entered) >= n:
                    return True
            time.sleep(0.005)
        return False

    def cuda_register(self, ptr, size):
        with self.lock:
            self.entered.append(ptr)
        if not self.free.is_set() and not self.permits.acquire(timeout=10):
            raise AssertionError("the test never let the registration run")
        return super().cuda_register(ptr, size)


class _OverlapOps(FakeOps):
    """Counts the cudaHostRegister calls in flight at once. Each call lasts a
    few milliseconds, so a second call made meanwhile would overlap it."""

    def __init__(self):
        super().__init__()
        self.in_flight = 0
        self.most = 0
        self.spans = []  # (enter, leave) of each call

    def cuda_register(self, ptr, size):
        with self.lock:
            self.in_flight += 1
            self.most = max(self.most, self.in_flight)
        tic = time.perf_counter()
        try:
            time.sleep(0.005)
            return super().cuda_register(ptr, size)
        finally:
            with self.lock:
                self.in_flight -= 1
                self.spans.append((tic, time.perf_counter()))


def _rows(nbytes: int, rows: int) -> torch.Tensor:
    """A page-aligned buffer of `rows` first-dimension rows."""
    flat = _page_aligned(nbytes)
    t = flat.view(rows, 1, 1, nbytes // rows)
    t._keep = flat
    return t


def _kv_pool(ops, rows, row_bytes, page_size, kind="shared"):
    """An MLA host pool as the transfer geometry sees it: page_first, one
    token row per host index, KV pages of `page_size` rows."""
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

    pool = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
    pool.pool_name, pool.pin_memory = "kv", True
    pool.layout, pool.page_size = "page_first", page_size
    pool.kv_buffer = _rows(rows * row_bytes, rows)
    ops.map(pool.kv_buffer, kind)
    ops.register_like_boot(pool.kv_buffer)
    pool.data_refs = [pool.kv_buffer]
    pool.data_ptrs = torch.tensor([pool.kv_buffer.data_ptr()], dtype=torch.uint64)
    return pool


def _mamba_pool(ops, slots, temporal_bytes, conv_bytes):
    """A Mamba host pool: one slot of the temporal and of the conv buffer per
    host index."""
    from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost

    pool = MambaPoolHost.__new__(MambaPoolHost)
    pool.pool_name, pool.pin_memory, pool.layout = "mamba", True, "page_first"
    pool.temporal_buffer = _rows(slots * temporal_bytes, slots)
    pool.conv_buffer = [_rows(slots * conv_bytes, slots)]
    pool.kv_buffer = [pool.temporal_buffer, *pool.conv_buffer]
    for t in pool.kv_buffer:
        ops.map(t)
        ops.register_like_boot(t)
    return pool


def _transfer(pool, *indices):
    return SimpleNamespace(host_pool=pool, host_indices=torch.tensor(indices))


class _BackgroundCase(_Case):
    """SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND with a fake allocator whose
    registration the test steps. The piece size counts pages here, not GiB."""

    def setUp(self):
        super().setUp()
        os.environ["SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND"] = "1"
        p = patch.object(hp, "_GIB", PAGE)
        p.start()
        self.addCleanup(p.stop)
        self.hold()

    def piece_pages(self, pages):
        """Pieces of `pages` pages instead of _PIECE_GIB (8) for this test."""
        p = patch.object(hp, "_PIECE_GIB", pages)
        p.start()
        self.addCleanup(p.stop)

    def hold(self):
        self.ops = _HeldOps()
        hp.set_ops(self.ops)
        # A test that fails early must not leave the thread waiting.
        self.addCleanup(self.ops.go)

    def released(self, pools=None, engine=True):
        pools = self.pools() if pools is None else pools
        s = FakeScheduler(pools)
        self.engine = SimpleNamespace(host_pool_gate=None)
        if engine:
            s.tree_cache.cache_controller.l2_transfer_engine = self.engine
        boot = dict(self.ops.registered)
        hp.release_host_pool(s)
        self.ops.calls.clear()
        return pools, s, boot

    def phases(self, logs):
        return [l.split("phase=")[1].split()[0] for l in logs.output if "phase=" in l]

    def finish(self, s):
        """Let every registration run and finish on the scheduler's poll."""
        attach = s.host_pool_background
        self.ops.go()
        if attach is not None:  # else a wait for the whole pool finished it
            attach.thread.join(timeout=5)
            self.assertFalse(attach.thread.is_alive())
            ct.poll_host_pool_background(s)
        return attach

    def in_background(self, fn):
        """Run fn on a thread; returns (thread, the list its exception lands in)."""
        errors = []

        def run():
            try:
                fn()
            except BaseException as e:
                errors.append(e)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, errors

    def assert_populated_before_registered(self, s_buffers):
        """Every whole page a registration covers was populated by an earlier
        call (the fake registration would fault it in, as pinning does)."""
        spans = [(b.start, b.end) for b in s_buffers]
        populated = set()
        for call in self.ops.calls:
            if call[0] == "madvise" and call[3] == hp.MADV_POPULATE_WRITE:
                populated.update(range(call[1], call[1] + call[2], PAGE))
            elif call[0] == "register":
                lo, hi = call[1], call[1] + call[2]
                for start, end in spans:
                    for a in range(max(lo, start), min(hi, end), PAGE):
                        self.assertIn(a, populated)


class TestBackgroundRestore(_BackgroundCase):
    """The restore returns first, the pool comes back on a thread, and what
    uses the pool waits for it. The pools here are of no class the transfer
    geometry knows, so their buffers keep the boot ranges."""

    def test_restore_returns_before_the_pool_is_registered(self):
        pools, s, boot = self.released()
        with (
            self.assertLogs(hp.logger, level="INFO") as logs,
            self.assertLogs(mmap_allocator.logger, level="INFO") as timing,
        ):
            hp.restore_host_pool(s, may_defer=True)
            attach = s.host_pool_background
            self.assertTrue(self.ops.wait_entered(1))
            self.assertEqual(self.ops.registered, {})
            self.assertIsNotNone(s.released_host_pool)
            self.assertEqual(self.engine.host_pool_gate, attach.wait)
            # The thread still runs: the scheduler's poll finishes nothing.
            ct.poll_host_pool_background(s)
            self.assertIs(s.host_pool_background, attach)
            # A redelivered restore starts no second thread.
            hp.restore_host_pool(s, may_defer=True)
            self.assertIs(s.host_pool_background, attach)
            attach.mark_ready()
            self.finish(s)
        self.assertEqual(self.ops.registered, boot)
        for b in attach.released.buffers:
            self.assertEqual(getattr(b.tensor, ATTR), b.ranges)
        self.assert_populated_before_registered(attach.released.buffers)
        self.assertEqual(set(self.ops.devices), {5})
        self.assertIsNone(s.released_host_pool)
        self.assertIsNone(s.host_pool_background)
        self.assertIsNone(self.engine.host_pool_gate)
        # The two phase lines of the synchronous restore, between the lines of
        # the background run.
        self.assertEqual(
            self.phases(logs),
            [
                "host_pool_background_start",
                "host_pool_background_first",
                "host_pool_populate",
                "host_pool_register",
                "host_pool_background",
            ],
        )
        start = [l for l in logs.output if "host_pool_background_start" in l][0]
        self.assertIn("chunks=7 ", start)
        register = [l for l in logs.output if "phase=host_pool_register" in l][0]
        self.assertIn("ranges=7 ptr_tables_checked=2", register)
        timing = [l for l in timing.output if "HOST_POOL_TIMING path=restore" in l]
        self.assertEqual(len(timing), 12)  # populate and register of 6 buffers
        self.assertTrue(all("stage=populate" in l for l in timing[:6]))
        self.assertFalse(any("threads=0 " in l for l in timing))
        self.assertIn("stage=register", timing[-1])
        self.assertIn("chunks=2", timing[-1])  # the page_first buffer's two ranges
        last = logs.output[-1]
        self.assertIn("chunks=7 ", last)
        self.assertRegex(last, r"first_chunk_after_ready_s=-?\d+\.\d{3} ")
        self.assertRegex(last, r"done_after_ready_s=\d+\.\d{3} ")
        self.assertRegex(last, r"usable_after_ready_s=\d+\.\d{3} ")
        self.assertIn("demand_chunks=0 waited_ops=0 ", last)
        self.assertIn("waited_max_s=0.000 waits=-", last)
        # A second poll finds nothing left.
        ct.poll_host_pool_background(s)

    def test_what_uses_the_pool_waits_for_the_registration(self):
        def transfer(s, operation):
            # A pool of an unknown class: the transfer needs its whole pool.
            pool = hp.host_pools(s.tree_cache)[0]
            self.engine.host_pool_gate(operation, [_transfer(pool, 0)])

        uses = {
            "device_to_host": lambda s: transfer(s, "device_to_host"),
            "host_to_device": lambda s: transfer(s, "host_to_device"),
            "l3_attach": lambda s: ct.wait_for_host_pool_background(s, "l3_attach"),
        }
        for operation, use in uses.items():
            with self.subTest(operation=operation):
                self.hold()
                pools, s, boot = self.released()
                hp.restore_host_pool(s, may_defer=True)
                self.assertTrue(self.ops.wait_entered(1))
                timer = threading.Timer(0.2, self.ops.go)
                timer.start()
                self.addCleanup(timer.cancel)
                with self.assertLogs(hp.logger, level="INFO") as logs:
                    use(s)
                    self.finish(s)
                self.assertEqual(self.ops.registered, boot)
                self.assertIsNone(s.released_host_pool)
                self.assertIsNone(self.engine.host_pool_gate)
                wait = [l for l in logs.output if "host_pool_background_wait" in l]
                self.assertEqual(len(wait), 1)
                self.assertIn(f"op={operation}", wait[0])
                self.assertIn("waited_ops=1 ", logs.output[-1])
                self.assertIn(f"waits={operation}:1", logs.output[-1])

    def test_a_transfer_of_an_unknown_pool_waits_for_every_piece(self):
        pools, s, boot = self.released()
        hp.restore_host_pool(s, may_defer=True)
        attach = s.host_pool_background
        stranger = SimpleNamespace(host_pool=object(), host_indices=torch.tensor([0]))
        self.assertEqual(attach._needed([stranger]), set(range(7)))
        # A pool the restore knows, with nothing released, needs nothing.
        attach.by_pool[id(stranger.host_pool)] = []
        self.assertEqual(attach._needed([stranger]), set())
        self.finish(s)

    def test_a_prepare_waits_for_the_pool_and_then_releases_it(self):
        pools, s, boot = self.released()
        hp.restore_host_pool(s, may_defer=True)
        self.assertTrue(self.ops.wait_entered(1))
        timer = threading.Timer(0.2, self.ops.go)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.release_host_pool(s)
        self.assertIn("waits=prepare:1", "".join(logs.output))
        self.assertIsNone(s.host_pool_background)
        # Every boot range was registered again and then unregistered.
        self.assertEqual(self.ops.registered, {})
        self.assertEqual(
            sorted(c[1] for c in self.ops.calls if c[0] == "unregister"), sorted(boot)
        )
        self.assertEqual(
            sum(len(b.ranges) for b in s.released_host_pool.buffers), len(boot)
        )

    def test_a_prepare_after_the_last_piece_waits_for_the_thread_to_end(self):
        """Every piece is registered but the thread has not ended (it still
        logs its stages). A prepare must wait for the thread and finish it
        there: otherwise the next poll's finish clears the new release
        record, and the next restore brings nothing back."""
        pools, s, boot = self.released()
        logging_stages = threading.Event()
        let_it_end = threading.Event()
        log_stages = hp.HostPoolBackgroundRestore._log_stages

        def held_log_stages(attach):
            logging_stages.set()
            if not let_it_end.wait(timeout=10):
                raise AssertionError("the test never let the thread end")
            log_stages(attach)

        self.addCleanup(let_it_end.set)
        with patch.object(hp.HostPoolBackgroundRestore, "_log_stages", held_log_stages):
            hp.restore_host_pool(s, may_defer=True)
            attach = s.host_pool_background
            self.ops.go()
            self.assertTrue(logging_stages.wait(timeout=5))
            self.assertEqual(attach.done_pieces, len(attach.pieces))
            self.assertEqual(self.ops.registered, boot)
            prepare, errors = self.in_background(lambda: hp.release_host_pool(s))
            prepare.join(timeout=0.3)
            self.assertTrue(prepare.is_alive(), "the prepare did not wait")
            self.assertIs(s.released_host_pool, attach.released)
            let_it_end.set()
            prepare.join(timeout=5)
        self.assertFalse(prepare.is_alive())
        self.assertEqual(errors, [])
        released = s.released_host_pool
        self.assertIsNotNone(released)
        self.assertIsNot(released, attach.released)
        self.assertIsNone(s.host_pool_background)
        # Released again: transfers are held until the next restore.
        self.assertIs(self.engine.host_pool_gate, hp._refuse_unregistered_host_pool)
        self.assertEqual(self.ops.registered, {})
        # The next scheduler iteration finds nothing to finish, and the next
        # restore brings the pool back.
        ct.poll_host_pool_background(s)
        self.assertIs(s.released_host_pool, released)
        hp.restore_host_pool(s)
        self.assertEqual(self.ops.registered, boot)
        self.assertIsNone(s.released_host_pool)
        self.assertIsNone(self.engine.host_pool_gate)

    def test_finish_clears_only_what_its_restore_owns(self):
        pools, s, boot = self.released()
        hp.restore_host_pool(s, may_defer=True)
        attach = s.host_pool_background
        self.ops.go()
        attach.thread.join(timeout=5)
        later = object()
        s.released_host_pool = later
        s.host_pool_background = None
        self.engine.host_pool_gate = gate = lambda operation, transfers: None
        attach.finish()
        self.assertIs(s.released_host_pool, later)
        self.assertIs(self.engine.host_pool_gate, gate)
        self.assertEqual(self.ops.registered, boot)

    def test_a_failure_is_raised_on_the_scheduler_thread_every_time(self):
        pools, s, boot = self.released()
        self.ops.fail_register.add(s.released_host_pool.buffers[0].ranges[0][0])
        self.ops.go()
        with self.assertLogs(hp.logger, level="ERROR") as logs:
            hp.restore_host_pool(s, may_defer=True)  # answers all the same
            s.host_pool_background.thread.join(timeout=5)
        self.assertIn("background populate and registration", logs.output[0])
        pool = hp.host_pools(s.tree_cache)[1]
        for use in (
            lambda: ct.poll_host_pool_background(s),
            lambda: self.engine.host_pool_gate("host_to_device", [_transfer(pool, 0)]),
            lambda: self.engine.host_pool_gate("device_to_host", []),
            lambda: ct.wait_for_host_pool_background(s, "l3_attach"),
            lambda: hp.release_host_pool(s),
            lambda: ct.poll_host_pool_background(s),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "in the background failed.*re-registering"
            ):
                use()
        # Still held: nothing may use the pool, and it is not released twice.
        self.assertIsNotNone(self.engine.host_pool_gate)
        self.assertIsNotNone(s.released_host_pool)
        self.assertIsNotNone(s.host_pool_background)

    def test_a_populate_failure_ends_it_unless_the_kernel_lacks_the_call(self):
        pools, s, boot = self.released()
        self.ops.fail_madvise[hp.MADV_POPULATE_WRITE] = errno.ENOMEM
        self.ops.go()
        with self.assertLogs(hp.logger, level="ERROR"):
            hp.restore_host_pool(s, may_defer=True)
            s.host_pool_background.thread.join(timeout=5)
        with self.assertRaisesRegex(RuntimeError, "populating the host pool failed"):
            ct.poll_host_pool_background(s)
        self.assertEqual(self.ops.registered, {})

        # EINVAL: no MADV_POPULATE_WRITE here; the registration faults pages in.
        self.hold()
        pools, s, boot = self.released()
        self.ops.fail_madvise[hp.MADV_POPULATE_WRITE] = errno.EINVAL
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.restore_host_pool(s, may_defer=True)
            self.finish(s)
        self.assertEqual(self.ops.registered, boot)
        populate = [l for l in logs.output if "phase=host_pool_populate" in l][0]
        self.assertIn(f"errno={os.strerror(errno.EINVAL)}", populate)

    def test_a_changed_pointer_table_fails_the_restore_itself(self):
        pools, s, boot = self.released()
        pools[0].data_ptrs.view(torch.int64)[1] += 4096
        with self.assertRaisesRegex(RuntimeError, "pointer table differs"):
            hp.restore_host_pool(s, may_defer=True)
        # Nothing was started: no thread, nothing registered, and the gate the
        # prepare set still refuses every transfer into the released pool.
        self.assertIsNone(getattr(s, "host_pool_background", None))
        with self.assertRaisesRegex(RuntimeError, "not registered again"):
            self.engine.host_pool_gate("host_to_device", [])
        self.assertEqual(self.ops.calls, [])
        self.assertIsNotNone(s.released_host_pool)

    def test_a_pointer_table_changed_meanwhile_ends_the_scheduler(self):
        pools, s, boot = self.released()
        hp.restore_host_pool(s, may_defer=True)
        attach = s.host_pool_background
        pools[0].data_ptrs.view(torch.int64)[1] += 4096
        self.ops.go()
        attach.thread.join(timeout=5)
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "pointer table differs"):
                ct.poll_host_pool_background(s)
        with self.assertRaisesRegex(RuntimeError, "pointer table differs"):
            self.engine.host_pool_gate("device_to_host", [])
        self.assertIsNotNone(self.engine.host_pool_gate)

    def test_without_the_env_the_restore_registers_before_it_returns(self):
        del os.environ["SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND"]
        pools, s, boot = self.released()
        self.ops.go()
        threads_before = threading.active_count()
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.restore_host_pool(s, may_defer=True)
        self.assertEqual(self.ops.registered, boot)
        self.assertIsNone(getattr(s, "host_pool_background", None))
        self.assertIsNone(self.engine.host_pool_gate)
        self.assertEqual(
            self.phases(logs), ["host_pool_populate", "host_pool_register"]
        )
        self.assertEqual(threading.active_count(), threads_before)

    def test_a_caller_that_needs_the_pool_gets_it_registered(self):
        pools, s, boot = self.released()
        self.ops.go()
        hp.restore_host_pool(s)  # background=False: e.g. beside the L3 attach
        self.assertEqual(self.ops.registered, boot)
        self.assertIsNone(getattr(s, "host_pool_background", None))

    def test_falls_back_when_transfers_cannot_be_held_or_l3_registers(self):
        def attached(s):
            s.tree_cache.cache_controller.enable_storage = True

        def deferred(s):
            s.hicache_storage_deferred = True

        def hisparse(s):
            s.enable_hisparse = True

        cases = [
            ("has no L2 transfer engine", False, lambda s: None),
            ("an L3 storage client registers", True, attached),
            ("an L3 storage client registers", True, deferred),
            ("HiSparse copies", True, hisparse),
        ]
        for message, engine, change in cases:
            with self.subTest(message=message, change=change.__name__):
                self.hold()
                self.ops.go()
                pools, s, boot = self.released(engine=engine)
                change(s)
                with self.assertLogs(hp.logger, level="WARNING") as logs:
                    hp.restore_host_pool(s, may_defer=True)
                self.assertIn("BACKGROUND not used", logs.output[0])
                self.assertIn(message, logs.output[0])
                self.assertEqual(self.ops.registered, boot)
                self.assertIsNone(getattr(s, "host_pool_background", None))


class TestBackgroundPieces(_BackgroundCase):
    """The buffers of the pools whose transfers are understood come back in
    pieces (_PIECE_GIB, pages here), and a transfer waits for the pieces its
    host indices fall into."""

    # A KV row of 3/4 page and KV pages of 2 rows: a copy unit is 1.5 pages,
    # so a piece may end every 3 pages (4 rows) only.
    ROW = 3 * PAGE // 4
    PIECE = 3 * PAGE

    def kv(self, rows=24, kind="shared"):
        return _kv_pool(self.ops, rows, self.ROW, 2, kind)

    def restore(self, pools, chunk_pages=4):
        self.piece_pages(chunk_pages)
        pools, s, boot = self.released(pools)
        hp.restore_host_pool(s, may_defer=True)
        return s, s.host_pool_background

    def piece_ranges(self, attach, buffer=0):
        return [
            (attach.pieces[i].ptr, attach.pieces[i].size)
            for i in attach.plans[buffer].pieces
        ]

    def test_a_buffer_comes_back_in_pieces_on_copy_units_and_pages(self):
        kv = self.kv()
        base, total = kv.kv_buffer.data_ptr(), kv.kv_buffer.nbytes
        with (
            self.assertLogs(hp.logger, level="INFO") as logs,
            self.assertLogs(mmap_allocator.logger, level="INFO") as timing,
        ):
            s, attach = self.restore([kv])
            buffers = attach.released.buffers
            self.finish(s)
        # 4 pages asked, 3 pages given: the largest multiple of the copy unit
        # and of the page.
        expected = [(base + off, self.PIECE) for off in range(0, total, self.PIECE)]
        self.assertEqual(len(expected), 6)
        self.assertEqual(self.piece_ranges(attach), expected)
        self.assertEqual(self.ops.registered, dict(expected))
        self.assertEqual(getattr(kv.kv_buffer, ATTR), expected)
        # In address order, each piece populated before it is registered.
        self.assertEqual(self.ops.entered, [p for p, _ in expected])
        self.assert_populated_before_registered(buffers)
        self.assertEqual(self.ops.resident_fraction(base, total), 1.0)
        start = [l for l in logs.output if "host_pool_background_start" in l][0]
        self.assertIn(f"chunks=6 chunk_bytes={4 * PAGE}", start)
        self.assertIn("stage=register", timing.output[-1])
        self.assertIn("chunks=6", timing.output[-1])
        self.assertIn("ranges=6 ptr_tables_checked=1", "".join(logs.output))

        # The next prepare unregisters the pieces, and a restore without the
        # thread registers the same ranges again.
        self.ops.calls.clear()
        released = hp.release_host_pool(s)
        self.assertEqual(self.ops.registered, {})
        self.assertEqual(released.buffers[0].ranges, expected)
        self.assertEqual(self.ops.resident_fraction(base, total), 0.0)
        del os.environ["SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND"]
        hp.restore_host_pool(s, may_defer=True)
        self.assertEqual(self.ops.registered, dict(expected))

    def test_the_last_piece_is_what_is_left_and_one_piece_may_be_all(self):
        s, attach = self.restore([self.kv(rows=20)])  # 15 pages: 4 pieces and 3 pages
        self.assertEqual(
            [size for _, size in self.piece_ranges(attach)],
            [self.PIECE] * 5,
        )
        self.finish(s)
        self.hold()
        s, attach = self.restore([self.kv(rows=18)], chunk_pages=7)  # 13.5 pages
        self.assertEqual(
            [size for _, size in self.piece_ranges(attach)],
            [2 * self.PIECE, 2 * self.PIECE, 3 * PAGE // 2],
        )
        self.finish(s)
        self.hold()
        s, attach = self.restore([self.kv(rows=8)], chunk_pages=64)
        self.assertEqual(len(self.piece_ranges(attach)), 1)
        self.finish(s)
        # A chunk smaller than a copy unit on a page still ends on one.
        self.hold()
        s, attach = self.restore([self.kv(rows=8)], chunk_pages=1)
        self.assertEqual(
            [size for _, size in self.piece_ranges(attach)], [self.PIECE] * 2
        )
        self.finish(s)

    def test_a_private_buffer_on_a_huge_page_ends_its_pieces_on_huge_pages(self):
        kv = self.kv()
        s = FakeScheduler([kv])
        s.tree_cache.cache_controller.l2_transfer_engine = SimpleNamespace(
            host_pool_gate=None
        )
        hp.release_host_pool(s)
        buf = s.released_host_pool.buffers[0]
        buf.kind = "private_anon"
        geometry = (1, 2)
        unit = math.lcm(2 * self.ROW, PAGE, hp._HUGE)
        with patch.object(torch.Tensor, "data_ptr", return_value=8 * hp._HUGE):
            fake = [(8 * hp._HUGE, kv.kv_buffer.nbytes)]
            buf.ranges = fake
            ranges, piece, row = hp._split_buffer(buf, geometry, 4 * unit + PAGE)
            self.assertEqual(piece, 4 * unit)
            # Smaller than a unit on huge pages: the page rule alone.
            ranges, piece, row = hp._split_buffer(buf, geometry, unit - PAGE)
            self.assertEqual(piece % self.PIECE, 0)
            self.assertLess(piece, unit)
        with patch.object(torch.Tensor, "data_ptr", return_value=8 * hp._HUGE + PAGE):
            buf.ranges = [(8 * hp._HUGE + PAGE, kv.kv_buffer.nbytes)]
            chunk = 4 * unit + 2 * self.PIECE
            ranges, piece, row = hp._split_buffer(buf, geometry, chunk)
            self.assertEqual(piece, chunk)  # off the boundary: the page rule alone

    def test_buffers_that_are_not_split_keep_their_boot_ranges(self):
        kv = self.kv()
        buf = hp.ReleasedBuffer(
            kv.kv_buffer, list(getattr(kv.kv_buffer, ATTR)), 0, 0, "shared"
        )
        boot = (list(buf.ranges), 0, 0)
        self.assertEqual(hp._split_buffer(buf, None, 4 * PAGE), boot)  # no geometry
        self.assertEqual(hp._split_buffer(buf, (1, 2), 0), boot)  # no chunk size
        base, total = buf.ranges[0]
        buf.ranges = [(base, total - PAGE)]  # not the whole tensor
        self.assertEqual(hp._split_buffer(buf, (1, 2), 4 * PAGE)[1], 0)
        buf.ranges = [(base, PAGE), (base + 2 * PAGE, total - 2 * PAGE)]  # a gap
        self.assertEqual(hp._split_buffer(buf, (1, 2), 4 * PAGE)[1], 0)
        # Layouts and pools whose transfers were not read for it.
        kv.layout = "layer_first"
        self.assertIsNone(hp._index_geometry(kv, kv.kv_buffer))
        kv.layout, kv.dcp_size = "page_first", 2
        self.assertIsNone(hp._index_geometry(kv, kv.kv_buffer))
        kv.dcp_size = 1
        self.assertEqual(hp._index_geometry(kv, kv.kv_buffer), (1, 2))
        self.assertIsNone(hp._index_geometry(kv, kv.kv_buffer[0]))
        self.assertIsNone(
            hp._index_geometry(FakePool(self.ops, "x", 1, PAGE), kv.kv_buffer)
        )

    def test_host_indices_name_the_pieces_a_copy_may_touch(self):
        # Pieces of 4 rows, copies of 2 rows from any row.
        plan = hp._BufferPlan([10, 11, 12], 4 * self.ROW, self.ROW, 1, 2)
        named = lambda *rows: plan.pieces_of(torch.tensor(rows))
        self.assertEqual(named(0, 1), {10})
        self.assertEqual(named(2, 3), {10})  # the last KV page of the piece
        self.assertEqual(named(0, 1, 2, 3, 4, 5), {10, 11})
        self.assertEqual(named(2, 3, 8, 9), {10, 12})
        self.assertEqual(named(10, 11), {12})  # the end of the buffer
        # A copy is addressed by the first index of its group and runs
        # `unit_rows` rows: one that starts off a KV page reaches the next piece.
        self.assertEqual(named(3), {10, 11})
        self.assertEqual(named(3, 4), {10, 11})
        self.assertEqual(named(11), {12})
        self.assertEqual(plan.pieces_of(torch.tensor([], dtype=torch.int64)), set())
        self.assertEqual(plan.pieces_of(None), set())
        self.assertEqual(plan.pieces_of(torch.tensor([6], dtype=torch.int32)), {11})
        # An indexer page per `page_size` host indices (the DSA sidecar).
        pages = hp._BufferPlan([0, 1], 2 * PAGE, PAGE, 64, 1)
        self.assertEqual(pages.pieces_of(torch.tensor([0, 127])), {0})
        self.assertEqual(pages.pieces_of(torch.tensor([128])), {1})
        # A buffer that kept its boot ranges: all of it, whatever the indices.
        whole = hp._BufferPlan([3, 4])
        self.assertEqual(whole.pieces_of(None), {3, 4})

    def test_the_slot_allocators_hand_rows_out_lowest_first_after_a_flush(self):
        """What the order of the pieces relies on: after the flush of a
        prepare (clear), a host pool hands its slots out from 0 upwards, and a
        freed slot is not handed out again before the pool has been through."""
        from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
        from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

        kv = MLATokenToKVPoolHost.__new__(MLATokenToKVPoolHost)
        kv.size, kv.page_size, kv.device = 16, 2, "cpu"
        mamba = MambaPoolHost.__new__(MambaPoolHost)
        mamba.size, mamba.page_size, mamba.device = 8, 1, "cpu"
        for pool, step in ((kv, 4), (mamba, 2)):
            with self.subTest(pool=type(pool).__name__):
                pool.lock = threading.RLock()
                pool.clear()
                first = pool.alloc(step)
                self.assertEqual(first.tolist(), list(range(step)))
                self.assertEqual(pool.alloc(step).tolist(), list(range(step, 2 * step)))
                pool.free(first)
                self.assertEqual(
                    pool.alloc(step).tolist(), list(range(2 * step, 3 * step))
                )
                pool.clear()
                self.assertEqual(pool.alloc(step).tolist(), list(range(step)))

    def test_a_transfer_waits_for_its_pieces_only_and_they_go_first(self):
        kv = self.kv()
        with self.assertLogs(hp.logger, level="INFO") as logs:
            s, attach = self.restore([kv])
            ranges = self.piece_ranges(attach)
            gate = self.engine.host_pool_gate
            self.ops.allow(1)  # piece 0
            self.assertTrue(self.ops.wait_entered(2))  # piece 1 is being registered
            # Rows of the registered piece, to its last KV page: no wait.
            gate("device_to_host", [_transfer(kv, 0, 1, 2, 3)])
            gate("host_to_device", [_transfer(kv, 2, 3)])
            self.assertEqual(attach.waits, {})
            # Rows 16..19 are piece 4: asked for, done after the piece in
            # flight, before pieces 2 and 3.
            waiter, errors = self.in_background(
                lambda: gate("device_to_host", [_transfer(kv, 16, 17, 18, 19)])
            )
            waiter.join(timeout=0.2)
            self.assertTrue(waiter.is_alive())
            self.ops.allow(1)  # piece 1
            self.assertTrue(self.ops.wait_entered(3))
            self.assertEqual(self.ops.entered[2], ranges[4][0])
            waiter.join(timeout=0.2)
            self.assertTrue(waiter.is_alive())
            self.ops.allow(1)  # piece 4
            waiter.join(timeout=5)
            self.assertFalse(waiter.is_alive())
            self.assertEqual(errors, [])
            # The transfer went on with pieces 2, 3 and 5 still to come.
            self.assertTrue(self.ops.wait_entered(4))
            self.assertEqual(
                set(self.ops.registered), {ranges[i][0] for i in (0, 1, 4)}
            )
            self.assertIsNotNone(self.engine.host_pool_gate)
            self.assertEqual(getattr(kv.kv_buffer, ATTR), [])
            self.finish(s)
        self.assertEqual(self.ops.entered, [ranges[i][0] for i in (0, 1, 4, 2, 3, 5)])
        # The registration attribute is in address order all the same.
        self.assertEqual(getattr(kv.kv_buffer, ATTR), ranges)
        wait = [l for l in logs.output if "host_pool_background_wait" in l]
        self.assertEqual(len(wait), 1)
        self.assertIn("op=device_to_host chunks=1 demanded=1", wait[0])
        last = logs.output[-1]
        self.assertIn("chunks=6 ", last)
        self.assertIn("demand_chunks=1 waited_ops=1 ", last)
        self.assertIn("waits=device_to_host:1", last)
        self.assertNotIn("waited_max_s=0.000", last)

    def test_a_transfer_across_a_piece_boundary_waits_for_both_pieces(self):
        kv = self.kv()
        s, attach = self.restore([kv])
        ranges = self.piece_ranges(attach)
        gate = self.engine.host_pool_gate
        # Rows 14..17: the last KV page of piece 3 and the first of piece 4.
        waiter, errors = self.in_background(
            lambda: gate("host_to_device", [_transfer(kv, 14, 15, 16, 17)])
        )
        self.assertTrue(self.ops.wait_entered(1))
        while not attach.demand and waiter.is_alive():
            time.sleep(0.005)
        self.ops.allow(1)  # piece 0, in flight when the transfer came
        self.ops.allow(1)  # piece 3
        self.assertTrue(self.ops.wait_entered(3))
        waiter.join(timeout=0.2)
        self.assertTrue(waiter.is_alive())  # piece 4 is still missing
        self.ops.allow(1)
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(self.ops.entered[:3], [ranges[i][0] for i in (0, 3, 4)])
        self.assertEqual(attach.demand_pieces, 2)
        self.finish(s)
        self.assertEqual(self.ops.registered, dict(ranges))

    def test_a_batch_is_one_piece_of_each_buffer(self):
        """The first write after a restore takes the lowest rows of every
        buffer (the slot allocators hand out torch.arange order after the flush): it needs
        the first piece of each, which is the first batch."""
        kv = self.kv()
        mamba = _mamba_pool(self.ops, 6, PAGE, PAGE // 4)
        s, attach = self.restore([kv, mamba])
        self.assertEqual([len(p.pieces) for p in attach.plans], [6, 2, 1])
        first = {self.piece_ranges(attach, b)[0][0] for b in range(3)}
        # One registration at a time: the first piece of the batch is in
        # flight, the other two are taken and wait for it.
        self.assertTrue(self.ops.wait_entered(1))
        self.assertFalse(self.ops.wait_entered(2, timeout=0.1))
        self.assertIn(self.ops.entered[0], first)
        write = [_transfer(kv, 0, 1), _transfer(mamba, 0)]
        self.assertEqual(
            attach._needed(write), {plan.pieces[0] for plan in attach.plans}
        )
        waiter, errors = self.in_background(
            lambda: self.engine.host_pool_gate("device_to_host", write)
        )
        self.ops.allow(3)
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(attach.demand_pieces, 0)  # in flight already: nothing moved
        self.assertEqual(set(self.ops.entered[:3]), first)
        # The conv buffer was one piece: registered whole, its attribute is back.
        self.assertTrue(self.ops.wait_entered(4))
        self.assertEqual(len(getattr(mamba.conv_buffer[0], ATTR)), 1)
        self.assertEqual(getattr(mamba.temporal_buffer, ATTR), [])
        # A Mamba slot names its piece of the temporal and of the conv buffer.
        self.assertEqual(
            attach._needed([_transfer(mamba, 5)]),
            {attach.plans[1].pieces[1], attach.plans[2].pieces[0]},
        )
        self.finish(s)
        self.assertEqual(len(self.ops.registered), 9)
        self.assertEqual(len(getattr(mamba.temporal_buffer, ATTR)), 2)

    def test_one_thread_takes_the_buffers_in_turn(self):
        os.environ["SGLANG_CHECKPOINT_HOST_POOL_THREADS"] = "1"
        kv = self.kv(rows=8)
        mamba = _mamba_pool(self.ops, 6, PAGE, PAGE // 4)
        s, attach = self.restore([kv, mamba])
        order = [(p.buffer, p.ptr) for p in attach.pieces]
        self.finish(s)
        by_ptr = {ptr: b for b, ptr in order}
        self.assertEqual([by_ptr[p] for p in self.ops.entered], [0, 1, 2, 0, 1])

    def test_registrations_never_overlap_and_pause_between_pieces(self):
        """Populate runs on the restore's threads, but no two cudaHostRegister
        calls run at once, and the thread pauses _PIECE_YIELD_S after each so
        that another thread's CUDA call gets in between."""
        self.ops = _OverlapOps()
        hp.set_ops(self.ops)
        kv = self.kv()
        mamba = _mamba_pool(self.ops, 6, PAGE, PAGE // 4)
        s, attach = self.restore([kv, mamba])
        self.assertEqual(attach.width, 3)  # a batch takes a piece of each buffer
        attach.thread.join(timeout=10)
        self.assertFalse(attach.thread.is_alive())
        ct.poll_host_pool_background(s)
        self.assertIsNone(s.host_pool_background)
        self.assertEqual(len(self.ops.registered), 9)
        self.assertEqual(self.ops.most, 1)
        spans = sorted(self.ops.spans)
        gaps = [b[0] - a[1] for a, b in zip(spans, spans[1:])]
        self.assertTrue(all(g >= 0.9 * hp._PIECE_YIELD_S for g in gaps), gaps)

    def test_a_failed_piece_ends_it_with_the_earlier_pieces_registered(self):
        kv = self.kv()
        s, attach = self.restore([kv])
        ranges = self.piece_ranges(attach)
        # The piece the transfer asks for fails, right after piece 0 (in flight
        # when it asked). The transfer must be queued first: else its piece
        # races with the failure.
        self.ops.fail_register.add(ranges[5][0])
        gate = self.engine.host_pool_gate
        waiter, errors = self.in_background(
            lambda: gate("device_to_host", [_transfer(kv, 20)])  # piece 5
        )
        self.assertTrue(self.ops.wait_entered(1))
        while not attach.demand and waiter.is_alive():
            time.sleep(0.005)
        with self.assertLogs(hp.logger, level="ERROR"):
            self.ops.go()
            attach.thread.join(timeout=5)
        waiter.join(timeout=5)
        self.assertFalse(waiter.is_alive())
        # The waiting transfer was not let through: it raised.
        self.assertEqual(len(errors), 1)
        self.assertRegex(str(errors[0]), "in the background failed.*re-registering")
        with self.assertRaisesRegex(RuntimeError, "in the background failed"):
            gate("device_to_host", [_transfer(kv, 0)])  # a registered piece, too
        with self.assertRaisesRegex(RuntimeError, "in the background failed"):
            ct.poll_host_pool_background(s)
        self.assertEqual(getattr(kv.kv_buffer, ATTR), [])
        self.assertIsNotNone(self.engine.host_pool_gate)

    def test_a_prepare_while_pieces_are_left_waits_for_all_of_them(self):
        kv = self.kv()
        s, attach = self.restore([kv])
        ranges = self.piece_ranges(attach)
        self.ops.allow(2)
        self.assertTrue(self.ops.wait_entered(3))
        timer = threading.Timer(0.2, self.ops.go)
        timer.start()
        self.addCleanup(timer.cancel)
        self.ops.calls.clear()
        with self.assertLogs(hp.logger, level="INFO") as logs:
            released = hp.release_host_pool(s)
        text = "".join(logs.output)
        self.assertIn("op=prepare chunks=4 demanded=0", text)
        self.assertIn("demand_chunks=0 waited_ops=1 ", text)
        self.assertIsNone(s.host_pool_background)
        self.assertEqual(self.ops.registered, {})
        self.assertEqual(
            sorted(c[1] for c in self.ops.calls if c[0] == "unregister"),
            [p for p, _ in ranges],
        )
        self.assertEqual(released.buffers[0].ranges, ranges)

    def test_unsplit_buffers_make_a_transfer_wait_for_its_whole_pool(self):
        # No piece size (as for a pool of no known geometry): boot ranges.
        kv = self.kv()
        mamba = _mamba_pool(self.ops, 6, PAGE, PAGE // 4)
        s, attach = self.restore([kv, mamba], chunk_pages=0)
        self.assertEqual([len(p.pieces) for p in attach.plans], [1, 1, 1])
        self.assertEqual(
            self.piece_ranges(attach), [(kv.kv_buffer.data_ptr(), kv.kv_buffer.nbytes)]
        )
        self.assertEqual(attach._needed([_transfer(kv, 0)]), {0})
        self.assertEqual(attach._needed([_transfer(mamba, 0)]), {1, 2})
        self.finish(s)
        self.assertEqual(len(self.ops.registered), 3)

    def test_a_buffer_two_pools_share_is_not_split(self):
        kv = self.kv()
        other = SimpleNamespace(pool_name="alias", kv_buffer=kv.kv_buffer)
        s, attach = self.restore([kv, other])
        self.assertEqual(len(attach.pieces), 1)
        self.assertEqual(attach._needed([_transfer(other, 0)]), {0})
        self.finish(s)


class TestBackgroundPrivateThpBuffers(_BackgroundCase):
    """SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS > 0 with the background
    restore: the restore sets the boot flags again on the private buffers
    before it starts the thread."""

    FLAGS = (hp.MADV_DONTFORK, hp.MADV_HUGEPAGE)

    def setUp(self):
        super().setUp()
        os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "8"

    def mixed_pools(self):
        return [
            FakePool(self.ops, "kv", 2, 4 * PAGE, kind="private_anon"),
            FakePool(self.ops, "mamba", 2, 4 * PAGE),
        ]

    def test_the_restore_advises_private_buffers_before_the_thread_starts(self):
        pools, s, boot = self.released(self.mixed_pools())
        buffers = list(s.released_host_pool.buffers)
        started = threading.Thread.start

        def noted_start(thread):
            self.ops.calls.append(("thread_start",))
            return started(thread)

        with patch.object(threading.Thread, "start", noted_start):
            hp.restore_host_pool(s, may_defer=True)
        self.finish(s)
        self.assertEqual(self.ops.registered, boot)
        advised = [
            c for c in self.ops.calls if c[0] == "madvise" and c[3] in self.FLAGS
        ]
        expected = []
        for b in buffers:
            if b.kind == "private_anon":
                expected.append(("madvise", b.start, b.nbytes, hp.MADV_DONTFORK))
                expected.append(("madvise", b.start, b.nbytes, hp.MADV_HUGEPAGE))
        self.assertEqual(len(expected), 4)
        self.assertEqual(advised, expected)
        kinds = [c[3] if c[0] == "madvise" else c[0] for c in self.ops.calls]
        self.assertLess(
            max(i for i, k in enumerate(kinds) if k in self.FLAGS),
            kinds.index("thread_start"),
        )
        self.assertLess(
            kinds.index("thread_start"),
            min(i for i, k in enumerate(kinds) if k == hp.MADV_POPULATE_WRITE),
        )

    def test_a_dontfork_failure_fails_the_restore_itself(self):
        pools, s, boot = self.released(self.mixed_pools())
        self.ops.fail_madvise = {hp.MADV_DONTFORK: errno.EINVAL}
        self.ops.go()
        with self.assertRaisesRegex(RuntimeError, "MADV_DONTFORK"):
            hp.restore_host_pool(s, may_defer=True)
        # Nothing was started: no thread, nothing populated or registered,
        # the release is still on record, and transfers are still refused.
        self.assertIsNone(getattr(s, "host_pool_background", None))
        with self.assertRaisesRegex(RuntimeError, "not registered again"):
            self.engine.host_pool_gate("device_to_host", [])
        self.assertEqual(self.ops.registered, {})
        self.assertFalse(any(c[0] == "register" for c in self.ops.calls))
        self.assertFalse(
            any(
                c[0] == "madvise" and c[3] == hp.MADV_POPULATE_WRITE
                for c in self.ops.calls
            )
        )
        self.assertIsNotNone(s.released_host_pool)


class TestTransferEngineGate(unittest.TestCase):
    """Both submissions of the L2 transfer engine pass the gate, with their
    transfers, before they prepare or submit anything."""

    def engine(self):
        # Without __init__: it creates device streams.
        engine = object.__new__(L2TransferEngine)
        engine.host_pool_gate = None
        return engine

    def test_no_gate_is_a_no_op(self):
        self.engine().wait_host_pool("device_to_host", [])

    def test_submissions_call_the_gate_first(self):
        engine = self.engine()
        seen = []

        def gate(operation, transfers):
            seen.append((operation, transfers))
            raise RuntimeError("held")

        engine.host_pool_gate = gate
        writes, loads = [object()], [object()]
        with patch.object(
            L2TransferEngine, "_start_event", side_effect=AssertionError("submitted")
        ):
            with self.assertRaisesRegex(RuntimeError, "held"):
                engine.submit_device_to_host(writes)
            with self.assertRaisesRegex(RuntimeError, "held"):
                engine.submit_host_to_device(loads, layer_num=1)
        self.assertEqual(seen, [("device_to_host", writes), ("host_to_device", loads)])


class TestPrivateThpBuffers(_Case):
    """Buffers of SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS > 0: private
    anonymous mappings that carry MADV_DONTFORK and MADV_HUGEPAGE from boot."""

    FLAGS = (hp.MADV_DONTFORK, hp.MADV_HUGEPAGE)

    def advised(self):
        return [c for c in self.ops.calls if c[0] == "madvise" and c[3] in self.FLAGS]

    def cycle(self, pools):
        s = FakeScheduler(pools)
        boot = dict(self.ops.registered)
        released = hp.release_host_pool(s)
        buffers = list(released.buffers)
        self.ops.calls.clear()
        with self.assertLogs(hp.logger, level="INFO") as logs:
            hp.restore_host_pool(s)
        self.assertEqual(self.ops.registered, boot)
        return buffers, logs.output

    def test_restore_advises_private_buffers_before_populating_them(self):
        os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "8"
        # A buffer whose private allocation failed at boot fell back to the
        # shared mapping: the two kinds can sit side by side.
        private = FakePool(self.ops, "kv", 2, 4 * PAGE, kind="private_anon")
        shared = FakePool(self.ops, "mamba", 2, 4 * PAGE)
        buffers, logs = self.cycle([private, shared])
        self.assertEqual(
            [b.kind for b in buffers], ["private_anon"] * 2 + ["shared"] * 2
        )
        expected = []
        for b in buffers[:2]:
            expected.append(("madvise", b.start, b.nbytes, hp.MADV_DONTFORK))
            expected.append(("madvise", b.start, b.nbytes, hp.MADV_HUGEPAGE))
        self.assertEqual(self.advised(), expected)
        # Both flags are on before the first page is faulted in.
        kinds = [c[3] if c[0] == "madvise" else c[0] for c in self.ops.calls]
        self.assertLess(
            max(i for i, k in enumerate(kinds) if k in self.FLAGS),
            min(i for i, k in enumerate(kinds) if k == hp.MADV_POPULATE_WRITE),
        )
        populated = {c[1] for c in self.ops.calls if c[3:] == (hp.MADV_POPULATE_WRITE,)}
        self.assertEqual(populated, {b.start for b in buffers})
        line = [l for l in logs if "set again" in l]
        self.assertEqual(len(line), 1)
        self.assertIn("2 private host pool buffers", line[0])
        self.assertIn(f"({8 * PAGE} bytes)", line[0])
        self.assertIn("hugepage_errno=-", line[0])

    def test_variable_unset_leaves_every_buffer_unadvised(self):
        # 0 (the default) is today's behaviour, whatever the mapping kind.
        for value in (None, "0"):
            with self.subTest(value=value):
                if value is not None:
                    os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = value
                private = FakePool(self.ops, "kv", 2, 4 * PAGE, kind="private_anon")
                shared = FakePool(self.ops, "mamba", 2, 4 * PAGE)
                _, logs = self.cycle([private, shared])
                self.assertEqual(self.advised(), [])
                self.assertFalse(any("set again" in l for l in logs))
                advice = {c[3] for c in self.ops.calls if c[0] == "madvise"}
                self.assertEqual(advice, {hp.MADV_POPULATE_WRITE})

    def test_flags_cover_the_partial_pages_the_release_keeps(self):
        os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "8"
        # Registered bytes that start and end inside a page: the release
        # returns the whole pages between, the flags go on every page that
        # holds a registered byte.
        raw = _page_aligned(6 * PAGE)
        t = raw[100 : 5 * PAGE + 50]
        t._keep = raw
        self.ops.map(t, "private_anon")
        self.ops.register_like_boot(t)
        base = raw.data_ptr()
        pool = SimpleNamespace(pool_name="kv", kv_buffer=t)
        s = FakeScheduler([pool])
        boot = dict(self.ops.registered)

        released = hp.release_host_pool(s)
        (buf,) = released.buffers
        self.assertEqual((buf.start, buf.end), (base + PAGE, base + 5 * PAGE))
        self.assertEqual(
            [c[1:] for c in self.ops.calls if c[0] == "madvise"],
            [(base + PAGE, 4 * PAGE, hp.MADV_DONTNEED)],
        )
        self.assertEqual(self.ops.resident, {base, base + 5 * PAGE})

        self.ops.calls.clear()
        hp.restore_host_pool(s)
        self.assertEqual(
            self.advised(),
            [
                ("madvise", base, 6 * PAGE, hp.MADV_DONTFORK),
                ("madvise", base, 6 * PAGE, hp.MADV_HUGEPAGE),
            ],
        )
        self.assertIn(
            ("madvise", base + PAGE, 4 * PAGE, hp.MADV_POPULATE_WRITE), self.ops.calls
        )
        self.assertEqual(self.ops.resident, {base + i * PAGE for i in range(6)})
        self.assertEqual(self.ops.registered, boot)

    def test_dontfork_failure_fails_the_restore_before_any_registration(self):
        os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "8"
        pool = FakePool(self.ops, "kv", 2, 4 * PAGE, kind="private_anon")
        s = FakeScheduler([pool])
        released = hp.release_host_pool(s)
        self.ops.calls.clear()
        self.ops.fail_madvise = {hp.MADV_DONTFORK: 22}
        with self.assertRaisesRegex(RuntimeError, "MADV_DONTFORK"):
            hp.restore_host_pool(s)
        self.assertEqual(self.ops.registered, {})
        self.assertFalse(any(c[0] == "register" for c in self.ops.calls))
        # Still released: a retry of the restore starts from the same state.
        self.assertIs(s.released_host_pool, released)

    def test_hugepage_failure_only_costs_the_huge_pages(self):
        os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "8"
        pool = FakePool(self.ops, "kv", 2, 4 * PAGE, kind="private_anon")
        self.ops.fail_madvise = {hp.MADV_HUGEPAGE: 22}
        _, logs = self.cycle([pool])
        line = [l for l in logs if "set again" in l]
        self.assertEqual(len(line), 1)
        self.assertIn(f"hugepage_errno={os.strerror(22)}", line[0])
        self.assertEqual(len(self.advised()), 4)


class _RealPageOps(hp.HostOps):
    """The real madvise, mincore and /proc/self/maps; CUDA left out."""

    def __init__(self):
        super().__init__()
        self.registered = {}

    def cuda_register(self, ptr, size):
        self.registered[ptr] = size
        return 0

    def cuda_unregister(self, ptr):
        del self.registered[ptr]
        return 0

    def synchronize(self):
        pass

    def current_device(self):
        return None


@unittest.skipUnless(sys.platform == "linux", "real madvise/mincore: Linux only")
class TestPrivateThpRealPages(_Case):
    """release_host_pool and restore_host_pool on the pages of a buffer that
    alloc_mmap mapped private (MADV_DONTFORK, MADV_HUGEPAGE), with registered
    bytes that start and end off the page and the 2 MiB boundaries."""

    THP = 2 * 1024 * 1024
    MADV_DOFORK = 11
    MADV_NOHUGEPAGE = 15

    def setUp(self):
        super().setUp()
        if not mmap_allocator._has_madv_populate_write():
            self.skipTest("kernel without MADV_POPULATE_WRITE")
        self.ops = _RealPageOps()
        hp.set_ops(self.ops)
        os.environ["SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS"] = "4"
        self.assertEqual(PAGE, mmap.PAGESIZE)

    def resident(self, addr, npages):
        vec = (ctypes.c_ubyte * npages)()
        self.assertEqual(self.ops._libc.mincore(addr, npages * PAGE, vec), 0)
        return [v & 1 for v in vec]

    def vm_flags(self, addr):
        """VmFlags of the VMA that holds addr (/proc/self/smaps)."""
        inside = False
        with open("/proc/self/smaps") as f:
            for line in f:
                head = line.split(None, 1)[0]
                if "-" in head and not head.endswith(":"):
                    lo, hi = (int(x, 16) for x in head.split("-"))
                    inside = lo <= addr < hi
                elif inside and head == "VmFlags:":
                    return line.split()[1:]
        self.fail(f"no VMA at {addr:#x}")

    def buffer(self):
        """A private THP buffer and a view of it whose first and last whole
        pages are off the 2 MiB grid, wherever the kernel put the mapping."""
        npages = 5 * self.THP // PAGE + 3
        whole = alloc_mmap((npages * PAGE,), torch.uint8, timed=True)
        base = whole.data_ptr()
        self.assertEqual(base % PAGE, 0)
        lo = next(k for k in (1, 2) if (base + k * PAGE) % self.THP)
        hi = next(k for k in (1, 2) if (base + (npages - k) * PAGE) % self.THP)
        view = whole[lo * PAGE - 100 : (npages - hi) * PAGE + 100]
        view._keep = whole
        setattr(view, ATTR, [(view.data_ptr(), view.nbytes)])
        self.ops.registered[view.data_ptr()] = view.nbytes
        return whole, view, base, npages, lo, hi

    def test_release_and_restore_of_a_span_off_the_huge_page_boundaries(self):
        whole, view, base, npages, lo, hi = self.buffer()
        start, end = base + lo * PAGE, base + (npages - hi) * PAGE
        self.assertTrue(start % self.THP and end % self.THP)
        self.assertEqual(self.ops.mapping_kind(start), "private_anon")
        self.assertIn("dc", self.vm_flags(start))
        self.assertEqual(self.resident(base, npages), [1] * npages)
        whole.fill_(7)
        pool = SimpleNamespace(pool_name="kv", kv_buffer=view)
        s = FakeScheduler([pool])
        boot = dict(self.ops.registered)

        with self.assertLogs(hp.logger, level="INFO") as logs:
            released = hp.release_host_pool(s)
        (buf,) = released.buffers
        self.assertEqual((buf.start, buf.end, buf.kind), (start, end, "private_anon"))
        self.assertIn("kinds=private_anon", logs.output[-1])
        self.assertIn("max_resident_after=0.0000", logs.output[-1])
        self.assertEqual(self.ops.registered, {})
        # Every page of the span is gone, 4 KiB pages and pieces of huge pages
        # alike; the partial pages around it keep their bytes.
        inner = npages - lo - hi
        self.assertEqual(self.resident(base, npages), [1] * lo + [0] * inner + [1] * hi)
        self.assertTrue(bool(whole[: lo * PAGE].eq(7).all()))
        self.assertTrue(bool(whole[(npages - hi) * PAGE :].eq(7).all()))

        # A checkpoint tool that does not put the two flags back.
        for advice in (self.MADV_DOFORK, self.MADV_NOHUGEPAGE):
            self.assertEqual(self.ops.madvise(base, npages * PAGE, advice), 0)
        flags = self.vm_flags(start)
        self.assertNotIn("dc", flags)
        self.assertNotIn("hg", flags)

        # Populate tasks that end off the 2 MiB grid, several per buffer.
        with (
            patch.object(hp, "_CHUNK", self.THP + PAGE),
            self.assertLogs(hp.logger, level="INFO") as logs,
        ):
            hp.restore_host_pool(s)
        populate = [l for l in logs.output if "phase=host_pool_populate" in l]
        self.assertIn("resident_before=0.0000", populate[0])
        self.assertIn("skipped=0", populate[0])
        self.assertIn("errno=-", populate[0])
        self.assertTrue(any("set again on 1 private" in l for l in logs.output))
        self.assertEqual(self.resident(base, npages), [1] * npages)
        for a in (base, start, end - PAGE, end):
            flags = self.vm_flags(a)
            self.assertIn("dc", flags)
            if os.path.exists("/sys/kernel/mm/transparent_hugepage/enabled"):
                self.assertIn("hg", flags)
                self.assertNotIn("nh", flags)
        self.assertEqual(self.ops.registered, boot)
        self.assertEqual(getattr(view, ATTR), [(view.data_ptr(), view.nbytes)])
        # The returned pages come back as zeros, the kept ones unchanged.
        self.assertTrue(bool(whole[lo * PAGE : (npages - hi) * PAGE].eq(0).all()))
        self.assertTrue(bool(whole[: lo * PAGE].eq(7).all()))
        self.assertTrue(bool(whole[(npages - hi) * PAGE :].eq(7).all()))


class TestValidation(_Case):
    def cfg(self, **kw):
        base = dict(
            enable_hierarchical_cache=True,
            checkpoint_prepare_on_startup=True,
            hicache_storage_backend="mooncake",
        )
        base.update(kw)
        return SimpleNamespace(**base)

    def test_rules(self):
        with self.assertRaisesRegex(ValueError, "DEFER_HICACHE_STORAGE"):
            hp.validate_host_pool_release(self.cfg())
        os.environ["SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE"] = "1"
        hp.validate_host_pool_release(self.cfg())
        with self.assertRaisesRegex(ValueError, "prepare-on-startup"):
            hp.validate_host_pool_release(self.cfg(checkpoint_prepare_on_startup=False))
        # No host pool: nothing to release.
        hp.validate_host_pool_release(
            self.cfg(
                enable_hierarchical_cache=False, checkpoint_prepare_on_startup=False
            )
        )
        os.environ.pop("SGLANG_CHECKPOINT_RELEASE_HOST_POOL")
        os.environ.pop("SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE")
        hp.validate_host_pool_release(self.cfg())

    def test_background_without_the_release_warns(self):
        os.environ.pop("SGLANG_CHECKPOINT_RELEASE_HOST_POOL")
        os.environ["SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND"] = "1"
        with self.assertLogs(hp.logger, level="WARNING") as logs:
            hp.validate_host_pool_release(self.cfg())
        self.assertIn("does nothing without", logs.output[0])
        os.environ["SGLANG_CHECKPOINT_RELEASE_HOST_POOL"] = "1"
        os.environ["SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE"] = "1"
        with self.assertNoLogs(hp.logger, level="WARNING"):
            hp.validate_host_pool_release(self.cfg())

    def test_deferral_validation_runs_it(self):
        cfg = self.cfg(
            disaggregation_mode="null",
            disaggregation_transfer_backend="mooncake",
            disaggregation_decode_enable_offload_kvcache=False,
        )
        with self.assertRaisesRegex(ValueError, "RELEASE_HOST_POOL"):
            ct.validate_checkpoint_deferral(cfg)


class TestCheckpointManagerWiring(_Case):
    def test_before_kv_release_captures_the_image_then_releases(self):
        order = []
        with (
            patch.object(
                ct,
                "capture_kv_region_image",
                side_effect=lambda s: order.append("image"),
            ),
            patch.object(
                hp, "release_host_pool", side_effect=lambda s: order.append("pool")
            ),
        ):
            ct.before_kv_release(object())
        self.assertEqual(order, ["image", "pool"])

    def test_request_field_defaults_to_none(self):
        self.assertIsNone(CheckpointReqInput().overlap_l3)

    def test_tokenizer_forwards_overlap_l3(self):
        import asyncio

        from sglang.srt.managers.io_struct import CheckpointReqType, CheckpointState
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        sent = []

        async def communicator(obj):
            sent.append(obj)
            return [
                SimpleNamespace(success=True, message="", state=CheckpointState.RUNNING)
            ]

        tokenizer = SimpleNamespace(
            auto_create_handle_loop=lambda: None,
            checkpoint_lock=asyncio.Lock(),
            checkpoint_communicator=communicator,
        )
        tokenizer._call_checkpoint = lambda req_type, **kw: (
            TokenizerControlMixin._call_checkpoint(tokenizer, req_type, **kw)
        )
        with patch(
            "sglang.srt.managers.io_struct.CheckpointReqOutput.merge",
            side_effect=lambda outs: outs[0],
        ):
            asyncio.run(
                TokenizerControlMixin.checkpoint_restore(
                    tokenizer, "10.2.0.7", None, True
                )
            )
        self.assertEqual(
            [(o.req_type, o.overlap_l3) for o in sent],
            [(CheckpointReqType.STATE, None), (CheckpointReqType.RESTORE, True)],
        )


class TestPrepareRefusedWhileServing(_Case):
    """A prepare the host pool release would refuse must be refused before
    generation is paused, with nothing changed: a released pool behind an
    attached L3 client (a second prepare after a restore, or an L3 client
    attached at runtime) would otherwise latch FAILED and leave a serving
    engine paused until it restarts.

    The checkpoint managers are built by Scheduler.init_checkpoint_manager on
    stand-in schedulers, under a tokenizer that records pause and continue."""

    def setUp(self):
        super().setUp()
        # The KV region image is covered elsewhere; this is the host pool.
        os.environ["SGLANG_CHECKPOINT_KV_REGION_IMAGE"] = "0"
        for p in (
            patch(
                "sglang.srt.managers.scheduler.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_memory_saver=True)
                ),
            ),
            patch(
                "sglang.srt.managers.scheduler.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def server(self, storage, tp_size=1):
        """One DP rank per entry of `storage` (whether its L3 client is
        attached), `tp_size` TP ranks each, every rank with its own pools."""
        import asyncio

        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        calls = []
        gathered = []
        ranks = []
        for enable_storage in storage:
            for _ in range(tp_size):
                s = FakeScheduler(self.pools(), enable_storage=enable_storage)
                s._engine_paused = False
                s.is_fully_idle = lambda ignore_waiting=False: True
                s.weight_updater = SimpleNamespace(
                    offload_tags=set(),
                    release_memory_occupation=lambda req: calls.append("release"),
                    resume_memory_occupation=lambda req: calls.append("resume"),
                )
                s.dp_tp_group = SimpleNamespace(
                    all_gather_object=lambda out: gathered.append(out) or list(gathered)
                )
                Scheduler.init_checkpoint_manager(s)
                ranks.append(s)

        async def communicator(obj):
            replies = []
            for dp in range(len(storage)):
                gathered.clear()
                tp = ranks[dp * tp_size : (dp + 1) * tp_size]
                replies.append(
                    [r.checkpoint_manager.handle(obj) for r in reversed(tp)][-1]
                )
            return replies

        async def pause_generation(obj):
            calls.append("pause")
            tokenizer.is_pause = True

        async def continue_generation(obj):
            calls.append("continue")
            tokenizer.is_pause = False

        tokenizer = SimpleNamespace(
            auto_create_handle_loop=lambda: None,
            checkpoint_lock=asyncio.Lock(),
            is_pause=False,
            checkpoint_communicator=communicator,
            pause_generation=pause_generation,
            continue_generation=continue_generation,
        )
        tokenizer._call_checkpoint = lambda req_type, **kw: (
            TokenizerControlMixin._call_checkpoint(tokenizer, req_type, **kw)
        )

        def prepare():
            return asyncio.run(
                TokenizerControlMixin.checkpoint_prepare(tokenizer, "abort")
            )

        return tokenizer, ranks, calls, prepare

    def assert_untouched(self, tokenizer, ranks, calls):
        from sglang.srt.managers.io_struct import CheckpointState

        self.assertEqual(calls, [])  # never paused, so nothing to continue
        self.assertFalse(tokenizer.is_pause)
        for s in ranks:
            self.assertEqual(s.checkpoint_manager.state, CheckpointState.RUNNING)
            # A normal request reaches the scheduler and is not refused.
            self.assertFalse(ct.checkpoint_refuses_new_requests(s))
            self.assertIsNone(getattr(s, "released_host_pool", None))
            self.assertEqual(s.flushes, [])
        self.assertTrue(all(c[0] == "register" for c in self.ops.calls))

    def test_attached_l3_client_refuses_before_the_pause(self):
        from sglang.srt.managers.io_struct import CheckpointState

        tokenizer, ranks, calls, prepare = self.server([True])
        out = prepare()
        self.assertFalse(out.success)
        self.assertEqual(out.state, CheckpointState.RUNNING)
        self.assertIn("L3 storage client is attached", out.message)
        self.assert_untouched(tokenizer, ranks, calls)

        # Once the L3 client is gone the same engine prepares.
        ranks[0].tree_cache.cache_controller.enable_storage = False
        out = prepare()
        self.assertTrue(out.success)
        self.assertEqual(out.state, CheckpointState.PREPARED)
        self.assertEqual(calls, ["pause", "release"])
        self.assertIsNotNone(ranks[0].released_host_pool)

    def test_one_refusing_dp_rank_refuses_for_all(self):
        from sglang.srt.managers.io_struct import CheckpointState

        tokenizer, ranks, calls, prepare = self.server([False, True])
        out = prepare()
        self.assertFalse(out.success)
        self.assertEqual(out.state, CheckpointState.RUNNING)
        self.assert_untouched(tokenizer, ranks, calls)

    def test_one_refusing_tp_rank_refuses_for_its_dp_rank(self):
        from sglang.srt.managers.io_struct import CheckpointState

        tokenizer, ranks, calls, prepare = self.server([False], tp_size=2)
        # The rank that does not reply to the tokenizer refuses.
        ranks[1].tree_cache.cache_controller.enable_storage = True
        out = prepare()
        self.assertFalse(out.success)
        self.assertEqual(out.state, CheckpointState.RUNNING)
        self.assert_untouched(tokenizer, ranks, calls)

    def test_without_the_release_flag_an_attached_l3_client_does_not_refuse(self):
        from sglang.srt.managers.io_struct import CheckpointState

        os.environ.pop("SGLANG_CHECKPOINT_RELEASE_HOST_POOL")
        tokenizer, ranks, calls, prepare = self.server([True])
        out = prepare()
        self.assertTrue(out.success)
        self.assertEqual(out.state, CheckpointState.PREPARED)
        self.assertEqual(calls, ["pause", "release"])


# ---------------------------------------------------------------------------
# build_transport_on_restore: host pool before the L3 attach, and overlap_l3.
# ---------------------------------------------------------------------------


class _Engine:
    def __init__(self, hostname, gpu_id, ib_device):
        self.hostname, self.ib_device = hostname, ib_device

    def get_session_id(self):
        return f"{self.hostname}:15000"

    def get_ib_device(self):
        return self.ib_device


class TestRestoreOrder(_Case):
    def setUp(self):
        super().setUp()
        os.environ["SGLANG_CHECKPOINT_DEFER_HICACHE_STORAGE"] = "1"
        self.calls = []
        self.lock = threading.Lock()
        bag = SimpleNamespace(
            checkpoint_prepare_on_startup=True,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
            disaggregation_ib_device="mlx5_0",
            enable_hierarchical_cache=True,
            hicache_storage_backend="mooncake",
            hicache_storage_backend_extra_config="{}",
            hicache_storage_prefetch_policy="timeout",
            hicache_write_policy="write_through",
            gpu_id=1,
            moe=SimpleNamespace(mooncake_ib_device=None),
        )
        self.bag = bag
        for name in (
            "get_serving",
            "get_disagg",
            "get_memory",
            "get_device",
            "get_exec",
        ):
            if not hasattr(ct, name):
                continue  # this tree's checkpoint_transport has no get_device
            p = patch.object(ct, name, return_value=bag)
            p.start()
            self.addCleanup(p.stop)
        self.parallel = SimpleNamespace(nnodes=1)
        p = patch("sglang.srt.runtime_context.get_parallel", return_value=self.parallel)
        p.start()
        self.addCleanup(p.stop)
        p = patch.object(
            mte,
            "init_mooncake_transfer_engine",
            side_effect=lambda **kw: self.note("engine") or _Engine(**kw),
        )
        p.start()
        self.addCleanup(p.stop)

    def note(self, what):
        with self.lock:
            self.calls.append(what)

    def scheduler(self, *, pd_waits_for_l3=False):
        pools = self.pools()
        s = FakeScheduler(pools)
        hp.release_host_pool(s)
        self.l3_started = threading.Event()

        def init_kv_manager():
            if pd_waits_for_l3:
                # Only an overlapped attach can start while the PD build waits here.
                if not self.l3_started.wait(timeout=5):
                    raise AssertionError(
                        "the L3 attach did not run beside the PD build"
                    )
            self.note("kv_manager")
            return SimpleNamespace(
                buffers_registered=True,
                buffer_registration_seconds=0.1,
                num_registered_regions=4,
                local_ip=os.environ["SGLANG_HOST_IP"],
                rank_port=1,
                kv_args=None,
                bootstrap_registered=True,
                bootstrap_registration_seconds=0.01,
            )

        queue = SimpleNamespace(
            transfer_backend=TransferBackend.FAKE,
            kv_manager=SimpleNamespace(kv_args=None),
            _init_kv_manager=init_kv_manager,
        )

        def attach(req):
            self.note(("l3", len(self.ops.registered)))
            self.l3_started.set()
            return AttachHiCacheStorageReqOutput(success=True)

        s.disaggregation_mode = DisaggregationMode.PREFILL
        s.ps = SimpleNamespace(gpu_id=1)  # where this tree keeps the GPU id
        s.disagg_prefill_bootstrap_queue = queue
        s.disagg_decode_prealloc_queue = None
        s.pd_transport_deferred = True
        s.hicache_storage_deferred = True
        s.transfer_backend = TransferBackend.FAKE
        s.attach_hicache_storage_wrapped = attach
        return s

    def phases(self, logs):
        return [l.split("phase=")[1].split()[0] for l in logs.output if "phase=" in l]

    def test_sequential_registers_the_pool_before_the_l3_attach(self):
        s = self.scheduler()
        with self.assertLogs(level="INFO") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7")
        self.assertEqual(self.calls, ["engine", "kv_manager", ("l3", 7)])
        phases = self.phases(logs)
        self.assertLess(
            phases.index("host_pool_register"), phases.index("transport_init")
        )
        self.assertIn("overlap_l3=0", logs.output[-1])

    def test_overlap_runs_the_attach_beside_the_pd_build(self):
        s = self.scheduler(pd_waits_for_l3=True)
        with self.assertLogs(level="INFO") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7", overlap_l3=True)
        self.assertIn(("l3", 7), self.calls)  # registered again before its attach
        self.assertIn("kv_manager", self.calls)
        self.assertFalse(s.pd_transport_deferred)
        self.assertFalse(s.hicache_storage_deferred)
        phases = self.phases(logs)
        self.assertIn("overlap_l3", phases)
        self.assertIn("overlap_l3=1", logs.output[-1])

    def test_env_turns_it_on_and_the_request_turns_it_off(self):
        os.environ["SGLANG_CHECKPOINT_RESTORE_OVERLAP_L3"] = "1"
        s = self.scheduler(pd_waits_for_l3=True)
        ct.build_transport_on_restore(s, "10.2.0.7")
        self.ops = FakeOps()  # a fresh process: its own pages and registrations
        hp.set_ops(self.ops)
        s = self.scheduler()
        self.calls.clear()
        ct.build_transport_on_restore(s, "10.2.0.7", overlap_l3=False)
        self.assertEqual(self.calls, ["engine", "kv_manager", ("l3", 7)])

    def test_multi_node_falls_back_to_sequential(self):
        self.parallel.nnodes = 2
        s = self.scheduler()
        with self.assertLogs(level="WARNING") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7", overlap_l3=True)
        self.assertIn("overlap_l3 not used: multi-node", logs.output[0])
        self.assertEqual(self.calls, ["engine", "kv_manager", ("l3", 7)])

    def test_overlap_failures_fail_the_restore(self):
        s = self.scheduler()
        s.attach_hicache_storage_wrapped = lambda req: AttachHiCacheStorageReqOutput(
            success=False, message="master unreachable"
        )
        with self.assertRaisesRegex(RuntimeError, "master unreachable"):
            ct.build_transport_on_restore(s, "10.2.0.7", overlap_l3=True)
        s = self.scheduler()
        s.disagg_prefill_bootstrap_queue._init_kv_manager = lambda: SimpleNamespace(
            buffers_registered=False, kv_args=None
        )
        with self.assertRaisesRegex(RuntimeError, "did not register"):
            ct.build_transport_on_restore(s, "10.2.0.7", overlap_l3=True)

    def test_in_place_restore_brings_the_pool_back(self):
        s = self.scheduler()
        s.pd_transport_deferred = s.hicache_storage_deferred = False
        s.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(buffers_registered=True)
        )
        ct.build_transport_on_restore(s, None)
        self.assertEqual(len(self.ops.registered), 7)

    def background_scheduler(self, ops):
        os.environ["SGLANG_CHECKPOINT_HOST_POOL_BACKGROUND"] = "1"
        self.ops = ops
        hp.set_ops(ops)
        s = self.scheduler()
        s.tree_cache.cache_controller.l2_transfer_engine = SimpleNamespace(
            host_pool_gate=None
        )
        return s

    def test_background_answers_with_the_transport_built_and_no_pool(self):
        ops = _HeldOps()
        self.addCleanup(ops.go)
        s = self.background_scheduler(ops)
        s.hicache_storage_deferred = False  # a prefill engine without L3
        with self.assertLogs(level="INFO") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7")
            attach = s.host_pool_background
            self.assertEqual(self.calls, ["engine", "kv_manager"])
            self.assertFalse(s.pd_transport_deferred)
            self.assertEqual(ops.registered, {})
            self.assertIsNotNone(attach.ready_at)
            ops.go()
            attach.thread.join(timeout=5)
            ct.poll_host_pool_background(s)
        self.assertEqual(len(ops.registered), 7)
        phases = self.phases(logs)
        self.assertLess(phases.index("total"), phases.index("host_pool_register"))
        self.assertEqual(phases[-1], "host_pool_background")

    def test_background_starts_after_the_pd_transport_build(self):
        """The thread's cudaHostRegister calls would hold up the PD
        transport's registration of the GPU memory (mr_registration), so the
        thread starts once the transport is built."""
        ops = _HeldOps()
        self.addCleanup(ops.go)
        s = self.background_scheduler(ops)
        s.hicache_storage_deferred = False  # a prefill engine without L3
        start = hp.HostPoolBackgroundRestore.start

        def noted_start(attach):
            self.note("host_pool_background_start")
            return start(attach)

        with (
            patch.object(hp.HostPoolBackgroundRestore, "start", noted_start),
            self.assertLogs(level="INFO") as logs,
        ):
            ct.build_transport_on_restore(s, "10.2.0.7")
            attach = s.host_pool_background
            self.assertEqual(
                self.calls, ["engine", "kv_manager", "host_pool_background_start"]
            )
            ops.go()
            attach.thread.join(timeout=5)
            ct.poll_host_pool_background(s)
        self.assertEqual(len(ops.registered), 7)
        phases = self.phases(logs)
        for before, after in (
            ("transport_init", "host_pool_background_start"),
            ("mr_registration", "host_pool_background_start"),
            ("kv_manager", "host_pool_background_start"),
            ("host_pool_background_start", "total"),
        ):
            self.assertLess(phases.index(before), phases.index(after))

    def test_a_failed_pd_build_still_starts_the_background_restore(self):
        """The restore fails, but the scheduler goes on serving: the released
        pool must come back behind the gate, not stay released without one."""
        ops = _HeldOps()
        self.addCleanup(ops.go)
        s = self.background_scheduler(ops)
        s.hicache_storage_deferred = False  # a prefill engine without L3
        s.disagg_prefill_bootstrap_queue._init_kv_manager = lambda: SimpleNamespace(
            buffers_registered=False, kv_args=None
        )
        with self.assertRaisesRegex(RuntimeError, "did not register"):
            ct.build_transport_on_restore(s, "10.2.0.7")
        attach = s.host_pool_background
        self.assertIsNotNone(attach)
        gate = s.tree_cache.cache_controller.l2_transfer_engine.host_pool_gate
        self.assertEqual(gate, attach.wait)
        ops.go()
        attach.thread.join(timeout=5)
        ct.poll_host_pool_background(s)
        self.assertEqual(len(ops.registered), 7)
        self.assertIsNone(s.released_host_pool)

    def test_a_pool_that_refuses_the_background_is_registered_first(self):
        """The env is on but restore_host_pool brings the pool back
        synchronously (no L2 transfer engine): before the PD build, as
        without the env."""
        s = self.background_scheduler(FakeOps())
        s.hicache_storage_deferred = False
        s.tree_cache.cache_controller.l2_transfer_engine = None
        with self.assertLogs(level="INFO") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7")
        self.assertIn("no L2 transfer engine", "".join(logs.output))
        self.assertEqual(len(self.ops.registered), 7)
        self.assertIsNone(getattr(s, "host_pool_background", None))
        phases = self.phases(logs)
        self.assertLess(
            phases.index("host_pool_register"), phases.index("transport_init")
        )

    def test_background_is_not_used_when_the_restore_registers_the_pool(self):
        s = self.background_scheduler(FakeOps())
        with self.assertLogs(level="WARNING") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7")
        self.assertIn("not used: the restore attaches the L3 client", logs.output[0])
        # Registered before the attach, as without the env.
        self.assertEqual(self.calls, ["engine", "kv_manager", ("l3", 7)])
        self.assertIsNone(getattr(s, "host_pool_background", None))

        # A tree with the decode host receive: it registers the pool as well.
        self.calls.clear()
        self.bag.disaggregation_decode_host_receive_threshold = 0.5
        s = self.background_scheduler(FakeOps())
        s.hicache_storage_deferred = False
        with self.assertLogs(level="WARNING") as logs:
            ct.build_transport_on_restore(s, "10.2.0.7")
        self.assertIn("not used: the decode host receive", logs.output[0])
        self.assertEqual(len(self.ops.registered), 7)
        self.assertIsNone(getattr(s, "host_pool_background", None))


if __name__ == "__main__":
    unittest.main()
