"""IO-clock prefetch deadline through UnifiedRadixCache with the file L3
backend, the `timeout` stop policy and the real storage threads (FULL +
MAMBA, CPU, Rust and Python tree cores).

The prefetch IO thread is held busy by another operation for longer than
the deadline budget, so the prefetch waits in the IO queue:

* Off: the budget runs from the first blocked admission poll, so the queued
  prefetch is cut and discarded, as before. With SGLANG_CACHE_OBS the cut is
  counted as revoked_deadline, not revoked_all_or_nothing.
* On: the queued time does not count; the read then completes and the whole
  path is a host hit. The CACHEOBS prefetch record carries the queue and
  read times.
* On, with the cap below the queued time: cut by the cap.
* On, with a read slower than the budget after the IO start: cut by the IO
  clock.
"""

import threading
import time
from array import array
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache import cache_observer as co
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_device_value,
)
from sglang.test.kits.unified_radix_cache.storage import (
    UnifiedRadixCacheStorageFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

CFG = CacheConfig(
    page_size=4,
    components=(ComponentType.FULL, ComponentType.MAMBA),
    enable_mamba_extra_buffer=True,
    mamba_cache_size=60,
)
PAGES = 6
BUDGET_S = 0.4
QUEUE_S = 1.5


def tearDownModule():
    co._OBSERVER = None


class _Suite(UnifiedRadixCacheStorageFixtures):
    cfg = CFG
    backend = "rust"

    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, co, "_OBSERVER", None)

    def _fixture(self):
        return build_fixture(self.cfg, tree_core_backend=self.backend)

    def _cpu_backup_path(self, cache, node, seed):
        group = cache.cache_controller.mem_pool_host
        mamba_host = group.entry_map[PoolName.MAMBA].host_pool
        for i, n in enumerate(self._path_chain(cache, node)):
            if cache.tree_core.is_backuped(n):
                continue
            dev = node_device_value(cache, n, ComponentType.FULL)
            host = group.alloc(len(dev))
            self.assertIsNotNone(host)
            cache.tree_core.set_component_host_value_raw(n, ComponentType.FULL, host)
            if node_device_value(cache, n, ComponentType.MAMBA) is not None:
                slot = mamba_host.alloc(1)
                self.assertIsNotNone(slot)
                g = torch.Generator().manual_seed(seed + i)
                nbytes = mamba_host.get_data_page(int(slot[0]), flat=True).numel()
                raw = torch.randint(0, 256, (nbytes,), dtype=torch.uint8, generator=g)
                mamba_host.set_from_flat_data_page(int(slot[0]), raw)
                cache.tree_core.set_component_host_value_raw(
                    n, ComponentType.MAMBA, slot
                )
            cache.tree_core.update_duplicate_tracking(n)

    def _produce(self, storage_dir):
        prod, alloc, rtp = self._fixture()
        self._init_hicache(
            prod, storage_backend="file", storage_dir=storage_dir, prefetch_threshold=1
        )
        seq = self._make_seq(1, PAGES)
        self._insert(prod, alloc, rtp, seq)
        leaf = match_prefix(prod, seq).last_device_node
        self._cpu_backup_path(prod, leaf, seed=11)
        self._write_path_to_l3(prod, leaf)
        self._flush_l3_backups(prod)
        return seq

    def _consumer(self, storage_dir, *, from_io, cap=2.0, obs=True):
        co.reset_cache_observer_for_test(obs)
        with envs.SGLANG_HICACHE_PREFETCH_DEADLINE_FROM_IO.override(
            from_io
        ), envs.SGLANG_HICACHE_PREFETCH_DEADLINE_CAP.override(cap):
            cache, _, _ = self._fixture()
            self._init_hicache(
                cache,
                storage_backend="file",
                storage_dir=storage_dir,
                prefetch_threshold=1,
                prefetch_policy="timeout",
                storage_extra={
                    "prefetch_timeout_base": BUDGET_S,
                    "prefetch_timeout_per_ki_token": 0.0,
                },
            )
        self.assertEqual(cache.prefetch_stop_policy, "timeout")
        self.assertEqual(cache.prefetch_deadline_from_io, from_io)
        self.assertEqual(
            cache.cache_controller.prefetch_io_timing, bool(from_io or obs)
        )
        return cache

    def _hold_io_thread(self, cache):
        """Keep the prefetch IO thread on another operation until the
        returned event is set."""
        cc = cache.cache_controller
        orig = cc._page_transfer
        taken = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        blocker = SimpleNamespace(
            request_id="blocker",
            handle=CacheRequestHandle("blocker", 0),
            ack_releases_incomplete_host_indices=False,
            completed_tokens=0,
            is_terminated=lambda: False,
        )

        def page_transfer(operation):
            if operation is blocker:
                taken.set()
                release.wait(30.0)
                return 0
            return orig(operation)

        cc._page_transfer = page_transfer
        cc.prefetch_buffer.put(blocker)
        self.assertTrue(taken.wait(5.0), "IO thread did not take the blocker")
        return release

    def _slow_reads(self, cache, seconds):
        cc = cache.cache_controller
        orig = cc._page_transfer

        def page_transfer(operation):
            time.sleep(seconds)
            return orig(operation)

        cc._page_transfer = page_transfer

    def _prefetch(self, cache, seq, rid, release=None):
        req = CacheRequestHandle(rid, 0)
        cache.prefetch_from_storage(
            req, cache.root_node_handle(), array("q", seq), None, None
        )
        # Stage it (hit query, host allocation, IO enqueue) before the first
        # admission poll starts the deadline clock: the case under test is
        # the wait in the IO queue.
        deadline = time.time() + 10.0
        while cache.ongoing_prefetch[req].host_indices is None:
            self.assertLess(time.time(), deadline, "prefetch was not staged")
            cache.check_hicache_events()
            time.sleep(0.005)
        if release is not None:
            # Queued behind the held IO thread for QUEUE_S from now on.
            timer = threading.Timer(QUEUE_S, release.set)
            timer.start()
            self.addCleanup(timer.cancel)
        self._run_prefetch_to_completion(cache, req, timeout=15.0)
        # Let the IO thread's last ack drain.
        deadline = time.time() + 5.0
        while time.time() < deadline:
            cache.check_hicache_events()
            if cache.cache_controller.prefetch_buffer.empty():
                break
            time.sleep(0.01)
        return req

    def _pf(self, rid):
        return co.get_cache_observer()._pending_pf.get(rid)

    def test_off_queued_prefetch_is_cut_and_counted_as_deadline(self):
        storage_dir = self._make_storage_dir()
        seq = self._produce(storage_dir)
        cache = self._consumer(storage_dir, from_io=False)
        release = self._hold_io_thread(cache)
        self._prefetch(cache, seq, release=release, rid="off")
        self.assertEqual(match_prefix(cache, seq).host_hit_length, 0)
        stats = cache._prefetch_outcome_stats
        self.assertEqual(stats["revoked_deadline"], 1, stats)
        self.assertEqual(stats["revoked_all_or_nothing"], 0, stats)
        self.assertEqual(stats["deadline_tokens"], len(seq), stats)
        pf = self._pf("off")
        self.assertEqual(pf["outcome"], "discarded")
        self.assertTrue(pf["deadline"])
        self.assertIn("queue_s", pf)
        self.assertNotIn("cut", pf)
        cache.sanity_check()

    def test_off_without_obs_counts_as_before(self):
        storage_dir = self._make_storage_dir()
        seq = self._produce(storage_dir)
        cache = self._consumer(storage_dir, from_io=False, obs=False)
        release = self._hold_io_thread(cache)
        self._prefetch(cache, seq, release=release, rid="off-noobs")
        self.assertEqual(match_prefix(cache, seq).host_hit_length, 0)
        stats = cache._prefetch_outcome_stats
        self.assertEqual(stats["revoked_deadline"], 0, stats)
        self.assertEqual(stats["revoked_all_or_nothing"], 1, stats)
        cache.sanity_check()

    def test_on_queued_time_is_forgiven(self):
        storage_dir = self._make_storage_dir()
        seq = self._produce(storage_dir)
        cache = self._consumer(storage_dir, from_io=True, cap=10.0)
        release = self._hold_io_thread(cache)
        self._prefetch(cache, seq, release=release, rid="on")
        self.assertEqual(match_prefix(cache, seq).host_hit_length, len(seq))
        stats = cache._prefetch_outcome_stats
        self.assertEqual(stats["revoked_deadline"], 0, stats)
        self.assertEqual(stats["revoked_all_or_nothing"], 0, stats)
        pf = self._pf("on")
        self.assertEqual(pf["outcome"], "success")
        self.assertFalse(pf["deadline"])
        self.assertIsNone(pf["cut"])
        self.assertGreater(pf["queue_s"], QUEUE_S * 0.5)
        self.assertLess(pf["read_s"], BUDGET_S)
        self.assertTrue(pf["io_started"])
        self.assertGreater(pf["admit_wait_s"], BUDGET_S)
        self.assertAlmostEqual(pf["budget_s"], BUDGET_S)
        for key in ("enq", "start"):
            self.assertIn(key, pf["t_io"])
        cache.sanity_check()

    def test_on_cap_cuts_a_long_queue_wait(self):
        storage_dir = self._make_storage_dir()
        seq = self._produce(storage_dir)
        cache = self._consumer(storage_dir, from_io=True, cap=2.0)
        t0 = time.perf_counter()
        release = self._hold_io_thread(cache)
        self._prefetch(cache, seq, release=release, rid="cap")
        self.assertEqual(match_prefix(cache, seq).host_hit_length, 0)
        pf = self._pf("cap")
        self.assertEqual(pf["outcome"], "discarded")
        self.assertEqual(pf["cut"], "cap")
        # Cut near cap * budget after the first blocked poll, while queued.
        self.assertFalse(pf["io_started"])
        self.assertGreaterEqual(pf["admit_wait_s"], 2.0 * BUDGET_S)
        self.assertLess(time.perf_counter() - t0, QUEUE_S + 5.0)
        self.assertEqual(cache._prefetch_outcome_stats["revoked_deadline"], 1)
        cache.sanity_check()

    def test_on_slow_read_is_cut_by_the_io_clock(self):
        storage_dir = self._make_storage_dir()
        seq = self._produce(storage_dir)
        cache = self._consumer(storage_dir, from_io=True, cap=10.0)
        self._slow_reads(cache, 3 * BUDGET_S)
        self._prefetch(cache, seq, "slow")
        self.assertEqual(match_prefix(cache, seq).host_hit_length, 0)
        pf = self._pf("slow")
        self.assertEqual(pf["outcome"], "discarded")
        self.assertEqual(pf["cut"], "io")
        self.assertTrue(pf["io_started"])
        self.assertLess(pf["admit_wait_s"], 10.0 * BUDGET_S)
        cache.sanity_check()


class TestDeadlineRust(_Suite, CustomTestCase):
    backend = "rust"


class TestDeadlinePython(_Suite, CustomTestCase):
    backend = "python"


if __name__ == "__main__":
    import unittest

    unittest.main()
