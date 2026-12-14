"""IO-clock prefetch deadline (SGLANG_HICACHE_PREFETCH_DEADLINE_FROM_IO) and
the prefetch timing observations (SGLANG_CACHE_OBS), on CPU without threads.

* Off: the verdict is the admission-poll clock exactly as before, over a
  sweep of clocks, IO starts and progress, and the wait's IO-clock fields
  are never touched.
* On: the budget runs from the IO start (never before the first blocked
  poll); progress moves the deadline to now + extend; the cap bounds the
  wait from the first blocked poll whatever the progress, also while the
  operation is still queued; landed KV is never cut.
* The per-tick vote terminates on the IO clock only.
* A prefetch the vote cut counts as revoked_deadline with SGLANG_CACHE_OBS
  and as before without it.
* Observer: IO queue length, host-capacity drops, backup ack latency
  percentiles, and the request line keeps its keys.
"""

import json
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache import cache_observer as co
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle
from sglang.srt.mem_cache.hicache_storage import STORAGE_BATCH_SIZE
from sglang.srt.mem_cache.unified_radix_cache import (
    UnifiedRadixCache,
    _StoragePrefetchWait,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 4
BASE = 1.0
PER_PAGE = 0.25


def tearDownModule():
    co._OBSERVER = None


def _cache(from_io=False, extend=0.0, cap=2.0):
    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    cache._storage_prefetch_wait = {}
    cache.tree_core = SimpleNamespace(page_size=PAGE)
    cache.prefetch_timeout_base = BASE
    cache.prefetch_timeout_per_page = PER_PAGE
    cache.prefetch_stop_policy = "timeout"
    if from_io:
        cache.prefetch_deadline_from_io = True
        cache.prefetch_deadline_extend_s = extend
        cache.prefetch_deadline_cap = cap
    return cache


def _op(name="r", pages=4, staged=True):
    return SimpleNamespace(
        handle=CacheRequestHandle(name, 0),
        host_indices=torch.arange(pages * PAGE) if staged else None,
        completed_tokens=0,
        hash_value=["h%d" % i for i in range(pages)],
        deadline_expired=False,
        stats_cut_reason=None,
    )


def _wait(cache, op, started=100.0, timeout=2.0):
    wait = _StoragePrefetchWait(timeout_s=timeout)
    wait.timer.started_at = started
    cache._storage_prefetch_wait[op.handle] = wait
    return wait


def _head_verdict(cache, operation):
    """The verdict of the commit before this change, verbatim."""
    if operation.host_indices is not None and (
        operation.completed_tokens >= len(operation.hash_value) * cache.page_size
    ):
        return False
    wait = cache._storage_prefetch_wait.get(operation.handle)
    return wait is not None and (
        wait.expired
        or (wait.timer.running and wait.timer.elapsed() > wait.timeout_s)
    )


def _at(cache, op, now):
    with mock.patch("time.perf_counter", return_value=now):
        return cache._prefetch_deadline_expired(op)


class TestOffIsUnchanged(unittest.TestCase):
    def test_class_defaults_are_off(self):
        self.assertFalse(UnifiedRadixCache.prefetch_deadline_from_io)
        self.assertFalse(_cache().prefetch_deadline_from_io)

    def test_verdict_sweep_matches_admission_poll_clock(self):
        fresh = _StoragePrefetchWait()
        for staged in (False, True):
            for io_start in (None, 90.0, 100.5, 101.9, 103.0):
                for completed in (0, 4, 8, 16):
                    for expired in (False, True):
                        for running in (False, True):
                            cache = _cache()
                            op = _op(staged=staged)
                            op.completed_tokens = completed
                            if io_start is not None:
                                op.io_start_time = io_start
                            wait = _wait(cache, op)
                            wait.expired = expired
                            if not running:
                                wait.timer.started_at = None
                            for now in (100.0, 101.0, 101.99, 102.01, 105.0, 1e6):
                                with mock.patch("time.perf_counter", return_value=now):
                                    want = _head_verdict(cache, op)
                                    got = cache._prefetch_deadline_expired(op)
                                self.assertEqual(
                                    got,
                                    want,
                                    (staged, io_start, completed, expired, running, now),
                                )
                            for field in (
                                "io_deadline",
                                "io_seen_completed",
                                "io_extensions",
                                "io_cut",
                            ):
                                self.assertEqual(
                                    getattr(wait, field), getattr(fresh, field)
                                )
        # No wait at all: never expired, as before.
        cache = _cache()
        self.assertFalse(_at(cache, _op(), 1e6))


class TestIoClock(unittest.TestCase):
    def test_queued_time_does_not_use_the_budget(self):
        cache = _cache(from_io=True, cap=3.0)
        op = _op()
        wait = _wait(cache, op, started=100.0, timeout=2.0)
        # The poll clock would have cut at 102; the operation is still queued.
        self.assertFalse(_at(cache, op, 102.5))
        op.io_start_time = 102.5
        self.assertFalse(_at(cache, op, 103.0))
        self.assertEqual(wait.io_deadline, 104.5)
        self.assertFalse(_at(cache, op, 104.4))
        self.assertTrue(_at(cache, op, 104.51))
        self.assertEqual(wait.io_cut, "io")

    def test_never_stricter_than_the_poll_clock(self):
        cache = _cache(from_io=True)
        op = _op()
        op.io_start_time = 90.0  # IO began before the first blocked poll
        wait = _wait(cache, op, started=100.0, timeout=2.0)
        self.assertFalse(_at(cache, op, 101.99))
        self.assertEqual(wait.io_deadline, 102.0)
        self.assertTrue(_at(cache, op, 102.01))

    def test_cap_bounds_a_queued_operation(self):
        cache = _cache(from_io=True, cap=2.0)
        op = _op()
        wait = _wait(cache, op, started=100.0, timeout=2.0)
        self.assertFalse(_at(cache, op, 103.99))
        self.assertTrue(_at(cache, op, 104.01))
        self.assertEqual(wait.io_cut, "cap")

    def test_progress_extends_up_to_the_cap(self):
        cache = _cache(from_io=True, extend=1.0, cap=3.0)
        op = _op(pages=1000)
        wait = _wait(cache, op, started=100.0, timeout=2.0)
        op.io_start_time = 100.0
        self.assertFalse(_at(cache, op, 100.1))
        self.assertEqual(wait.io_deadline, 102.0)
        # No progress: no extension.
        self.assertFalse(_at(cache, op, 101.5))
        self.assertEqual(wait.io_extensions, 0)
        # Progress at 101.9: at least 1.0 s more.
        op.completed_tokens = 4
        self.assertFalse(_at(cache, op, 101.9))
        self.assertAlmostEqual(wait.io_deadline, 102.9)
        self.assertEqual(wait.io_extensions, 1)
        # Same completed count: the deadline stays.
        self.assertFalse(_at(cache, op, 102.5))
        self.assertTrue(_at(cache, op, 102.95))
        self.assertEqual(wait.io_cut, "io")

    def test_steady_progress_is_cut_at_the_cap(self):
        cache = _cache(from_io=True, extend=1.0, cap=3.0)
        op = _op(pages=100000)
        wait = _wait(cache, op, started=100.0, timeout=2.0)
        op.io_start_time = 100.2
        cut_at = None
        for tick in range(1, 200):
            now = 100.0 + tick * 0.05
            op.completed_tokens += PAGE
            if _at(cache, op, now):
                cut_at = now
                break
        self.assertIsNotNone(cut_at)
        self.assertGreater(cut_at, 106.0)
        self.assertLessEqual(cut_at, 106.0 + 0.05 + 1e-9)
        self.assertEqual(wait.io_cut, "cap")
        self.assertGreater(wait.io_extensions, 0)

    def test_default_extend_is_one_storage_batch_budget(self):
        cache = _cache(from_io=True, extend=0.0, cap=100.0)
        op = _op(pages=1000)
        wait = _wait(cache, op, started=100.0, timeout=2.0)
        op.io_start_time = 100.0
        self.assertFalse(_at(cache, op, 100.5))
        op.completed_tokens = 4
        self.assertFalse(_at(cache, op, 101.0))
        self.assertAlmostEqual(
            wait.io_deadline, 101.0 + BASE + STORAGE_BATCH_SIZE * PER_PAGE
        )

    def test_cap_below_one_budget_is_one_budget(self):
        cache = _cache(from_io=True, cap=0.25)
        op = _op()
        _wait(cache, op, started=100.0, timeout=2.0)
        op.io_start_time = 100.0
        self.assertFalse(_at(cache, op, 101.9))
        self.assertTrue(_at(cache, op, 102.01))

    def test_landed_kv_is_never_cut(self):
        cache = _cache(from_io=True)
        op = _op(pages=4)
        op.completed_tokens = 4 * PAGE
        _wait(cache, op, started=100.0, timeout=2.0)
        self.assertFalse(_at(cache, op, 1e6))

    def test_not_started_wait_and_agreed_expiry(self):
        cache = _cache(from_io=True)
        op = _op()
        op.io_start_time = 0.0
        wait = _wait(cache, op)
        wait.timer.started_at = None
        self.assertFalse(_at(cache, op, 1e6))
        wait.expired = True
        self.assertTrue(_at(cache, op, 0.0))


class TestVote(unittest.TestCase):
    def _voting_cache(self, from_io):
        cache = _cache(from_io=from_io, cap=5.0)
        op = _op()
        _wait(cache, op, started=100.0, timeout=2.0)
        cache.pp_rank = 0
        cache.ongoing_prefetch = {op.handle: SimpleNamespace(operation=op)}
        cache._all_reduce = lambda tensor, op: None
        terminated = []
        cache.cache_controller = SimpleNamespace(
            terminate_prefetch=lambda o: terminated.append(o)
        )
        cache.storage_prefetch_retries = SimpleNamespace(cancel=lambda rid: None)
        return cache, op, terminated

    def test_vote_follows_the_io_clock(self):
        for from_io, cut in ((False, True), (True, False)):
            cache, op, terminated = self._voting_cache(from_io)
            with mock.patch("time.perf_counter", return_value=103.0):
                cache._vote_prefetch_deadlines()
            self.assertEqual(bool(terminated), cut, from_io)
            self.assertEqual(op.deadline_expired, cut)
        # On: the IO started at 103, so the cut comes after 105.
        cache, op, terminated = self._voting_cache(True)
        op.io_start_time = 103.0
        with mock.patch("time.perf_counter", return_value=104.9):
            cache._vote_prefetch_deadlines()
        self.assertEqual(terminated, [])
        with mock.patch("time.perf_counter", return_value=105.1):
            cache._vote_prefetch_deadlines()
        self.assertEqual(terminated, [op])
        self.assertTrue(cache._storage_prefetch_wait[op.handle].expired)


class TestDeadlineCountedWithObs(unittest.TestCase):
    def test_vote_cut_reason(self):
        cache = _cache()
        op = _op()
        op.deadline_expired = True
        co.reset_cache_observer_for_test(False)
        self.assertIsNone(cache._obs_cut_reason(op))
        co.reset_cache_observer_for_test(True)
        self.assertEqual(cache._obs_cut_reason(op), "deadline")
        op.deadline_expired = False
        self.assertIsNone(cache._obs_cut_reason(op))
        op.stats_cut_reason = "stop_policy"
        self.assertEqual(cache._obs_cut_reason(op), "stop_policy")


def _observer():
    obs = co.reset_cache_observer_for_test(True)
    obs._special = {}
    obs._role = "prefill"
    obs.summary_s = 1e9
    return obs


def _lines(log):
    return [
        json.loads(call.args[1])
        for call in log.info.call_args_list
        if call.args and call.args[0] == "CACHEOBS %s"
    ]


class TestObserverTiming(unittest.TestCase):
    def test_summary_queue_host_cap_and_backup_latency(self):
        obs = _observer()
        with mock.patch("time.perf_counter", return_value=10.0):
            obs.on_host_capacity_defer("a", 64)
            obs.on_host_capacity_defer("a", 64)
            for op_id in range(100):
                obs.on_backup_enqueue(op_id)
        with mock.patch("time.perf_counter", return_value=12.5):
            obs.on_io_enqueue("a", 3)  # closes a's drop: 2.5 s
            obs.on_io_enqueue("b", 0)
        for i in range(100):
            with mock.patch("time.perf_counter", return_value=10.0 + (i + 1) / 100):
                obs.on_backup_ack([i])
        obs.on_backup_ack([12345])  # unknown id: ignored
        with mock.patch.object(co, "logger") as log:
            obs._maybe_summary(force=True)
        (rec,) = _lines(log)
        self.assertEqual(rec["kind"], "summary")
        for key in ("counters", "evict"):
            self.assertIn(key, rec)
        self.assertEqual(rec["io_queue"]["all"], {"n": 2, "mean": 1.5, "max": 3})
        self.assertEqual(rec["host_cap"]["defers"], 2)
        self.assertEqual(rec["host_cap"]["tokens"], 128)
        self.assertAlmostEqual(rec["host_cap"]["s"], 2.5)
        ack = rec["backup_ack_s"]
        self.assertEqual((ack["acked"], ack["pending"], ack["n"]), (100, 0, 100))
        self.assertAlmostEqual(ack["p50"], 0.505, places=3)
        self.assertAlmostEqual(ack["p90"], 0.901, places=3)
        self.assertAlmostEqual(ack["p99"], 0.9901, places=3)
        self.assertAlmostEqual(ack["max"], 1.0, places=3)
        # Window values reset at each summary; totals stay.
        with mock.patch.object(co, "logger") as log:
            obs._maybe_summary(force=True)
        (rec,) = _lines(log)
        self.assertEqual(rec["io_queue"]["win"]["n"], 0)
        self.assertEqual(rec["io_queue"]["all"]["n"], 2)
        self.assertEqual(rec["backup_ack_s"]["n"], 0)
        self.assertNotIn("p50", rec["backup_ack_s"])

    def test_request_line_carries_host_cap_and_pf_timing(self):
        obs = _observer()
        with mock.patch("time.perf_counter", return_value=1.0):
            obs.on_host_capacity_defer("r", 8)
        obs.on_prefetch(
            "r",
            {"outcome": "discarded", "requested": 8, "queue_s": 1.25, "read_s": 0.5},
        )
        req = SimpleNamespace(
            rid="r",
            bootstrap_room=1,
            origin_input_ids=array("q", range(8)),
            output_ids=array("q"),
            finished=lambda: True,
            finished_reason=None,
            last_node=None,
        )
        with mock.patch("time.perf_counter", return_value=3.0), mock.patch.object(
            co, "logger"
        ) as log:
            obs.on_release(req)
        (rec,) = _lines(log)
        for key in ("kind", "role", "rid", "room", "t_release", "finish", "leaf", "tail"):
            self.assertIn(key, rec)
        self.assertEqual(rec["host_cap"], {"n": 1, "s": 2.0})
        self.assertEqual(rec["pf"]["queue_s"], 1.25)
        self.assertEqual(obs.pf_io["n"], 1)
        self.assertAlmostEqual(obs.pf_io["queue_s"], 1.25)

    def test_off_observer_records_nothing(self):
        obs = co.reset_cache_observer_for_test(False)
        obs.on_io_enqueue("a", 5)
        obs.on_host_capacity_defer("a", 5)
        obs.on_backup_enqueue(1)
        obs.on_backup_ack([1])
        self.assertEqual(obs.io_queue, [0, 0, 0])
        self.assertEqual(obs.host_cap["defers"], 0)
        self.assertEqual(len(obs._backup_t), 0)


if __name__ == "__main__":
    unittest.main()
