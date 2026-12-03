"""hc (INF-1008): SGLANG_HC_CHUNKED_REQ_BUDGET_SHARE.

While requests wait, a continuing chunked request takes only a share of the
chunk budget, and the rest goes to waiting requests that fit whole. A request
that would need truncating while the chunked request is still unfinished is
skipped, so a batch never holds two chunked requests."""

import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import sglang.srt.managers.schedule_policy as schedule_policy
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import AddReqResult, PrefillAdder
from sglang.srt.mem_cache.base_prefix_cache import DecLockRefResult, IncLockRefResult
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.srt.utils.common import Range
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 64
CHUNK = 65536
ENV = "SGLANG_HC_CHUNKED_REQ_BUDGET_SHARE"
# The issue's `applied` regex for the start log line.
APPLIED = re.compile(r"chunked request budget share: 0\.5")


def _req(rid, tokens, *, ignore_eos=False):
    req = MagicMock(spec=Req)
    req.rid = rid
    req.prefix_indices = []
    req.full_untruncated_fill_ids = [0] * tokens
    req.origin_input_ids = [0] * tokens
    req.output_ids = []
    req.sampling_params = SimpleNamespace(max_new_tokens=16, ignore_eos=ignore_eos)
    req.retracted_stain = False
    req.host_hit_length = 0
    req.swa_host_hit_length = 0
    req.storage_hit_length = 0
    req.storage_hit_start = None
    req.host_hit_is_storage = False
    req.host_loaded_length = 0
    req.materialized_host_hit_len.return_value = 0
    req.fulfilled_storage_hit_len.return_value = 0
    req.needs_host_load_back.return_value = False
    req.last_node = MagicMock()
    req.extend_range = None
    req.set_extend_range = MagicMock(
        side_effect=lambda start, end: setattr(req, "extend_range", Range(start, end))
    )
    return req


class TestBudgetShareParse(CustomTestCase):
    def parse(self, value):
        env = {k: v for k, v in os.environ.items() if k != ENV}
        if value is not None:
            env[ENV] = value
        with patch.dict(os.environ, env, clear=True):
            return schedule_policy._hc_chunked_req_budget_share()

    def test_unset_and_one_are_off(self):
        self.assertIsNone(self.parse(None))
        self.assertIsNone(self.parse("1"))
        self.assertIsNone(self.parse("1.0"))

    def test_half_is_on_and_logs_the_applied_line(self):
        share = self.parse("0.5")
        self.assertEqual(share, 0.5)
        with patch.object(schedule_policy, "HC_CHUNKED_REQ_BUDGET_SHARE", share):
            with self.assertLogs(schedule_policy.logger, "INFO") as logs:
                schedule_policy.log_hc_chunked_req_budget_share()
        self.assertEqual(len(logs.records), 1)
        self.assertRegex(logs.records[0].getMessage(), APPLIED)

    def test_off_logs_nothing(self):
        with patch.object(schedule_policy, "HC_CHUNKED_REQ_BUDGET_SHARE", None):
            with self.assertNoLogs(schedule_policy.logger):
                schedule_policy.log_hc_chunked_req_budget_share()

    def test_values_outside_range_fail_the_start(self):
        for value in ("0", "-0.5", "1.5", "abc", "", "nan", "inf"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.parse(value)


class TestBudgetShareBatch(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))

    def adder(self, waiting_queue_len, *, hybrid_ssm=False, tree_disabled=False):
        tree_cache = MagicMock()
        tree_cache.evictable_size.return_value = 0
        tree_cache.full_evictable_size.return_value = 0
        tree_cache.supports_mamba.return_value = hybrid_ssm
        tree_cache.disable = tree_disabled
        tree_cache.page_size = PAGE
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        allocator = MagicMock()
        allocator.available_size.return_value = 10_000_000
        running_batch = MagicMock()
        running_batch.reqs = []
        return PrefillAdder(
            page_size=PAGE,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=running_batch,
            new_token_ratio=1.0,
            rem_input_tokens=10_000_000,
            rem_chunk_tokens=CHUNK,
            waiting_queue_len=waiting_queue_len,
        )

    def compose(self, share, chunked_left, waiting, **kwargs):
        """One pass of Scheduler.get_new_batch_prefill: the continuing chunked
        request first, then the waiting queue in order (SKIP continues, any
        other non-CONTINUE result stops). Returns the batch as (rid, tokens),
        whether the continuing request is still unfinished, and the new
        chunked request's rid."""
        with patch.object(schedule_policy, "HC_CHUNKED_REQ_BUDGET_SHARE", share):
            adder = self.adder(len(waiting), **kwargs)
            chunked = adder.add_chunked_req(_req("chunked", chunked_left))
            for req in waiting:
                res = adder.add_one_req(
                    req,
                    has_chunked_req=chunked is not None,
                    truncation_align_size=None,
                )
                if res == AddReqResult.SKIP:
                    continue
                if res != AddReqResult.CONTINUE:
                    break
        batch = [(r.rid, r.extend_range.length) for r in adder.can_run_list]
        new_chunked = adder.new_chunked_req.rid if adder.new_chunked_req else None
        self.assertFalse(chunked is not None and new_chunked is not None)
        return batch, chunked is not None, new_chunked

    def waiting(self):
        return [_req("long", 100_000), _req("short1", 1_000), _req("short2", 2_000)]

    def test_off_keeps_the_base_batch(self):
        # Case 1: the continuing request takes the whole budget and the
        # waiting queue stops at the first request.
        self.assertEqual(
            self.compose(None, 200_000, self.waiting()),
            ([("chunked", CHUNK)], True, None),
        )

    def test_on_with_waiting_requests_shares_the_budget(self):
        # Case 2: half the budget (page-floored), and the short requests that
        # fit whole join the batch; the long one is skipped, not truncated.
        self.assertEqual(
            self.compose(0.5, 200_000, self.waiting()),
            (
                [("chunked", CHUNK // 2), ("short1", 1_000), ("short2", 2_000)],
                True,
                None,
            ),
        )

    def test_on_without_waiting_requests_takes_the_whole_budget(self):
        # Case 3.
        self.assertEqual(
            self.compose(0.5, 200_000, []),
            ([("chunked", CHUNK)], True, None),
        )

    def test_on_never_truncates_a_second_chunked_request(self):
        # Case 4: only requests that would need truncating are waiting.
        self.assertEqual(
            self.compose(0.5, 200_000, [_req("long1", 40_000), _req("long2", 50_000)]),
            ([("chunked", CHUNK // 2)], True, None),
        )

    def test_on_never_truncates_a_second_ignore_eos_request(self):
        # Case 4 on the ignore_eos path (tree cache disabled).
        batch = self.compose(
            0.5,
            200_000,
            [
                _req("long", 40_000, ignore_eos=True),
                _req("short", 1_000, ignore_eos=True),
            ],
            tree_disabled=True,
        )
        self.assertEqual(
            batch, ([("chunked", CHUNK // 2), ("short", 1_000)], True, None)
        )

    def test_last_chunk_leaving_budget_matches_base(self):
        # Case 5: the continuing request finishes inside its share, so the
        # rest of the budget goes to the queue as before, truncation included.
        for left in (10_000, CHUNK // 2):
            with self.subTest(left=left):
                base = self.compose(None, left, self.waiting())
                self.assertEqual(self.compose(0.5, left, self.waiting()), base)
                self.assertEqual(base[0][0], ("chunked", left))
                self.assertEqual(base[2], "long")

    def test_cap_keeps_chunk_alignment(self):
        with patch.object(schedule_policy, "HC_CHUNKED_REQ_BUDGET_SHARE", 0.3):
            adder = self.adder(1)
            # 0.3 * 65536 = 19660.8 -> page floor 19648, align-4096 floor 16384
            self.assertEqual(adder._hc_chunked_req_cap(None), 19_648)
            self.assertEqual(adder._hc_chunked_req_cap(4096), 16_384)

    def test_cap_is_at_least_the_mamba_checkpoint_grid(self):
        with (
            patch.object(schedule_policy, "HC_CHUNKED_REQ_BUDGET_SHARE", 0.001),
            patch.object(
                schedule_policy, "_hc_mamba_checkpoint_grid", return_value=256
            ),
        ):
            adder = self.adder(1, hybrid_ssm=True)
            # 0.001 * 65536 = 65 -> below one grid unit -> raised to 256
            self.assertEqual(adder._hc_chunked_req_cap(None), 256)
        with (
            patch.object(schedule_policy, "HC_CHUNKED_REQ_BUDGET_SHARE", 0.5),
            patch.object(
                schedule_policy, "_hc_mamba_checkpoint_grid", return_value=192
            ),
        ):
            adder = self.adder(1, hybrid_ssm=True)
            # lcm(64, 192) = 192; 32768 // 192 * 192 = 32640
            self.assertEqual(adder._hc_chunked_req_cap(None), 32_640)


if __name__ == "__main__":
    unittest.main()
