"""CPU-only tests for the cache placement policy's stage 2 (INF-1099): the
rules that change cache decisions. 2-0b: the decision config is identical on
every rank or the server stops; the compact parameter form.
"""

import multiprocessing as mp
import os
import tempfile
import unittest
from datetime import timedelta

import torch

from sglang.srt.mem_cache.cache_policy import (
    CachePolicyParams,
    agree_across_ranks,
    load_cache_policy_params,
    reset_cache_policy_for_test,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


def _agree_worker(rank, rendezvous, raw_by_rank, out):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        rt = reset_cache_policy_for_test(True, raw_params=raw_by_rank[rank])
        try:
            agree_across_ranks(rt.decision_digest(), torch.distributed.group.WORLD)
            out.put((rank, "ok"))
        except RuntimeError as e:
            out.put((rank, "mismatch" if "differs across ranks" in str(e) else repr(e)))
    finally:
        torch.distributed.destroy_process_group()


def _run_two_ranks(raw_by_rank):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(
                target=_agree_worker,
                args=(rank, os.path.join(tmp, "rdv"), raw_by_rank, out),
            )
            for rank in range(2)
        ]
        for p in procs:
            p.start()
        results = dict(out.get(timeout=120) for _ in procs)
        for p in procs:
            p.join(timeout=60)
    return results


class TestParamsAgreement(CustomTestCase):
    def test_same_config_passes_and_different_config_stops_every_rank(self):
        self.assertEqual(
            _run_two_ranks(["y_on:3", "y_on:3"]), {0: "ok", 1: "ok"}
        )
        self.assertEqual(
            _run_two_ranks(["y_on:3", "y_on:4"]), {0: "mismatch", 1: "mismatch"}
        )

    def test_no_group_or_one_rank_skips_the_check(self):
        agree_across_ranks("0" * 64, None)

    def test_compact_form_matches_json(self):
        compact = load_cache_policy_params("y_on:3.5,f_on:3,state_pin_slots:64")
        as_json = load_cache_policy_params(
            '{"y_on": 3.5, "f_on": 3, "state_pin_slots": 64}'
        )
        self.assertEqual(compact, as_json)
        self.assertEqual(compact.digest(), as_json.digest())
        # The compact form fits a launcher's env value pattern.
        self.assertRegex("y_on:3.5,f_on:3,state_pin_slots:64", r"^[A-Za-z0-9._,:-]{0,64}$")
        with self.assertRaises(ValueError):
            load_cache_policy_params("y_on")
        with self.assertRaises(ValueError):
            load_cache_policy_params("nope:1")
        self.assertEqual(load_cache_policy_params(" "), CachePolicyParams())

    def test_digest_covers_the_params(self):
        a = reset_cache_policy_for_test(True, raw_params="y_on:3").decision_digest()
        b = reset_cache_policy_for_test(True, raw_params="y_on:3").decision_digest()
        c = reset_cache_policy_for_test(True, raw_params="y_on:5").decision_digest()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


if __name__ == "__main__":
    unittest.main()
