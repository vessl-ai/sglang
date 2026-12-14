"""CacheObserver (SGLANG_CACHE_OBS): request lines, prompt-tail classes, the
same-path gap index and the host-eviction histograms, on CPU."""

import json
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache import cache_observer as co
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

IDS = {
    "<|system|>": 1,
    "<|user|>": 2,
    "<|assistant|>": 3,
    "<|observation|>": 4,
    "<tool_call>": 5,
}


def tearDownModule():
    # The observer is process-wide: leave the env default for later modules.
    co._OBSERVER = None


def _observer():
    obs = co.reset_cache_observer_for_test(True)
    obs._special = dict(IDS)
    obs._role = "prefill"
    obs.summary_s = 1e9
    return obs


def _req(rid, tokens, *, last_node=None, finished=True, room=7):
    return SimpleNamespace(
        rid=rid,
        bootstrap_room=room,
        origin_input_ids=array("q", tokens),
        output_ids=array("q"),
        finished=lambda: finished,
        finished_reason=SimpleNamespace(to_json=lambda: {"type": "length"}),
        last_node=last_node,
        prefix_len=0,
        cached_tokens_device=0,
        cached_tokens_host=0,
        cached_tokens_storage=0,
        mamba_branching_seqlen=None,
    )


class TestTail(unittest.TestCase):
    def test_after_tool_call(self):
        obs = _observer()
        # system, user, assistant(tool call), observation, generation prompt
        toks = [1, 9, 2, 9, 9, 3, 9, 5, 9, 4, 9, 9, 3]
        self.assertEqual(
            obs.classify_tail(array("q", toks)),
            {"last": "observation", "prev_tool_call": True},
        )

    def test_after_final_answer(self):
        obs = _observer()
        toks = [1, 9, 2, 9, 3, 9, 9, 2, 9, 3]
        self.assertEqual(
            obs.classify_tail(array("q", toks)),
            {"last": "user", "prev_tool_call": False},
        )

    def test_first_turn_and_unknown_tokens(self):
        obs = _observer()
        self.assertEqual(
            obs.classify_tail(array("q", [1, 9, 2, 9, 3])),
            {"last": "user", "prev_tool_call": None},
        )
        obs._special = {}
        self.assertEqual(
            obs.classify_tail(array("q", [1, 2, 3])),
            {"last": None, "prev_tool_call": None},
        )


class TestRequestLines(unittest.TestCase):
    def _emitted(self, logger_mock):
        return [
            json.loads(call.args[1])
            for call in logger_mock.info.call_args_list
            if call.args and call.args[0] == "CACHEOBS %s"
        ]

    def test_split_state_miss_and_same_path_gap(self):
        obs = _observer()
        with mock.patch.object(co, "logger") as log, mock.patch.object(
            co.time, "time", side_effect=[100.0, 101.0, 101.0, 130.0, 131.0, 131.0]
        ):
            a = _req("a", [1, 9, 2, 9, 3], last_node=42)
            obs.on_match(
                a,
                SimpleNamespace(
                    full_kv_hit_length=0, last_visited_node_id=None, best_match_node=0
                ),
            )
            obs.on_admit(a)
            obs.on_release(a)
            b = _req("b", [1, 9, 2, 9, 3, 9, 5, 4, 9, 3], last_node=43)
            b.prefix_len = 256
            b.cached_tokens_device = 200
            b.cached_tokens_host = 56
            obs.on_match(
                b,
                SimpleNamespace(
                    full_kv_hit_length=512, last_visited_node_id=42, best_match_node=40
                ),
            )
            obs.on_admit(b)
            obs.on_prefetch(
                "b",
                {"outcome": "success", "l3_kv_pages": 3, "l3_restorable_pages": 2},
            )
            obs.page_size = 256
            obs.on_release(b)
        lines = self._emitted(log)
        self.assertEqual([r["rid"] for r in lines], ["a", "b"])
        rb = lines[1]
        self.assertEqual(rb["dev"], 200)
        self.assertEqual(rb["host"], 56)
        self.assertEqual(rb["recomp"], 10 - 256)  # toy prompt: only the arithmetic
        self.assertEqual(rb["state_miss"], 256)
        self.assertEqual(rb["l3_state_miss"], 256)
        self.assertEqual(rb["prev"]["rid"], "a")
        self.assertEqual(rb["prev"]["gap_s"], 29.0)
        self.assertEqual(rb["tail"], {"last": "observation", "prev_tool_call": True})
        self.assertEqual(obs.counters["prev_found"], 1)

    def test_unfinished_and_off_write_nothing(self):
        obs = _observer()
        with mock.patch.object(co, "logger") as log:
            obs.on_release(_req("x", [1], finished=False))
            off = co.reset_cache_observer_for_test(False)
            off.on_release(_req("y", [1]))
            off.on_host_kv_free([torch.arange(4)])
        self.assertEqual(self._emitted(log), [])

    def test_decode_line(self):
        obs = _observer()
        obs._role = "decode"
        r = _req("d", [1, 2])
        r.output_ids = array("q", [9, 5, 9])
        with mock.patch.object(co, "logger") as log:
            obs.on_release(r)
        (line,) = self._emitted(log)
        self.assertEqual(line["output"], 3)
        self.assertTrue(line["tool_call"])
        self.assertEqual(line["finish"], "length")


class TestEvictionShadow(unittest.TestCase):
    def test_age_idle_uses_and_size(self):
        obs = _observer()
        obs.attach_host_pool(num_tokens=64, page_size=4)
        pages = torch.arange(8, 16)  # host pages 2 and 3
        with mock.patch.object(co.time, "time", side_effect=[10.0, 14.0, 26.0, 26.0]):
            obs.on_host_write(pages)
            obs.on_host_load(pages[:4])
            obs.on_host_kv_free([pages])
        self.assertEqual(obs.counters["host_evicted_nodes"], 1)
        self.assertEqual(obs.counters["host_evicted_tokens"], 8)
        self.assertEqual(dict(obs.ev_size.weighted), {3: 8})  # 8 tokens -> bin 3
        self.assertEqual(dict(obs.ev_age.weighted), {4: 8})  # 16 s -> bin 4
        self.assertEqual(dict(obs.ev_idle.weighted), {3: 8})  # 12 s -> bin 3
        self.assertEqual(dict(obs.ev_uses), {1: 8})
        # Freed pages forget their history.
        self.assertEqual(obs._born[2:4].tolist(), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
