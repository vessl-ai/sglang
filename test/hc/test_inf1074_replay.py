"""GPU-free checks of the INF-1074 split replay (SGLANG_HC_DSA_SPLIT_REPLAY).

Eight ranks run as eight threads, each with its own copy of the instrumentation blocks and
the real Indexer._get_topk_ragged (cut out of dsa_indexer.py). The attn-TP group is a fake
that really exchanges tensors between the threads and moves a virtual clock that the CUDA
events read; the kernels are the stand-ins of test_inf1074_split.py with a per-row cost.

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf1074_replay.py
"""

import json
import os
import threading
import unittest
from unittest import mock

import torch

from test_inf958_topk_row import Scenario, TorchShim
from test_inf1074_split import BOUNDS, TP, SplitTest, three_requests

TLS = threading.local()
BASE = {"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3", "SGLANG_HC_DSA_SPLIT_REPLAY": "base",
        "SGLANG_HC_DSA_SPLIT_REPLAY_WARMUP": "0"}
FULL = {**BASE, "SGLANG_HC_DSA_SPLIT_REPLAY": "full"}


class FakeGroup:
    """The attn-TP group of all ranks: collectives rendezvous at a barrier, and each one also
    brings the virtual clocks of the ranks together (a collective ends when the slowest is in)."""

    def __init__(self, tp):
        self.tp = tp
        self.barrier = threading.Barrier(tp, timeout=20)
        self.slots = [None] * tp
        self.clocks = [0.0] * tp
        self.logs = [[] for _ in range(tp)]

    def view(self, rank):
        return RankGroup(self, rank)

    def exchange(self, rank, value, name):
        self.logs[rank].append(name)
        self.slots[rank] = (value, self.clocks[rank])
        self.barrier.wait()
        got = list(self.slots)
        self.barrier.wait()
        self.clocks[rank] = max(c for _, c in got)
        return [v for v, _ in got]


class RankGroup:
    def __init__(self, shared, rank):
        self.shared, self.rank_in_group, self.world_size = shared, rank, shared.tp

    def all_reduce(self, t):
        return sum(self.shared.exchange(self.rank_in_group, t.clone(), "all_reduce"))

    def all_gather(self, t, dim=0):
        return torch.cat(self.shared.exchange(self.rank_in_group, t.clone(), "all_gather"), dim=dim)

    def all_gatherv(self, inp, sizes=None, output=None):
        assert inp.shape[0] == sizes[self.rank_in_group] and output.shape[0] == sum(sizes)
        output.copy_(torch.cat(self.shared.exchange(self.rank_in_group, inp.clone(), "all_gatherv")))


class FakeEvent:
    clocks = None

    def __init__(self, enable_timing=False):
        self.t = None

    trace = None  # per-rank lists of what the origin thread did, when a test wants the order

    def record(self):
        self.t = FakeEvent.clocks[TLS.rank]
        if FakeEvent.trace is not None:
            FakeEvent.trace[TLS.rank].append("record")

    def elapsed_time(self, end):
        return end.t - self.t

    def query(self):
        return True


def big_scenario():
    return Scenario([(5, 40), (3, 30), (0, 20)])


class ReplayTest(SplitTest):
    def run_ranks(self, env, calls=1, sc=None, budgets=None, cost=None, topk_hook=None, mqa_hook=None,
                  tp=TP, layer=1, cache=None, shim=None, mod_hook=None):
        """Every rank runs `calls` real calls at once; returns per-rank [topk_result, ...] and the group."""
        sc = sc or big_scenario()
        budgets = budgets or [1 << 40] * tp
        cost = cost or [1.0] * tp
        shared = FakeGroup(tp)
        FakeEvent.clocks = shared.clocks
        self.shared = shared
        self.seen = [[] for _ in range(tp)]  # (kind, args) each stand-in was called with, per rank
        if cache is not None:
            self.budget_cache.update(cache)

        def make_mqa(r):
            def mqa(q, kv, w, ks, ke):
                self.seen[r].append(("mqa", q[:, 0, 0].long().tolist(), ks.tolist(), ke.tolist()))
                if mqa_hook:
                    mqa_hook(r, len(self.seen[r]))
                shared.clocks[r] += cost[r] * q.shape[0]
                return sc.full[q[:, 0, 0].long()].clone()
            return mqa

        def make_wrap(r):
            def wrap(fn):
                def topk(logits, topk_, **kw):
                    self.seen[r].append(("topk", {k: (v.tolist() if torch.is_tensor(v) else v)
                                                  for k, v in kw.items()}))
                    out = fn(logits, topk_, **kw)
                    changed = topk_hook(r, len(self.seen[r]), out) if topk_hook else None
                    return out if changed is None else changed
                return topk
            return wrap

        mods = [self.load(env, rank=r, tp=tp, group=shared.view(r), torch_mod=shim() if shim else TorchShim())
                for r in range(tp)]
        for r, m in enumerate(mods):
            if mod_hook:
                mod_hook(r, m)
        preps = [[self.prepare(mods[r], sc, layer=layer, budget=budgets[r], mqa_logits=make_mqa(r),
                               topk_wrap=make_wrap(r)) for _ in range(calls)] for r in range(tp)]
        errors = []

        def work(r):
            TLS.rank = r
            try:
                for fn, args in preps[r]:
                    fn(*args)
            except BaseException as exc:  # a barrier timeout shows up here
                errors.append((r, repr(exc)))
                shared.barrier.abort()

        with mock.patch("torch.cuda.is_current_stream_capturing", lambda: False), \
                mock.patch("torch.distributed.get_rank", lambda: TLS.rank), \
                mock.patch("torch.cuda.Event", FakeEvent), \
                mock.patch("torch.cuda.synchronize", lambda: None), \
                mock.patch("torch.cuda.set_device", lambda device: None), \
                mock.patch("torch.cuda.memory_allocated", lambda: 1000), \
                mock.patch.dict(os.environ, mods[0].env):
            threads = [threading.Thread(target=work, args=(r,)) for r in range(tp)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        self.assertEqual(errors, [])
        self.sc = sc
        return [[args[-1] for _, args in preps[r]] for r in range(tp)]

    def replays(self, rank):
        return self.lines(rank, "split_replay")

    def ops(self):
        return self.shared.logs


class OffTest(ReplayTest):
    def test_without_the_variable_there_are_no_replay_lines_and_meta_keys_are_null(self):
        self.run_ranks({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3"})
        for r in range(TP):
            self.assertEqual(self.replays(r), [])
        m = self.load({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3"})
        self.call(m, three_requests(), layer=1)
        self.call(m, three_requests(), layer=3)
        meta = self.lines(kind="meta")[0]
        self.assertEqual((meta["dsa_replay"], meta["dsa_replay_max"], meta["dsa_replay_warmup"]),
                         (None, None, None))
        self.assertNotIn("dsa_replay_error", meta)

    def test_other_value_turns_it_off_and_says_why(self):
        for value in ("both", "FULL", "1"):
            with self.subTest(value=value):
                m = self.load({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3", "SGLANG_HC_DSA_SPLIT_REPLAY": value})
                self.call(m, three_requests(), layer=1)
                self.call(m, three_requests(), layer=3)
                meta = self.lines(kind="meta")[-1]
                self.assertIn("dsa_replay_error", meta)
                self.assertIsNone(meta["dsa_replay"])
                self.assertEqual(self.lines(kind="split_replay"), [])

    def test_replay_without_split_layers_says_why(self):
        m = self.load({"SGLANG_HC_DSA_SPLIT_REPLAY": "base"})
        self.call(m, three_requests(), layer=1)
        self.call(m, three_requests(), layer=3)
        self.assertIn("dsa_replay_error", self.lines(kind="meta")[0])

    def test_meta_keys_when_on(self):
        m = self.load({**BASE, "SGLANG_HC_DSA_SPLIT_REPLAY_MAX": "7", "SGLANG_HC_DSA_SPLIT_REPLAY_WARMUP": "3"})
        self.call(m, three_requests(), layer=1)
        meta = self.lines(kind="meta")[0]
        self.assertEqual((meta["dsa_replay"], meta["dsa_replay_max"], meta["dsa_replay_warmup"]),
                         ("base", 7, 3))


class BaseModeTest(ReplayTest):
    def test_base_runs_two_sets_that_reproduce_the_real_result(self):
        results = self.run_ranks(BASE)
        for r in range(TP):
            (x,) = self.replays(r)
            self.assertEqual((x["mode"], x["stop"], x["calib"]), ("base", "mode_base", None))
            self.assertEqual(list(x["sets"]), ["base0", "base1"])
            for name, s in x["sets"].items():
                self.assertEqual((s["local_equal"], s["gather_equal"], s["owner_equal"], s["cross_rank"]),
                                 (True, True, True, True), name)
                self.assertEqual(s["diff"], None)
            self.assertTrue(x["sets"]["base0"]["chunks_equal"])
            self.assertTrue(all(s["rows_ok"] for s in x["sets"].values()))
            (split,) = self.splits(r)
            self.assertEqual((x["layer"], x["call_seq"], x["forward_seq"], x["rank"], x["tp"], x["global_rank"]),
                             (split["layer"], split["call_seq"], split["forward_seq"], r, TP, r))
            self.assertEqual(x["orig"]["bounds"], split["bounds"])
            self.assertEqual(x["orig"]["sizes"], split["sizes"])
            self.assertEqual([c[:2] for c in split["chunks"]], x["orig"]["chunks"])
            self.assertFalse(x["budget_was_cached"])

    def test_the_real_result_is_the_one_a_run_without_replay_gives(self):
        with_replay = self.run_ranks(BASE)
        self.dir = os.path.join(self.dir, "off")
        os.makedirs(self.dir)
        without = self.run_ranks({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3"})
        for r in range(TP):
            self.assertTrue(torch.equal(with_replay[r][0], without[r][0]))

    def test_set_times_come_from_the_events_and_the_common_start(self):
        cost = [1.0] * 7 + [3.0]
        self.run_ranks(BASE, cost=cost)
        done = [self.replays(r)[0]["sets"]["base0"]["done_ms"] for r in range(TP)]
        self.assertEqual(len(set(done)), 1)  # the gather ends when the slowest rank is in
        ready = [self.replays(r)[0]["sets"]["base0"]["ready_ms"] for r in range(TP)]
        sizes = self.replays(0)[0]["orig"]["sizes"]
        self.assertEqual(ready, [c * n for c, n in zip(cost, sizes)])
        for r in range(TP):
            s = self.replays(r)[0]["sets"]["base0"]
            self.assertEqual(s["chunks"][-1][2], s["ready_ms"])

    def test_memory_counts_the_tensors_the_set_made(self):
        self.run_ranks(BASE)
        sc = self.sc
        for r in range(TP):
            x = self.replays(r)[0]
            mem = x["sets"]["base0"]["mem"]
            rows = x["orig"]["sizes"][r]
            self.assertEqual(mem["replay_dst_nbytes"], rows * 8 * 4)
            self.assertEqual(mem["replay_out_nbytes"], sc.rows * 8 * 4)
            self.assertEqual(mem["logits_max_nbytes"], rows * sc.keys * 4)
            self.assertEqual(mem["topk_nbytes"], rows * 8 * 4)
            self.assertEqual(mem["alloc_peak_delta"], 0)

    def test_a_cached_budget_is_reported(self):
        self.run_ranks(BASE, cache={0: 1 << 40})
        self.assertTrue(self.replays(0)[0]["budget_was_cached"])

    def test_the_replay_never_asks_the_indexer_for_a_budget(self):
        self.run_ranks({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3"})
        without = len(self.budget_calls)
        self.budget_calls.clear()
        self.run_ranks(FULL, cost=[1.0] * 7 + [3.0])
        self.assertEqual(len(self.budget_calls), without)
        self.assertGreater(without, 0)
        self.assertTrue(all(self.replays(r)[0]["budget_known"] for r in range(TP)))

    def test_warmup_runs_are_not_recorded(self):
        self.run_ranks({**BASE, "SGLANG_HC_DSA_SPLIT_REPLAY_WARMUP": "2"})
        x = self.replays(0)[0]
        self.assertEqual((x["warmup"], list(x["sets"])), (2, ["base0", "base1"]))
        mqa = [s for s in self.seen[0] if s[0] == "mqa"]
        self.assertEqual(len(mqa), 1 + 2 + 2)  # the real call, two warmups, base0, base1

    def test_ranks_with_different_budgets_all_replay_and_their_chunks_follow_the_real_ones(self):
        sc = big_scenario()
        budgets = [4 * sc.keys * 3] + [1 << 40] * (TP - 1)
        self.run_ranks(BASE, sc=sc, budgets=budgets)
        for r in range(TP):
            self.assertEqual(len(self.replays(r)), 1)
        x = self.replays(0)[0]
        self.assertTrue(x["orig"]["need_chunk"])
        self.assertGreater(len(x["orig"]["chunks"]), 1)
        self.assertEqual(x["sets"]["base0"]["chunks"], [c + [x["sets"]["base0"]["chunks"][i][2]]
                                                         for i, c in enumerate(x["orig"]["chunks"])])
        self.assertTrue(x["sets"]["base0"]["chunks_equal"])
        self.assertFalse(self.replays(1)[0]["orig"]["need_chunk"])


class CheckTest(ReplayTest):
    """The replay's top-k differs from the real one in one row of rank 0, from its first replayed call."""

    def perturb(self, change):
        # with no warmup the real call makes the first top-k call of a rank, the replay the second
        def hook(rank, n, out):
            if rank == 0 and n == 4:  # seen holds mqa, topk of the real call, then mqa, topk of base0
                out = out.clone()
                change(out)
                return out
        return hook

    def assert_stops(self, change, **expected):
        self.run_ranks(BASE, topk_hook=self.perturb(change))
        for r in range(TP):
            (x,) = self.replays(r)
            self.assertEqual(x["stop"], "base_check")
            self.assertEqual(list(x["sets"]), ["base0"])
            self.assertFalse(x["sets"]["base0"]["gather_equal"])
            diff = x["sets"]["base0"]["diff"]
            self.assertEqual({k: diff[k] for k in expected}, expected)
            self.assertEqual(diff["rows"], 1)
            self.assertEqual(diff["first"], [0])
        self.assertFalse(self.replays(0)[0]["sets"]["base0"]["local_equal"])
        self.assertTrue(self.replays(1)[0]["sets"]["base0"]["local_equal"])

    def test_two_keys_in_another_order(self):
        def swap(out):
            out[0, 0], out[0, 1] = out[0, 1].clone(), out[0, 0].clone()
        self.assert_stops(swap, order_only=1, key_diff=0, dup=0, pad_diff=0)

    def test_another_key(self):
        def other(out):
            out[0, 0] = 7777
        self.assert_stops(other, order_only=0, key_diff=1, dup=0, pad_diff=0)

    def test_a_key_twice(self):
        def twice(out):
            out[0, 1] = out[0, 0]
        self.assert_stops(twice, order_only=0, key_diff=0, dup=1, pad_diff=0)

    def test_one_more_pad(self):
        def pad(out):
            out[0, 0] = -1
        self.assert_stops(pad, order_only=0, key_diff=0, dup=0, pad_diff=1)

    def test_diff_helper_counts_each_row_once(self):
        m = self.load({})
        real = torch.tensor([[1, 2, 3, -1], [1, 2, 3, -1], [1, 2, 3, -1], [1, 2, 3, -1], [4, 5, 6, 7]], dtype=torch.int32)
        rep = torch.tensor([[3, 2, 1, -1], [1, 2, 9, -1], [1, 1, 3, -1], [1, 2, -1, -1], [4, 5, 6, 7]], dtype=torch.int32)
        d = m.hc_replay_diff(real, rep)
        self.assertEqual(d, {"rows": 4, "first": [0, 1, 2, 3], "order_only": 1, "key_diff": 1, "dup": 1, "pad_diff": 1})
        self.assertEqual(m.hc_replay_diff(real, real)["rows"], 0)

    def test_checksum_is_deterministic_and_sees_order(self):
        m = self.load({})
        a = torch.tensor([[1, 2], [3, 4]], dtype=torch.int32)
        b = torch.tensor([[3, 4], [1, 2]], dtype=torch.int32)
        self.assertEqual(m.hc_replay_checksum(a), m.hc_replay_checksum(a.clone()))
        self.assertNotEqual(m.hc_replay_checksum(a), m.hc_replay_checksum(b))
        self.assertLess(m.hc_replay_checksum(a), 1 << 52)


class MoveTest(SplitTest):
    def setUp(self):
        super().setUp()
        self.m = self.load({})
        self.bounds = [0, 10, 20, 30, 40, 50, 60, 70, 80]
        self.kv = [1] * 80  # each row costs the same, so rows are time

    def move(self, ready, kv=None, bounds=None):
        return self.m.hc_replay_move(ready, bounds or self.bounds, kv or self.kv)

    def test_the_last_rank_gives_rows_from_its_front_to_the_faster_neighbour(self):
        r = self.move([1, 1, 1, 1, 1, 1, 1, 4])
        self.assertEqual((r["slow"], r["neighbor"], r["delta_ms"], r["moved_boundary"]), (7, 6, 1.5, 7))
        self.assertEqual(r["ms_per_key"], 0.4)
        self.assertEqual(r["moved_rows"], 4)  # 4 rows x 0.4 ms is closer to 1.5 than 3 rows
        self.assertEqual(r["cand_bounds"], [0, 10, 20, 30, 40, 50, 60, 74, 80])

    def test_a_slow_rank_in_the_middle_moves_toward_its_faster_neighbour(self):
        r = self.move([5, 5, 5, 4, 8, 1, 5, 5])
        self.assertEqual((r["slow"], r["neighbor"], r["moved_boundary"]), (4, 5, 5))
        self.assertLess(r["cand_bounds"][5], self.bounds[5])  # rows leave the back of rank 4
        self.assertEqual(r["cand_bounds"][:5], self.bounds[:5])
        self.assertEqual(r["cand_bounds"][6:], self.bounds[6:])

    def test_the_neighbour_with_the_smaller_ready_time_wins_and_a_tie_the_smaller_rank(self):
        self.assertEqual(self.move([1, 1, 1, 9, 1, 1, 1, 1])["neighbor"], 2)
        self.assertEqual(self.move([1, 1, 2, 9, 1, 1, 1, 1])["neighbor"], 4)
        self.assertEqual(self.move([9, 1, 1, 1, 1, 1, 1, 1])["neighbor"], 1)

    def test_the_slowest_tie_is_the_smaller_rank(self):
        self.assertEqual(self.move([1, 1, 5, 1, 5, 1, 1, 1])["slow"], 2)

    def test_it_stops_at_the_row_whose_cost_equals_the_delta(self):
        r = self.move([1, 1, 1, 1, 1, 1, 1, 3], kv=[1] * 80)  # ms_per_key 0.3, delta 1.0
        self.assertEqual(r["moved_rows"], 3)  # 0.9 ms is nearer to 1.0 than 1.2 ms
        exact = self.move([1, 1, 1, 1, 1, 1, 1, 2.0], kv=[1] * 80)  # ms_per_key 0.2, delta 0.5
        self.assertEqual(exact["moved_rows"], 2)  # 0.4 vs 0.6: a tie of distance 0.1 goes to fewer rows

    def test_it_is_cut_at_one_row_less_than_the_rank_has(self):
        r = self.move([1, 1, 1, 1, 1, 1, 1, 100], kv=[1] * 79 + [1000])  # the last row would be the cost
        self.assertEqual(r["moved_rows"], 9)
        self.assertEqual(r["cand_bounds"][7], 79)

    def test_nothing_to_move_when_the_ranks_are_even(self):
        r = self.move([2] * 8)
        self.assertEqual((r["moved_rows"], r["cand_bounds"]), (0, self.bounds))

    def test_costs_follow_the_keys_of_each_row(self):
        kv = [1] * 70 + [100, 1, 1, 1, 1, 1, 1, 1, 1, 1]
        r = self.move([1, 1, 1, 1, 1, 1, 1, 2], kv=kv)
        self.assertEqual(r["ms_per_key"], 2 / 109)
        self.assertEqual(r["moved_rows"], 0)  # the first row alone costs 100 / 109 x 2 ms, far from 0.5 ms

    def test_the_same_input_gives_the_same_answer_eight_times(self):
        ready = [1.25, 1.0, 1.5, 1.125, 1.0, 1.0, 1.0, 4.5]
        first = self.move(ready)
        for _ in range(8):
            self.assertEqual(self.move(ready), first)

    def test_row_kv_follows_the_requests(self):
        self.assertEqual(self.m.hc_replay_row_kv([(7, 3), (2, 2)]), [5, 6, 7, 1, 2])
        self.assertEqual(self.m.hc_replay_row_kv([(1, 1)]), [1])

    def test_chunk_plan_of_a_rank_follows_its_own_budget(self):
        keys, bpe = 50, 4
        small = self.m.hc_replay_chunk_plan(bpe, 10, 30, keys, 80, lambda: bpe * keys * 7, False)
        self.assertEqual((small["need_chunk"], small["max_rows"]), (True, 7))
        self.assertEqual(small["chunks"], [[10, 17], [17, 24], [24, 30]])
        big = self.m.hc_replay_chunk_plan(bpe, 10, 30, keys, 80, lambda: 1 << 40, False)
        self.assertEqual((big["need_chunk"], big["max_rows"], big["chunks"]), (False, 20, [[10, 30]]))


class RowsTest(SplitTest):
    def test_rows_run_from_zero_to_the_end_and_every_rank_has_one(self):
        m = self.load({})
        self.assertTrue(m.hc_replay_rows_ok([0, 3, 9, 12], 12))
        for bad, q in (([1, 3, 12], 12), ([0, 3, 12], 13), ([0, 3, 3, 12], 12), ([0, 5, 4, 12], 12)):
            self.assertFalse(m.hc_replay_rows_ok(bad, q), bad)


class FullModeTest(ReplayTest):
    def test_full_runs_five_sets_and_moves_one_boundary(self):
        cost = [1.0] * 7 + [3.0]
        self.run_ranks(FULL, cost=cost)
        for r in range(TP):
            (x,) = self.replays(r)
            self.assertEqual((x["stop"], list(x["sets"])), (None, ["base0", "calib", "base1", "cand", "base2"]))
            for name, s in x["sets"].items():
                self.assertTrue(s["gather_equal"] and s["owner_equal"] and s["cross_rank"], name)
                self.assertIsNone(s["diff"], name)
            c = x["calib"]
            self.assertEqual((c["slow"], c["neighbor"], c["moved_boundary"]), (7, 6, 7))
            self.assertGreater(c["moved_rows"], 0)
            self.assertEqual(c["cand_bounds"][7], x["orig"]["bounds"][7] + c["moved_rows"])
            self.assertEqual(x["sets"]["cand"]["bounds"], c["cand_bounds"])
            self.assertEqual(x["sets"]["base1"]["bounds"], x["orig"]["bounds"])
            self.assertEqual(x["sets"]["base2"]["bounds"], x["orig"]["bounds"])
            differing = [i for i, (a, b) in enumerate(zip(x["sets"]["cand"]["sizes"], x["orig"]["sizes"])) if a != b]
            self.assertEqual(differing, [6, 7])
            self.assertGreaterEqual(c["calib_ms"], 0)
        x = self.replays(0)[0]
        self.assertEqual(len(x["calib"]["ready_ms_all"]), TP)
        self.assertEqual(len(x["calib"]["chunks_all"]), TP)
        self.assertEqual(len(x["calib"]["cand_chunks_all"]), TP)
        for key in ("cand_chunks_all", "cand_bounds", "slow", "neighbor", "moved_rows", "delta_ms", "ready_ms_all"):
            self.assertEqual(len({json.dumps(self.replays(r)[0]["calib"][key]) for r in range(TP)}), 1, key)

    def test_the_candidate_is_faster_than_the_even_split_when_a_rank_is_slow(self):
        self.run_ranks(FULL, cost=[1.0] * 7 + [3.0])
        s = self.replays(0)[0]["sets"]
        self.assertLess(s["cand"]["done_ms"], s["base1"]["done_ms"])
        self.assertEqual(s["base1"]["done_ms"], s["base2"]["done_ms"])

    def test_the_candidate_chunks_follow_each_ranks_own_budget(self):
        sc = big_scenario()
        budgets = [4 * sc.keys * 3] + [1 << 40] * (TP - 1)
        self.run_ranks(FULL, sc=sc, budgets=budgets, cost=[1.0] * 7 + [3.0])
        x = self.replays(3)[0]
        cb = x["calib"]["cand_bounds"]
        cand = x["calib"]["cand_chunks_all"]
        for r in range(TP):
            self.assertEqual(cand[r][0][0], cb[r])
            self.assertEqual(cand[r][-1][1], cb[r + 1])
            for prev, nxt in zip(cand[r][:-1], cand[r][1:]):
                self.assertEqual(prev[1], nxt[0])
        self.assertTrue(all(c[1] - c[0] <= 3 for c in cand[0]))
        self.assertEqual(len(cand[1]), 1)
        self.assertEqual(self.replays(0)[0]["sets"]["cand"]["chunks"][0][:2], cand[0][0])

    def test_no_move_stops_after_the_calibration_set(self):
        sc = Scenario([(0, 64), (0, 64)])
        bounds = BOUNDS(sc.forward_batch().seq_lens_cpu, [64, 64], 128, TP)
        sizes = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        self.run_ranks(FULL, sc=sc, cost=[1.0 / n for n in sizes])  # every rank is ready at the same time
        x = self.replays(0)[0]
        self.assertEqual(x["stop"], "no_move")
        self.assertEqual(list(x["sets"]), ["base0", "calib"])
        self.assertEqual(x["calib"]["moved_rows"], 0)


class CollectiveOrderTest(ReplayTest):
    def test_a_failing_rank_stops_everyone_and_the_collectives_stay_in_step(self):
        def fail(rank, n):
            if rank == 3 and n == 3:  # the first replayed chunk of base0 (after the real call's two stand-in calls)
                raise RuntimeError("boom")
        self.run_ranks(BASE, calls=2, mqa_hook=fail)
        for r in range(TP):
            (x,) = self.replays(r)  # the second call replays nothing
            self.assertEqual(x["stop"], "error", r)
        self.assertIn("boom", self.replays(3)[0]["sets"]["base0"]["error"])
        self.assertIn("boom", self.replays(3)[0]["error"])
        self.assertIn("failed on rank [3]", self.replays(0)[0]["error"])
        ops = self.ops()
        self.assertTrue(all(o == ops[0] for o in ops))
        # the second real call added only its own all_gatherv
        self.assertEqual(ops[0][-1], "all_gatherv")
        self.assertEqual(ops[0].count("all_gatherv"), 2 + 1)

    def test_a_failing_rank_on_the_first_set_still_leaves_every_rank_with_the_same_collectives(self):
        def fail(rank, n):
            if rank == 5 and n == 2:
                raise RuntimeError("late")
        self.run_ranks(BASE, calls=1, mqa_hook=fail)
        ops = self.ops()
        self.assertTrue(all(o == ops[0] for o in ops))

    def test_a_rank_that_cannot_allocate_its_buffers_stops_everyone_at_the_same_collective(self):
        class NoMemory(TorchShim):
            def __getattr__(self, name):
                if name == "empty" and TLS.rank == 3:
                    def empty(*a, **k):
                        raise MemoryError("out of memory")
                    return empty
                return super().__getattr__(name)

        self.run_ranks(BASE, calls=2, shim=NoMemory)
        for r in range(TP):
            (x,) = self.replays(r)
            self.assertEqual((x["stop"], list(x["sets"])), ("error", ["base0"]), r)
        self.assertIn("MemoryError", self.replays(3)[0]["error"])
        self.assertIn("buffers failed on rank [3]", self.replays(0)[0]["error"])
        ops = self.ops()
        self.assertTrue(all(o == ops[0] for o in ops))
        self.assertEqual(ops[0].count("all_gatherv"), 2)  # the two real calls: no replay kernel ran

    def test_a_rank_that_cannot_write_its_line_stops_everyone_and_keeps_the_collectives_in_step(self):
        def break_write(rank, m):
            if rank == 2:
                real = m._HC_TOPK_COMPARE._write

                def write(line):
                    if line["kind"] == "split_replay":
                        raise OSError("disk full")
                    return real(line)
                m._HC_TOPK_COMPARE._write = write

        self.run_ranks(BASE, calls=2, mod_hook=break_write)
        self.assertEqual(len(self.replays(2)), 0)
        self.assertEqual([x["reason"] for x in self.lines(2, "split_replay_skipped")], ["error"])
        for r in (0, 1, 3):
            self.assertEqual(len(self.replays(r)), 1)  # the second call replays on no rank
        ops = self.ops()
        self.assertTrue(all(o == ops[0] for o in ops))

    def test_after_the_cap_nothing_is_replayed(self):
        self.run_ranks({**BASE, "SGLANG_HC_DSA_SPLIT_REPLAY_MAX": "2"}, calls=4)
        for r in range(TP):
            self.assertEqual(len(self.replays(r)), 2)
            self.assertEqual([x["call_seq"] for x in self.replays(r)], [0, 1])
        ops = self.ops()
        self.assertTrue(all(o == ops[0] for o in ops))

    def test_a_batch_of_one_request_is_not_replayed(self):
        self.run_ranks(BASE, sc=Scenario([(0, 128)]))
        for r in range(TP):
            self.assertEqual(self.replays(r), [])

    def test_a_layer_that_is_not_listed_is_not_replayed(self):
        self.run_ranks(BASE, layer=5)
        self.assertEqual(self.replays(0), [])


class SameArgumentsTest(ReplayTest):
    def test_the_replay_hands_the_kernels_what_the_real_call_does(self):
        sc = big_scenario()
        budgets = [4 * sc.keys * 3] * TP  # several chunks on every rank
        self.run_ranks(BASE, sc=sc, budgets=budgets)
        for r in range(TP):
            seen = self.seen[r]
            n = len(self.replays(r)[0]["orig"]["chunks"]) * 2  # a stand-in call per kernel per chunk
            self.assertGreater(n, 2)
            real, base0 = seen[:n], seen[n: 2 * n]
            self.assertEqual(real, base0)


if __name__ == "__main__":
    unittest.main()
