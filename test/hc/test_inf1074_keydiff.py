"""GPU-free checks of the INF-1074 key diff diagnostic (SGLANG_HC_DSA_REPLAY_KEYDIFF).

The same eight rank threads, fake group and kernel stand-ins as test_inf1074_replay.py. The
diagnostic's input is a replay whose base0 set selects other keys than the real call: here a
stand-in changes one selection (or one score, offset or range) of one row of rank 0 only in base0.

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf1074_keydiff.py
"""

import os
import struct
import unittest

import torch

from test_inf1074_replay import BASE, TP, ReplayTest, big_scenario
from test_inf1074_split import SplitTest

KD = {**BASE, "SGLANG_HC_DSA_REPLAY_KEYDIFF": "1"}
ROW = 12  # a row of request 0 (prefix 5, so 18 valid keys) that rank 0 computes
TOPK = 8


def bits(x: float) -> str:
    return struct.pack(">f", x).hex()


def window_order(sc, row):
    """Positions of a row's window, best score first, as the masked row ranks them."""
    window = sc.mask(sc.full[row, int(sc.ks[row]): int(sc.ks[row] + sc.lens[row])], row)
    return window.argsort(descending=True).tolist()


class KeydiffTest(ReplayTest):
    def run_kd(self, env=KD, **kw):
        """A run whose base0 differs from the real call as `kw` says; returns the base0 keydiff of each rank."""
        self.run_ranks(env, **kw)
        return [self.replays(r)[0]["sets"]["base0"].get("keydiff") for r in range(TP)]

    def on_base0(self, rank, change):
        """A stand-in hook that runs `change()` once, when `rank` starts the mqa of base0
        (the real call made the stand-in calls 1 and 2)."""
        def hook(r, n):
            if r == rank and n == 3:
                change()
        return hook

    def after_real_call(self, rank, change, then=None):
        """A top-k hook that runs `change()` once the real call's selection on `rank` is made, before
        the replay computes anything (so before the fingerprints of base0), then hands on to `then`."""
        def hook(r, n, out):
            if r == rank and n == 2:
                change()
            return then(r, n, out) if then else None
        return hook

    def swap_selection(self, row, take_from=None):
        """A top-k hook: base0's selection of `row` holds `take_from` (or a key it did not select) instead of one key."""
        def hook(rank, n, out):
            if rank == 0 and n == 4:
                out = out.clone()
                chosen = out[row].tolist()
                new = take_from if take_from is not None else next(p for p in range(18) if p not in chosen)
                gone = next(p for p in chosen if p != new and p not in (0, 17))
                out[row, chosen.index(gone)] = new
                return out
        return hook

    def one(self, kd):
        self.assertEqual(kd[0]["rows_recorded"], 1)
        return kd[0]["rows"][0]


class OffTest(KeydiffTest):
    def test_without_the_variable_nothing_is_kept_and_meta_says_null(self):
        copies = []
        self.run_ranks(BASE, mod_hook=lambda r, m: m._HcKeep.chunk.__globals__.update(
            _hc_host_copy=lambda dst, src: copies.append(r)))
        self.assertEqual(copies, [])
        for r in range(TP):
            self.assertNotIn("keydiff", self.replays(r)[0]["sets"]["base0"])
        self.assertIsNone(self.lines(0, "meta")[0]["dsa_replay_keydiff"])

    def test_the_variable_without_a_replay_says_why_and_does_nothing(self):
        m = self.load({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3", "SGLANG_HC_DSA_REPLAY_KEYDIFF": "1"})
        self.call(m, big_scenario(), layer=1)
        meta = self.lines(kind="meta")[0]
        self.assertIsNone(meta["dsa_replay_keydiff"])
        self.assertIn("dsa_replay_keydiff_error", meta)

    def test_meta_when_on(self):
        m = self.load({**KD, "SGLANG_HC_DSA_REPLAY_KEYDIFF_ROWS": "3", "SGLANG_HC_DSA_REPLAY_KEYDIFF_MB": "5"})
        self.call(m, big_scenario(), layer=1)
        self.assertEqual(self.lines(kind="meta")[0]["dsa_replay_keydiff"], {"rows": 3, "mb": 5})
        m = self.load(KD)
        self.call(m, big_scenario(), layer=1)
        self.assertEqual(self.lines(kind="meta")[-1]["dsa_replay_keydiff"], {"rows": 16, "mb": 1024})

    def test_the_real_result_and_the_collectives_are_those_of_a_run_without_it(self):
        with_kd = self.run_ranks(KD)
        ops = self.ops()
        self.dir = os.path.join(self.dir, "off")
        os.makedirs(self.dir)
        without = self.run_ranks(BASE)
        for r in range(TP):
            self.assertTrue(torch.equal(with_kd[r][0], without[r][0]))
        self.assertEqual(ops, self.ops())


class SameScoresTest(KeydiffTest):
    """Another key of the same score: the selection at a tie differs, the scores do not."""

    def setUp(self):
        super().setUp()
        self.sc = sc = big_scenario()
        order = window_order(sc, ROW)
        self.p8, self.p9 = order[TOPK - 1], order[TOPK]
        sc.full[ROW, self.p9] = sc.full[ROW, self.p8]  # the 8th and 9th best are tied
        self.value = bits(float(sc.full[ROW, self.p8]))

    def hook(self):
        def hook(rank, n, out):
            if rank == 0 and n == 4:
                out = out.clone()
                chosen = out[ROW].tolist()
                held = self.p8 if self.p8 in chosen else self.p9
                out[ROW, chosen.index(held)] = self.p9 if held == self.p8 else self.p8
                return out
        return hook

    def test_the_row_is_recorded_by_its_owner_with_equal_scores_and_the_tied_boundary(self):
        kd = self.run_kd(sc=self.sc, topk_hook=self.hook())
        for r in range(TP):
            x = self.replays(r)[0]
            self.assertEqual((x["stop"], list(x["sets"])), ("base_check", ["base0"]))  # no base1
            self.assertEqual(x["sets"]["base0"]["diff"]["key_rows"], [ROW])
            self.assertEqual((kd[r]["status"], kd[r]["in_timing"], kd[r]["inputs"]["equal"]), ("ok", True, True))
        self.assertEqual(kd[0]["rows_total"], 1)
        for r in range(1, TP):
            self.assertEqual((kd[r]["rows_total"], kd[r]["rows"]), (0, []))
        row = self.one(kd)
        self.assertEqual((row["row"], row["owner"], row["class"], row["req"], row["req_pos"]), (ROW, 0, "key_diff", 0, ROW))
        self.assertEqual((row["seq_len"], row["extend_len"]), (45, 40))
        self.assertEqual(row["scores"], {"equal": True, "diff_n": 0, "diff_first": []})
        self.assertEqual((row["orig_range"], row["base0_range"]), ([0, 18], [0, 18]))
        self.assertEqual((row["orig_offset"], row["base0_offset"]), (0, 0))
        self.assertEqual((row["orig_only_n"], row["base0_only_n"]), (1, 1))
        (orig,), (base,) = row["orig_only"], row["base0_only"]
        self.assertEqual({orig, base}, {self.p8, self.p9})
        self.assertEqual(row["swap"], {"orig_only": [[orig, self.value, self.value]],
                                       "base0_only": [[base, self.value, self.value]]})
        for side in ("orig", "base0"):
            b = row["boundary"][side]
            self.assertEqual((b["k"], b["value_hex"], b["eq_n"], b["gt_n"]), (TOPK, self.value, 2, TOPK - 1))
        self.assertEqual(row["mode"]["method"], "RAGGED")
        self.assertEqual(row["mode"]["logits_dtype"], "float32")
        self.assertEqual(kd[0]["scores_rows_compared"], self.replays(0)[0]["orig"]["sizes"][0])
        self.assertEqual(kd[0]["scores_rows_differ"], 0)
        self.assertEqual(kd[0]["orig_keep"]["status"], "ok")
        self.assertEqual(kd[0]["orig_keep"]["bytes"], kd[0]["orig_keep"]["need_bytes"])


class ChangedScoreTest(KeydiffTest):
    def test_a_score_that_changes_in_base0_enters_the_selection_and_the_record_shows_it(self):
        sc = big_scenario()
        order = window_order(sc, ROW)
        out_pos, boundary_pos = order[-1], order[TOPK - 1]  # the worst key replaces the 8th best
        old, boundary_old = float(sc.full[ROW, out_pos]), float(sc.full[ROW, boundary_pos])

        def change():
            sc.full[ROW, out_pos] = 1000.0
        kd = self.run_kd(sc=sc, mqa_hook=self.on_base0(0, change))
        row = self.one(kd)
        self.assertEqual((row["class"], row["orig_only"], row["base0_only"]), ("key_diff", [boundary_pos], [out_pos]))
        self.assertEqual(row["scores"], {"equal": False, "diff_n": 1, "diff_first": [[out_pos, bits(old), bits(1000.0)]]})
        self.assertEqual(row["swap"]["base0_only"], [[out_pos, bits(old), bits(1000.0)]])
        self.assertEqual(row["swap"]["orig_only"], [[boundary_pos, bits(boundary_old), bits(boundary_old)]])
        self.assertEqual(row["boundary"]["orig"]["value_hex"], bits(boundary_old))
        self.assertNotEqual(row["boundary"]["base0"]["value_hex"], bits(boundary_old))
        self.assertEqual((kd[0]["scores_rows_compared"], kd[0]["scores_rows_differ"]),
                         (self.replays(0)[0]["orig"]["sizes"][0], 1))
        self.assertTrue(kd[0]["inputs"]["equal"])  # the scores changed, not an input the fingerprints cover


class OffsetAndRangeTest(KeydiffTest):
    def test_an_offset_that_differs_is_recorded_on_each_side(self):
        sc = big_scenario()
        kd = self.run_kd(sc=sc, topk_hook=self.after_real_call(
            0, lambda: sc.offsets.__setitem__(ROW, 5), then=self.swap_selection(ROW)))
        row = self.one(kd)
        self.assertEqual((row["orig_offset"], row["base0_offset"]), (0, 5))
        self.assertFalse(kd[0]["inputs"]["equal"])
        self.assertEqual(row["scores"]["equal"], True)
        (orig,), (base,) = row["orig_raw"], row["base0_raw"]
        self.assertEqual((row["orig_only"], row["base0_only"]), ([orig - 0], [base - 5]))  # each by its own offset

    def test_a_range_that_differs_has_no_score_comparison(self):
        sc = big_scenario()
        kd = self.run_kd(sc=sc, topk_hook=self.after_real_call(0, lambda: sc.ks.__setitem__(ROW, 1)))
        rows = {x["row"]: x for x in kd[0]["rows"]}
        self.assertIn(ROW, rows)
        row = rows[ROW]
        self.assertEqual((row["orig_range"], row["base0_range"]), ([0, 18], [1, 19]))
        self.assertEqual((row["scores"], row["scores_reason"]), (None, "range_diff"))
        self.assertGreaterEqual(kd[0]["scores_rows_differ"], 1)
        self.assertFalse(kd[0]["inputs"]["equal"])


class LimitTest(KeydiffTest):
    def hook(self):
        def hook(rank, n, out):
            if rank == 0 and n == 4:
                out = out.clone()
                out[10:13, 0] = 7777  # another key in three rows
                return out
        return hook

    def test_over_the_memory_limit_nothing_is_kept_and_the_record_says_how_much_was_needed(self):
        env = {**KD, "SGLANG_HC_DSA_REPLAY_KEYDIFF_MB": "0"}
        kd = self.run_kd(env, topk_hook=self.hook())
        need = self.replays(0)[0]["orig"]["sizes"][0] * self.sc.keys * 4
        for side in ("orig_keep", "base0_keep"):
            self.assertEqual({k: kd[0][side][k] for k in ("status", "bytes", "need_bytes", "limit_bytes")},
                             {"status": "over_limit", "bytes": 0, "need_bytes": need, "limit_bytes": 0})
        self.assertEqual((kd[0]["rows_total"], kd[0]["rows_recorded"]), (3, 3))
        for row in kd[0]["rows"]:
            self.assertEqual((row["scores"], row["scores_reason"]), (None, "orig_over_limit"))
            self.assertEqual(row["boundary"], {"orig": None, "base0": None})
            self.assertEqual(row["swap"]["orig_only"], [[p, None, None] for p, *_ in row["swap"]["orig_only"]])
            self.assertEqual(row["orig_range"], [0, int(self.sc.lens[row["row"]])])  # ranges are kept regardless
        self.assertEqual((kd[0]["scores_rows_compared"], kd[0]["scores_rows_differ"]), (0, 0))

    def test_the_row_limit_counts_the_rows_and_cuts_the_records(self):
        kd = self.run_kd({**KD, "SGLANG_HC_DSA_REPLAY_KEYDIFF_ROWS": "1"}, topk_hook=self.hook())
        self.assertEqual((kd[0]["rows_total"], kd[0]["rows_recorded"], len(kd[0]["rows"])), (3, 1, 1))
        self.assertEqual(kd[0]["rows"][0]["row"], 10)
        diff = self.replays(1)[0]["sets"]["base0"]["diff"]
        self.assertEqual((diff["key_diff"], diff["key_rows"]), (3, [10]))


class NotReproducedTest(KeydiffTest):
    def test_rows_that_differ_only_in_order_leave_no_records_but_the_scores_are_still_compared(self):
        def hook(rank, n, out):
            if rank == 0 and n == 4:
                out = out.clone()
                out[ROW, 0], out[ROW, 1] = out[ROW, 1].clone(), out[ROW, 0].clone()
                return out
        kd = self.run_kd(topk_hook=hook)
        sizes = self.replays(0)[0]["orig"]["sizes"]
        for r in range(TP):
            self.assertEqual((kd[r]["status"], kd[r]["rows"], kd[r]["rows_total"]), ("not_reproduced", [], 0))
            self.assertEqual((kd[r]["scores_rows_compared"], kd[r]["scores_rows_differ"]), (sizes[r], 0))
            self.assertTrue(kd[r]["inputs"]["equal"])
        self.assertEqual(self.replays(0)[0]["sets"]["base0"]["diff"]["order_only"], 1)

    def test_a_replay_that_reproduces_the_result_is_not_reproduced_too(self):
        kd = self.run_kd()
        self.assertEqual({k["status"] for k in kd}, {"not_reproduced"})
        self.assertEqual([k["scores_rows_compared"] for k in kd], self.replays(0)[0]["orig"]["sizes"])


class FailureTest(KeydiffTest):
    def test_a_failing_host_copy_is_that_ranks_status_and_nothing_else(self):
        base = self.run_ranks(BASE)
        ops = self.ops()
        self.dir = os.path.join(self.dir, "kd")
        os.makedirs(self.dir)

        def boom(rank, m):
            if rank == 3:
                def copy(dst, src):
                    raise RuntimeError("no host memory")
                m._HcKeep.chunk.__globals__["_hc_host_copy"] = copy
        results = self.run_ranks(KD, mod_hook=boom)
        self.assertEqual(ops, self.ops())  # the same collectives in the same order
        for r in range(TP):
            self.assertTrue(torch.equal(results[r][0], base[r][0]))
            x = self.replays(r)[0]
            self.assertEqual((x["stop"], list(x["sets"])), ("mode_base", ["base0", "base1"]))
            self.assertTrue(x["sets"]["base0"]["gather_equal"])
        kd = [self.replays(r)[0]["sets"]["base0"]["keydiff"] for r in range(TP)]
        self.assertEqual(kd[3]["status"], "error")
        self.assertIn("no host memory", kd[3]["error"])
        self.assertEqual(kd[3]["orig_keep"]["status"], "error")
        self.assertEqual({k["status"] for r, k in enumerate(kd) if r != 3}, {"not_reproduced"})

    def test_a_failure_while_recording_a_row_is_that_ranks_status_and_the_set_goes_on(self):
        hook = LimitTest.hook(self)
        self.run_ranks(BASE, topk_hook=hook)
        ops = self.ops()
        self.dir = os.path.join(self.dir, "kd")
        os.makedirs(self.dir)

        def boom(rank, m):
            def row(*a, **k):
                raise RuntimeError("cannot describe the row")
            m._HcKeep.chunk.__globals__["_hc_keydiff_row"] = row
        self.run_ranks(KD, topk_hook=hook, mod_hook=boom)
        self.assertEqual(ops, self.ops())
        for r in range(TP):
            x = self.replays(r)[0]
            self.assertEqual((x["stop"], list(x["sets"])), ("base_check", ["base0"]), r)
            self.assertFalse(x["sets"]["base0"]["gather_equal"])
        kd = self.replays(0)[0]["sets"]["base0"]["keydiff"]
        self.assertEqual(kd["status"], "error")
        self.assertIn("cannot describe the row", kd["error"])

    def test_the_copy_reads_the_scores_and_leaves_them_as_they_were(self):
        copies = []

        def watch(rank, m):
            g = m._HcKeep.chunk.__globals__
            real = g["_hc_host_copy"]

            def copy(dst, src):
                before = src.clone()
                real(dst, src)
                copies.append((rank, torch.equal(src, before), torch.equal(dst, src)))
            g["_hc_host_copy"] = copy
        self.run_ranks(KD, mod_hook=watch)
        self.assertEqual({r for r, *_ in copies}, set(range(TP)))
        self.assertEqual(len(copies), 2 * TP)  # the real call's one chunk and base0's, on every rank
        self.assertTrue(all(unchanged and same for _, unchanged, same in copies))

    def test_a_failure_to_start_keeping_does_not_reach_the_forward(self):
        def break_start(rank, m):
            def fingerprints(*a, **k):
                raise RuntimeError("no fingerprints")
            if rank == 2:
                m._HcKeep.chunk.__globals__["hc_keydiff_inputs"] = fingerprints
        base = self.run_ranks(BASE)
        self.dir = os.path.join(self.dir, "kd")
        os.makedirs(self.dir)
        results = self.run_ranks(KD, mod_hook=break_start)
        for r in range(TP):
            self.assertTrue(torch.equal(results[r][0], base[r][0]))
        kd = self.replays(2)[0]["sets"]["base0"]["keydiff"]
        self.assertEqual(kd["status"], "error")

    def test_the_keydiff_exists_only_in_base0(self):
        self.run_ranks({**KD, "SGLANG_HC_DSA_SPLIT_REPLAY": "full"}, cost=[1.0] * 7 + [3.0])
        sets = self.replays(0)[0]["sets"]
        self.assertIn("keydiff", sets["base0"])
        self.assertEqual([n for n, s in sets.items() if "keydiff" in s], ["base0"])


class UnitTest(SplitTest):
    def setUp(self):
        super().setUp()
        self.m = self.load({})

    def boundary(self, values, k):
        return self.m._hc_keydiff_boundary(torch.tensor(values, dtype=torch.float32), k)

    def test_exactly_k_valid_keys_have_no_kth_value(self):
        self.assertEqual(self.boundary([5, 4, 3], 3), {"k": 3, "value_hex": None, "why": "valid_le_k"})
        self.assertEqual(self.boundary([5], 3)["why"], "valid_le_k")

    def test_one_more_key_that_ties_the_kth_counts_both(self):
        b = self.boundary([5, 4, 3, 3], 3)
        self.assertEqual((b["value_hex"], b["eq_n"], b["gt_n"]), (bits(3.0), 2, 2))

    def test_infinities_compare_as_numbers_and_nan_is_counted_apart(self):
        inf = float("inf")
        b = self.boundary([inf, inf, 1.0, -inf, -inf], 2)
        self.assertEqual((b["value_hex"], b["eq_n"], b["gt_n"]), (bits(inf), 2, 0))
        b = self.boundary([float("nan"), 3.0, 2.0, 1.0], 2)
        self.assertEqual((b["value_hex"], b["nan_n"], b["eq_n"], b["gt_n"]), (bits(2.0), 1, 1, 1))

    def test_bf16_scores_are_hexed_by_their_two_bytes(self):
        self.assertEqual(self.m._hc_hex(torch.tensor(1.0, dtype=torch.bfloat16)), "3f80")

    def test_fingerprints_see_value_and_position_and_do_not_depend_on_the_piece_size(self):
        fp = self.m.hc_keydiff_fingerprint
        a = torch.arange(10, dtype=torch.float32)
        self.assertEqual(fp(a), fp(a.clone()))
        self.assertNotEqual(fp(a), fp(a.flip(0)))
        big = torch.randint(0, 255, ((1 << 20) * 2 + 5,), dtype=torch.uint8)
        week = sum((int(x) * (i + 1)) for i, x in enumerate(big.tolist())) % (1 << 52)
        self.assertEqual(fp(big), week)

    def test_diff_lists_the_rows_of_each_cause_up_to_the_limit(self):
        real = torch.tensor([[1, 2, 3, -1]] * 6, dtype=torch.int32)
        rep = torch.tensor([[1, 2, 9, -1], [3, 2, 1, -1], [1, 1, 3, -1], [1, 2, -1, -1], [1, 2, 8, -1], [1, 2, 3, -1]],
                           dtype=torch.int32)
        d = self.m.hc_replay_diff(real, rep, max_rows=1)
        self.assertEqual((d["key_diff"], d["key_rows"], d["dup_rows"], d["pad_rows"]), (2, [0], [2], [3]))
        d = self.m.hc_replay_diff(real, rep, max_rows=16)
        self.assertEqual(d["key_rows"], [0, 4])
        self.assertNotIn("key_rows", self.m.hc_replay_diff(real, rep))


if __name__ == "__main__":
    unittest.main()
