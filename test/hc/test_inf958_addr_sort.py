"""GPU-free checks of the INF-958 address-order timing (hc_addr_sort.py).

hc_addr_sort.py runs as is, with a CPU stand-in for the Prims-TS kernel (a row's result
depends on the order of its keys through bf16/fp32 accumulation) and CUDA events replaced by
a counter clock.

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf958_addr_sort.py
"""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

import torch

from test_inf958_topk_compare import ORDER_SRC, load_order_module

ADDR_SRC = ORDER_SRC.parent / "hc_addr_sort.py"
HEADS, COMP, WIDTH, INDEX_TOPK = 2, 4, 8, 4
VISIBLE = [3, 4, 9, 10, 11]  # rows 0 and 1 see no more than INDEX_TOPK keys
TARGET, QPOS, SHA = 4, 10, "cd" * 32
SHORT_ROWS = [[2, 5, 9, -1, -1, -1, -1, -1], [4, 6, 7, 8, -1, -1, -1, -1]]  # ascending, as the kernel gets them
LONG_ROWS = [
    [30, 12, 25, 7, 19, 3, -1, -1],
    [8, 40, 2, 33, 15, 21, 27, -1],
    [50, 11, 36, 4, 29, 18, 6, 44],
]
G = torch.Generator().manual_seed(5)
VALUES = (torch.randint(-12, 14, (64,), generator=G).float().exp2() * torch.where(torch.rand(64, generator=G) < 0.5, -1.0, 1.0))


class FakeRec:
    def __init__(self, directory):
        self.directory, self.lines = directory, []

    def _now(self):
        return "2026-12-07T00:00:00.000+00:00"

    def _write(self, record):
        self.lines.append(record)


class FakeKernel:
    """Sums the values of a row's valid cells in index order, in bf16 (out) and fp32 (lse)."""

    def __init__(self, noisy=False, reuse=False):
        self.calls, self.noisy, self.reuse, self.buf = [], noisy, reuse, None

    def __call__(self, indices, lengths):
        self.calls.append((indices.clone(), lengths.clone()))
        out = torch.zeros(indices.shape[0], HEADS, COMP, dtype=torch.bfloat16)
        lse = torch.zeros(indices.shape[0], HEADS, dtype=torch.float32)
        for r in range(indices.shape[0]):
            for h in range(HEADS):
                acc, accf = torch.zeros(COMP, dtype=torch.bfloat16), torch.zeros(())
                for j in range(int(lengths[r])):
                    k = int(indices[r, j])
                    if k >= 0:
                        v = VALUES[k] * (h + 1)
                        acc = (acc + (v * torch.arange(1, COMP + 1)).bfloat16()).bfloat16()
                        accf = accf + v
                out[r, h], lse[r, h] = acc, accf
        if self.noisy and len(self.calls) == 2:
            out[0, 0, 0] = out[0, 0, 0].float().mul(2).add(64).bfloat16()
        if self.reuse:  # every result lands in the same buffers, as an engine that reuses them would
            if self.buf is None:
                self.buf = (torch.zeros_like(out), torch.zeros_like(lse))
            self.buf[0].copy_(out)
            self.buf[1].copy_(lse)
            return self.buf
        return out, lse


class Clock:
    t = 0.0


class FakeEvent:
    def record(self):
        Clock.t += 1.0
        self.t = Clock.t

    def elapsed_time(self, other):
        return other.t - self.t


def load_addr_module(order):
    """hc_addr_sort.py with `sglang...dsa.hc_order_replay` standing for the order module under test."""
    names = ["sglang", "sglang.srt", "sglang.srt.layers", "sglang.srt.layers.attention", "sglang.srt.layers.attention.dsa"]
    mods = {n: types.ModuleType(n) for n in names}
    mods[names[-1]].hc_order_replay = order
    saved = {n: sys.modules.get(n) for n in names}
    sys.modules.update(mods)
    try:
        spec = importlib.util.spec_from_file_location("hc_addr_sort_under_test", ADDR_SRC)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        for n, old in saved.items():
            if old is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = old
    mod._new_event = FakeEvent
    mod._synchronize = lambda: None
    mod._device = lambda: 0
    return mod


class AddrCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.o = load_order_module(enabled=True)
        self.a = load_addr_module(self.o)
        self.rec = FakeRec(self.dir)
        Clock.t = 0.0

    def arm(self, name="addr-sort-arm.json", **over):
        arm = {"version": 1, "set": "s", "idx": 2, "label": "addrA", "layer": 3, "qpos": QPOS,
               "seq_len": QPOS + 1, "repeats": 3, "written": "w1"}
        arm.update(over)
        with open(os.path.join(self.dir, name), "w") as f:
            json.dump({k: v for k, v in arm.items() if v is not None}, f)

    def call(self, kernel=None, rows=None, visible=None, qpos=QPOS, link_layer=3, unsupported=None,
             path="sharded_dcp", run_order=False, lengths=None):
        kernel = kernel or FakeKernel()
        rows = rows or (SHORT_ROWS + LONG_ROWS)
        pt = torch.tensor(rows, dtype=torch.int32)
        lengths = (pt >= 0).sum(1).int() if lengths is None else torch.tensor(lengths, dtype=torch.int32)
        out, lse = kernel(pt, lengths)
        want_out, want_lse = out.clone(), lse.clone()
        n_before = len(kernel.calls)
        vis = VISIBLE if visible is None else visible
        target = self.o.Target("rid", TARGET, qpos, SHA, [1, 2, 3], None)
        link = self.o.Link(self.rec, 9, link_layer, INDEX_TOPK, [target])
        ctx = self.o.Ctx(path=path, unsupported=unsupported, topk_indices=None, rebuild=None, forward=kernel,
                         page_table=pt, lengths=lengths, out=out, lse=lse, visible=lambda: list(vis))
        if run_order:
            self.o.run_after_call(link, ctx)
        self.a.run_after_call(link, ctx)
        self.assertTrue(torch.equal(out.view(torch.int16), want_out.view(torch.int16)))
        self.assertTrue(torch.equal(lse.view(torch.int32), want_lse.view(torch.int32)))
        return kernel, len(kernel.calls) - n_before

    def lines(self, kind="addr_sort"):
        return [x for x in self.rec.lines if x["kind"] == kind]

    def only(self):
        got = self.lines()
        self.assertEqual(len(got), 1)
        return got[0]


class AddrSortTest(AddrCase):
    def test_sort_valid_sorts_valid_cells_in_place(self):
        pt = torch.tensor([[30, -1, 12, 25, -1, 7, 99, 98]], dtype=torch.int32)
        got = self.a.sort_valid(pt, torch.tensor([6], dtype=torch.int32))
        self.assertEqual(got.tolist(), [[7, -1, 12, 25, -1, 30, 99, 98]])  # cells past the length stay

    def test_timed_long_rows(self):
        self.arm()
        kernel, calls = self.call()
        x = self.only()
        self.assertEqual(calls, 2 + 3 * 3)  # two warm-up calls, then three per repeat
        self.assertEqual(
            (x["status"], x["rows_long"], x["rows_short"], x["rows_changed"], x["short_rows_unsorted"],
             x["short_rows_out_mismatch"], x["pad_moved_rows"], x["len_changed_rows"], x["base_repro"],
             x["dup_keys"], x["keys_long"]), ("timed", 3, 2, 3, 0, 0, 0, 0, True, 0, 6 + 7 + 8))
        self.assertFalse(x["cand"]["row_same"])
        self.assertGreater(x["cand"]["out_mismatch"], 0)
        self.assertEqual((x["repeats"], len(x["cand_ms"]), len(x["sort_ms"]), len(x["cand_total_ms"]),
                          len(x["base_ms"]), {len(b) for b in x["base_ms"]}), (3, 3, 3, 3, 3, {2}))
        self.assertEqual(x["timer"], "cuda_event")
        self.assertEqual((x["restored"], x["device"], x["arm_label"], x["arm_written"]), (False, 0, "addrA", "w1"))
        self.assertEqual((x["rid"], x["row"], x["qpos"], x["path"], x["rows"], x["width"], x["index_topk"]),
                         ("rid", TARGET, QPOS, "sharded_dcp", 5, WIDTH, INDEX_TOPK))
        # the clock ticks once per event, so every interval is one tick and the total is two
        self.assertEqual(x["sort_ms"], [1.0] * 3)
        self.assertEqual(x["cand_total_ms"], [2.0] * 3)
        # candidate calls get long rows sorted, short rows as they were, nothing else moved
        cand_pt = kernel.calls[2][0]  # calls: the original, the base and the candidate warm-ups, the repeats
        self.assertEqual(cand_pt[:2].tolist(), SHORT_ROWS)
        for r, row in enumerate(LONG_ROWS):
            valid = sorted(c for c in row if c >= 0)
            self.assertEqual(cand_pt[2 + r].tolist(), valid + [-1] * (WIDTH - len(valid)))
        # every timed repeat sorts from the original rows: base, sorted, base
        timed = kernel.calls[3:]
        self.assertTrue(torch.equal(timed[0][0], torch.tensor(SHORT_ROWS + LONG_ROWS, dtype=torch.int32)))
        self.assertTrue(torch.equal(timed[1][0], cand_pt))

    def test_already_sorted_long_rows(self):
        self.arm()
        rows = SHORT_ROWS + [sorted(r, key=lambda c: (c < 0, c)) for r in LONG_ROWS]
        self.call(rows=rows)
        x = self.only()
        self.assertEqual((x["status"], x["rows_changed"], x["cand"]["row_same"], x["cand"]["out_first"]),
                         ("timed", 0, True, None))

    def test_pads_in_the_middle_stay_put(self):
        self.arm()
        rows = SHORT_ROWS + [[30, -1, 12, 25, -1, 7, 3, -1]] + LONG_ROWS[1:]
        kernel, _ = self.call(rows=rows, lengths=[3, 4, 8, 8, 8])
        x = self.only()
        self.assertEqual((x["status"], x["pad_moved_rows"], x["len_changed_rows"]), ("timed", 0, 0))
        self.assertEqual(kernel.calls[2][0][2].tolist(), [3, -1, 7, 12, -1, 25, 30, -1])

    def test_a_sort_that_moves_pads_is_shape_changed(self):
        self.arm()
        self.a.sort_valid = lambda pt, ln, cols=None: pt.sort(dim=1).values  # -1 cells go to the front
        self.call()
        x = self.only()
        self.assertEqual(x["status"], "shape_changed")
        self.assertGreater(x["pad_moved_rows"], 0)
        self.assertEqual(len(x["cand_ms"]), 3)

    def test_duplicate_coordinates_are_counted(self):
        self.arm()
        rows = SHORT_ROWS + [[30, 12, 30, 7, 19, 3, -1, -1]] + LONG_ROWS[1:]
        self.call(rows=rows)
        self.assertEqual(self.only()["dup_keys"], 1)

    def test_base_that_does_not_reproduce(self):
        self.arm()
        self.call(kernel=FakeKernel(noisy=True))
        x = self.only()
        self.assertEqual((x["status"], x["base_repro"], x["base_row_mismatch"], x["base_other_rows_mismatch"]),
                         ("base_mismatch", False, 0, 1))
        self.assertEqual(len(x["base_ms"]), 3)

    def test_a_kernel_that_reuses_its_buffers_leaves_the_original_output(self):
        self.arm()
        _, _ = self.call(kernel=FakeKernel(reuse=True))
        x = self.only()
        self.assertEqual((x["status"], x["base_repro"]), ("timed", True))  # call() checks the returned bits

    def test_chunks_and_one_arm_per_written(self):
        self.arm()
        self.call(qpos=16383)  # first chunk: not the arm's
        self.assertEqual(self.lines(), [])
        self.call()
        self.assertEqual(len(self.lines()), 1)
        self.call()  # the second request with the same arm
        self.assertEqual(len(self.lines()), 1)
        self.arm(written="w2")
        self.call()
        self.assertEqual(len(self.lines()), 2)
        self.assertEqual(self.lines()[1]["arm_written"], "w2")

    def test_other_layer_does_not_spend_the_arm(self):
        self.arm()
        self.call(link_layer=5)
        self.assertEqual(self.lines(), [])
        self.call()
        self.assertEqual(len(self.lines()), 1)

    def test_runs_after_the_order_replays(self):
        self.arm()
        self.arm(name="order-ref-arm.json", written=None)  # the reference arm wants layer, qpos, seq_len
        self.call(run_order=True)
        self.assertEqual(len(self.lines("order_ref")), 1)
        self.assertEqual(len(self.lines()), 1)
        self.assertEqual(self.only()["status"], "timed")

    def test_with_an_order_arm_on_the_same_call(self):
        self.arm()
        with open(os.path.join(self.dir, "order-arm.json"), "w") as f:
            json.dump({"version": 1, "set": "s", "idx": 1, "label": "o", "rid": "rid", "input_sha256": SHA,
                       "layer": 3, "qpos": QPOS, "index_topk": INDEX_TOPK, "order_logical": [1, 2, 3],
                       "written": "t"}, f)
        self.call(run_order=True)
        self.assertEqual([x["status"] for x in self.lines("order_replay")], ["order_same"])
        self.assertEqual(self.only()["status"], "timed")

    def test_a_coordinate_seen_three_times_counts_once(self):
        self.arm()
        self.call(rows=SHORT_ROWS + [[30, 30, 30, 7, 19, 3, -1, -1]] + LONG_ROWS[1:])
        self.assertEqual(self.only()["dup_keys"], 1)

    def test_unmeasured_lines_still_say_repeats_and_device(self):
        self.arm()
        self.call(path="replicated_dcp")
        x = self.only()
        self.assertEqual((x["repeats"], x["device"]), (3, 0))

    def test_bad_arm_is_one_invalid_line(self):
        self.arm(repeats=99)
        self.call()
        self.call()
        x = self.only()
        self.assertEqual(x["status"], "invalid_arm")
        self.assertIn("repeats", x["error"])
        with open(os.path.join(self.dir, "addr-sort-arm.json"), "w") as f:
            f.write("{not json")
        self.call()
        self.assertEqual([y["status"] for y in self.lines()], ["invalid_arm", "invalid_arm"])
        self.call()
        self.assertEqual(len(self.lines()), 2)

    def test_exception_in_the_measurement_is_an_error_line(self):
        self.arm()

        class Boom(FakeKernel):
            def __call__(self, indices, lengths):
                if len(self.calls) >= 2:
                    raise RuntimeError("boom")
                return super().__call__(indices, lengths)

        self.call(kernel=Boom())
        x = self.only()
        self.assertEqual(x["status"], "error")
        self.assertIn("boom", x["error"])

    def test_unsupported(self):
        self.arm()
        self.call(path="replicated_dcp")
        self.assertEqual(self.only()["status"], "unsupported")
        self.arm(written="w2")
        self.call(visible=[3, 4, 4, 4, 4])
        self.assertEqual(self.lines()[1]["status"], "unsupported")
        self.assertIn("index_topk", self.lines()[1]["reason"])

    def test_link_is_still_handed_over_after_both_order_arms_are_done(self):
        self.o._done = self.o._ref_done = True
        self.o.set_link(self.o.Link(self.rec, 9, 3, INDEX_TOPK, []))
        self.assertIsNotNone(self.o.take(3))
        self.assertIsNone(self.o.take(3))  # consumed: a later decode call of the layer sees none

    def test_no_arm_file_writes_nothing_and_calls_nothing(self):
        _, calls = self.call()
        self.assertEqual((self.lines(), calls), ([], 0))


if __name__ == "__main__":
    unittest.main()
