"""GPU-free checks of the INF-958 order replay (SGLANG_HC_TOPK_ORDER_REPLAY).

hc_order_replay.py runs as is, with a CPU stand-in for the Prims-TS kernel (a row's
result depends on the order of its keys through bf16/fp32 accumulation) and a stand-in
for the page-table rebuild of dsa_backend.py. The links the indexer hands over are
checked on the indexer's own block (test_inf958_topk_row.py's harness).

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf958_order_replay.py
"""

import json
import os
import tempfile
import types
import unittest

import torch

from test_inf958_topk_compare import load_block, load_order_module
from test_inf958_topk_row import ROW_ENV, RowTest, Scenario, fake_logits_fn

ROWS, WIDTH, HEADS, COMP = 6, 8, 2, 4
TARGET = 5
SHA = "ab" * 32
OWN = [3, 9, 1, 14, 7, 2]  # the target row's keys (positions in the request), 2 slots of padding
ARM_ORDER = [14, 1, 9, 3, 2, 7, -1, -1]


def phys(p: int) -> int:
    return 100 + 2 * p  # a physical slot per position; parity gives the DCP owner


class FakeRec:
    def __init__(self, directory):
        self.directory, self.lines = directory, []

    def _now(self):
        return "2026-12-07T00:00:00.000+00:00"

    def _write(self, record):
        self.lines.append(record)


class FakeKernel:
    """out[row, head] accumulates the keys' values in the order of ``indices`` (bf16 for out,
    fp32 for lse). ``mode`` picks how: "order" is order sensitive, "exact" is not."""

    def __init__(self, mode="order", noisy=False, clobber=False):
        # The target row's keys: two big ones that cancel, so what the small ones add up to
        # depends on whether they come before or after the pair (bf16 and fp32 both).
        table = {3: 2.0 ** 26, 9: -(2.0 ** 26), 1: 1.5, 14: 1.25, 7: 3.0, 2: 1.0}
        self.values = torch.ones(400)
        for pos, v in table.items():
            self.values[phys(pos)] = v
        if mode == "exact":
            self.values = torch.randint(0, 4, (400,)).float()
        self.noisy, self.clobber = noisy, clobber
        self.calls = []
        self.last_out = None

    def __call__(self, indices, lengths):
        self.calls.append((indices.clone(), lengths.clone()))
        out = torch.zeros(indices.shape[0], HEADS, COMP, dtype=torch.bfloat16)
        lse = torch.zeros(indices.shape[0], HEADS, dtype=torch.float32)
        for r in range(indices.shape[0]):
            for h in range(HEADS):
                acc = torch.zeros(COMP, dtype=torch.bfloat16)
                accf = torch.zeros((), dtype=torch.float32)
                for j in range(int(lengths[r])):
                    k = int(indices[r, j])
                    if k < 0:
                        continue
                    v = self.values[k] * (h + 1)
                    acc = (acc + (v * torch.arange(1, COMP + 1)).bfloat16()).bfloat16()
                    accf = accf + v
                out[r, h], lse[r, h] = acc, accf
        if self.noisy and len(self.calls) > 1:
            out[0, 0, 0] = -out[0, 0, 0] - 1
        if self.clobber and self.last_out is not None:
            self.last_out.zero_()  # the previous result's buffer is reused for this one
        self.last_out = out
        return out, lse


def rebuild_single(topk):
    pt = torch.full((topk.shape[0], WIDTH), -1, dtype=torch.int32)
    for r in range(topk.shape[0]):
        for j in range(WIDTH):
            if int(topk[r, j]) >= 0:
                pt[r, j] = phys(int(topk[r, j]))
    return pt, None


def rebuild_replicated(topk):
    """This DCP rank keeps the slots with an even physical number, compacted in order."""
    pt, _ = rebuild_single(topk)
    local = torch.full_like(pt, -1)
    counts = torch.zeros(pt.shape[0], dtype=torch.int32)
    for r in range(pt.shape[0]):
        keep = [int(x) for x in pt[r] if int(x) >= 0 and int(x) % 2 == 0]
        local[r, : len(keep)] = torch.tensor(keep, dtype=torch.int32)
        counts[r] = len(keep)
    return local, counts


def make_topk():
    topk = torch.full((ROWS, WIDTH), -1, dtype=torch.int32)
    for r in range(ROWS):
        n = 4 + r % 3
        topk[r, :n] = torch.tensor([(7 * r + 3 * j) % 40 for j in range(n)], dtype=torch.int32)
    topk[TARGET] = torch.tensor(OWN + [-1, -1], dtype=torch.int32)
    return topk


class ReplayCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.m = load_order_module(enabled=True)
        self.rec = FakeRec(self.dir)

    def write_arm(self, **over):
        arm = {"version": 1, "set": "s", "idx": 8, "label": "rowTargetA", "rid": "first", "input_sha256": SHA,
               "layer": 3, "qpos": 63, "index_topk": WIDTH, "order_logical": ARM_ORDER, "written": "t"}
        arm.update(over)
        arm = {k: v for k, v in arm.items() if v is not None}
        with open(os.path.join(self.dir, "order-arm.json"), "w") as f:
            json.dump(arm, f)

    def run_call(self, kernel=None, rebuild=rebuild_single, path="sharded_dcp", unsupported=None,
                 order=None, unlinked=None, topk=None, targets=None, clamp=True):
        kernel = kernel or FakeKernel()
        topk = make_topk() if topk is None else topk
        pt, ln = rebuild(topk)
        lengths = ln if ln is not None else (pt >= 0).sum(1).int()
        out, lse = kernel(pt, lengths)
        n_before = len(kernel.calls)
        want_out, want_lse = out.clone(), lse.clone()
        target = self.m.Target("second", TARGET, 63, SHA, OWN + [-1, -1] if order is None else order, unlinked)
        link = self.m.Link(self.rec, 7, 3, WIDTH, targets or [target])
        ctx = self.m.Ctx(path=path, unsupported=unsupported, topk_indices=topk, rebuild=rebuild,
                         forward=kernel, page_table=pt, lengths=lengths, out=out, lse=lse,
                         clamp_width=WIDTH if clamp else None)
        self.m.run_after_call(link, ctx)
        self.assertTrue(torch.equal(out.view(torch.int16), want_out.view(torch.int16)))
        self.assertTrue(torch.equal(lse.view(torch.int32), want_lse.view(torch.int32)))
        return kernel, len(kernel.calls) - n_before

    def only_line(self):
        self.assertEqual(len(self.rec.lines), 1)
        return self.rec.lines[0]


class ReplayTest(ReplayCase):
    def test_no_arm_writes_nothing_and_stays_armed(self):
        _, calls = self.run_call()
        self.assertEqual((self.rec.lines, calls), ([], 0))
        self.write_arm()
        self.run_call()
        self.assertEqual(self.only_line()["status"], "compared")  # the next call can still replay

    def test_same_order_does_not_replay(self):
        self.write_arm(order_logical=OWN + [-1, -1])
        _, calls = self.run_call()
        self.assertEqual((self.only_line()["status"], calls), ("order_same", 0))

    def test_different_order_is_compared(self):
        self.write_arm()
        kernel, calls = self.run_call()
        x = self.only_line()
        self.assertEqual((x["status"], calls), ("compared", 3))  # two base replays and the candidate
        self.assertEqual((x["coord_ok"], x["base_row_mismatch"], x["base_other_rows_mismatch"],
                          x["cand_other_rows_mismatch"], x["base_repeats"]), (True, 0, 0, 0, 2))
        self.assertEqual((x["rows"], x["heads"], x["width"], x["path"], x["row"], x["layer"]),
                         (ROWS, HEADS, WIDTH, "sharded_dcp", TARGET, 3))
        self.assertEqual((x["arm_rid"], x["arm_label"], x["rid"], x["forward_seq"]), ("first", "rowTargetA", "second", 7))
        self.assertFalse(x["row_same"])
        self.assertGreater(x["out_mismatch"], 0)
        self.assertGreater(x["out_max_abs"], 0)
        # The first mismatch is the first one in (head, component) order, with both values.
        (a, _), _, _, (c, c_len) = kernel.calls  # the call itself, two base replays, the candidate
        cand_out, cand_lse = kernel(c, c_len)
        srv_out, srv_lse = kernel(a, kernel.calls[0][1])
        bad = (cand_out[TARGET].view(torch.int16) != srv_out[TARGET].view(torch.int16)).nonzero()[0].tolist()
        self.assertEqual(x["out_first"][:2], bad)
        self.assertEqual(x["out_first"][2:], [srv_out[TARGET][tuple(bad)].item(), cand_out[TARGET][tuple(bad)].item()])
        self.assertGreater(x["lse_mismatch"], 0)
        self.assertEqual(x["lse_first"][0], int((cand_lse[TARGET] != srv_lse[TARGET]).nonzero()[0]))
        self.assertEqual(x["order_diff_positions"], sum(a != b for a, b in zip(OWN + [-1, -1], ARM_ORDER)))
        self.assertEqual((x["first_order_diff"], x["dup_keys"], x["pad_positions"]), (0, 0, {"count": 2, "first": 6}))
        # Only the target row's key order changed.
        self.assertEqual(c[:TARGET].tolist(), a[:TARGET].tolist())
        self.assertEqual(sorted(c[TARGET].tolist()), sorted(a[TARGET].tolist()))
        self.assertNotEqual(c[TARGET].tolist(), a[TARGET].tolist())

    def test_order_blind_kernel_gives_row_same(self):
        self.write_arm()
        self.run_call(kernel=FakeKernel(mode="exact"))
        x = self.only_line()
        self.assertEqual((x["status"], x["row_same"], x["out_mismatch"], x["lse_mismatch"], x["out_first"],
                          x["lse_first"], x["out_max_abs"]), ("compared", True, 0, 0, None, None, 0.0))

    def test_each_mismatch_names_its_field(self):
        for field, over in (
            ("input_sha256", {"input_sha256": "cd" * 32}),
            ("layer", {"layer": 5}),
            ("index_topk", {"index_topk": 2048}),
            ("length", {"order_logical": ARM_ORDER[:-1]}),
            ("pad_positions", {"order_logical": [14, 1, 9, 3, 2, -1, 7, -1]}),
            ("multiset", {"order_logical": [14, 1, 9, 3, 2, 8, -1, -1]}),
            ("multiset", {"order_logical": [14, 1, 9, 3, 2, 2, -1, -1]}),  # a repeated key is another multiset
        ):
            with self.subTest(field=field, over=over):
                self.rec.lines.clear()
                self.m.reset_for_test()
                self.write_arm(**over)
                _, calls = self.run_call()
                x = self.only_line()
                self.assertEqual((x["status"], x["field"], calls), ("input_mismatch", field, 0))
                self.assertTrue(x["reason"])

    def test_invalid_arm_is_a_line_and_ends_replay(self):
        for over in ({"version": 2}, {"order_logical": None}, {"order_logical": [1, "x"]}, {"qpos": "63"}):
            with self.subTest(over=over):
                self.rec.lines.clear()
                self.m.reset_for_test()
                self.write_arm(**over)
                _, calls = self.run_call()
                self.assertEqual((self.only_line()["status"], calls), ("invalid_arm", 0))
        self.rec.lines.clear()
        self.m.reset_for_test()
        with open(os.path.join(self.dir, "order-arm.json"), "w") as f:
            f.write("{not json")
        self.run_call()
        x = self.only_line()
        self.assertEqual(x["status"], "invalid_arm")
        self.assertTrue(x["error"])

    def test_coordinates_that_do_not_rebuild_the_actual_row(self):
        self.write_arm()
        topk = make_topk()
        broken = lambda t: (lambda pt, ln: (pt.add(1).where(pt >= 0, pt), ln))(*rebuild_single(t))  # noqa: E731
        calls = []

        def rebuild(t):  # the real call's table was built with the true rule, the check's with a wrong one
            calls.append(1)
            return rebuild_single(t) if len(calls) == 1 and False else broken(t)

        pt, _ = rebuild_single(topk)
        kernel = FakeKernel()
        out, lse = kernel(pt, (pt >= 0).sum(1).int())
        link = self.m.Link(self.rec, 7, 3, WIDTH, [self.m.Target("second", TARGET, 63, SHA, OWN + [-1, -1])])
        self.m.run_after_call(link, self.m.Ctx(
            path="sharded_dcp", unsupported=None, topk_indices=topk, rebuild=rebuild, forward=kernel,
            page_table=pt, lengths=(pt >= 0).sum(1).int(), out=out, lse=lse, clamp_width=WIDTH))
        x = self.only_line()
        self.assertEqual((x["status"], x["coord_ok"]), ("coord_mismatch", False))
        self.assertEqual(len(kernel.calls), 1)  # nothing was replayed

    def test_fused_topk_rows_hold_offset_positions(self):
        """The fused top-k returns position + the row's offset; the arm's positions go through the same shift."""
        off = 10
        topk = torch.where(make_topk() >= 0, make_topk() + off, make_topk())
        self.write_arm()
        target = self.m.Target("second", TARGET, 63, SHA, OWN + [-1, -1], None, off)
        rebuild = lambda t: (torch.where(t >= 0, 100 + 2 * (t - off), t).int(), None)  # noqa: E731
        kernel = FakeKernel()
        pt, _ = rebuild(topk)
        lengths = (pt >= 0).sum(1).int()
        out, lse = kernel(pt, lengths)
        link = self.m.Link(self.rec, 7, 3, WIDTH, [target])
        self.m.run_after_call(link, self.m.Ctx(
            path="sharded_dcp", unsupported=None, topk_indices=topk, rebuild=rebuild, forward=kernel,
            page_table=pt, lengths=lengths, out=out, lse=lse, clamp_width=WIDTH))
        x = self.only_line()
        self.assertEqual((x["status"], x["coord_ok"]), ("compared", True))
        self.assertEqual(kernel.calls[3][0][TARGET].tolist(), [phys(p) if p >= 0 else -1 for p in ARM_ORDER])

    def test_replicated_dcp_localises_before_comparing(self):
        self.write_arm()
        kernel, calls = self.run_call(rebuild=rebuild_replicated, path="replicated_dcp")
        x = self.only_line()
        self.assertEqual((x["status"], x["path"], x["coord_ok"], calls), ("compared", "replicated_dcp", True, 3))
        cand_pt, cand_len = kernel.calls[3]
        base_pt, base_len = kernel.calls[0]
        self.assertTrue(torch.equal(cand_pt[:TARGET], base_pt[:TARGET]))
        self.assertEqual(int(cand_len[TARGET]), int(base_len[TARGET]))
        self.assertEqual(x["lengths_r"], int(base_len[TARGET]))
        # Only this rank's own slots are in the row, in the arm's order.
        want = [phys(p) for p in ARM_ORDER if p >= 0 and phys(p) % 2 == 0]
        self.assertEqual(cand_pt[TARGET][: len(want)].tolist(), want)

    def test_replicated_lengths_that_differ_are_a_coordinate_failure(self):
        self.write_arm()
        topk = make_topk()
        pt, ln = rebuild_replicated(topk)
        kernel = FakeKernel()
        lengths = ln.clone()
        lengths[TARGET] += 1  # the call's own length disagrees with the rebuilt one
        out, lse = kernel(pt, lengths)
        link = self.m.Link(self.rec, 7, 3, WIDTH, [self.m.Target("second", TARGET, 63, SHA, OWN + [-1, -1])])
        self.m.run_after_call(link, self.m.Ctx(
            path="replicated_dcp", unsupported=None, topk_indices=topk, rebuild=rebuild_replicated,
            forward=kernel, page_table=pt, lengths=lengths, out=out, lse=lse, clamp_width=WIDTH))
        self.assertEqual(self.only_line()["status"], "coord_mismatch")

    def test_unstable_base_stops_before_the_candidate(self):
        self.write_arm()
        kernel, calls = self.run_call(kernel=FakeKernel(noisy=True))
        x = self.only_line()
        self.assertEqual((x["status"], calls), ("base_mismatch", 1))  # the first replay already differs
        self.assertEqual((x["base_row_mismatch"], x["base_other_rows_mismatch"]), (0, 1))
        self.assertIn("1 of 2", x["reason"])

    def test_replay_that_overwrites_the_output_buffer_is_restored(self):
        self.write_arm()
        # run_call checks the returned tensors against the original values.
        class Aliasing(FakeKernel):
            def __call__(inner, indices, lengths):
                result = super().__call__(indices, lengths)
                if len(inner.calls) > 1:
                    inner.shared.copy_(result[0])  # writes into the request's own buffer
                    inner.shared_lse.copy_(result[1])
                    return inner.shared.clone(), inner.shared_lse.clone()
                return result

        k = Aliasing()
        topk = make_topk()
        pt, _ = rebuild_single(topk)
        lengths = (pt >= 0).sum(1).int()
        out, lse = FakeKernel()(pt, lengths)
        k.shared, k.shared_lse = out, lse
        want_out, want_lse = out.clone(), lse.clone()
        link = self.m.Link(self.rec, 7, 3, WIDTH, [self.m.Target("second", TARGET, 63, SHA, OWN + [-1, -1])])
        k.calls.append(None)  # the call under test already ran
        self.m.run_after_call(link, self.m.Ctx(
            path="sharded_dcp", unsupported=None, topk_indices=topk, rebuild=rebuild_single, forward=k,
            page_table=pt, lengths=lengths, out=out, lse=lse, clamp_width=WIDTH))
        x = self.only_line()
        self.assertEqual((x["status"], x["restored"]), ("compared", True))
        self.assertTrue(torch.equal(out.view(torch.int16), want_out.view(torch.int16)))
        self.assertTrue(torch.equal(lse.view(torch.int32), want_lse.view(torch.int32)))

    def test_untouched_output_is_not_restored(self):
        self.write_arm()
        self.run_call()
        self.assertFalse(self.only_line()["restored"])

    def test_exception_in_the_replay_is_a_line_and_the_output_survives(self):
        self.write_arm()

        class Boom(FakeKernel):
            def __call__(inner, indices, lengths):
                if len(inner.calls) >= 2:
                    raise RuntimeError("CUDA out of memory")
                return super().__call__(indices, lengths)

        self.run_call(kernel=Boom())
        x = self.only_line()
        self.assertEqual(x["status"], "error")
        self.assertIn("out of memory", x["error"])
        self.assertTrue(x["restored"] is None or x["restored"] is False)

    def test_replays_once_per_process(self):
        self.write_arm()
        self.run_call()
        self.rec.lines.clear()
        self.assertIsNone(self.m.take(3))  # the process is done: no link is handed out
        _, calls = self.run_call()
        self.assertEqual((self.rec.lines, calls), ([], 0))

    def test_unsupported_and_unlinked(self):
        for kwargs, status in (
            ({"unsupported": "dcp_partial call", "path": "dcp_partial"}, "unsupported"),
            ({"unlinked": "unsupported: the top-k method is PAGED"}, "unsupported"),
            ({"unlinked": "row record skipped: lite", "order": None}, "unlinked"),
        ):
            with self.subTest(kwargs=kwargs):
                self.rec.lines.clear()
                self.m.reset_for_test()
                self.write_arm()
                _, calls = self.run_call(**kwargs)
                x = self.only_line()
                self.assertEqual((x["status"], calls), (status, 0))
                self.assertTrue(x["reason"])

    def test_target_is_the_one_with_the_arms_input(self):
        self.write_arm()
        other = self.m.Target("other", 2, 63, "ef" * 32, OWN + [-1, -1])
        mine = self.m.Target("second", TARGET, 63, SHA, OWN + [-1, -1])
        self.run_call(targets=[other, mine])
        self.assertEqual((self.only_line()["rid"], self.rec.lines[0]["status"]), ("second", "compared"))

    def test_take_hands_out_a_link_once_and_only_for_its_layer(self):
        link = self.m.Link(self.rec, 1, 3, WIDTH, [])
        self.m.set_link(link)
        self.assertIsNone(self.m.take(4))
        self.assertIs(self.m.take(3), link)
        self.assertIsNone(self.m.take(3))


class LinkTest(RowTest):
    """The order the indexer hands over is the one it records as out_logical."""

    def enabled(self, env=None):
        m = load_block({"SGLANG_HC_TOPK_COMPARE_DIR": self.dir, **ROW_ENV, **(env or {})}, logits_fn=fake_logits_fn)
        m._hc_order.ENABLED = True
        return m

    def test_off_by_default_hands_over_nothing(self):
        m, _ = self.run_indexer(Scenario([(0, 64)]), ROW_ENV)
        self.assertIsNone(m._hc_order._link)
        self.assertFalse(self.lines(kind="meta")[0]["order_replay"])
        self.assertFalse(self.lines(kind="meta")[0]["order_ref"])

    def test_unsplit_order_is_out_logical(self):
        sc = Scenario([(0, 40), (10, 30)])
        m, _ = self.run_indexer(sc, ROW_ENV, recorder=self.enabled({"SGLANG_HC_TOPK_ROW_MIN_LEN": "40"}))
        link = m._hc_order._link
        rows = self.lines(kind="row")
        self.assertEqual((link.seq, link.layer, link.index_topk), (1, 1, 8))
        self.assertEqual([(t.rid, t.row, t.qpos, t.input_sha256) for t in link.targets],
                         [(x["rid"], x["row"], x["qpos"], x["input_sha256"]) for x in rows])
        self.assertEqual([t.order for t in link.targets], [x["out_logical"] for x in rows])
        self.assertEqual([t.raw_offset for t in link.targets], [0, 40])  # the fused top-k adds the row's offset
        self.assertTrue(self.lines(kind="meta")[0]["order_replay"])
        self.assertTrue(self.lines(kind="meta")[0]["order_ref"])
        self.assertEqual([(t.extend_prefix_len, t.extend_len) for t in link.targets],
                         [(x["extend_prefix_len"], x["extend_len"]) for x in rows])

    def test_split_order_comes_from_the_gathered_rows_on_every_rank(self):
        sc = Scenario([(0, 16), (0, 16)])
        full = sc.expected_topk()
        gathered = torch.where(full >= 0, full + sc.offsets[:, None], full)  # what the kernel returns
        bounds = [(0, 11), (11, 22), (22, 32)]
        orders = []
        for rank, (lo, hi) in enumerate(bounds):
            split = types.SimpleNamespace(row_lo=lo, row_hi=hi, group=types.SimpleNamespace(), rows_per_rank=[11, 11, 10])
            m, _ = self.run_indexer(sc, {"SGLANG_HC_TOPK_ROW_MIN_LEN": "16"}, rank=rank, tp_split=split,
                                    gathered=gathered, recorder=self.enabled({"SGLANG_HC_TOPK_ROW_MIN_LEN": "16"}))
            orders.append([t.order for t in m._hc_order._link.targets])
        want = [full[15].tolist(), full[31].tolist()]
        self.assertEqual(orders, [want] * 3)
        # The owner's own out_logical agrees with the gathered conversion.
        owner = self.lines(rank=2, kind="row")[1]
        self.assertEqual(owner["out_logical"], want[1])

    def test_unfused_order_is_the_gathered_row_itself(self):
        sc = Scenario([(0, 64)])
        m, _ = self.run_indexer(sc, ROW_ENV, recorder=self.enabled(), unfused=True)
        self.assertEqual(m._hc_order._link.targets[0].order, sc.expected_topk()[63].tolist())
        self.assertEqual(m._hc_order._link.targets[0].raw_offset, 0)

    def test_paged_call_is_unsupported(self):
        sc = Scenario([(0, 64)], offsets=False)
        m, _ = self.run_indexer(sc, ROW_ENV, recorder=self.enabled())
        t = m._hc_order._link.targets[0]
        self.assertIsNone(t.order)
        self.assertTrue(t.unlinked.startswith("unsupported:"))

    def test_lite_and_capped_calls_are_unlinked(self):
        sc = Scenario([(0, 64)])
        m, _ = self.run_indexer(sc, {**ROW_ENV, "SGLANG_HC_TOPK_COMPARE_LAYERS": "5"}, lite=True, recorder=self.enabled())
        self.assertIn("lite", m._hc_order._link.targets[0].unlinked)
        m, _ = self.run_indexer(sc, {**ROW_ENV, "SGLANG_HC_TOPK_ROW_MAX": "0"},
                                recorder=self.enabled({"SGLANG_HC_TOPK_ROW_MAX": "0"}))
        self.assertIn("max", m._hc_order._link.targets[0].unlinked)

    def test_calls_after_the_record_ended_are_unlinked(self):
        sc = Scenario([(0, 64)])
        m = self.enabled({"SGLANG_HC_TOPK_ROW_MAX": "0"})
        env = {**ROW_ENV, "SGLANG_HC_TOPK_ROW_MAX": "0"}
        self.run_indexer(sc, env, recorder=m)
        m._hc_order.set_link(None)
        self.run_indexer(sc, env, recorder=m)  # row_done by now
        t = m._hc_order._link.targets[0]
        self.assertEqual((t.row, t.qpos, t.order), (63, 63, None))
        self.assertIn("ended", t.unlinked)
        self.run_indexer(Scenario([(0, 32)]), env, recorder=m)  # no target in this one
        self.assertIsNone(m._hc_order._link)

    def test_a_later_indexer_call_drops_the_link(self):
        sc = Scenario([(0, 64)])
        m = self.enabled()
        self.run_indexer(sc, ROW_ENV, recorder=m)
        self.assertIsNotNone(m._hc_order._link)
        self.run_indexer(Scenario([(0, 32)]), ROW_ENV, recorder=m)  # too short to be a target
        self.assertIsNone(m._hc_order._link)


class BackendHookTest(ReplayCase):
    """The hook block of dsa_backend.py (between its markers), with the kernels replaced."""

    BEGIN = "    # --- hc INF-958 order replay (begin) ---"
    END = "    # --- hc INF-958 order replay (end) ---"

    def backend(self, **attrs):
        import textwrap
        from test_inf958_topk_compare import PY

        text = (PY / "sglang/srt/layers/attention/dsa_backend.py").read_text()
        block = textwrap.dedent(text[text.index(self.BEGIN): text.index(self.END)])
        self.table_calls = []

        def transform_prefill(**kw):
            self.table_calls.append(kw)
            return rebuild_single(kw["topk_indices"])[0]

        ns = {"_hc_order": self.m, "_hc_addr": types.SimpleNamespace(run_after_call=lambda link, ctx: None), "Optional": __import__("typing").Optional, "transform_index_page_table_prefill": transform_prefill}
        exec(compile("from __future__ import annotations\nclass B:\n" + textwrap.indent(block, "    "), "block", "exec"), ns)
        b = ns["B"]()
        b.use_fused_topk = False
        b.attn_dcp_size, b.attn_dcp_rank = 2, 1
        b._pad_trtllm_sparse_page_table = lambda pt: (pt, pt.shape[1])
        b._prims_ts = types.SimpleNamespace(forward=lambda **kw: FakeKernel()(kw["indices"], kw["lengths"]))
        for k, v in attrs.items():
            setattr(b, k, v)
        return b

    def inputs(self, b, **over):
        mode = over.pop("mode", None)
        kw = dict(
            layer=types.SimpleNamespace(layer_id=3),
            forward_batch=types.SimpleNamespace(forward_mode=mode or types.SimpleNamespace(
                is_target_verify=lambda: False, is_draft_extend_v2=lambda: False)),
            metadata=types.SimpleNamespace(page_table_1="PT", dsa_extend_seq_lens_list=[6], cu_seqlens_q="CU"),
            is_prefill=True, topk_indices=make_topk(), num_tokens=ROWS, sharded_dcp=True,
            dcp_partial=False, replicated_dcp=False,
        )
        kw.update(over)
        return b._hc_order_inputs(**kw)

    def link(self):
        self.m.set_link(self.m.Link(self.rec, 1, 3, WIDTH, [self.m.Target("r", TARGET, 63, SHA, OWN + [-1, -1])]))

    def test_no_link_no_inputs(self):
        self.assertIsNone(self.inputs(self.backend()))

    def test_paths_and_unsupported_calls(self):
        b = self.backend()
        for over, path, unsupported in (
            ({}, "sharded_dcp", None),
            ({"sharded_dcp": False}, "single", None),
            ({"sharded_dcp": False, "replicated_dcp": True}, "replicated_dcp", None),
            ({"dcp_partial": True}, "dcp_partial", "dcp_partial call"),
            ({"topk_indices": None}, "sharded_dcp", "no top-k indices"),
        ):
            with self.subTest(over=over):
                self.link()
                link, _, _, got_path, got_unsupported, _ = self.inputs(b, **over)
                self.assertEqual((got_path, got_unsupported), (path, unsupported))

    def test_calls_that_are_not_plain_extend_take_the_link_and_hand_back_nothing(self):
        b = self.backend()
        verify = types.SimpleNamespace(is_target_verify=lambda: True, is_draft_extend_v2=lambda: False)
        for over in ({"is_prefill": False}, {"mode": verify}):
            self.link()
            self.assertIsNone(self.inputs(b, **over))
            self.assertIsNone(self.m.take(3))  # and the link is gone

    def test_fused_topk_rebuilds_with_the_fused_page_table(self):
        b = self.backend(use_fused_topk=True, _get_fused_topk_page_table=lambda topk: topk)
        self.link()
        _, rebuild, topk, _, unsupported, _ = self.inputs(b)
        self.assertIsNone(unsupported)
        before = len(self.table_calls)
        pt, _ = rebuild(topk)
        self.assertEqual((len(self.table_calls), pt.tolist()), (before, topk.tolist()))  # no prefill transform
    def test_rebuild_uses_the_calls_own_table_arguments(self):
        b = self.backend()
        self.link()
        _, rebuild, topk, _, _, _ = self.inputs(b)
        pt, ln = rebuild(topk)
        kw = self.table_calls[-1]
        self.assertEqual((kw["page_table"], kw["extend_lens_cpu"], kw["page_size"], kw["output_num_tokens"],
                          kw["page_table_is_expanded"], kw["cu_seqlens_q"]), ("PT", [6], 1, ROWS, False, "CU"))
        self.assertIsNone(ln)

    def test_the_hook_replays_through_the_backends_kernel(self):
        b = self.backend()
        self.write_arm()
        self.link()
        hc = self.inputs(b)
        topk = hc[2]
        pt, _ = rebuild_single(topk)
        lengths = (pt >= 0).sum(1).int()
        out, lse = FakeKernel()(pt, lengths)
        layer = types.SimpleNamespace(scaling=1.0)
        b._hc_order_replay(hc, "q", "kv", pt, lengths, layer, 1.0, out, lse, WIDTH)
        x = self.only_line()
        self.assertEqual((x["status"], x["path"]), ("compared", "sharded_dcp"))


# --- INF-958 A/B: the reference row kept from a first request and compared with a second ---

Q = torch.randn(ROWS, HEADS, COMP, generator=torch.Generator().manual_seed(1)).to(torch.float8_e4m3fn)
KV = torch.randint(0, 256, (200, COMP), dtype=torch.uint8, generator=torch.Generator().manual_seed(2))
PLAN = (16384, HEADS, WIDTH, True)


def phys2(p: int) -> int:
    return 1 + 2 * p + 100 * (p % 2)  # other slots than phys() for every key


def rebuild_moved(topk):
    pt = torch.full((topk.shape[0], WIDTH), -1, dtype=torch.int32)
    for r in range(topk.shape[0]):
        for j in range(WIDTH):
            if int(topk[r, j]) >= 0:
                pt[r, j] = phys2(int(topk[r, j]))
    return pt, None


class AbTest(ReplayCase):
    def write_ref_arm(self, **over):
        arm = {"version": 1, "set": "s", "idx": 8, "label": "order16A", "layer": 3, "qpos": 63, "seq_len": 64,
               "written": "t"}
        arm.update(over)
        with open(os.path.join(self.dir, "order-ref-arm.json"), "w") as f:
            json.dump(arm, f)

    def call(self, own, rid="first", qpos=63, q=Q, kv=KV, k_scale=1.0, plan=PLAN, rebuild=rebuild_single,
             unsupported=None, extend_len=64):
        """One attention call whose target row holds the keys ``own`` in that order."""
        kernel = FakeKernel()
        topk = make_topk()
        topk[TARGET] = torch.tensor(own, dtype=torch.int32)
        pt, _ = rebuild(topk)
        lengths = (pt >= 0).sum(1).int()
        out, lse = kernel(pt, lengths)
        want_out, want_lse = out.clone(), lse.clone()
        target = self.m.Target(rid, TARGET, qpos, SHA, own, extend_prefix_len=0, extend_len=extend_len)
        link = self.m.Link(self.rec, 7, 3, WIDTH, [target])
        ctx = self.m.Ctx(path="sharded_dcp", unsupported=unsupported, topk_indices=topk, rebuild=rebuild,
                         forward=kernel, page_table=pt, lengths=lengths, out=out, lse=lse, clamp_width=WIDTH,
                         q=q, kv_cache=kv, k_scale=k_scale, sm_scale=0.5, plan=plan)
        self.m.run_after_call(link, ctx)
        self.assertTrue(torch.equal(out.view(torch.int16), want_out.view(torch.int16)))
        self.assertTrue(torch.equal(lse.view(torch.int32), want_lse.view(torch.int32)))
        return out, lse

    def fresh(self):
        """A new process: no lines, no state kept, no arm files."""
        self.rec.lines.clear()
        self.m.reset_for_test()
        for name in ("order-arm.json", "order-ref-arm.json"):
            if os.path.exists(os.path.join(self.dir, name)):
                os.remove(os.path.join(self.dir, name))

    def kind(self, kind):
        return [x for x in self.rec.lines if x["kind"] == kind]

    def ab(self, a_order=ARM_ORDER, b_order=None, **b):
        """A with the reference arm, then B with the order arm of A's order; the B line."""
        self.write_ref_arm()
        self.call(a_order)
        self.write_arm(order_logical=a_order)
        self.call(OWN + [-1, -1] if b_order is None else b_order, rid="second", **b)
        lines = self.kind("order_replay")
        self.assertEqual(len(lines), 1)
        return lines[0]

    def test_the_reference_row_is_kept_bit_for_bit_and_only_once(self):
        self.write_ref_arm()
        out, lse = self.call(ARM_ORDER)
        x = self.kind("order_ref")[0]
        self.assertEqual((x["status"], x["rid"], x["qpos"], x["arm_label"], x["path"]),
                         ("captured", "first", 63, "order16A", "sharded_dcp"))
        saved = torch.load(x["file"])
        self.assertTrue(torch.equal(saved["out_row"].view(torch.int16), out[TARGET].view(torch.int16)))
        self.assertTrue(torch.equal(saved["lse_row"].view(torch.int32), lse[TARGET].view(torch.int32)))
        self.assertEqual(saved["order"], ARM_ORDER)
        self.assertEqual(saved["keys"].tolist(), sorted(k for k in ARM_ORDER if k != -1))
        self.assertEqual(saved["pad_positions"], [6, 7])
        self.assertEqual((saved["config"]["valid_keys"], saved["config"]["pad_count"], saved["config"]["pad_first"]),
                         (6, 2, 6))
        self.assertEqual((x["q_sha"], x["kv_sha"], x["scale_sha"]), (saved["q_sha"], saved["kv_sha"], saved["scale_sha"]))
        self.assertEqual(os.listdir(os.path.join(self.dir, "order-ref")), [os.path.basename(x["file"])])
        self.call(OWN + [-1, -1], rid="second")  # a second request keeps nothing
        self.assertEqual(len(self.kind("order_ref")), 1)

    def test_no_arm_touches_nothing(self):
        self.call(ARM_ORDER)
        self.assertEqual(self.rec.lines, [])
        self.assertFalse(os.path.exists(os.path.join(self.dir, "order-ref")))

    def test_a_chunk_that_does_not_end_at_the_arms_qpos_spends_neither_arm(self):
        self.write_ref_arm(qpos=63, seq_len=64)
        self.write_arm(qpos=63)
        kernel, calls = self.run_call(targets=[self.m.Target("second", TARGET, 31, SHA, OWN + [-1, -1])])
        self.assertEqual((self.rec.lines, calls), ([], 0))
        self.call(ARM_ORDER, qpos=63)  # the later chunk: kept, and replayed (A's order here, so unchanged)
        self.assertEqual([x["status"] for x in self.kind("order_ref")], ["captured"])
        self.assertEqual([x["status"] for x in self.kind("order_replay")], ["order_same"])

    def test_the_replay_arm_waits_for_its_chunk(self):
        self.write_arm(qpos=63)
        _, calls = self.run_call(targets=[self.m.Target("second", TARGET, 31, SHA, OWN + [-1, -1])])
        self.assertEqual((self.rec.lines, calls), ([], 0))
        _, calls = self.run_call()
        self.assertEqual(self.only_line()["status"], "compared")
        self.assertEqual(calls, 3)

    def test_same_input_in_another_order_is_closer_to_a_in_a_order(self):
        x = self.ab()
        self.assertEqual((x["status"], x["ab_ref"]), ("compared", "found"))
        self.assertEqual((x["ab_q_same"], x["ab_kv_same"], x["ab_scale_same"], x["ab_kv_first_key"],
                          x["ab_config_diff"]), (True, True, True, None, []))
        self.assertFalse(x["ab_orig"]["row_same"])
        self.assertTrue(x["ab_cand"]["row_same"])
        self.assertEqual(x["ab_orig"]["out_mismatch"], x["out_mismatch"])  # B's original against A is the replay's too

    def test_a_key_with_other_bytes_is_named_and_a_key_in_another_slot_is_not_a_difference(self):
        kv = KV.clone()
        kv[phys(9)] ^= 1
        x = self.ab(kv=kv)
        self.assertEqual((x["ab_kv_same"], x["ab_kv_first_key"], x["ab_q_same"]), (False, 9, True))
        self.fresh()
        moved = KV.clone()
        for p in OWN:
            moved[phys2(p)] = KV[phys(p)]
        x = self.ab(kv=moved, rebuild=rebuild_moved)
        self.assertEqual((x["status"], x["ab_kv_same"], x["ab_kv_first_key"]), ("compared", True, None))

    def test_query_scale_and_shape_differences(self):
        q = Q.clone()
        q[TARGET, 1, 2] = 3.0
        x = self.ab(q=q)
        self.assertEqual((x["ab_q_same"], x["ab_kv_same"], x["ab_scale_same"]), (False, True, True))
        self.fresh()
        x = self.ab(k_scale=2.0)
        self.assertEqual((x["ab_scale_same"], x["ab_q_same"]), (False, True))
        self.fresh()
        x = self.ab(plan=(1, HEADS, WIDTH, False), extend_len=65)
        self.assertEqual(x["ab_config_diff"], ["extend_len", "plan"])

    def test_the_same_order_still_compares_the_original_with_a(self):
        x = self.ab(b_order=ARM_ORDER)
        self.assertEqual((x["status"], x["ab_ref"], x["ab_cand"], x["ab_q_same"], x["ab_kv_same"]),
                         ("order_same", "found", None, True, True))
        self.assertTrue(x["ab_orig"]["row_same"])

    def test_the_second_request_without_a_usable_reference(self):
        self.write_arm()
        self.call(OWN + [-1, -1], rid="second")
        x = self.only_line()
        self.assertEqual((x["status"], x["ab_ref"], x["ab_ref_file"], x["ab_orig"], x["ab_cand"], x["ab_q_same"],
                          x["ab_config_diff"]), ("compared", "none", None, None, None, None, None))
        self.fresh()
        self.write_ref_arm()
        self.call(ARM_ORDER, rid="first")
        self.write_arm(rid="someone else")
        self.call(OWN + [-1, -1], rid="second")
        x = self.kind("order_replay")[0]
        self.assertEqual((x["ab_ref"], x["ab_orig"], x["ab_cand"]), ("rid_mismatch", None, None))
        self.assertTrue(x["ab_ref_file"])
        self.fresh()
        self.write_ref_arm()
        self.call(ARM_ORDER, unsupported="dcp_partial call")
        self.assertEqual(self.kind("order_ref")[0]["status"], "unsupported")
        self.write_arm()
        self.call(OWN + [-1, -1], rid="second")
        self.assertEqual(self.kind("order_replay")[0]["ab_ref"], "ref_failed:unsupported")

    def test_a_reference_from_another_process_is_named(self):
        os.makedirs(os.path.join(self.dir, "order-ref"))
        open(os.path.join(self.dir, "order-ref", "rankx-pid1.pt"), "w").close()
        self.write_arm()
        self.call(OWN + [-1, -1], rid="second")
        self.assertEqual(self.only_line()["ab_ref"], "other_pid")

    def test_an_exception_while_keeping_is_a_line_and_the_output_is_untouched(self):
        self.write_ref_arm()
        self.call(ARM_ORDER, q=None)  # the call's own tensors are asserted unchanged in call()
        x = self.kind("order_ref")[0]
        self.assertEqual(x["status"], "error")
        self.assertIn("query", x["error"])
        self.write_arm()
        self.call(OWN + [-1, -1], rid="second")
        self.assertEqual(self.kind("order_replay")[0]["ab_ref"], "ref_failed:error")

    def test_an_invalid_ref_arm_is_a_line_and_ends_the_capture(self):
        for over in ({"version": 2}, {"seq_len": 65}, {"qpos": "63"}):
            with self.subTest(over=over):
                self.fresh()
                self.write_ref_arm(**over)
                self.call(ARM_ORDER)
                x = self.only_line()
                self.assertEqual(x["status"], "invalid_arm")
                self.assertTrue(x["error"])
                self.call(ARM_ORDER)
                self.assertEqual(len(self.rec.lines), 1)

    def test_a_call_of_another_layer_does_not_spend_the_ref_arm(self):
        self.write_ref_arm(layer=5)
        self.call(ARM_ORDER)  # the link's layer is 3
        self.assertEqual(self.rec.lines, [])
        self.assertFalse(self.m._ref_done)

    def test_a_row_the_call_does_not_rebuild_is_not_kept(self):
        self.write_ref_arm()
        kernel = FakeKernel()
        topk = make_topk()
        topk[TARGET] = torch.tensor(ARM_ORDER, dtype=torch.int32)
        pt, _ = rebuild_single(topk)
        lengths = (pt >= 0).sum(1).int()
        out, lse = kernel(pt, lengths)
        link = self.m.Link(self.rec, 7, 3, WIDTH, [self.m.Target("first", TARGET, 63, SHA, ARM_ORDER)])
        self.m.run_after_call(link, self.m.Ctx(
            path="sharded_dcp", unsupported=None, topk_indices=topk, rebuild=rebuild_moved, forward=kernel,
            page_table=pt, lengths=lengths, out=out, lse=lse, q=Q, kv_cache=KV, k_scale=1.0, sm_scale=0.5))
        self.assertEqual(self.only_line()["status"], "coord_mismatch")

    def test_a_replicated_dcp_or_partial_call_is_unsupported(self):
        for path in ("replicated_dcp", "dcp_partial"):
            with self.subTest(path=path):
                self.fresh()
                self.write_ref_arm()
                kernel = FakeKernel()
                topk = make_topk()
                pt, _ = rebuild_single(topk)
                lengths = (pt >= 0).sum(1).int()
                out, lse = kernel(pt, lengths)
                link = self.m.Link(self.rec, 7, 3, WIDTH, [self.m.Target("first", TARGET, 63, SHA, OWN + [-1, -1])])
                self.m.run_after_call(link, self.m.Ctx(
                    path=path, unsupported=None, topk_indices=topk, rebuild=rebuild_single, forward=kernel,
                    page_table=pt, lengths=lengths, out=out, lse=lse, q=Q, kv_cache=KV, k_scale=1.0))
                self.assertEqual(self.only_line()["status"], "unsupported")


if __name__ == "__main__":
    unittest.main()
