"""GPU-free checks of the INF-958 top-k compare (SGLANG_HC_TOPK_COMPARE_DIR).

Runs the instrumentation block of the real dsa_indexer.py (between its "hc
INF-958 top-k compare" markers) on CPU tensors, with the GPU kernels replaced by
CPU stand-ins, and checks how the indexer's _get_topk_ragged calls it.

    uv run --python 3.12 --with torch python test/hc/test_inf958_topk_compare.py
"""

import ast
import base64
import datetime
import enum
import hashlib
import json
import logging
import os
import pathlib
import tempfile
import types
import unittest
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
from unittest import mock

import torch

PY = pathlib.Path(__file__).resolve().parents[2] / "python"
SRC = PY / "sglang/srt/layers/attention/dsa/dsa_indexer.py"
ORDER_SRC = PY / "sglang/srt/layers/attention/dsa/hc_order_replay.py"
BEGIN = "# --- hc INF-958 top-k compare (begin) ---"
END = "# --- hc INF-958 top-k compare (end) ---"
SPLIT_BEGIN = "# --- hc INF-1074 split record (begin) ---"
SPLIT_END = "# --- hc INF-1074 split record (end) ---"
REPLAY_BEGIN = "# --- hc INF-1074 split replay (begin) ---"
REPLAY_END = "# --- hc INF-1074 split replay (end) ---"
TOPK = 8
INF = float("inf")


class Method(enum.Enum):
    RAGGED = "ragged"
    PAGED = "paged"


ENVS = {
    "SGLANG_DSA_FUSE_TOPK": True, "SGLANG_OPT_USE_TOPK_V2": True, "SGLANG_TOPK_V2_MODE": 2,
    "SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC": False, "SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK": None,
}


def fake_bf16_logits(*a, **k):
    raise AssertionError("not called")


def load_order_module(enabled: bool = False):
    """A fresh copy of hc_order_replay.py (the indexer block hands its links to it)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("hc_order_replay_under_test", ORDER_SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ENABLED = enabled
    return mod


def load_block(env: dict, capture: bool = False, paged_topk=None, logits_fn=None, parallel=None,
               bf16=False, should_chunk=None, torch_mod=None):
    text = SRC.read_text()
    block = text[text.index(BEGIN) : text.index(END) + len(END)]
    ns = {
        "torch": torch_mod or torch,  # the replay blocks build tensors on the fake device of the tests
        "os": os,
        "json": json,
        "base64": base64,
        "hashlib": hashlib,
        "datetime": datetime,
        "envs": types.SimpleNamespace(**{
            name: types.SimpleNamespace(get=lambda v=v: v) for name, v in ENVS.items()}),
        "use_bf16_indexer_logits": lambda: bf16,
        "fp8_mqa_logits_bf16": fake_bf16_logits,
        "logger": logging.getLogger("inf958"),
        "Any": Any,
        "Dict": Dict,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "NamedTuple": NamedTuple,
        "get_parallel": parallel or (lambda: types.SimpleNamespace(
            attn_tp_rank=1, attn_tp_size=2, attn_dcp_rank=1, attn_dcp_size=2)),
        "get_is_capture_mode": lambda: capture,
        "TopkTransformMethod": Method,
        "fp8_indexer_topk": paged_topk,
        "resolve_fp8_mqa_logits_fn": lambda: logits_fn,
        "topk_page_table_transform_": page_map,
        "_hc_order": load_order_module(),
        # what the INF-1074 split record block reads from the module
        "_is_cuda": True,
        "_is_gfx95_supported": False,
        "is_cp_active": lambda forward_batch: False,
        "dsa_shards_index_k": lambda: False,
        "MQA_LOGITS_STATIC_SKIP_ELEMS": 8_000_000,
        "mqa_logits_static_budget_bytes": lambda device_index: 1 << 30,
        "mqa_logits_free_mem_fraction": lambda: 0.2,
        "get_schedule": lambda: types.SimpleNamespace(mem_fraction_static=0.8),
        # what the INF-1074 split replay block reads from the module
        "mqa_logits_should_chunk": should_chunk,
    }
    split_block = text[text.index(SPLIT_BEGIN) : text.index(SPLIT_END) + len(SPLIT_END)]
    with mock.patch.dict(os.environ, env, clear=True):
        exec(compile(block, str(SRC), "exec"), ns)
        exec(compile(split_block, str(SRC), "exec"), ns)
        replay_block = text[text.index(REPLAY_BEGIN) : text.index(REPLAY_END) + len(REPLAY_END)]
        exec(compile(replay_block, str(SRC), "exec"), ns)
    return types.SimpleNamespace(**ns)


def page_map(t, page_table, batch_idx, page_size):
    """Stand-in for the page-table mapping: every key index moves by 1000."""
    assert page_table == "PT" and page_size == 64
    t[t >= 0] += 1000


def masked(full: torch.Tensor, ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
    cols = torch.arange(full.shape[1])[None, :]
    keep = (cols >= ks[:, None]) & (cols < ke[:, None])
    return full.masked_fill(~keep, -INF)


def exact_topk(logits: torch.Tensor, ks, ke, topk=TOPK) -> torch.Tensor:
    out = torch.full((logits.shape[0], topk), -1, dtype=torch.long)
    for r in range(logits.shape[0]):
        n = min(topk, int(ke[r] - ks[r]))
        if n:
            out[r, :n] = logits[r].topk(n).indices
    return out


class CheckTest(unittest.TestCase):
    """hc_topk_check against test_fp8_indexer_topk's rule."""

    def setUp(self):
        self.m = load_block({})
        g = torch.Generator().manual_seed(0)
        self.ks = torch.tensor([0, 0, 40])
        self.ke = torch.tensor([40, 40, 64])
        self.logits = masked(torch.randn(3, 64, generator=g) * 4, self.ks, self.ke)
        self.sel = exact_topk(self.logits, self.ks, self.ke)

    def run_check(self, sel, logits=None):
        logits = self.logits if logits is None else logits
        bad, swapped, gap = self.m.hc_topk_check(logits, sel, self.ks, self.ke, TOPK)
        return bad.tolist(), swapped.tolist(), gap.tolist()

    def test_exact_match(self):
        bad, swapped, gap = self.run_check(self.sel)
        self.assertEqual(bad, [False] * 3)
        self.assertEqual(swapped, [0] * 3)
        self.assertEqual(gap, [0.0] * 3)

    def test_swap_within_tie_is_not_a_violation(self):
        logits = self.logits.clone()
        row = logits[0]
        order = row.topk(TOPK + 1).indices
        kth, nxt = order[TOPK - 1], order[TOPK]
        # The next key ties the k-th within tol: 1e-5 x max |logit|.
        row[nxt] = row[kth] - 1e-6 * row[torch.isfinite(row)].abs().max()
        sel = exact_topk(logits, self.ks, self.ke)
        sel[0][sel[0] == kth] = nxt
        bad, swapped, gap = self.run_check(sel, logits)
        self.assertEqual(bad, [False] * 3)
        self.assertEqual(swapped, [1, 0, 0])
        self.assertGreater(gap[0], 0)
        self.assertLessEqual(gap[0], 1.0)

    def test_missing_key_above_kth_is_a_violation(self):
        sel = self.sel.clone()
        row = self.logits[0]
        top = row.topk(TOPK).indices[0]
        outside = row.topk(TOPK + 1).indices[TOPK]
        sel[0][sel[0] == top] = outside
        bad, swapped, gap = self.run_check(sel)
        self.assertEqual(bad, [True, False, False])
        self.assertEqual(swapped[0], 1)
        self.assertGreater(gap[0], 1.0)

    def test_key_outside_row_range_is_a_violation(self):
        sel = self.sel.clone()
        sel[2, 0] = 10  # row 2 sees keys [40, 64)
        bad, _, _ = self.run_check(sel)
        self.assertEqual(bad, [False, False, True])

    def test_duplicate_is_a_violation(self):
        sel = self.sel.clone()
        sel[1, 1] = sel[1, 0]
        bad, _, _ = self.run_check(sel)
        self.assertEqual(bad, [False, True, False])

    def test_short_row_padded_with_minus_one(self):
        ks = torch.tensor([0, 10])
        ke = torch.tensor([5, 10])  # 5 keys, then an empty row
        logits = masked(torch.randn(2, 16), ks, ke)
        sel = exact_topk(logits, ks, ke)
        self.assertEqual(sel[0, 5:].tolist(), [-1] * (TOPK - 5))
        bad, swapped, _ = self.m.hc_topk_check(logits, sel, ks, ke, TOPK)
        self.assertEqual(bad.tolist(), [False, False])
        self.assertEqual(swapped.tolist(), [0, 0])
        hole = sel.clone()
        hole[0, 2] = -1  # a slot below min(topk, len) left at -1
        self.assertEqual(self.m.hc_topk_check(logits, hole, ks, ke, TOPK)[0].tolist(), [True, False])
        extra = sel.clone()
        extra[0, 6] = 1  # a slot past min(topk, len) filled
        self.assertEqual(self.m.hc_topk_check(logits, extra, ks, ke, TOPK)[0].tolist(), [True, False])

    def test_fewer_keys_than_topk_in_the_whole_call(self):
        ks, ke = torch.tensor([0]), torch.tensor([5])
        logits = masked(torch.randn(1, 5), ks, ke)
        sel = exact_topk(logits, ks, ke)
        self.assertEqual(self.m.hc_topk_check(logits, sel, ks, ke, TOPK)[0].tolist(), [False])


class SampleRowsTest(unittest.TestCase):
    def setUp(self):
        self.m = load_block({})

    def test_sizes(self):
        for n, want in ((1, 1), (64, 64), (65, 64), (1024, 64)):
            rows = self.m.hc_sample_rows(n)
            self.assertEqual(len(rows), want, n)
            self.assertEqual(len(set(rows)), want, n)
            self.assertTrue(all(0 <= r < n for r in rows))
            self.assertTrue(set(range(max(0, n - 32), n)) <= set(rows), n)
        self.assertEqual(self.m.hc_sample_rows(0), [])
        self.assertEqual(self.m.hc_sample_rows(1024)[:3], [0, 31, 62])


class Batch:
    def __init__(self, rids):
        self.rids = rids


class RecorderTest(unittest.TestCase):
    """Records of a model with DSA layers 1, 3, 5, 7 on a TP-2 rank 1."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def make(self, env=None, **kw):
        env = {"SGLANG_HC_TOPK_COMPARE_DIR": self.dir, "SGLANG_OPT_USE_PREFILL_LITE_TOPK": "1", **(env or {})}
        m = load_block(env, **kw)
        rec = m._HC_TOPK_COMPARE
        rec._rank_info = lambda: {
            "global_rank": None, "world_size": None, "tp_rank": 1, "tp_size": 2,
            "attn_tp_rank": 1, "attn_tp_size": 2, "dcp_rank": 1, "dcp_size": 2,
            "pid": 4242, "rank_errors": {"global_rank": "E", "world_size": "E"}}
        for layer in (1, 3, 5, 7):
            rec.register_layer(layer)
        return m, rec

    def lines(self):
        path = os.path.join(self.dir, "rank1-pid4242.jsonl")
        with open(path) as f:
            return [json.loads(x) for x in f]

    def test_off_without_env(self):
        m = load_block({"SGLANG_OPT_USE_PREFILL_LITE_TOPK": "1"})
        self.assertIsNone(m._HC_TOPK_COMPARE)
        self.assertEqual(os.listdir(self.dir), [])

    def test_forward_summaries(self):
        m, rec = self.make()
        b1, b2 = Batch(["a", "b"]), Batch(["c"])
        compared = [
            rec.on_call(b1, layer, lite, 20000, 300, 40000, 2048)
            for layer, lite in ((1, True), (3, True), (5, False), (7, True))
        ]
        self.assertEqual(compared, [True, False, False, True])  # first, middle (5) is dense, last
        rec.on_call(b2, 1, False, 100, 100, 100, 2048)
        rec.on_call(b2, 3, False, 100, 100, 100, 2048)
        # b2 never reached layer 7 (e.g. a skipped layer): the next forward flushes it.
        rec.on_call(b2, 1, True, 30000, 64, 30000, 2048)
        lines = self.lines()
        datetime.datetime.fromisoformat(lines[0].pop("t"))
        self.assertEqual(
            lines[0],
            {"kind": "meta", "rank": 1, "tp_size": 2, "index_topk": 2048,
             "dsa_layers": [1, 3, 5, 7], "compare_layers": [1, 5, 7], "lite_env": "1",
             "pid": 4242, "global_rank": None, "world_size": None, "tp_rank": 1,
             "attn_tp_rank": 1, "attn_tp_size": 2, "dcp_rank": 1, "dcp_size": 2,
             "rank_errors": {"global_rank": "E", "world_size": "E"}, "rank_source": "tp",
             "row_min_len": None, "row_layers": None, "row_max": None, "order_replay": False,
             "dsa_split_layers": None, "dsa_split_min_reqs": None, "dsa_split_max": None,
             "dsa_replay": None, "dsa_replay_max": None, "dsa_replay_warmup": None,
             "dsa_replay_keydiff": None},
        )
        fwd = [x for x in lines if x["kind"] == "forward"]
        self.assertEqual(len(fwd), 2)
        for x in fwd:
            self.assertEqual(
                set(x), {"kind", "t", "forward_seq", "max_seq_len", "extend_rows", "num_keys",
                         "lite_calls", "dense_calls", "rids"})
            datetime.datetime.fromisoformat(x["t"])
        self.assertEqual(
            [(x["forward_seq"], x["max_seq_len"], x["extend_rows"], x["num_keys"],
              x["lite_calls"], x["dense_calls"], x["rids"]) for x in fwd],
            [(1, 20000, 300, 40000, 3, 1, ["a", "b"]), (2, 100, 100, 100, 0, 2, ["c"])],
        )

    def test_layers_env(self):
        _, rec = self.make({"SGLANG_HC_TOPK_COMPARE_LAYERS": "3, 5"})
        b = Batch([])
        self.assertEqual(
            [rec.on_call(b, layer, True, 20000, 10, 20000, 2048) for layer in (1, 3, 5, 7)],
            [False, True, True, False],
        )
        self.assertEqual(self.lines()[0]["compare_layers"], [3, 5])

    def test_capture_mode_records_nothing(self):
        _, rec = self.make(capture=True)
        self.assertFalse(rec.on_call(Batch([]), 7, True, 20000, 10, 20000, 2048))
        self.assertEqual(os.listdir(self.dir), [])

    def _compare(self, method, offsets, corrupt_output=False):
        """A call of 100 rows over 200 keys; rows of two requests, keys [0, 120) and [120, 200)."""
        g = torch.Generator().manual_seed(1)
        rows = 100
        ks = torch.tensor([0] * 50 + [120] * 50)
        ke = torch.tensor([60 + r for r in range(50)] + [150 + r % 50 for r in range(50)])
        full = masked(torch.randn(rows, 200, generator=g), ks, ke)
        exact = exact_topk(full, ks, ke)
        # One row of the call leaves its best key out.
        bad_row = 99
        best = full[bad_row].topk(TOPK + 1).indices
        exact[bad_row][exact[bad_row] == best[0]] = best[TOPK]
        raw = torch.where(exact >= 0, exact - ks[:, None], exact)

        def logits_fn(q, kv, w, ks_r, ke_r, clean_logits):
            assert clean_logits and kv == ("K", "S")
            return masked(full[q[:, 0, 0].long()], ks_r, ke_r)

        def paged_topk(q, w, k, s, ks_r, ke_r, topk):
            assert topk == TOPK
            return raw[q[:, 0, 0].long()].int()

        m, rec = self.make(paged_topk=paged_topk, logits_fn=logits_fn)
        if offsets is None:
            out = raw.int()
        else:
            out = torch.where(raw >= 0, raw + offsets[:, None], raw).int()
        if method == Method.PAGED:
            page_map(out, "PT", None, 64)
            if corrupt_output:
                out[98, 0] = 7  # a sampled row whose output is not what re-selection maps to
        q = torch.zeros(rows, 4, 128)
        q[:, 0, 0] = torch.arange(rows)
        before = out.clone()
        metadata = types.SimpleNamespace(
            topk_transform_method=method,
            attn_metadata=types.SimpleNamespace(topk_indices_offset=offsets, page_size=64),
            get_page_table_64=lambda: "PT",
            get_token_to_batch_idx=lambda: torch.zeros(rows, dtype=torch.long),
        )
        indexer = types.SimpleNamespace(
            index_topk=TOPK, _pad_heads_for_deep_gemm=lambda q, w: (q, w, q.shape[1])
        )
        self.assertTrue(rec.on_call(Batch(["r"]), 7, True, 20000, rows, 200, TOPK))
        rec.compare(indexer, 7, q, torch.ones(rows, 4), "K", "S", ks, ke, metadata, out)
        self.assertTrue(torch.equal(out, before))
        cmp = [x for x in self.lines() if x["kind"] == "compare"]
        self.assertEqual(len(cmp), 1)
        x = cmp[0]
        self.assertEqual(
            set(x), {"kind", "t", "forward_seq", "layer", "rows_checked", "rows_violating",
                     "rows_swapped", "swapped_max", "max_gap_over_tol", "num_keys", "max_seq_len",
                     "rows_output_mismatch"})
        self.assertEqual(
            (x["forward_seq"], x["layer"], x["rows_checked"], x["rows_violating"],
             x["rows_swapped"], x["swapped_max"], x["num_keys"], x["max_seq_len"]),
            (1, 7, 64, 1, 1, 1, 200, 20000),
        )
        self.assertGreater(x["max_gap_over_tol"], 1.0)
        want = None if method == Method.RAGGED else int(corrupt_output)
        self.assertEqual(x["rows_output_mismatch"], want)

    def test_compare_ragged_with_offsets(self):
        self._compare(Method.RAGGED, torch.arange(100, dtype=torch.int32) * 7 + 3)

    def test_compare_ragged_without_offsets(self):
        self._compare(Method.RAGGED, None)

    def test_compare_paged_reselects_rows(self):
        self._compare(Method.PAGED, None)

    def test_compare_paged_counts_rows_unlike_the_output(self):
        self._compare(Method.PAGED, None, corrupt_output=True)

    def test_failed_compare_stops_compares_only(self):
        def boom(*a, **k):
            raise RuntimeError("no kernel")

        _, rec = self.make(logits_fn=boom)
        b = Batch([])
        rec.on_call(b, 1, True, 20000, 4, 20000, TOPK)
        md = types.SimpleNamespace(topk_transform_method=Method.RAGGED,
                                   attn_metadata=types.SimpleNamespace(topk_indices_offset=None))
        ix = types.SimpleNamespace(index_topk=TOPK, _pad_heads_for_deep_gemm=lambda q, w: (q, w, 1))
        rec.compare(ix, 1, torch.zeros(4, 1, 1), torch.zeros(4, 1), "K", "S",
                    torch.zeros(4, dtype=torch.long), torch.ones(4, dtype=torch.long), md,
                    torch.zeros(4, TOPK, dtype=torch.int32))
        self.assertFalse(rec.stopped)
        self.assertFalse(rec.on_call(b, 7, True, 20000, 4, 20000, TOPK))  # a compare layer
        self.assertEqual([x["kind"] for x in self.lines()], ["meta", "forward"])


class FakeDist:
    def __init__(self, rank=None, world=None):
        self.rank, self.world = rank, world

    def is_initialized(self):
        return self.rank is not None

    def get_rank(self):
        return self.rank

    def get_world_size(self):
        return self.world


class RankTest(unittest.TestCase):
    """Which file each process writes and how its meta line says where the rank came from."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()

    def write_one(self, dist, tp, pid, parallel=None):
        """One record from a fresh recorder; tp is (rank, size) or an exception."""
        m = load_block({"SGLANG_HC_TOPK_COMPARE_DIR": self.dir}, parallel=parallel)
        rec = m._HC_TOPK_COMPARE
        tp_mod = types.ModuleType("sglang.srt.distributed")
        if isinstance(tp, Exception):
            def fail():
                raise tp
            tp_mod.get_tensor_model_parallel_rank = tp_mod.get_tensor_model_parallel_world_size = fail
        else:
            tp_mod.get_tensor_model_parallel_rank = lambda: tp[0]
            tp_mod.get_tensor_model_parallel_world_size = lambda: tp[1]
        logs = []
        with mock.patch.object(torch, "distributed", dist), \
                mock.patch.dict("sys.modules", {"sglang.srt.distributed": tp_mod}), \
                mock.patch.object(os, "getpid", lambda: pid), \
                mock.patch.object(m.logger, "info", lambda *a: logs.append(a[0] % a[1:])):
            rec._write({"kind": "forward"})
        self.assertFalse(rec.stopped)
        return logs

    def read(self, name):
        with open(os.path.join(self.dir, name)) as f:
            return [json.loads(x) for x in f]

    def test_global_rank_names_the_file(self):
        logs = self.write_one(FakeDist(3, 8), (0, 1), 271)
        self.assertEqual(os.listdir(self.dir), ["rank3-pid271.jsonl"])
        meta = self.read("rank3-pid271.jsonl")[0]
        self.assertEqual(
            {k: meta[k] for k in ("rank", "rank_source", "global_rank", "world_size", "tp_rank",
                                  "tp_size", "attn_tp_rank", "dcp_size", "pid", "rank_errors")},
            {"rank": 3, "rank_source": "global", "global_rank": 3, "world_size": 8, "tp_rank": 0,
             "tp_size": 1, "attn_tp_rank": 1, "dcp_size": 2, "pid": 271, "rank_errors": {}},
        )
        self.assertEqual(len(logs), 1)
        self.assertIn("global_rank 3 tp_rank 0 pid 271", logs[0])
        self.assertIn(os.path.join(self.dir, "rank3-pid271.jsonl"), logs[0])
        self.assertNotIn("rank_errors", logs[0])

    def test_tp_rank_without_torch_distributed(self):
        self.write_one(FakeDist(), (5, 8), 300)
        meta = self.read("rank5-pid300.jsonl")[0]
        self.assertEqual((meta["rank"], meta["rank_source"], meta["global_rank"]), (5, "tp", None))
        self.assertIn("not initialized", meta["rank_errors"]["global_rank"])

    def test_no_rank_at_all(self):
        def broken():
            raise KeyError("parallel")
        logs = self.write_one(FakeDist(), AssertionError("tp group is not initialized"), 266,
                              parallel=broken)
        self.assertEqual(os.listdir(self.dir), ["rankx-pid266.jsonl"])
        meta = self.read("rankx-pid266.jsonl")[0]
        self.assertEqual((meta["rank"], meta["rank_source"], meta["tp_rank"], meta["tp_size"]),
                         (None, "none", None, None))
        self.assertEqual(meta["rank_errors"]["tp_rank"], "AssertionError('tp group is not initialized')")
        self.assertEqual(meta["rank_errors"]["dcp_rank"], "KeyError('parallel')")
        self.assertIn("rank_errors", logs[0])
        self.assertIn("tp group is not initialized", logs[0])

    def test_processes_write_their_own_files(self):
        self.write_one(FakeDist(), AssertionError("x"), 266)
        self.write_one(FakeDist(), AssertionError("x"), 267)
        self.assertEqual(sorted(os.listdir(self.dir)), ["rankx-pid266.jsonl", "rankx-pid267.jsonl"])
        for name in ("rankx-pid266.jsonl", "rankx-pid267.jsonl"):
            self.assertEqual([x["kind"] for x in self.read(name)], ["meta", "forward"])


class CallSiteTest(unittest.TestCase):
    """Indexer touches the recorder only behind `_HC_TOPK_COMPARE is not None`."""

    def test_guards(self):
        tree = ast.parse(SRC.read_text())
        indexer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Indexer")
        guarded = set()
        uses = []
        for node in ast.walk(indexer):
            if isinstance(node, (ast.If, ast.BoolOp)):
                test = node.test if isinstance(node, ast.If) else node.values[0]
                body = node.body if isinstance(node, ast.If) else node.values[1:]
                if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name)
                        and test.left.id == "_HC_TOPK_COMPARE"
                        and isinstance(test.ops[0], ast.IsNot)):
                    for b in body:
                        guarded.update(id(n) for n in ast.walk(b))
                if isinstance(node, ast.If) and isinstance(test, ast.Name) and test.id == "hc_compare":
                    for b in body:
                        guarded.update(id(n) for n in ast.walk(b))
            if isinstance(node, ast.Name) and node.id == "_HC_TOPK_COMPARE" and isinstance(node.ctx, ast.Load):
                uses.append(node)
        # hc_compare is only ever assigned from the guarded expression.
        assigns = [n for n in ast.walk(indexer) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == "hc_compare" for t in n.targets)]
        self.assertEqual(len(assigns), 1)
        self.assertIsInstance(assigns[0].value, ast.BoolOp)
        calls = [n for n in uses if id(n) in guarded]
        bare = [n.lineno for n in uses if id(n) not in guarded and not self._is_guard(n, indexer)]
        self.assertEqual(bare, [])
        self.assertEqual(len(calls), 4)  # register_layer, on_call, row_targets, compare
        # hc_row is None unless the recorder made it, and only touched when it is not None.
        row_uses = [n for n in ast.walk(indexer) if isinstance(n, ast.Attribute)
                    and isinstance(n.value, ast.Name) and n.value.id == "hc_row"]
        row_guarded = set()
        for node in ast.walk(indexer):
            if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                    and isinstance(node.test.left, ast.Name) and node.test.left.id == "hc_row"
                    and isinstance(node.test.ops[0], ast.IsNot)):
                for b in node.body:
                    row_guarded.update(id(n) for n in ast.walk(b))
        self.assertGreaterEqual(len(row_uses), 6)
        self.assertEqual([n.lineno for n in row_uses if id(n) not in row_guarded], [])

    @staticmethod
    def _is_guard(name, root):
        for node in ast.walk(root):
            if (isinstance(node, ast.Compare) and node.left is name
                    and isinstance(node.ops[0], ast.IsNot)):
                return True
        return False


if __name__ == "__main__":
    unittest.main()
