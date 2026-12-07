"""GPU-free checks of the INF-1074 split record (SGLANG_HC_DSA_SPLIT_LAYERS).

Runs the real Indexer._get_topk_ragged and _indexer_tp_split_bounds (cut out of
dsa_indexer.py), the instrumentation blocks and the real mqa_logits_should_chunk
on CPU tensors, with the kernels and the indexer's other methods replaced by
stand-ins, and reads the rank files back.

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf1074_split.py
"""

import ast
import contextlib
import itertools
import json
import os
import tempfile
import textwrap
import types
import unittest
from unittest import mock

import torch

from test_inf958_topk_compare import PY, SRC, TOPK, Method, load_block
from test_inf958_topk_row import FUNCTION, DSAIndexerMetadata, Q, Scenario, TorchShim, fake_logits_fn

UTILS = PY / "sglang/srt/layers/attention/mqa_logits_utils.py"
TP = 8
SKIP_ELEMS = 100  # the real 8,000,000 would never chunk a test-sized matrix
MIN_ROWS = 16
SPLIT_ENV = {"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3"}


def extract(path, class_name, fn_name):
    text = path.read_text()
    tree = ast.parse(text)
    body = tree.body
    if class_name:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == class_name).body
    fn = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    lines = text.splitlines()[fn.lineno - 1: fn.end_lineno]
    return textwrap.dedent("\n".join(lines))


def real_bounds():
    ns = {"torch": torch, "List": list, "staticmethod": staticmethod}
    src = extract(SRC, "Indexer", "_indexer_tp_split_bounds")
    exec(compile(src, str(SRC), "exec"), ns)
    return staticmethod(ns["_indexer_tp_split_bounds"]).__func__


def real_should_chunk():
    ns = {"MQA_LOGITS_BYTES_PER_ELEM": 4, "MQA_LOGITS_STATIC_SKIP_ELEMS": SKIP_ELEMS,
          "MQA_LOGITS_MAX_BYTES_ROCM": 2**31 - 1, "Callable": object, "Tuple": tuple}
    for name in ("mqa_logits_needs_budget_check", "mqa_logits_should_chunk"):
        exec(compile("from __future__ import annotations\n" + extract(UTILS, None, name), str(UTILS), "exec"), ns)
    return ns["mqa_logits_should_chunk"]


BOUNDS = real_bounds()
SHOULD_CHUNK = real_should_chunk()


class TpSplit:
    def __init__(self, rank, bounds, group):
        self.group = group
        self.row_lo, self.row_hi = bounds[rank], bounds[rank + 1]
        self.rows_per_rank = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.budget_cache = {}
        self.budget_calls = []  # every ask of the indexer for its budget

    def load(self, env, rank=0, tp=TP, capture=False, group=None, torch_mod=None):
        env = {"SGLANG_HC_TOPK_COMPARE_DIR": self.dir, **env}
        group = group or types.SimpleNamespace(rank_in_group=rank, world_size=tp, all_gatherv=lambda *a, **k: None)
        parallel = types.SimpleNamespace(
            attn_tp_rank=rank, attn_tp_size=tp, attn_dcp_rank=0, attn_dcp_size=1, attn_tp_group=group)
        m = load_block(env, logits_fn=fake_logits_fn, parallel=lambda: parallel, capture=capture,
                       should_chunk=SHOULD_CHUNK, torch_mod=torch_mod)
        m._HC_TOPK_COMPARE._rank_info = lambda: {
            "global_rank": rank, "world_size": tp, "tp_rank": rank, "tp_size": tp,
            "attn_tp_rank": rank, "attn_tp_size": tp, "dcp_rank": 0, "dcp_size": 1,
            "pid": 7000 + rank, "rank_errors": {}}
        m._HC_TOPK_COMPARE.register_layer(1)
        m._HC_TOPK_COMPARE.register_layer(3)
        m.group = group
        m.env = env
        m.rank, m.tp = rank, tp
        return m

    def prepare(self, m, sc, layer=1, budget=1 << 40, min_rows=MIN_ROWS, prefill_cp=False,
                min_rows_attr=MIN_ROWS, split_possible=True, mqa_logits=None, topk_wrap=None):
        """The _get_topk_ragged of the rank m was loaded for, with its arguments:
        (function, args). mqa_logits / topk_wrap replace the stand-ins (topk_wrap gets the
        stand-in top-k and returns the one to use)."""
        rank, tp, group = m.rank, m.tp, m.group
        md = DSAIndexerMetadata()
        attn = types.SimpleNamespace(topk_indices_offset=sc.offsets)
        md.topk_transform_method = Method.RAGGED
        md.attn_metadata = attn
        md.force_unfused_topk = False
        md.topk_backend = types.SimpleNamespace(value="sgl-kernel")
        md.packed_extend_topk = False
        md.dcp_size = 1
        seq_lens = torch.tensor([p + e for p, e in sc.requests])
        md.get_logical_page_table = lambda: torch.zeros(len(sc.requests), 1)
        md.get_indexer_kvcache_range = lambda: (sc.ks, sc.ke)
        md.get_indexer_kvcache_start_cpu = lambda: None
        md.get_indexer_seq_len_cpu = lambda: seq_lens
        md.get_indexer_seq_len = lambda: seq_lens
        md.get_seqlens_expanded = lambda: sc.lens
        md.get_token_to_batch_idx = lambda: torch.zeros(sc.rows, dtype=torch.int32)

        def topk_transform(logits, topk, ks=None, cu_seqlens_q=None, ke_offset=None,
                           batch_idx_list=None, topk_indices_offset_override=None):
            lengths = ke_offset if ke_offset is not None else sc.lens
            out = torch.full((logits.shape[0], topk), -1, dtype=torch.int32)
            for r in range(logits.shape[0]):
                k0, n = int(ks[r]), int(lengths[r])
                out[r, : min(topk, n)] = logits[r, k0: k0 + n].topk(min(topk, n)).indices.int()
            return out

        md.topk_transform = topk_wrap(topk_transform) if topk_wrap else topk_transform

        def mask_init_and_local(logits, lengths, row_starts=None):
            for r in range(logits.shape[0]):
                logits[r, int(row_starts[r])] = float("inf")
                logits[r, int(row_starts[r]) + int(lengths[r]) - 1] = float("inf")
            return logits

        def indexer_tp_split(forward_batch, q_offset):
            if tp <= 1 or q_offset < max(tp, min_rows) or prefill_cp or not split_possible:
                return None
            bounds = BOUNDS(forward_batch.seq_lens_cpu, forward_batch.extend_seq_lens_cpu, q_offset, tp)
            return TpSplit(rank, bounds, group)

        indexer = types.SimpleNamespace(
            fp4_index_k=False, use_prefill_lite_topk=False, index_topk=TOPK,
            _MQA_LOGITS_BYTES_PER_ELEM=4,
            _mqa_logits=mqa_logits or (lambda q, kv, w, ks, ke: sc.full[q[:, 0, 0].long()].clone()),
            _mask_init_and_local_tokens=mask_init_and_local,
            _with_real_sm_count=contextlib.nullcontext,
            _get_mqa_logits_budget_bytes=lambda device_index: self.budget_calls.append(device_index) or budget,
            _mqa_logits_budget_bytes=self.budget_cache,
            _indexer_tp_split=indexer_tp_split,
            _indexer_tp_split_bounds=BOUNDS,
            tp_split_min_rows=min_rows_attr,
            dsa_enable_prefill_cp=prefill_cp,
            _prefill_lite_topk=lambda *a, **k: None,
        )
        pool = types.SimpleNamespace(
            index_page_size=64,
            get_index_k_scale_buffer=lambda *a: (
                torch.zeros(sc.keys, 128, dtype=torch.uint8), torch.zeros(sc.keys, 4, dtype=torch.uint8)),
        )
        ns = dict(vars(m))
        ns.update(
            itertools=itertools, torch=TorchShim(), TYPE_CHECKING=False, DSATokenToKVPool=None, ForwardBatch=None,
            BaseIndexerMetadata=DSAIndexerMetadata, DSAIndexerMetadata=DSAIndexerMetadata,
            _is_hip=False, _is_xpu=False, _is_fp8_fnuz=False,
            _use_aiter_gfx95=False, _use_aiter_preshuffle=False,
            get_token_to_kv_pool=lambda: pool, dsa_shards_index_k=lambda: False,
            mqa_logits_should_chunk=SHOULD_CHUNK, MQA_LOGITS_STATIC_SKIP_ELEMS=SKIP_ELEMS,
            resolve_fp8_mqa_logits_fn=lambda: fake_logits_fn,
        )
        exec(FUNCTION, ns)
        weights = torch.ones(sc.rows, 4, 1)
        q = torch.zeros(sc.rows, 4, 128)
        q[:, 0, 0] = torch.arange(sc.rows)
        topk_result = torch.full((sc.rows, TOPK), -1, dtype=torch.int32)
        return ns["_get_topk_ragged"], (indexer, sc.forward_batch(), layer, Q(q), weights, md, topk_result)

    def call(self, m, sc, **kw):
        """One _get_topk_ragged call of the rank m was loaded for; returns topk_result."""
        fn, args = self.prepare(m, sc, **kw)
        with mock.patch("torch.cuda.is_current_stream_capturing", lambda: False), \
                mock.patch("torch.distributed.get_rank", lambda: m.rank), \
                mock.patch.dict(os.environ, m.env):
            fn(*args)
        return args[-1]

    def lines(self, rank=0, kind=None):
        path = os.path.join(self.dir, f"rank{rank}-pid{7000 + rank}.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            lines = [json.loads(x) for x in f]
        return [x for x in lines if kind is None or x["kind"] == kind]

    def splits(self, rank=0):
        return self.lines(rank, "split")


def three_requests():
    # the first two have a prefix; extend lengths differ
    return Scenario([(5, 40), (3, 30), (0, 20)])


class OffTest(SplitTest):
    def test_without_the_variable_nothing_is_written_and_meta_keys_are_null(self):
        sc = three_requests()
        m = self.load({})
        self.call(m, sc, layer=1)
        self.call(m, sc, layer=3)  # the last DSA layer ends the forward and opens the file
        self.assertEqual(self.splits(), [])
        meta = self.lines(kind="meta")[0]
        self.assertEqual((meta["dsa_split_layers"], meta["dsa_split_min_reqs"], meta["dsa_split_max"]),
                         (None, None, None))
        self.assertNotIn("dsa_split_error", meta)

    def test_bad_layer_list_turns_it_off_and_says_why(self):
        m = self.load({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,x"})
        self.call(m, three_requests(), layer=1)
        self.call(m, three_requests(), layer=3)
        self.assertEqual(self.splits(), [])
        meta = self.lines(kind="meta")[0]
        self.assertIn("dsa_split_error", meta)
        self.assertIsNone(meta["dsa_split_layers"])

    def test_other_layer_is_not_recorded(self):
        m = self.load(SPLIT_ENV)
        self.call(m, three_requests(), layer=5)
        self.assertEqual(self.splits(), [])

    def test_meta_keys_when_on(self):
        m = self.load({**SPLIT_ENV, "SGLANG_HC_DSA_SPLIT_MAX": "5"})
        self.call(m, three_requests())
        meta = self.lines(kind="meta")[0]
        self.assertEqual((meta["dsa_split_layers"], meta["dsa_split_min_reqs"], meta["dsa_split_max"]),
                         ([1, 3], 2, 5))


class SplitRowsTest(SplitTest):
    def test_split_without_chunking(self):
        sc = three_requests()
        for rank in (0, 3, 7):
            m = self.load(SPLIT_ENV, rank=rank)
            self.call(m, sc)
            (x,) = self.splits(rank)
            bounds = BOUNDS(sc.forward_batch().seq_lens_cpu, [e for _, e in sc.requests], sc.rows, TP)
            self.assertEqual((x["tp_split"], x["bounds"], x["tp_split_reason"]), (True, bounds, None))
            self.assertEqual(x["sizes"], [b - a for a, b in zip(bounds[:-1], bounds[1:])])
            self.assertEqual((x["row_lo"], x["row_hi"]), (bounds[rank], bounds[rank + 1]))
            self.assertFalse(x["need_chunk"])
            self.assertEqual(x["path"], "chunked")
            self.assertEqual(len(x["chunks"]), 1)
            start, end, dtype, rows, cols, stride0 = x["chunks"][0]
            self.assertEqual((start, end, dtype, rows, cols, stride0),
                             (x["row_lo"], x["row_hi"], "torch.float32", x["row_hi"] - x["row_lo"],
                              sc.keys, sc.keys))
            self.assertEqual((x["rank"], x["tp"], x["global_rank"], x["layer"], x["call_seq"]),
                             (rank, TP, rank, 1, 0))
            self.assertEqual((x["q_offset"], x["k_offset"], x["tp_split_min_rows"]), (sc.rows, sc.keys, MIN_ROWS))

    def test_requests_keep_the_batch_order(self):
        sc = three_requests()
        m = self.load(SPLIT_ENV)
        self.call(m, sc)
        (x,) = self.splits()
        self.assertEqual(x["reqs"], [
            {"rid": "req0", "extend_len": 40, "seq_len": 45, "indexer_seq_len": 45},
            {"rid": "req1", "extend_len": 30, "seq_len": 33, "indexer_seq_len": 33},
            {"rid": "req2", "extend_len": 20, "seq_len": 20, "indexer_seq_len": 20},
        ])

    def test_one_rank_with_a_small_budget_runs_several_chunks(self):
        sc = three_requests()
        small = 4 * sc.keys * 7  # 7 rows per chunk
        m0, m1 = self.load(SPLIT_ENV, rank=0), self.load(SPLIT_ENV, rank=1)
        self.call(m0, sc, budget=small)
        self.call(m1, sc)
        (a,), (b,) = self.splits(0), self.splits(1)
        self.assertTrue(a["need_chunk"])
        self.assertEqual((a["budget_bytes"], a["max_rows"], a["path"]), (small, 7, "chunked"))
        self.assertGreater(len(a["chunks"]), 1)
        self.assertEqual(a["chunks"][0][0], a["row_lo"])
        self.assertEqual(a["chunks"][-1][1], a["row_hi"])
        for prev, nxt in zip(a["chunks"][:-1], a["chunks"][1:]):
            self.assertEqual(prev[1], nxt[0])
        self.assertTrue(all(c[1] - c[0] <= 7 for c in a["chunks"]))
        self.assertFalse(b["need_chunk"])
        self.assertEqual(len(b["chunks"]), 1)

    def test_cached_budget_is_reported(self):
        self.budget_cache[0] = 123
        m = self.load(SPLIT_ENV)
        self.call(m, three_requests())
        self.assertEqual(self.splits()[0]["budget_cached"], 123)

    def test_topk_and_logits_description(self):
        m = self.load(SPLIT_ENV)
        self.call(m, three_requests())
        (x,) = self.splits()
        self.assertEqual(x["logits_fn"], {"module": fake_logits_fn.__module__, "qualname": "fake_logits_fn"})
        self.assertEqual((x["topk_method"], x["topk_fused"], x["topk_backend"]),
                         ("RAGGED", True, "SimpleNamespace"))
        self.assertTrue(all("TOPK" in k for k in x["topk_env"]))
        self.assertIn("SGLANG_HC_TOPK_COMPARE_DIR", x["topk_env"])
        self.assertEqual(x["topk_backend_value"], "sgl-kernel")
        self.assertEqual((x["bytes_per_elem"], x["static_skip_elems"], x["index_topk"]), (4, 8_000_000, TOPK))


class NoSplitTest(SplitTest):
    def test_few_rows_whole_under_the_budget(self):
        sc = Scenario([(0, 8), (2, 5)])
        m = self.load(SPLIT_ENV)
        self.call(m, sc)
        (x,) = self.splits()
        self.assertEqual((x["tp_split"], x["bounds"], x["sizes"], x["tp_split_reason"]),
                         (False, None, None, "few_rows"))
        self.assertEqual((x["row_lo"], x["row_hi"], x["path"], x["max_rows"]), (0, sc.rows, "whole", None))
        self.assertEqual(len(x["chunks"]), 1)
        self.assertEqual(x["chunks"][0][:2], [0, sc.rows])

    def test_few_rows_over_the_budget_is_chunked(self):
        sc = Scenario([(0, 8), (2, 5)])
        m = self.load(SPLIT_ENV)
        self.call(m, sc, budget=4 * sc.keys * 4)
        (x,) = self.splits()
        self.assertEqual((x["tp_split_reason"], x["need_chunk"], x["path"], x["max_rows"]),
                         ("few_rows", True, "chunked", 4))
        self.assertEqual([c[:2] for c in x["chunks"]], [[0, 4], [4, 8], [8, 12], [12, 13]])

    def test_reasons_follow_the_order_of_the_conditions(self):
        sc = Scenario([(0, 8), (2, 5)])
        cases = [
            ({"tp": 1}, "tp1"),
            ({"prefill_cp": True}, "prefill_cp"),
            ({"min_rows_attr": None}, "no_min_rows"),
            ({}, "few_rows"),
        ]
        for kw, reason in cases:
            with self.subTest(reason=reason):
                self.dir = tempfile.mkdtemp()
                m = self.load(SPLIT_ENV, rank=0, tp=kw.pop("tp", TP))
                self.call(m, sc, **kw)
                (x,) = self.splits()
                self.assertEqual((x["tp_split"], x["tp_split_reason"]), (False, reason))


class SelectionTest(SplitTest):
    def test_one_request_batches_are_skipped_by_default_and_do_not_count(self):
        m = self.load(SPLIT_ENV)
        single, pair = Scenario([(0, 40)]), three_requests()
        self.call(m, single)
        self.call(m, pair)
        self.call(m, single)
        self.call(m, pair)
        self.assertEqual([x["call_seq"] for x in self.splits()], [0, 1])

    def test_min_reqs_one_records_single_requests(self):
        m = self.load({**SPLIT_ENV, "SGLANG_HC_DSA_SPLIT_MIN_REQS": "1"})
        self.call(m, Scenario([(0, 40)]))
        self.assertEqual(len(self.splits()), 1)

    def test_call_seq_counts_per_layer(self):
        m = self.load(SPLIT_ENV)
        sc = three_requests()
        for layer in (1, 3, 1, 3, 1):
            self.call(m, sc, layer=layer)
        self.assertEqual([(x["layer"], x["call_seq"]) for x in self.splits()],
                         [(1, 0), (3, 0), (1, 1), (3, 1), (1, 2)])

    def test_cap_writes_one_skipped_line_then_nothing(self):
        m = self.load({**SPLIT_ENV, "SGLANG_HC_DSA_SPLIT_MAX": "2"})
        sc = three_requests()
        for _ in range(5):
            self.call(m, sc)
        self.assertEqual(len(self.splits()), 2)
        skipped = self.lines(kind="split_skipped")
        self.assertEqual([(x["reason"]) for x in skipped], ["max"])
        kinds = [x["kind"] for x in self.lines() if x["kind"].startswith("split")]
        self.assertEqual(kinds, ["split", "split", "split_skipped"])

    def test_a_failing_record_is_one_line_and_the_result_is_unchanged(self):
        sc = three_requests()
        plain = self.call(self.load({}, rank=1), sc)
        m = self.load(SPLIT_ENV, rank=1)
        with mock.patch.object(m.HcSplitRecord, "_header", side_effect=RuntimeError("boom")):
            got = self.call(m, sc)
            self.call(m, sc)
        self.assertEqual(self.splits(1), [])
        skipped = self.lines(1, "split_skipped")
        self.assertEqual(len(skipped), 1)
        self.assertEqual((skipped[0]["reason"], skipped[0]["error"]), ("error", "RuntimeError('boom')"))
        self.assertTrue(torch.equal(got, plain))

    def test_recording_does_not_change_the_result_bits(self):
        sc = three_requests()
        for rank in (0, 2):
            for budget in (1 << 40, 4 * sc.keys * 5):
                off = self.call(self.load({}, rank=rank), sc, budget=budget)
                on = self.call(self.load(SPLIT_ENV, rank=rank), sc, budget=budget)
                self.assertTrue(torch.equal(on.view(torch.int32), off.view(torch.int32)))
        self.assertEqual(len(self.splits(0)), 2)


if __name__ == "__main__":
    unittest.main()
