"""GPU-free checks of the INF-958 row record (SGLANG_HC_TOPK_ROW_MIN_LEN).

Runs the real Indexer._get_topk_ragged (cut out of dsa_indexer.py) and the
instrumentation block on CPU tensors, with the kernels and the indexer's other
methods replaced by stand-ins, and reads the rank file back.

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf958_topk_row.py
"""

import __future__
import ast
import base64
import contextlib
import hashlib
import json
import os
import tempfile
import textwrap
import types
import unittest
from unittest import mock

import torch

from test_inf958_topk_compare import SRC, TOPK, Method, load_block

FAKE_DEVICE = types.SimpleNamespace(index=0)


class Q:
    """Stands in for q_fp8: a CPU tensor that reports an indexed device."""

    def __init__(self, t):
        self.t, self.shape, self.device = t, t.shape, FAKE_DEVICE

    def __getitem__(self, i):
        return self.t[i]


class TorchShim:
    """torch, except that tensor factories ignore the fake device."""

    def __getattr__(self, name):
        attr = getattr(torch, name)
        if name in ("empty", "full", "ones", "zeros", "tensor", "arange"):
            return lambda *a, device=None, **k: attr(*a, **k)
        return attr


class DSAIndexerMetadata:
    pass


def read_function():
    text = SRC.read_text()
    tree = ast.parse(text)
    indexer = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Indexer")
    fn = next(n for n in indexer.body if isinstance(n, ast.FunctionDef) and n.name == "_get_topk_ragged")
    src = textwrap.dedent("\n".join(text.splitlines()[fn.lineno - 1: fn.end_lineno]))
    return compile(src, str(SRC), "exec", flags=__future__.annotations.compiler_flag)


FUNCTION = read_function()


def fake_logits_fn():
    pass


class Scenario:
    """Requests (prefix, extend) laid out as the indexer sees them: one K buffer of
    every request's keys, rows in request order, row r of a request keyed to
    [ks, ks + prefix + r + 1)."""

    def __init__(self, requests, seed=0, offsets=True):
        g = torch.Generator().manual_seed(seed)
        self.requests = requests
        self.rows = sum(e for _, e in requests)
        self.keys = sum(p + e for p, e in requests)
        ks, lens = [], []
        start = 0
        for pre, ext in requests:
            for j in range(ext):
                ks.append(start)
                lens.append(pre + j + 1)
            start += pre + ext
        self.ks = torch.tensor(ks, dtype=torch.int32)
        self.lens = torch.tensor(lens, dtype=torch.int32)
        self.ke = self.ks + self.lens
        self.full = torch.randn(self.rows, self.keys, generator=g) * 3
        self.input_ids = torch.randint(0, 1000, (self.rows,), generator=g)
        self.offsets = self.ks.clone() if offsets else None
        self.rids = [f"req{i}" for i in range(len(requests))]

    def forward_batch(self, input_ids=True):
        return types.SimpleNamespace(
            forward_mode=types.SimpleNamespace(is_extend_without_speculative=lambda: True),
            seq_lens_cpu=torch.tensor([p + e for p, e in self.requests]),
            extend_seq_lens_cpu=[e for _, e in self.requests],
            extend_prefix_lens_cpu=[p for p, _ in self.requests],
            rids=self.rids,
            input_ids=self.input_ids if input_ids else None,
        )

    def expected_topk(self):
        """What the real selection returns for every row: positions in the row's window."""
        out = torch.full((self.rows, TOPK), -1, dtype=torch.int32)
        for r in range(self.rows):
            n = min(TOPK, int(self.lens[r]))
            window = self.full[r, int(self.ks[r]): int(self.ks[r] + self.lens[r])]
            window = self.mask(window, r)
            out[r, :n] = window.topk(n).indices.int()
        return out

    def mask(self, window, r):
        window = window.clone()
        window[0] = float("inf")  # the indexer's init token
        window[-1] = float("inf")  # its local token
        return window


class RowTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.seen = []  # the logits each topk_transform call received, before it ran

    def run_indexer(self, sc, env=None, layer=1, rank=0, tp_split=None, chunk_rows=None, lite=False,
                    forward_batch=None, gathered=None, recorder=None, break_global=None,
                    unfused=False):
        env = {"SGLANG_HC_TOPK_COMPARE_DIR": self.dir, **(env or {})}
        m = recorder or load_block(env, logits_fn=fake_logits_fn)
        rec = m._HC_TOPK_COMPARE
        rec._rank_info = lambda: {
            "global_rank": rank, "world_size": 8, "tp_rank": rank, "tp_size": 8,
            "attn_tp_rank": rank, "attn_tp_size": 8, "dcp_rank": rank, "dcp_size": 8,
            "pid": 7000 + rank, "rank_errors": {}}
        if not rec.dsa_layers:
            for lay in (1, 3, 5):
                rec.register_layer(lay)

        offsets = sc.offsets
        attn = types.SimpleNamespace(topk_indices_offset=offsets)
        md = DSAIndexerMetadata()
        seen = self.seen

        def topk_transform(logits, topk, ks=None, cu_seqlens_q=None, ke_offset=None,
                           batch_idx_list=None, topk_indices_offset_override=None):
            lengths = ke_offset if ke_offset is not None else md.get_seqlens_expanded()
            off = topk_indices_offset_override if topk_indices_offset_override is not None else attn.topk_indices_offset
            seen.append((logits.clone(), ks.clone(), lengths.clone()))
            out = torch.full((logits.shape[0], topk), -1, dtype=torch.int32)
            for r in range(logits.shape[0]):
                k0, n = int(ks[r]), int(lengths[r])
                pick = logits[r, k0: k0 + n].topk(min(topk, n)).indices.int()
                out[r, : len(pick)] = pick + (0 if off is None or unfused else int(off[r]))
                logits[r, max(0, k0 - 3): k0] = -float("inf")  # the v2 kernel's in-place write
            return out

        md.topk_transform_method = Method.RAGGED if offsets is not None else Method.PAGED
        md.attn_metadata = attn
        md.force_unfused_topk = unfused
        md.topk_backend = types.SimpleNamespace(value="sgl-kernel")
        md.packed_extend_topk = False
        md.dcp_size = 1
        md.get_logical_page_table = lambda: torch.zeros(len(sc.requests), 1)
        md.get_indexer_kvcache_range = lambda: (sc.ks, sc.ke)
        md.get_indexer_kvcache_start_cpu = lambda: None
        md.get_indexer_seq_len_cpu = lambda: torch.tensor([p + e for p, e in sc.requests])
        md.get_indexer_seq_len = lambda: torch.tensor([p + e for p, e in sc.requests])
        md.get_seqlens_expanded = lambda: sc.lens
        md.get_token_to_batch_idx = lambda: torch.zeros(sc.rows, dtype=torch.int32)
        md.topk_transform = topk_transform

        def mask_init_and_local(logits, lengths, row_starts=None):
            for r in range(logits.shape[0]):
                logits[r, int(row_starts[r])] = float("inf")
                logits[r, int(row_starts[r]) + int(lengths[r]) - 1] = float("inf")
            return logits

        def mqa_logits(q, kv, w, ks, ke):
            return sc.full[q[:, 0, 0].long()].clone()

        indexer = types.SimpleNamespace(
            fp4_index_k=False, use_prefill_lite_topk=lite, index_topk=TOPK,
            _MQA_LOGITS_BYTES_PER_ELEM=4,
            _mqa_logits=mqa_logits,
            _mask_init_and_local_tokens=mask_init_and_local,
            _with_real_sm_count=contextlib.nullcontext,
            _get_mqa_logits_budget_bytes=lambda device_index: 0,
            _indexer_tp_split=lambda forward_batch, q_offset: tp_split,
            _prefill_lite_topk=lambda *a, **k: None,
        )
        pool = types.SimpleNamespace(
            index_page_size=64,
            get_index_k_scale_buffer=lambda *a: (
                torch.zeros(sc.keys, 128, dtype=torch.uint8), torch.zeros(sc.keys, 4, dtype=torch.uint8)),
        )
        ns = dict(vars(m))
        ns.update(
            torch=TorchShim(), TYPE_CHECKING=False, DSATokenToKVPool=None, ForwardBatch=None,
            BaseIndexerMetadata=DSAIndexerMetadata, DSAIndexerMetadata=DSAIndexerMetadata,
            _is_hip=False, _is_xpu=False, _is_gfx95_supported=False, _is_fp8_fnuz=False,
            _use_aiter_gfx95=False, _use_aiter_preshuffle=False,
            get_token_to_kv_pool=lambda: pool, dsa_shards_index_k=lambda: False,
            mqa_logits_should_chunk=lambda **k: (
                (True, chunk_rows * k["num_cols"] * 4) if chunk_rows else (False, 0)),
            resolve_fp8_mqa_logits_fn=lambda: fake_logits_fn,
        )
        exec(FUNCTION, ns)
        weights = torch.ones(sc.rows, 4, 1)
        q = torch.zeros(sc.rows, 4, 128)
        q[:, 0, 0] = torch.arange(sc.rows)
        topk_result = torch.full((sc.rows, TOPK), -1, dtype=torch.int32)
        if gathered is not None:
            tp_split.group.all_gatherv = lambda dst, sizes, output: output.copy_(gathered)
        patch = {} if break_global is None else {break_global: None}
        with mock.patch.dict(rec.row_targets.__globals__, patch), mock.patch.dict(os.environ, env):
            ns["_get_topk_ragged"](indexer, forward_batch or sc.forward_batch(), layer, Q(q), weights,
                                   md, topk_result)
        return m, topk_result

    def lines(self, rank=0, kind=None):
        path = os.path.join(self.dir, f"rank{rank}-pid{7000 + rank}.jsonl")
        if not os.path.exists(path):
            return []
        with open(path) as f:
            lines = [json.loads(x) for x in f]
        return [x for x in lines if kind is None or x["kind"] == kind]

    @staticmethod
    def scores(line):
        return torch.frombuffer(bytearray(base64.b64decode(line["scores_b64"])), dtype=torch.float32)


ROW_ENV = {"SGLANG_HC_TOPK_ROW_MIN_LEN": "64"}


class UnsplitTest(RowTest):
    def test_one_request(self):
        sc = Scenario([(0, 64)])
        _, result = self.run_indexer(sc, ROW_ENV)
        rows = self.lines(kind="row")
        self.assertEqual(len(rows), 1)
        x = rows[0]
        self.assertEqual((x["layer"], x["rid"], x["row"], x["qpos"], x["seq_len"], x["owner"]),
                         (1, "req0", 63, 63, 64, True))
        self.assertEqual((x["extend_prefix_len"], x["extend_len"], x["forward_seq"]), (0, 64, 1))
        self.assertEqual(x["input_sha256"], hashlib.sha256(sc.input_ids.numpy().tobytes()).hexdigest())
        self.assertEqual((x["split"], x["row_lo"], x["row_hi"], x["need_chunk"]), (False, 0, 64, False))
        self.assertEqual((x["chunk_start"], x["chunk_end"]), (0, 64))
        self.assertEqual((x["valid_lo"], x["valid_hi"], x["keys"]), (0, 64, 64))
        # The bits the selection saw: after masking, before its own in-place writes.
        seen = self.seen[0][0][63, 0:64]
        got = self.scores(x)
        self.assertTrue(torch.equal(got.view(torch.int32), seen.view(torch.int32)))
        self.assertEqual(x["scores_dtype"], "float32")
        self.assertEqual(x["scores_sha256"], hashlib.sha256(got.numpy().tobytes()).hexdigest())
        self.assertEqual(got[0].item(), float("inf"))  # masking came first
        want = sc.expected_topk()[63]
        self.assertEqual(x["out_raw"], (want + 0).tolist())  # offsets == ks == 0 for one request
        self.assertEqual(x["out_logical"], want.tolist())
        self.assertIsNone(x["out_gathered"])
        self.assertEqual(x["method"], "RAGGED")
        self.assertEqual(x["logits_fn"], {"module": __name__ if __name__ != "__main__" else "__main__",
                                          "qualname": "fake_logits_fn"})
        self.assertEqual(x["topk_cfg"]["topk_v2_mode"], 2)
        self.assertEqual(x["topk_cfg"]["topk_backend"], "sgl-kernel")
        self.assertIn("SGLANG_HC_TOPK_ROW_MIN_LEN", x["topk_env"])
        self.assertTrue(torch.equal(result, sc.expected_topk()))  # the result is the plain selection
        self.assertEqual(self.lines(kind="meta")[0]["row_min_len"], 64)
        self.assertEqual(self.lines(kind="meta")[0]["row_layers"], [1])
        self.assertEqual(self.lines(kind="meta")[0]["row_max"], 16)

    def test_two_requests_two_rows_with_offsets(self):
        sc = Scenario([(0, 40), (10, 30)])  # second request: qpos 39 + ... = seq_len 40
        self.run_indexer(sc, {"SGLANG_HC_TOPK_ROW_MIN_LEN": "40", "SGLANG_HC_TOPK_ROW_LAYERS": "3"}, layer=3)
        rows = self.lines(kind="row")
        self.assertEqual([(x["rid"], x["row"], x["qpos"], x["seq_len"]) for x in rows],
                         [("req0", 39, 39, 40), ("req1", 69, 39, 40)])
        second = rows[1]
        self.assertEqual((second["valid_lo"], second["valid_hi"]), (40, 80))
        ids = sc.input_ids[40:70]
        self.assertEqual(second["input_sha256"], hashlib.sha256(ids.numpy().tobytes()).hexdigest())
        want = sc.expected_topk()[69]
        self.assertEqual(second["out_logical"], want.tolist())
        self.assertEqual(second["out_raw"], (want + 40).tolist())

    def test_chunked_without_split_records_the_chunk(self):
        sc = Scenario([(0, 64)])
        self.run_indexer(sc, ROW_ENV, chunk_rows=10)
        x = self.lines(kind="row")[0]
        # A chunked call is split (chunks of its own) though this rank holds every row.
        self.assertEqual((x["split"], x["need_chunk"], x["chunk_start"], x["chunk_end"]), (True, True, 60, 64))
        self.assertEqual((x["row_lo"], x["row_hi"]), (0, 64))
        self.assertEqual(x["out_gathered"], sc.expected_topk()[63].tolist())
        got = self.scores(x)
        self.assertTrue(torch.equal(got.view(torch.int32), self.seen[-1][0][3, 0:64].view(torch.int32)))
        self.assertEqual(x["out_logical"], sc.expected_topk()[63].tolist())

    def test_paged_has_no_logical_positions(self):
        sc = Scenario([(0, 64)], offsets=False)
        self.run_indexer(sc, ROW_ENV)
        x = self.lines(kind="row")[0]
        self.assertEqual((x["method"], x["out_logical"], x["out_logical_reason"]), ("PAGED", None, "paged"))
        self.assertEqual(x["out_raw"], sc.expected_topk()[63].tolist())


class UnfusedTest(RowTest):
    def test_unfused_selection_is_already_in_window_positions(self):
        sc = Scenario([(0, 40), (10, 30)])
        self.run_indexer(sc, {"SGLANG_HC_TOPK_ROW_MIN_LEN": "40"}, unfused=True)
        second = self.lines(kind="row")[1]
        want = sc.expected_topk()[69].tolist()
        self.assertEqual((second["out_raw"], second["out_logical"], second["out_logical_reason"]),
                         (want, want, "unfused"))


class BadEnvTest(RowTest):
    def test_bad_layer_list_records_nothing_and_raises_nothing(self):
        sc = Scenario([(0, 64)])
        self.run_indexer(sc, {**ROW_ENV, "SGLANG_HC_TOPK_ROW_LAYERS": "one"})
        self.assertEqual(self.lines(kind="row") + self.lines(kind="row_skipped"), [])

    def test_bad_min_len_is_off(self):
        m = load_block({"SGLANG_HC_TOPK_COMPARE_DIR": self.dir, "SGLANG_HC_TOPK_ROW_MIN_LEN": "x"})
        self.assertIsNone(m._HC_TOPK_COMPARE.row_min_len)


class SplitTest(RowTest):
    BOUNDS = [(0, 6), (6, 11), (11, 16)]

    def run_ranks(self, chunk_rows=None):
        sc = Scenario([(0, 16)])
        full = sc.expected_topk()
        recs = []
        for rank, (lo, hi) in enumerate(self.BOUNDS):
            split = types.SimpleNamespace(row_lo=lo, row_hi=hi, group=types.SimpleNamespace(),
                                          rows_per_rank=[6, 5, 5])
            self.run_indexer(sc, {"SGLANG_HC_TOPK_ROW_MIN_LEN": "16"}, rank=rank, tp_split=split,
                             chunk_rows=chunk_rows, gathered=full)
        return sc, full

    def test_only_the_owner_has_scores(self):
        sc, full = self.run_ranks()
        by_rank = [self.lines(rank=r, kind="row")[0] for r in range(3)]
        self.assertEqual([x["owner"] for x in by_rank], [False, False, True])
        for x in by_rank[:2]:
            for key in ("scores_b64", "scores_sha256", "scores_dtype", "valid_lo", "valid_hi", "keys",
                        "out_raw", "out_logical", "chunk_start", "chunk_end"):
                self.assertIsNone(x[key], key)
        owner = by_rank[2]
        self.assertEqual((owner["split"], owner["row_lo"], owner["row_hi"]), (True, 11, 16))
        self.assertEqual((owner["chunk_start"], owner["chunk_end"], owner["need_chunk"]), (11, 16, False))
        self.assertEqual(owner["out_logical"], full[15].tolist())
        self.assertEqual({tuple(x["out_gathered"]) for x in by_rank}, {tuple(full[15].tolist())})
        last_seen = self.seen[-1][0]
        self.assertTrue(torch.equal(self.scores(owner).view(torch.int32), last_seen[4, 0:16].view(torch.int32)))

    def test_chunk_holding_the_target_row(self):
        self.run_ranks(chunk_rows=2)  # rows [11, 16) in chunks [11,13) [13,15) [15,16)
        owner = self.lines(rank=2, kind="row")[0]
        self.assertEqual((owner["chunk_start"], owner["chunk_end"], owner["need_chunk"]), (15, 16, True))
        self.assertEqual(self.lines(rank=0, kind="row")[0]["need_chunk"], True)


class SelectionTest(RowTest):
    def test_short_request_and_other_layer_record_nothing(self):
        sc = Scenario([(0, 32)])
        self.run_indexer(sc, ROW_ENV)  # seq_len 32 < 64
        self.run_indexer(Scenario([(0, 64)]), ROW_ENV, layer=3)  # layer 3 is not the first
        self.assertEqual(self.lines(kind="row") + self.lines(kind="row_skipped"), [])

    def test_lite_call_is_skipped(self):
        sc = Scenario([(0, 64)])
        _, result = self.run_indexer(sc, {**ROW_ENV, "SGLANG_HC_TOPK_COMPARE_LAYERS": "5"}, lite=True)
        self.assertEqual(self.lines(kind="row"), [])
        skipped = self.lines(kind="row_skipped")
        self.assertEqual([(x["reason"], x["rid"], x["row"], x["layer"]) for x in skipped],
                         [("lite", "req0", 63, 1)])

    def test_cap_then_silence(self):
        sc = Scenario([(0, 64), (0, 64)])
        env = {**ROW_ENV, "SGLANG_HC_TOPK_ROW_MAX": "1"}
        m, _ = self.run_indexer(sc, env)
        self.run_indexer(sc, env, recorder=m)
        self.assertEqual(len(self.lines(kind="row")), 1)
        skipped = self.lines(kind="row_skipped")
        self.assertEqual([x["reason"] for x in skipped], ["max"])

    def test_failure_is_one_line_and_the_forward_survives(self):
        sc = Scenario([(0, 64)])
        m, result = self.run_indexer(sc, ROW_ENV, forward_batch=sc.forward_batch(input_ids=False))
        self.assertTrue(torch.equal(result, sc.expected_topk()))
        skipped = self.lines(kind="row_skipped")
        self.assertEqual([x["reason"] for x in skipped], ["error"])
        self.assertIn("TypeError", skipped[0]["error"])
        self.run_indexer(sc, ROW_ENV, recorder=m)  # nothing more is recorded
        self.assertEqual(self.lines(kind="row") + self.lines(kind="row_skipped"), skipped)

    def test_failure_after_the_selection(self):
        sc = Scenario([(0, 64)])
        # Writing the line fails once the selection has run: the result is still the selection.
        _, result = self.run_indexer(sc, ROW_ENV, break_global="base64")
        self.assertEqual(self.lines(kind="row"), [])
        self.assertEqual([x["reason"] for x in self.lines(kind="row_skipped")], ["error"])
        self.assertTrue(torch.equal(result, sc.expected_topk()))

    def test_unset_writes_no_row_lines(self):
        sc = Scenario([(0, 64)])
        _, result = self.run_indexer(sc, layer=5)  # the last DSA layer flushes the forward line
        self.assertEqual([x["kind"] for x in self.lines()], ["meta", "forward"])
        meta = self.lines(kind="meta")[0]
        self.assertEqual((meta["row_min_len"], meta["row_layers"], meta["row_max"]), (None, None, None))
        self.assertTrue(torch.equal(result, sc.expected_topk()))


if __name__ == "__main__":
    unittest.main()
