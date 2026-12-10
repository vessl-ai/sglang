"""GPU-free checks of the INF-1080 VERIFY sk record (SGLANG_HC_VERIFY_SK_DIR).

The real ``hc_verify_sk`` and ``step_span_utils`` modules are imported under
stub parent packages (so ``sglang/__init__`` and torch are not loaded). The real
``_resolve_spec_v2_tokens``, ``build_step_span_name`` and the ``forward_iter``
argument of ``ForwardBatch.init_new`` are taken from their files with ``ast``
and run against fake requests, batches and results.

    python3 -m unittest test/hc/test_inf1080_verify_sk.py
"""

import ast
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest
from typing import List
from unittest import mock

PY = pathlib.Path(__file__).resolve().parents[2] / "python"
SRT = PY / "sglang/srt"
BRP = SRT / "managers/scheduler_components/batch_result_processor.py"
PROFILE_UTILS = SRT / "observability/profile_utils.py"
FORWARD_BATCH_INFO = SRT / "model_executor/forward_batch_info.py"
SCHEDULER = SRT / "managers/scheduler.py"


def _stub_packages():
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.model_executor",
        "sglang.srt.managers",
        "sglang.srt.managers.scheduler_components",
    ):
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [str(PY / name.replace(".", "/"))]
            sys.modules[name] = mod


_stub_packages()
import sglang.srt.model_executor.step_span_utils as ssu  # noqa: E402
import sglang.srt.managers.scheduler_components.hc_verify_sk as hvs  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402


def _function(path, name, cls=None):
    tree = ast.parse(path.read_text())
    body = tree.body
    if cls is not None:
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == cls).body
    node = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == name)
    node.decorator_list = []
    return node


def _exec_function(node, path, glb):
    mod = ast.Module(body=[node], type_ignores=[])
    ast.fix_missing_locations(mod)
    exec(compile(mod, str(path), "exec"), glb)
    return glb[node.name]


# --- fakes -----------------------------------------------------------------


class CpuList(list):
    is_cpu = True

    def tolist(self):
        return list(self)


class FakeKV:
    def __init__(self, committed):
        self.kv_committed_len = committed

    def commit_decode(self, n):
        self.kv_committed_len += n


class FakeReq:
    def __init__(self, committed, finished=False, retracted=False):
        self.kv = FakeKV(committed)
        self.grammar = None
        self.is_retracted = retracted
        self.retraction_count = 1 if retracted else 0
        self._finished = finished
        self.spec_verify_ct = 0
        self.spec_num_correct_drafts = 0

    def finished(self):
        return self._finished

    def update_spec_correct_drafts_histogram(self, n):
        pass

    def retract(self):
        # What Req.reset_for_retract does to the fields read here.
        self.is_retracted = True
        self.retraction_count += 1
        self.kv.kv_committed_len = 0


class FakeBatch:
    def __init__(self, reqs, forward_iter):
        self.reqs = list(reqs)
        self.forward_iter = forward_iter


STRIDE = 4


def _result(accept_lens):
    bs = len(accept_lens)
    return types.SimpleNamespace(
        next_token_ids=CpuList(range(bs * STRIDE)),
        accept_lens=CpuList(accept_lens),
        num_non_draft_tokens_per_req=1,
        block_accept_lens=None,
        cap_lens=None,
        grammar_retained_tokens=None,
    )


class FakeProcessor:
    def __init__(self, recorder):
        self.hc_verify_sk = recorder
        self.metrics_reporter = types.SimpleNamespace(
            snapshot_spec_decode_metrics=lambda batch, result: None
        )
        self.model_worker = types.SimpleNamespace(
            on_verify_complete_cpu=lambda drafts, batch_size: None
        )

    def advance_grammar_fsm(self, result, batch):
        pass


_resolve_node = _function(BRP, "_resolve_spec_v2_tokens", cls="SchedulerBatchResultProcessor")
_resolve = _exec_function(
    _resolve_node,
    BRP,
    {
        "GenerationBatchResult": object,
        "ScheduleBatch": object,
        "List": List,
        "_get_speculative_output_stride": lambda result: STRIDE,
        "_solar_fsm": types.SimpleNamespace(advance_committed=lambda result, batch: None),
    },
)


def resolve(proc, batch, accept_lens, still=None):
    if still is None:
        still = [True] * len(batch.reqs)
    return _resolve(proc, _result(accept_lens), batch, still)


def read_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class RecorderCase(unittest.TestCase):
    rank = 3

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = os.path.join(self.tmp.name, "out")
        ssu.set_detailed_annotations_enabled(True)
        with mock.patch.dict(os.environ, {hvs.VERIFY_SK_DIR_ENV: self.dir}):
            with self.assertLogs(hvs.logger, "INFO") as logs:
                self.rec = hvs.VerifySkRecorder.from_env(self.rank)
        self.applied = logs.output
        self.proc = FakeProcessor(self.rec)

    def tearDown(self):
        self.rec.close()
        ssu.set_detailed_annotations_enabled(False)
        self.tmp.cleanup()

    @property
    def path(self):
        return os.path.join(self.dir, f"verify-sk-rank{self.rank}.jsonl")

    def lines(self):
        self.rec._file.flush()
        return read_lines(self.path)

    def verify_lines(self):
        return [l for l in self.lines() if l["type"] == "verify_sk"]


class TestNormal(RecorderCase):
    def test_sum_before_commit_and_commit_unchanged(self):
        reqs = [FakeReq(100), FakeReq(250), FakeReq(7)]
        accept = [3, 1, 4]
        resolve(self.proc, FakeBatch(reqs, 11), accept)
        (line,) = self.verify_lines()
        self.assertEqual(line["sk"], 357)
        self.assertEqual((line["bs"], line["n_summed"], line["iter"]), (3, 3, 11))
        self.assertIsNone(line["missing"])
        self.assertEqual(set(line), {"type", "rank", "iter", "bs", "sk", "n_summed", "missing", "t"})
        # The commit is the same as without the record.
        self.assertEqual([r.kv.kv_committed_len for r in reqs], [103, 251, 11])

    def test_commit_same_as_without_recorder(self):
        with_rec = [FakeReq(100), FakeReq(250)]
        without = [FakeReq(100), FakeReq(250)]
        for it in (1, 2, 3):
            out_a = resolve(self.proc, FakeBatch(with_rec, it), [2, 3])
            out_b = resolve(FakeProcessor(None), FakeBatch(without, it), [2, 3])
            self.assertEqual(out_a, out_b)
        self.assertEqual(
            [r.kv.kv_committed_len for r in with_rec], [r.kv.kv_committed_len for r in without]
        )

    def test_consecutive_iterations_follow_commits(self):
        reqs = [FakeReq(10), FakeReq(20)]
        resolve(self.proc, FakeBatch(reqs, 1), [2, 3])
        resolve(self.proc, FakeBatch(reqs, 2), [1, 1])
        a, b = self.verify_lines()
        self.assertEqual((a["sk"], b["sk"]), (30, 35))
        self.assertIsNone(b["missing"])

    def test_clock_line_first_and_applied_log(self):
        resolve(self.proc, FakeBatch([FakeReq(5)], 1), [1])
        first = self.lines()[0]
        self.assertEqual(first["type"], "clock")
        self.assertEqual(set(first), {"type", "rank", "t", "perf_counter"})
        self.assertEqual(len(self.applied), 1)
        self.assertIn(
            f"SGLANG_HC_VERIFY_SK_DIR applied: VERIFY sk of rank {self.rank} goes to {self.path}",
            self.applied[0],
        )

    def test_every_line_has_the_file_rank(self):
        reqs = [FakeReq(1), FakeReq(2)]
        for it in range(1, 6):
            resolve(self.proc, FakeBatch(reqs, it), [1, 1])
        self.assertTrue(all(l["rank"] == self.rank for l in self.lines()))


class TestLeftRows(RecorderCase):
    def test_finished_row_is_summed(self):
        # Finished while settling the previous iteration, after this one launched:
        # this VERIFY still ran it, and its length is the one it read.
        reqs = [FakeReq(100), FakeReq(40)]
        resolve(self.proc, FakeBatch(reqs, 1), [2, 2])
        reqs[1]._finished = True
        resolve(self.proc, FakeBatch(reqs, 2), [3, 1], still=[True, False])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["n_summed"], line["missing"]), (102 + 42, 2, None))
        # The finished row is not committed.
        self.assertEqual(reqs[1].kv.kv_committed_len, 42)

    def test_retracted_row_is_missing(self):
        reqs = [FakeReq(100), FakeReq(40)]
        resolve(self.proc, FakeBatch(reqs, 1), [2, 2])
        reqs[1].retract()
        resolve(self.proc, FakeBatch(reqs, 2), [3, 1], still=[True, False])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["n_summed"], line["missing"]), (None, 1, "retracted"))
        self.assertEqual(line["bs"], 2)

    def test_row_left_unfinished_is_missing(self):
        reqs = [FakeReq(100), FakeReq(40)]
        resolve(self.proc, FakeBatch(reqs, 1), [3, 1], still=[True, False])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["missing"]), (None, "left_batch"))

    def test_readmitted_after_retract_is_not_flagged(self):
        req = FakeReq(100)
        resolve(self.proc, FakeBatch([req], 1), [2])
        req.retract()
        resolve(self.proc, FakeBatch([req], 2), [1], still=[False])
        # Re-prefilled: a new length, not retracted any more.
        req.is_retracted = False
        req.kv.kv_committed_len = 500
        resolve(self.proc, FakeBatch([req], 9), [1])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["missing"]), (500, None))


class TestOverlap(RecorderCase):
    def test_overlap_order_reads_the_launched_lengths(self):
        # Overlap: iteration 2 is launched before iteration 1's result is settled.
        # Device lengths of a launch = committed lengths after the previous
        # iteration's accept, which is what the CPU holds when that launch's result
        # is settled.
        reqs = [FakeReq(10), FakeReq(20)]
        accepts = {1: [2, 3], 2: [1, 4], 3: [3, 3]}
        device = {}
        lens = [10, 20]
        for it in (1, 2, 3):
            device[it] = sum(lens)
            lens = [l + a for l, a in zip(lens, accepts[it])]
        for it in (1, 2, 3):
            resolve(self.proc, FakeBatch(reqs, it), accepts[it])
        self.assertEqual([l["sk"] for l in self.verify_lines()], [device[1], device[2], device[3]])

    def test_later_iteration_already_settled_is_missing(self):
        reqs = [FakeReq(10), FakeReq(20)]
        resolve(self.proc, FakeBatch(reqs, 5), [1, 1])
        # A result of an earlier iteration settled after iteration 5's.
        resolve(self.proc, FakeBatch(reqs, 4), [1, 1])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["missing"]), (None, "overlap_advanced"))

    def test_length_changed_outside_a_commit_is_missing(self):
        reqs = [FakeReq(10), FakeReq(20)]
        resolve(self.proc, FakeBatch(reqs, 1), [1, 1])
        reqs[0].kv.kv_committed_len -= 3  # e.g. a session truncation
        resolve(self.proc, FakeBatch(reqs, 2), [1, 1])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["n_summed"], line["missing"]), (None, 1, "changed"))

    def test_stamps_of_an_earlier_window_are_ignored(self):
        reqs = [FakeReq(10)]
        resolve(self.proc, FakeBatch(reqs, 1), [1])
        ssu.set_detailed_annotations_enabled(False)
        for it in (2, 3):
            resolve(self.proc, FakeBatch(reqs, it), [2])
        ssu.set_detailed_annotations_enabled(True)
        resolve(self.proc, FakeBatch(reqs, 4), [1])
        line = self.verify_lines()[-1]
        self.assertEqual((line["iter"], line["sk"], line["missing"]), (4, 15, None))

    def test_bs_mismatch(self):
        reqs = [FakeReq(10), FakeReq(20)]
        rec = self.rec
        self.assertTrue(rec.before_commit(FakeBatch(reqs, 1), [True, True], 3))
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["missing"], line["bs"]), (None, "bs_mismatch", 2))

    def test_no_iter(self):
        resolve(self.proc, FakeBatch([FakeReq(10)], None), [1])
        line = self.verify_lines()[-1]
        self.assertEqual((line["sk"], line["missing"]), (None, "no_iter"))


class TestOff(unittest.TestCase):
    def test_env_unset_makes_no_recorder(self):
        env = {k: v for k, v in os.environ.items() if k != hvs.VERIFY_SK_DIR_ENV}
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertIsNone(hvs.VerifySkRecorder.from_env(0))

    def test_annotations_off_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "out")
            ssu.set_detailed_annotations_enabled(False)
            with mock.patch.dict(os.environ, {hvs.VERIFY_SK_DIR_ENV: d}):
                rec = hvs.VerifySkRecorder.from_env(0)
            reqs = [FakeReq(10)]
            with mock.patch.object(rec, "after_commit") as after, mock.patch.object(
                rec, "_write"
            ) as write:
                resolve(FakeProcessor(rec), FakeBatch(reqs, 1), [2])
            write.assert_not_called()
            after.assert_not_called()
            self.assertFalse(os.path.exists(d))
            self.assertEqual(reqs[0].kv.kv_committed_len, 12)
            rec.close()

    def test_no_recorder_leaves_resolution_unchanged(self):
        reqs = [FakeReq(10), FakeReq(20)]
        out = resolve(FakeProcessor(None), FakeBatch(reqs, 1), [2, 3])
        self.assertEqual(out, [[0, 1], [4, 5, 6]])
        self.assertEqual([r.kv.kv_committed_len for r in reqs], [12, 23])

    def test_processor_and_scheduler_wiring(self):
        brp = BRP.read_text()
        self.assertIn("hc_verify_sk: Optional[VerifySkRecorder] = None", brp)
        sched = SCHEDULER.read_text()
        self.assertIn(
            "hc_verify_sk=VerifySkRecorder.from_env(get_parallel().tp_rank)", sched
        )


# --- span name and ForwardBatch.forward_iter ---------------------------------

_span_node = _function(PROFILE_UTILS, "build_step_span_name")
build_step_span_name = _exec_function(
    _span_node,
    PROFILE_UTILS,
    {
        "ForwardBatch": object,
        "ForwardMode": ForwardMode,
        "build_detailed_annotation_suffix": ssu.build_detailed_annotation_suffix,
        "detailed_annotations_enabled": ssu.detailed_annotations_enabled,
    },
)


def _init_new_forward_iter_expr():
    node = _function(FORWARD_BATCH_INFO, "init_new", cls="ForwardBatch")
    for call in ast.walk(node):
        if isinstance(call, ast.Call) and getattr(call.func, "id", None) == "cls":
            for kw in call.keywords:
                if kw.arg == "forward_iter":
                    return ast.Expression(kw.value)
    raise AssertionError("init_new's cls(...) has no forward_iter argument")


def _verify_fb(seq_lens, forward_iter, seq_lens_cpu=None):
    return types.SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=len(seq_lens),
        seq_lens_cpu=seq_lens_cpu,
        spec_info=types.SimpleNamespace(num_tokens_per_req=STRIDE),
        forward_iter=forward_iter,
    )


class TestSpanAndForwardBatch(unittest.TestCase):
    def tearDown(self):
        ssu.set_detailed_annotations_enabled(False)

    def test_forward_batch_has_the_field(self):
        tree = ast.parse(FORWARD_BATCH_INFO.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ForwardBatch")
        field = next(
            n for n in cls.body
            if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", None) == "forward_iter"
        )
        self.assertIsNone(ast.literal_eval(field.value))

    def test_init_new_copies_forward_iter(self):
        expr = compile(_init_new_forward_iter_expr(), "init_new", "eval")
        self.assertEqual(eval(expr, {}, {"batch": types.SimpleNamespace(forward_iter=42)}), 42)
        self.assertIsNone(eval(expr, {}, {"batch": types.SimpleNamespace()}))

    def test_span_name_appends_iter_when_detailed(self):
        fb = _verify_fb([1, 2], 17)
        base = build_step_span_name(fb, False, forward_id=9)
        self.assertEqual(base, "step[VERIFY bs=2]")
        named = build_step_span_name(fb, True, forward_id=9)
        self.assertEqual(named, "step[VERIFY bs=2 forward_id=9 iter=17]")
        # Off: the same name as before the patch, with or without forward_iter.
        fb_none = _verify_fb([1, 2], None)
        self.assertEqual(build_step_span_name(fb_none, True, forward_id=9), "step[VERIFY bs=2 forward_id=9]")

    def test_span_iter_and_record_iter_match_and_g_sk_equals_sk(self):
        # A backend with CPU seq_lens (needs_cpu_seq_lens=True) annotates g_sk;
        # with seq_lens taken as the committed lengths before the commit, the
        # record's sk is the same number. This checks the arithmetic and the iter
        # binding only; that the device seq_lens equal those lengths is unverified.
        with tempfile.TemporaryDirectory() as tmp:
            ssu.set_detailed_annotations_enabled(True)
            with mock.patch.dict(os.environ, {hvs.VERIFY_SK_DIR_ENV: tmp}):
                rec = hvs.VerifySkRecorder.from_env(0)
            reqs = [FakeReq(100), FakeReq(333), FakeReq(64)]
            lens = [r.kv.kv_committed_len for r in reqs]
            fb = _verify_fb(lens, 23, seq_lens_cpu=CpuList(lens))
            name = build_step_span_name(fb, forward_id=1)
            resolve(FakeProcessor(rec), FakeBatch(reqs, 23), [1, 2, 3])
            rec._file.flush()
            line = [l for l in read_lines(rec.path) if l["type"] == "verify_sk"][-1]
            fields = dict(f.split("=") for f in name[len("step[VERIFY ") : -1].split())
            self.assertEqual(int(fields["iter"]), line["iter"])
            self.assertEqual(int(fields["g_sk"]), line["sk"])
            # stepprof.py's parse of the name still finds every field.
            import re

            step = re.compile(r"^step\[(\S+)(.*)\]$").match(name)
            parsed = dict(re.findall(r"(\w+)=(-?\d+)", step.group(2)))
            self.assertEqual(parsed["g_sk"], fields["g_sk"])
            self.assertEqual(parsed["forward_id"], "1")
            rec.close()


if __name__ == "__main__":
    unittest.main()
