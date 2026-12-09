"""GPU-free checks of the INF-1093 prealloc lookahead (SGLANG_HC_PREALLOC_LOOKAHEAD),
carried onto MiniMax-M3.1-Flash's move_preallocated for INF-947 (from 0a22e32181a5,
with the fakes MiniMax's loop reads: corrector_context, _reset_window_floors, the
queue's own request_retirer and kv_manager's deferred release).

The real ``move_preallocated`` and the ``_hc_lookahead_*`` methods are taken from
decode.py with ``ast`` and run against fake pools and requests; the recorder
module is loaded on its own.

    python3 test/hc/test_inf1093_prealloc_lookahead.py
"""

import __future__
import ast
import importlib.util
import json
import logging
import os
import pathlib
import tempfile
import types
import unittest
from unittest import mock

PY = pathlib.Path(__file__).resolve().parents[2] / "python"
DECODE = PY / "sglang/srt/disaggregation/decode.py"
DIAG = PY / "sglang/srt/disaggregation/hc_prealloc_diag.py"

spec = importlib.util.spec_from_file_location("hc_prealloc_diag", DIAG)
diagmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagmod)

METHODS = (
    "move_preallocated",
    "_hc_lookahead_candidates",
    "_hc_lookahead_verdict",
    "_hc_lookahead_mamba",
)


def _load_methods():
    tree = ast.parse(DECODE.read_text())
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DecodePreallocQueue"
    )
    fns = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in METHODS]
    assert sorted(f.name for f in fns) == sorted(METHODS)
    return compile(
        ast.Module(body=fns, type_ignores=[]), str(DECODE), "exec",
        flags=__future__.annotations.compiler_flag, dont_inherit=True,
    )


CODE = _load_methods()


# -- fakes ---------------------------------------------------------------------


class Forbidden(AssertionError):
    pass


class FINISH_ABORT:
    pass


class KVDemand:
    def __init__(self, full_tokens=0, window_tokens=None, state_slots=0, request_rows=0):
        self.full_tokens = full_tokens
        self.window_tokens = dict(window_tokens or {})
        self.state_slots = state_slots
        self.request_rows = request_rows

    def completed(self, names):
        return KVDemand(
            self.full_tokens, {n: self.window_tokens.get(n, 0) for n in names},
            self.state_slots, self.request_rows,
        )


class MambaSlotAllocator:
    def __init__(self, free):
        self.free = free

    def schedulable_available_size(self):
        return self.free


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Req:
    def __init__(self, rid, fill_len=100, need=100, lora_id=None):
        self.rid = rid
        self.fill_len = fill_len
        self.need = need  # full_required_for_admission
        self.finished_reason = None
        self.return_logprob = False
        self.sampling_params = Obj(max_new_tokens=10)
        self.kv = Obj(protect_prefix=lambda n: None, req_pool_idx=None, holds_mamba=False)
        self.lora_id = lora_id
        self.priority = 0
        self.lock = None


class DReq:
    def __init__(self, rid, ready=True, **kw):
        self.req = Req(rid, **kw)
        self.waiting_for_input = ready
        self.is_rebootstrap = False
        self.kv_receiver = Obj(clear=lambda: None, supports_host_destination=True)
        self.prefix_match = None


class Queue:
    def __init__(self):
        self.items_ = []

    def items(self):
        return list(self.items_)

    def __bool__(self):
        return bool(self.items_)

    def reorder(self, q):
        self.items_ = list(q)


class Env:
    """One decode prealloc queue. ``calls`` logs every call that changes pools or
    the cache; those calls raise while a lookahead runs."""

    def __init__(self, recorder):
        self.queue = Queue()
        self.budget = 1000  # full_allocatable_tokens
        self.metadata_free = 10
        self.req_free = 10
        self.mamba_ok = True
        self.lora_blocked = set()
        self.host_threshold = 1.0
        self.radix = False
        self.calls = []
        self.violations = []  # pool-changing calls made inside a lookahead
        self.in_lookahead = False
        self.retired = []
        self.corrector = None
        self.deferred_release = False
        self.fake = set()  # rids of fake transfers
        env = self

        def changes(name, result=None):
            def call(*a, **kw):
                if env.in_lookahead:
                    env.violations.append(name)
                    raise Forbidden(name)
                env.calls.append(name)
                return result() if callable(result) else result
            return call

        self.free_group = None
        self.alloc = Obj(
            page_size=64,
            state=None,
            stage_capacity=None,
            mamba_allocator=Obj(free_group=None),
            window_pool_names=lambda: (),
            usage=lambda: {"full": (1000, 500)},
            page_demands=lambda d: {"full": -(-d.full_tokens // 64)},
            units_fit=changes("units_fit", True),
            ensure_capacity=changes("ensure_capacity", True),
            _settle_state_free_group=changes("_settle_state_free_group"),
            take=changes("take"),
        )
        self.tree = Obj(
            unlock=changes("unlock"),
            lock=changes("lock"),
            evict_for_alloc=changes("evict_for_alloc"),
            supports_mamba=lambda: False,
            request_mamba_only=False,
            token_to_kv_pool_allocator=self.alloc,
        )

        def ensure_mamba(pool, state, reqs, tree):
            if env.in_lookahead:
                env.violations.append("ensure_mamba_capacity")
                raise Forbidden("ensure_mamba_capacity")
            env.calls.append("ensure_mamba_capacity")
            if not env.mamba_ok:
                tree.evict_for_alloc(None)
            return env.mamba_ok

        def fits(demand, **kw):
            if not env.in_lookahead:  # a read: the lookahead may ask it
                env.calls.append("fits")
            return demand.full_tokens <= kw["full_allocatable_tokens"]

        self.self_ = Obj(
            pp_size=1,
            queue=self.queue,
            hc_prealloc_diag=recorder,
            draft_kv_ring=None,
            # MiniMax's move_preallocated (INF-947 base 3f10aa31d7): fake
            # transfers reset their window floors when a corrector runs, failed
            # requests leave through the queue's own retirer, and deferred KV
            # release clears their abort state.
            corrector_context=env.corrector,
            _reset_window_floors=changes("_reset_window_floors"),
            request_retirer=Obj(release=lambda req, checkpoint: env.retired.append(req.rid)),
            kv_manager=Obj(
                enable_deferred_decode_kv_release=env.deferred_release,
                clear_deferred_abort_state=changes("clear_deferred_abort_state"),
            ),
            _defer_publish=False,
            transfer_queue=Obj(queue=[]),
            tree_cache=self.tree,
            token_to_kv_pool_allocator=self.alloc,
            req_to_metadata_buffer_idx_allocator=Obj(
                available_size=lambda: env.metadata_free
            ),
            req_to_token_pool=Obj(
                available_size=lambda: env.req_free,
                holds_state_slots=False,
                binds_row_units=False,
            ),
            scheduler=Obj(
                running_batch=Obj(reqs=[]),
                running_mbs=[],
                waiting_queue=[],
                enable_priority_scheduling=False,
                enable_lora=False,
                lora_drainer=None,
                enable_hisparse=False,
                enable_decode_hicache=False,
                output_streamer=Obj(stream_output=lambda reqs, lp: None),
                request_retirer=Obj(release=lambda req, checkpoint: env.retired.append(req.rid)),
                pool_stats_observer=Obj(
                    get_pool_stats=lambda: Obj(full_token_usage=0.99),
                    storage=Obj(usage=lambda: ()),
                ),
                can_schedule_lora_req=lambda req, loras: req.rid not in env.lora_blocked,
            ),
            _resolve_pending_reqs=lambda: None,
            _update_handshake_waiters=lambda *a: None,
            _uses_swa_tail_prealloc=lambda: False,
            _uses_swa_reservation=lambda: False,
            _running_window_retractable_tokens=lambda: {},
            _allocatable_token_budgets=lambda **kw: env.budget,
            _hicache_pending_restore_tokens=lambda: 0,
            _required_alloc_tokens=lambda fill_len, prefix_len: fill_len - prefix_len,
            _required_admission_tokens=lambda req, alloc, prefix, retract: req.need,
            _pending_state_slots=lambda req: 0,
            _prealloc_demand=lambda req, full, **kw: KVDemand(full, kw.get("window_tokens")),
            _prealloc_reservation_fits=fits,
            _reclaim_prealloc_capacity=changes("_reclaim_prealloc_capacity"),
            _match_prefix_and_lock=changes("_match_prefix_and_lock"),
            _pre_alloc_host=changes("_pre_alloc_host", True),
            _pre_alloc=changes("_pre_alloc", list),
            _publish_destination=lambda **kw: None,
            note_destinations_queued=lambda n: None,
        )
        ns = {
            "get_disagg": lambda: Obj(
                disaggregation_decode_host_receive_threshold=env.host_threshold,
                disaggregation_decode_enable_radix_cache=env.radix,
            ),
            "_is_fake_transfer": lambda req: req.rid in env.fake,
            "ensure_mamba_capacity": ensure_mamba,
            "pre_alloc_fill_len": lambda req: req.fill_len,
            "ceil_align": lambda x, a: -(-x // a) * a,
            "logger": Obj(error=lambda *a: None),
            "prepare_abort": lambda req, msg, status_code: None,
            "HTTPStatus": Obj(SERVICE_UNAVAILABLE=503),
            "FINISH_ABORT": FINISH_ABORT,
            "CLIP_MAX_NEW_TOKEN": 4096,
            "move": lambda src, dst: dst.extend(src),
            "evictable_by_sub_pool": lambda tree, alloc: {"full": 7},
            "hc_prealloc_diag": diagmod,
            "KVDemand": KVDemand,
            "MambaSlotAllocator": MambaSlotAllocator,
        }
        exec(CODE, ns)
        self.move = ns["move_preallocated"]
        for name in METHODS[1:]:
            setattr(self.self_, name, types.MethodType(ns[name], self.self_))
        if recorder is not None:
            real = recorder.lookahead

            def guarded(*a, **kw):
                env.in_lookahead = True
                try:
                    return real(*a, **kw)
                finally:
                    env.in_lookahead = False

            recorder.lookahead = guarded

    def add(self, *dreqs):
        self.queue.items_.extend(dreqs)

    def round(self, pp=None):
        dst = []
        if pp is None:
            admitted, failed = self.move(self.self_, dst)
        else:
            self.self_.pp_size = 2
            admitted, failed = self.move(self.self_, dst, pp, [])
        gone = {d.req.rid for d in admitted + failed}
        self.queue.items_ = [d for d in self.queue.items_ if d.req.rid not in gone]
        return admitted, failed


class Clock:
    def __init__(self):
        self.t = 0

    def __call__(self):
        self.t += 1000
        return self.t


def make_recorder(directory, k):
    return diagmod.PreallocDiag(
        directory, tp_rank=0, dp_rank=0, page_size=64, extra_slots=32,
        max_running_requests=96, metadata_slots=128, req_slots=129,
        lookahead=k, clock=Clock(),
    )


def read(rec):
    rec.flush()
    with open(rec.path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def lines(rec, kind):
    return [r for r in read(rec) if r["type"] == kind]


def verdicts(line):
    return [(c["rid"], c["verdict"]) for c in line["cands"]]


class Base(unittest.TestCase):
    K = 8

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rec = make_recorder(self.tmp.name, self.K)
        self.env = Env(self.rec)

    def tearDown(self):
        self.rec.close()
        self.tmp.cleanup()
        self.assertEqual(self.env.violations, [])

    def closed(self, kind="lookahead"):
        self.rec.close()
        return lines(self.rec, kind)


# -- 1. the loop is unchanged ----------------------------------------------------


def _scenario(env):
    """Rounds over a queue with a KV-refused head, handshakes, aborts and a change
    of budget; returns what each round handed back and the queue after it."""
    a = DReq("A", need=2000)
    b, c, d = DReq("B"), DReq("C", ready=False), DReq("D", need=1500)
    e = DReq("E")
    env.add(a, b, c, d, e)
    out = []
    for step in range(6):
        if step == 2:
            e.req.finished_reason = FINISH_ABORT()
        if step == 3:
            env.budget = 2500
        if step == 4:
            env.mamba_ok = False
            env.add(DReq("F"), DReq("G", need=9000))
        if step == 5:
            env.mamba_ok = True
        admitted, failed = env.round()
        out.append((
            [x.req.rid for x in admitted],
            [x.req.rid for x in failed],
            [x.req.rid for x in env.queue.items_],
        ))
    return out


def _strip_times(records):
    keep = []
    for r in records:
        if r["type"] in ("clock", "lookahead"):
            continue
        keep.append({k: v for k, v in r.items() if k not in ("t", "t0", "t1", "first", "worst")})
    return keep


class TestLoopUnchanged(unittest.TestCase):
    def run_with(self, k):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, k)
            env = Env(rec)
            out = _scenario(env)
            rec.close()
            self.assertEqual(env.violations, [])
            raw = read(rec)
            judged = [c["verdict"] for r in raw if r["type"] == "lookahead" for c in r["cands"]]
            self.assertNotIn("error", judged)
            return out, env.calls, _strip_times(raw), raw

    def test_k0_and_k8_same_result_calls_and_lines(self):
        out0, calls0, recs0, raw0 = self.run_with(0)
        out8, calls8, recs8, raw8 = self.run_with(8)
        self.assertEqual(out0, out8)
        self.assertEqual(calls0, calls8)
        self.assertIn("evict_for_alloc", calls0)  # the mamba round evicted
        self.assertEqual(recs0, recs8)
        self.assertEqual(raw0[0]["lookahead"], 0)
        self.assertEqual(raw8[0]["lookahead"], 8)
        self.assertEqual([r for r in raw0 if r["type"] == "lookahead"], [])
        self.assertTrue([r for r in raw8 if r["type"] == "lookahead"])

    def test_without_recorder_same_result(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            env = Env(None)
            out = _scenario(env)
        out0, calls0, _, _ = self.run_with(0)
        self.assertEqual(out, out0)
        self.assertEqual(env.calls, calls0)


# -- 2. verdicts -------------------------------------------------------------------


class TestVerdicts(Base):
    def test_fit_kv_and_handshake(self):
        self.env.add(
            DReq("A", need=2000), DReq("B", need=10), DReq("C", ready=False),
            DReq("D", need=1001),
        )
        self.env.round()
        (line,) = self.closed()
        self.assertEqual(
            verdicts(line), [("B", "fit"), ("C", "handshake"), ("D", "kv")]
        )
        self.assertEqual(line["by_rid"], "A")
        self.assertEqual([c["pos"] for c in line["cands"]], [1, 2, 3])
        self.assertEqual(line["verdicts"], {"fit": 1, "handshake": 1, "kv": 1})
        self.assertEqual((line["k"], line["skipped"], line["rounds"]), (8, None, 1))
        self.assertGreater(line["cost_ns"], 0)
        self.assertEqual(line["cost_ns"], line["cost_max_ns"])

    def test_no_budget_taken_between_candidates(self):
        # Each fits alone; together they would not.
        self.env.add(DReq("A", need=2000), DReq("B", need=900), DReq("C", need=900))
        self.env.round()
        (line,) = self.closed()
        self.assertEqual(verdicts(line), [("B", "fit"), ("C", "fit")])

    def test_aborted_behind_is_not_a_candidate(self):
        b = DReq("B")
        b.req.finished_reason = FINISH_ABORT()
        self.env.add(DReq("A", need=2000), b, DReq("C"))
        self.env.round()
        (line,) = self.closed()
        self.assertEqual(verdicts(line), [("C", "fit")])
        self.assertEqual(line["cands"][0]["pos"], 2)

    def test_conditions_in_loop_order(self):
        env = self.env
        env.add(DReq("A", need=2000), DReq("B"))
        cases = []

        def judge(setup, undo):
            setup()
            cases.append(env.self_._hc_lookahead_verdict(
                env.queue.items_[1], retractable_tokens=0,
                retractable_window_tokens=None, full_allocatable_tokens=1000,
                window_allocatable_tokens=None, hisparse_req_budget=0
                if setup is hisparse else float("inf"),
                running_loras=set(),
            ))
            undo()

        def nothing():
            pass

        def metadata():
            env.metadata_free = 0

        def no_metadata():
            env.metadata_free = 10

        def req_slot():
            env.req_free = 0

        def no_req_slot():
            env.req_free = 10

        def host():
            env.host_threshold = 0.5

        def no_host():
            env.host_threshold = 1.0

        def hisparse():
            pass

        judge(metadata, no_metadata)
        judge(host, no_host)
        judge(req_slot, no_req_slot)
        judge(hisparse, nothing)
        judge(nothing, nothing)
        self.assertEqual(cases, ["metadata", "host_path", "req_slot", "hisparse", "fit"])
        self.assertNotIn("_pre_alloc_host", env.calls)

    def test_lora(self):
        env = self.env
        env.self_.scheduler.enable_lora = True
        drained = {"x"}
        env.self_.scheduler.lora_drainer = Obj(can_schedule=lambda req: req.lora_id not in drained)
        env.add(
            DReq("A", need=2000, lora_id="r"), DReq("B", lora_id="x"),
            DReq("C", lora_id="r"), DReq("D", lora_id="new"),
        )
        env.queue.items_[0].req.lora_id = "r"
        env.self_.scheduler.waiting_queue = [Obj(lora_id="r")]
        env.round()
        (line,) = self.closed()
        self.assertEqual(
            verdicts(line), [("B", "lora"), ("C", "fit"), ("D", "lora_unknown")]
        )

    def test_kv_unknown_when_state_free_group_holds_frees(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.alloc.mamba_allocator.free_group = ["pending"]
        self.env.round()
        (line,) = self.closed()
        self.assertEqual(verdicts(line), [("B", "kv_unknown")])

    def test_queued_and_ready_times(self):
        env, rec = self.env, self.rec
        b = DReq("B", ready=False)
        env.add(DReq("A", need=2000))
        env.round()
        env.add(b)
        env.round()  # B first seen, not ready
        b.waiting_for_input = True
        env.round()  # B first ready
        env.round()
        out = self.closed()
        b_lines = [l for l in out if l["cands"]]
        self.assertEqual([verdicts(l) for l in b_lines], [[("B", "handshake")], [("B", "fit")]])
        hs, fit = b_lines
        self.assertIsNone(hs["cands"][0]["ready_t"])
        self.assertLess(hs["cands"][0]["queued_t"], fit["cands"][0]["ready_t"])
        self.assertEqual(hs["cands"][0]["queued_t"], fit["cands"][0]["queued_t"])
        self.assertEqual(fit["rounds"], 2)

    def test_first_seen_in_this_round_uses_this_round(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.round()
        (line,) = self.closed()
        cand = line["cands"][0]
        self.assertEqual(cand["queued_t"], cand["ready_t"])
        self.assertEqual(cand["queued_t"], line["t0"])

    def test_times_dropped_when_requests_leave(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.round()
        self.env.queue.items_[0].req.need = 10
        self.env.round()  # both admitted
        self.env.round()
        self.assertEqual((self.rec._queued_t, self.rec._ready_t), ({}, {}))


# -- 3. how many -----------------------------------------------------------------------


class TestHowMany(unittest.TestCase):
    def judged(self, k, behind):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, k)
            env = Env(rec)
            env.add(DReq("A", need=2000), *(DReq(f"B{i}") for i in range(behind)))
            env.round()
            rec.close()
            return [verdicts(l) for l in lines(rec, "lookahead")]

    def test_first_k_only(self):
        self.assertEqual(self.judged(1, 3), [[("B0", "fit")]])
        self.assertEqual(len(self.judged(2, 3)[0]), 2)

    def test_fewer_than_k(self):
        self.assertEqual(self.judged(8, 2), [[("B0", "fit"), ("B1", "fit")]])

    def test_none_behind(self):
        self.assertEqual(self.judged(1, 0), [[]])


# -- 4. Mamba ----------------------------------------------------------------------------


class TestMamba(Base):
    def setUp(self):
        super().setUp()
        pool = self.env.self_.req_to_token_pool
        pool.holds_state_slots = True
        self.env.alloc.state = Obj(
            pending_request_slots=lambda table, req: 1, slots=MambaSlotAllocator(0)
        )
        self.env.add(DReq("A", need=2000), DReq("B"))

    def verdict(self):
        self.env.round()
        (line,) = self.closed()
        return verdicts(line)[0][1]

    def test_plain_short_without_mamba_in_tree(self):
        self.assertEqual(self.verdict(), "mamba")

    def test_plain_short_with_mamba_in_tree(self):
        self.env.tree.supports_mamba = lambda: True
        self.assertEqual(self.verdict(), "mamba_unknown")
        self.assertNotIn("evict_for_alloc", self.env.calls)

    def test_plain_fits(self):
        self.env.alloc.state.slots = MambaSlotAllocator(1)
        self.assertEqual(self.verdict(), "fit")

    def test_byte_coordinated_slots_unknown(self):
        self.env.alloc.state.slots = Obj(schedulable_available_size=lambda: 10)
        self.assertEqual(self.verdict(), "mamba_unknown")

    def chain(self, fits):
        self.env.tree.supports_mamba = lambda: True
        self.env.self_.req_to_token_pool.binds_row_units = True
        self.asked = []
        alloc = self.env.alloc
        alloc.pricing_snapshot = lambda: "snap"
        alloc._units_fit_on = lambda snap, demands: self.asked.append(demands) or fits
        alloc.page_demands = lambda d: {"mamba": d.state_slots, "req": d.request_rows}

    def test_chain_fits(self):
        self.chain(True)
        self.assertEqual(self.verdict(), "fit")
        self.assertEqual(self.asked, [{"mamba": 1, "req": 1}])

    def test_chain_short_is_unknown_and_not_evicted(self):
        self.chain(False)
        self.assertEqual(self.verdict(), "mamba_unknown")
        for name in ("evict_for_alloc", "units_fit", "ensure_capacity", "_settle_state_free_group"):
            self.assertNotIn(name, self.env.calls)

    def test_chain_open_free_group_is_unknown(self):
        self.chain(True)
        self.env.alloc.mamba_allocator.free_group = ["pending"]
        self.assertEqual(self.verdict(), "mamba_unknown")
        self.assertEqual(self.asked, [])


# -- 5. folding ---------------------------------------------------------------------------


class TestFolding(Base):
    def test_same_rounds_fold_and_a_change_starts_a_line(self):
        env = self.env
        env.add(DReq("A", need=2000), DReq("B"), DReq("C", need=5000))
        for _ in range(3):
            env.round()
        self.assertEqual(lines(self.rec, "lookahead"), [])  # still pending
        out = self.closed()
        self.assertEqual(
            [(verdicts(l), l["rounds"]) for l in out], [([("B", "fit"), ("C", "kv")], 3)]
        )
        (line,) = out
        self.assertLess(line["t0"], line["t1"])
        self.assertGreater(line["cost_ns"], line["cost_max_ns"])
        self.assertEqual(line["verdicts"], {"fit": 1, "kv": 1})

    def test_change_of_verdict_writes_the_pending_line(self):
        env = self.env
        env.add(DReq("A", need=2000), DReq("B"), DReq("C", need=1500))
        env.round()
        env.round()
        env.queue.items_[2].req.need = 10
        env.round()
        env.round()
        out = self.closed()
        self.assertEqual(
            [(verdicts(l), l["rounds"]) for l in out],
            [([("B", "fit"), ("C", "kv")], 2), ([("B", "fit"), ("C", "fit")], 2)],
        )

    def test_round_not_stopped_on_kv_writes_the_pending_line(self):
        env = self.env
        a = DReq("A", need=2000)
        env.add(a, DReq("B"))
        env.round()
        env.round()
        self.assertEqual(lines(self.rec, "lookahead"), [])
        a.req.need = 10
        env.round()  # runs to its end
        (line,) = lines(self.rec, "lookahead")
        self.assertEqual(line["rounds"], 2)

    def test_close_writes_the_pending_line(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.round()
        self.assertEqual(lines(self.rec, "lookahead"), [])
        self.assertEqual(len(self.closed()), 1)

    def test_kv_rounds_equal_looked_rounds(self):
        env = self.env
        env.add(DReq("A", need=2000), DReq("B"))
        for _ in range(3):
            env.round()
        env.metadata_free = 0
        env.round()
        env.metadata_free = 10
        env.round()
        rounds = self.closed("round")
        # A line's ``same`` counts skipped rounds of the line before it.
        kv_rounds = sum(r["stop"] == "kv" for r in rounds) + sum(
            later["same"] for earlier, later in zip(rounds, rounds[1:])
            if earlier["stop"] == "kv"
        )
        looked = sum(l["rounds"] for l in lines(self.rec, "lookahead"))
        self.assertEqual((kv_rounds, looked), (4, 4))


# -- 6. rounds not looked at ------------------------------------------------------------------


class TestSkipped(Base):
    def test_pp_consensus(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.round(pp=["A", "B"])
        self.env.round(pp=["A", "B"])
        (line,) = self.closed()
        self.assertEqual((line["skipped"], line["cands"], line["rounds"]), ("pp", [], 2))
        self.assertEqual(line["by_rid"], "A")

    def test_stage_capacity(self):
        self.env.alloc.stage_capacity = object()
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.round()
        (line,) = self.closed()
        self.assertEqual(line["skipped"], "pp")

    def test_radix(self):
        self.env.radix = True
        self.env.self_._match_prefix_and_lock = lambda req: Obj(
            prefix_indices=None, l1_prefix_len=0, decode_prefix_len=0,
            restore_token_count=0,
        )
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.round()
        (line,) = self.closed()
        self.assertEqual((line["skipped"], line["cands"]), ("radix", []))

    def test_other_stops_have_no_line(self):
        self.env.add(DReq("A"), DReq("B"))
        for setup in ("metadata_free", "req_free"):
            setattr(self.env, setup, 0)
            self.env.round()
            setattr(self.env, setup, 10)
        self.env.mamba_ok = False
        self.env.round()
        self.assertEqual(self.closed(), [])


# -- 7. failures and the variable -----------------------------------------------------------------


class TestFailures(Base):
    def test_verdict_error_is_counted(self):
        self.env.add(DReq("A", need=2000), DReq("B"), DReq("C"))
        self.env.queue.items_[1].req.sampling_params = None  # breaks only if read
        self.env.self_._required_admission_tokens = (
            lambda req, alloc, prefix, retract: 1 // 0 if req.rid == "B" else req.need
        )
        # A is refused before B is judged, so the loop itself never reaches B.
        self.env.round()
        (line,) = self.closed()
        self.assertEqual(verdicts(line), [("B", "error"), ("C", "fit")])

    def test_round_error_is_skipped_error(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        self.env.self_._hc_lookahead_candidates = lambda *a: 1 // 0
        admitted, failed = self.env.round()
        self.assertEqual((admitted, failed), ([], []))
        (line,) = self.closed()
        self.assertEqual((line["skipped"], line["cands"]), ("error", []))

    def test_variable(self):
        cases = {"": 0, " ": 0, "0": 0, "3": 3, " 16 ": 16, "-1": 0, "x": 0, "1.5": 0}
        for raw, want in cases.items():
            with mock.patch.dict(os.environ, {diagmod.PREALLOC_LOOKAHEAD_ENV: raw}):
                with self.assertLogs(diagmod.logger, logging.WARNING) if raw.strip() in (
                    "-1", "x", "1.5"
                ) else _nothing():
                    self.assertEqual(diagmod.lookahead_k(), want, raw)
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(diagmod.lookahead_k(), 0)

    def test_k0_recorder_never_looks(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, 0)
            rec.lookahead = lambda *a, **kw: (_ for _ in ()).throw(Forbidden("lookahead"))
            env = Env(rec)
            env.add(DReq("A", need=2000), DReq("B"))
            env.round()
            rec.close()
            self.assertEqual(read(rec)[0]["lookahead"], 0)

    def test_unopenable_directory_keeps_lookahead_off(self):
        rec = make_recorder(os.path.join(self.tmp.name, "missing"), 8)
        self.assertEqual(rec.lookahead_k, 0)


class _nothing:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


if __name__ == "__main__":
    unittest.main()
