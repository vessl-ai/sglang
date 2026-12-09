"""GPU-free checks of the INF-947 prealloc wait diagnosis on MiniMax-M3.1-Flash revision 10 (SGLANG_HC_PREALLOC_DIAG_DIR).

The real ``DecodePreallocQueue.move_preallocated`` body is taken from decode.py
with ``ast`` and run against fake pools and requests, so the record sites in
decode.py are what is tested; the recorder module is loaded on its own.

    python3 test/hc/test_inf947_prealloc_diag.py
"""

import __future__
import ast
import importlib.util
import json
import os
import pathlib
import sys
import tempfile
import types
import unittest

PY = pathlib.Path(__file__).resolve().parents[2] / "python"
DECODE = PY / "sglang/srt/disaggregation/decode.py"
DIAG = PY / "sglang/srt/disaggregation/hc_prealloc_diag.py"

spec = importlib.util.spec_from_file_location("hc_prealloc_diag", DIAG)
diagmod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagmod)


def _load_move_preallocated():
    tree = ast.parse(DECODE.read_text())
    cls = next(
        n for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "DecodePreallocQueue"
    )
    fn = next(
        n for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "move_preallocated"
    )
    module = ast.Module(body=[fn], type_ignores=[])
    return compile(
        module, str(DECODE), "exec",
        flags=__future__.annotations.compiler_flag, dont_inherit=True,
    )


MOVE_CODE = _load_move_preallocated()


# -- fakes ---------------------------------------------------------------------


class FINISH_ABORT:
    pass


class KVDemand:
    def __init__(self, full_tokens=0, window_tokens=None, state_slots=0, request_rows=0):
        self.full_tokens = full_tokens
        self.window_tokens = dict(window_tokens or {})
        self.state_slots = state_slots
        self.request_rows = request_rows


class Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class Req:
    def __init__(self, rid, fill_len=100, need=100):
        self.rid = rid
        self.fill_len = fill_len
        self.need = need  # full_required_for_admission
        self.finished_reason = None
        self.return_logprob = False
        self.sampling_params = Obj(max_new_tokens=10)
        self.kv = Obj(protect_prefix=lambda n: None, req_pool_idx=None)
        self.lora_id = None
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


class Allocator:
    page_size = 64
    state = None

    def __init__(self):
        self.usage_calls = 0

    def window_pool_names(self):
        return ()

    def usage(self):
        self.usage_calls += 1
        return {"full": (1000, self.free)}

    def page_demands(self, demand):
        return {"full": -(-demand.full_tokens // self.page_size)}


class Env:
    """One decode prealloc queue with knobs the record sites depend on."""

    def __init__(self, recorder):
        self.queue = Queue()
        self.budget = 1000  # full_allocatable_tokens
        self.metadata_free = 10
        self.req_free = 10
        self.mamba_ok = True
        self.hisparse = False
        self.lora_blocked = set()
        self.host_threshold = 1.0
        self.host_ok = True
        self.reclaim_fail = set()
        self.alloc = Allocator()
        self.alloc.free = 500
        self.retired = []
        env = self

        self.self_ = Obj(
            pp_size=1,
            queue=self.queue,
            hc_prealloc_diag=recorder,
            draft_kv_ring=None,
            corrector_context=None,
            _reset_window_floors=lambda req: None,
            # MiniMax's move_preallocated releases failed requests through the
            # queue's own retirer and clears deferred abort state when enabled.
            request_retirer=Obj(release=lambda req, checkpoint: env.retired.append(req.rid)),
            kv_manager=Obj(enable_deferred_decode_kv_release=False),
            _defer_publish=False,
            transfer_queue=Obj(queue=[]),
            tree_cache=Obj(unlock=lambda lock: None),
            token_to_kv_pool_allocator=self.alloc,
            req_to_metadata_buffer_idx_allocator=Obj(
                available_size=lambda: env.metadata_free
            ),
            req_to_token_pool=Obj(available_size=lambda: env.req_free),
            scheduler=Obj(
                running_batch=Obj(reqs=[]),
                running_mbs=[],
                waiting_queue=[],
                enable_priority_scheduling=False,
                enable_lora=True,
                enable_hisparse=False,
                enable_decode_hicache=False,
                output_streamer=Obj(stream_output=lambda reqs, lp: None),
                pool_stats_observer=Obj(
                    get_pool_stats=lambda: Obj(full_token_usage=0.99),
                    storage=Obj(usage=lambda: (
                        Obj(metrics="full", available=1, capacity=2),
                        Obj(metrics="mamba", available=0, capacity=96),
                    )),
                ),
                can_schedule_lora_req=lambda req, loras: req.rid not in env.lora_blocked,
            ),
            _resolve_pending_reqs=lambda: None,
            _update_handshake_waiters=lambda *a: None,
            _uses_swa_tail_prealloc=lambda: False,
            _uses_swa_reservation=lambda: bool(env.reclaim_fail),
            _running_window_retractable_tokens=lambda: {},
            _window_aware_allocatable_token_budgets=lambda **kw: (env.budget, {"w": 10**9}),
            _allocatable_token_budgets=lambda **kw: env.budget,
            _hicache_pending_restore_tokens=lambda: 0,
            _required_alloc_tokens=lambda fill_len, prefix_len: fill_len - prefix_len,
            _required_admission_tokens=lambda req, alloc, prefix, retract: req.need,
            _pending_state_slots=lambda req: 0,
            _prealloc_demand=lambda req, full, **kw: KVDemand(full, kw.get("window_tokens")),
            _prealloc_reservation_fits=lambda demand, **kw: demand.full_tokens
            <= kw["full_allocatable_tokens"],
            _reclaim_prealloc_capacity=lambda demand, rid: (
                "reclaim failed" if rid in env.reclaim_fail else None
            ),
            _pre_alloc_host=lambda dreq: env.host_ok,
            _pre_alloc=lambda *a: [],
            _publish_destination=lambda **kw: None,
            note_destinations_queued=lambda n: None,
        )
        self.globals = {
            "get_disagg": lambda: Obj(
                disaggregation_decode_host_receive_threshold=env.host_threshold,
                disaggregation_decode_enable_radix_cache=False,
            ),
            "_is_fake_transfer": lambda req: False,
            "ensure_mamba_capacity": lambda *a: env.mamba_ok,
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
        }
        ns = dict(self.globals)
        exec(MOVE_CODE, ns)
        self.move = ns["move_preallocated"]
        self.hisparse_on = False

    def add(self, *dreqs):
        self.queue.items_.extend(dreqs)

    def round(self):
        if self.hisparse:
            self.self_.scheduler.enable_hisparse = True
            self.self_.scheduler.hisparse_coordinator = Obj(
                padded_buffer_size=1, spec_swap=Obj(scratch_capacity=0)
            )
            self.alloc.hisparse_attn_allocator = Obj(available_size=lambda: 0)
        dst = []
        admitted, failed = self.move(self.self_, dst)
        gone = {d.req.rid for d in admitted + failed}
        self.queue.items_ = [d for d in self.queue.items_ if d.req.rid not in gone]
        return admitted, failed


class Clock:
    def __init__(self):
        self.t = 0

    def __call__(self):
        self.t += 1000
        return self.t


def make_recorder(directory):
    return diagmod.PreallocDiag(
        directory, tp_rank=0, dp_rank=0, page_size=64, extra_slots=32,
        max_running_requests=96, metadata_slots=128, req_slots=129, clock=Clock(),
    )


def read(rec):
    rec.flush()
    with open(rec.path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def spans(rec, rid=None):
    return [r for r in read(rec) if r["type"] == "span" and (rid is None or r["rid"] == rid)]


def rounds(rec):
    return [r for r in read(rec) if r["type"] == "round"]


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rec = make_recorder(self.tmp.name)
        self.env = Env(self.rec)

    def tearDown(self):
        self.rec.close()
        self.tmp.cleanup()


class TestStateMachine(Base):
    def test_clock_line(self):
        first = read(self.rec)[0]
        self.assertEqual(first["type"], "clock")
        for key in ("pid", "tp_rank", "dp_rank", "wall_minus_mono_ns", "page_size",
                    "extra_slots", "max_running_requests", "metadata_slots", "req_slots"):
            self.assertIn(key, first)
        self.assertEqual(os.path.basename(self.rec.path), f"prealloc-diag-dp0-pid{os.getpid()}.jsonl")

    def test_kv_reject_then_behind_then_admitted(self):
        a, b, c = DReq("A", need=2000), DReq("B"), DReq("C")
        self.env.add(a, b, c)
        for _ in range(3):
            self.env.round()
        self.assertEqual(spans(self.rec), [])  # nothing changes for three rounds
        a.req.need = 100
        b.req.need = 2000  # B is refused now, C waits behind B
        self.env.round()
        (sa, ta) = spans(self.rec, "A")
        self.assertEqual((sa["state"], sa["rounds"], sa["pos"], sa["qlen"]), ("reject:kv", 3, 0, 3))
        self.assertEqual((ta["state"], ta["t0"] == ta["t1"]), ("admitted", True))
        self.assertEqual(ta["fill_len"], 100)
        for rid in ("B", "C"):
            (s,) = spans(self.rec, rid)
            self.assertEqual(
                (s["state"], s["by_rid"], s["by_reason"], s["rounds"]),
                ("behind", "A", "reject:kv", 3),
            )
        self.assertEqual(sa["t1"], spans(self.rec, "B")[0]["t1"])

    def test_handshake_then_admitted(self):
        a = DReq("A", ready=False)
        self.env.add(a)
        self.env.round()
        self.env.round()
        a.waiting_for_input = True
        self.env.round()
        self.assertEqual(
            [(s["state"], s["rounds"]) for s in spans(self.rec, "A")],
            [("handshake", 2), ("admitted", 1)],
        )

    def test_round_lines_only_on_change(self):
        self.env.add(DReq("A", need=2000), DReq("B"))
        for _ in range(4):
            self.env.round()
        self.env.queue.items_[0].req.need = 1
        self.env.round()
        rs = rounds(self.rec)
        self.assertEqual(len(rs), 2)
        self.assertEqual(
            [(r["qlen"], r["ready"], r["checked"], r["admitted"], r["stop"], r["same"]) for r in rs],
            [(2, 2, 1, 0, "kv", 0), (2, 2, 2, 2, None, 3)],
        )

    def test_close_writes_the_last_skipped_round(self):
        self.env.add(DReq("A", need=2000))
        for _ in range(5):
            self.env.round()
        self.rec.close()
        with open(self.rec.path, encoding="utf-8") as f:
            rs = [json.loads(l) for l in f if '"round"' in l]
        self.assertEqual([r["same"] for r in rs], [0, 3])
        self.assertEqual(sum(1 + r["same"] for r in rs), 5)

    def test_worst_is_largest_shortfall(self):
        a = DReq("A", need=1500)
        self.env.add(a)
        for need, free in ((1500, 11), (1900, 22), (1200, 33)):
            a.req.need = need
            self.env.alloc.free = free
            self.env.round()
        a.req.need = 10
        self.env.round()
        (s, _) = spans(self.rec, "A")
        self.assertEqual(s["first"]["full_required_for_admission"], 1500)
        self.assertEqual(s["first"]["usage"], {"full": [1000, 11]})
        self.assertEqual(s["worst"]["full_required_for_admission"], 1900)
        self.assertEqual(s["worst"]["usage"], {"full": [1000, 22]})
        w = s["worst"]
        for key in ("required_alloc_tokens", "fill_len", "l1_prefix_len", "decode_prefix_len",
                    "state_slots", "window_admission_tokens", "full_allocatable_tokens",
                    "window_allocatable_tokens", "demand", "evictable", "page_demands"):
            self.assertIn(key, w)
        self.assertEqual(w["evictable"], {"full": 7})
        # The third round's smaller shortfall took no snapshot: one per span start or growth.
        self.assertEqual(self.env.alloc.usage_calls, 2)

    def test_adjusted_demand_adds_negative_budget(self):
        a = DReq("A", need=300)
        self.env.add(a)
        self.env.budget = -50
        self.env.round()
        self.env.budget = 1000
        self.env.round()
        (s, _) = spans(self.rec, "A")
        self.assertEqual(s["first"]["demand"]["full_tokens"], 350)
        self.assertEqual(s["first"]["page_demands"], {"full": 6})


class TestRejectPoints(Base):
    def _one(self, setup, state):
        a, b = DReq("A"), DReq("B")
        self.env.add(a, b)
        setup()
        self.env.round()
        self.env.__init__(self.rec)  # everything fits again
        self.env.add(a, b)
        self.env.round()
        (s, _) = spans(self.rec, "A")
        self.assertEqual(s["state"], state)
        (bs, _) = spans(self.rec, "B")
        self.assertEqual((bs["state"], bs["by_reason"]), ("behind", state))
        return s

    def test_metadata(self):
        s = self._one(lambda: setattr(self.env, "metadata_free", 0), "reject:metadata")
        self.assertEqual(s["available"], 0)

    def test_host_pool(self):
        def setup():
            self.env.host_threshold = 0.5
            self.env.host_ok = False
        self._one(setup, "reject:host_pool")

    def test_req_slot(self):
        s = self._one(lambda: setattr(self.env, "req_free", 0), "reject:req_slot")
        self.assertEqual(s["available"], 0)

    def test_mamba(self):
        s = self._one(lambda: setattr(self.env, "mamba_ok", False), "reject:mamba")
        self.assertEqual((s["available"], s["total"]), (0, 96))

    def test_mamba_read_error_stays_in_the_recorder(self):
        def boom():
            raise RuntimeError("usage failed")
        self.env.self_.scheduler.pool_stats_observer.storage = Obj(usage=boom)
        s = self._one(lambda: setattr(self.env, "mamba_ok", False), "reject:mamba")
        self.assertNotIn("available", s)

    def test_hisparse(self):
        self._one(lambda: setattr(self.env, "hisparse", True), "reject:hisparse")

    def test_kv(self):
        self._one(lambda: setattr(self.env, "budget", 0), "reject:kv")

    def test_lora_continues(self):
        a, b = DReq("A"), DReq("B")
        self.env.add(a, b)
        self.env.lora_blocked = {"A"}
        self.env.round()
        self.env.lora_blocked = set()
        self.env.round()
        self.assertEqual([s["state"] for s in spans(self.rec, "A")], ["skip:lora", "admitted"])
        self.assertEqual([s["state"] for s in spans(self.rec, "B")], ["admitted"])

    def test_host_admitted(self):
        self.env.host_threshold = 0.5
        self.env.add(DReq("A"))
        self.env.round()
        (s,) = spans(self.rec, "A")
        self.assertEqual((s["state"], s["fill_len"], s["l1_prefix_len"]), ("admitted", 100, None))


class TestLeaving(Base):
    def test_abort_and_reclaim_failed_and_gone(self):
        a, b, c = DReq("A"), DReq("B"), DReq("C", ready=False)
        a.req.finished_reason = FINISH_ABORT()
        self.env.reclaim_fail = {"B"}
        self.env.add(a, b, c)
        self.env.round()
        self.env.queue.items_.remove(c)  # left the queue with no record site
        self.env.round()
        self.assertEqual([(s["state"], s["why"]) for s in spans(self.rec, "A")], [("failed", "abort")])
        self.assertEqual([(s["state"], s["why"]) for s in spans(self.rec, "B")], [("failed", "reclaim")])
        self.assertEqual([s["state"] for s in spans(self.rec, "C")], ["handshake", "gone"])
        self.assertEqual(self.rec._spans, {})
        self.assertEqual(sorted(self.env.retired), ["A", "B"])

    def test_empty_queue_round_closes_leftovers(self):
        c = DReq("C", ready=False)
        self.env.add(c)
        self.env.round()
        self.env.queue.items_.clear()
        self.env.round()  # takes the early return
        self.assertEqual([s["state"] for s in spans(self.rec, "C")], ["handshake", "gone"])


class Exploding:
    def __getattr__(self, name):
        raise AssertionError(f"recorder module touched while off: {name}")


class TestOff(unittest.TestCase):
    def test_no_recorder_calls_and_same_result(self):
        env = Env(None)
        env.globals["hc_prealloc_diag"] = Exploding()
        ns = dict(env.globals)
        exec(MOVE_CODE, ns)
        env.move = ns["move_preallocated"]
        for setup in (
            lambda: setattr(env, "budget", 0),
            lambda: setattr(env, "mamba_ok", False),
            lambda: setattr(env, "req_free", 0),
        ):
            env.queue.items_ = [DReq("A"), DReq("B")]
            env.budget, env.mamba_ok, env.req_free = 1000, True, 10
            setup()
            admitted, failed = env.round()
            self.assertEqual((admitted, failed), ([], []))
        env.queue.items_ = [DReq("A"), DReq("B")]
        env.budget, env.mamba_ok, env.req_free = 1000, True, 10
        admitted, _ = env.round()
        self.assertEqual([d.req.rid for d in admitted], ["A", "B"])
        env.round()  # empty queue path

    def _create(self, env_value, mode="decode", attn_tp_rank=0):
        rc = types.ModuleType("sglang.srt.runtime_context")
        rc.get_disagg = lambda: Obj(disaggregation_mode=mode, disaggregation_decode_extra_slots=32)
        rc.get_parallel = lambda: Obj(attn_tp_rank=attn_tp_rank, tp_rank=attn_tp_rank, attn_dp_rank=0)
        queue = Obj(
            token_to_kv_pool_allocator=Obj(page_size=64),
            scheduler=Obj(max_running_requests=96),
            req_to_metadata_buffer_idx_allocator=Obj(size=128),
            req_to_token_pool=Obj(size=129),
        )
        saved = {k: sys.modules.get(k) for k in ("sglang", "sglang.srt", "sglang.srt.runtime_context")}
        sys.modules["sglang"] = types.ModuleType("sglang")
        sys.modules["sglang.srt"] = types.ModuleType("sglang.srt")
        sys.modules["sglang.srt.runtime_context"] = rc
        old = os.environ.pop(diagmod.PREALLOC_DIAG_DIR_ENV, None)
        try:
            if env_value is not None:
                os.environ[diagmod.PREALLOC_DIAG_DIR_ENV] = env_value
            return diagmod.create(queue)
        finally:
            os.environ.pop(diagmod.PREALLOC_DIAG_DIR_ENV, None)
            if old is not None:
                os.environ[diagmod.PREALLOC_DIAG_DIR_ENV] = old
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_create_gates(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(self._create(None))
            self.assertIsNone(self._create(""))
            self.assertIsNone(self._create(d, attn_tp_rank=1))
            self.assertIsNone(self._create(d, mode="prefill"))
            self.assertEqual(os.listdir(d), [])
            rec = self._create(d)
            self.assertIsNotNone(rec)
            rec.close()
            (name,) = os.listdir(d)
            self.assertTrue(name.startswith("prealloc-diag-dp0-pid"))
            with open(os.path.join(d, name)) as f:
                clock = json.loads(f.readline())
            self.assertEqual(
                (clock["metadata_slots"], clock["req_slots"], clock["extra_slots"],
                 clock["max_running_requests"], clock["page_size"]),
                (128, 129, 32, 96, 64),
            )


if __name__ == "__main__":
    unittest.main()
