"""GPU-free checks of the INF-947 lookahead on MiniMax-M3.1-Flash revision 11
(SGLANG_HC_PREALLOC_LOOKAHEAD over INF-947's recorder, base 3f10aa31d7).

Reuses the fakes of test_inf1093_prealloc_lookahead.py, which run the real
``move_preallocated`` and ``_hc_lookahead_*`` methods taken from decode.py.

    python3 test/hc/test_inf947_prealloc_lookahead.py
"""

import importlib.util
import pathlib
import tempfile
import unittest

_HERE = pathlib.Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "test_inf1093_prealloc_lookahead", _HERE / "test_inf1093_prealloc_lookahead.py"
)
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

DReq, Env, FINISH_ABORT = base.DReq, base.Env, base.FINISH_ABORT
make_recorder, read, lines, verdicts = (
    base.make_recorder, base.read, base.lines, base.verdicts,
)

K = 16

# Every call that changes pools, the cache or a request's resources.
STATE_CHANGING = (
    ("alloc", "take"),
    ("alloc", "units_fit"),
    ("alloc", "ensure_capacity"),
    ("alloc", "_settle_state_free_group"),
    ("tree", "evict_for_alloc"),
    ("tree", "lock"),
    ("tree", "unlock"),
    ("self_", "_reclaim_prealloc_capacity"),
    ("self_", "_reset_window_floors"),
    ("self_", "_pre_alloc"),
)


def minimax_scenario(env):
    """Rounds over a queue with a KV-refused head, a handshake, aborts, fake
    transfers (their window floors reset under a corrector), deferred KV release,
    a Mamba refusal and changes of budget."""
    env.corrector = object()
    env.self_.corrector_context = env.corrector
    env.deferred_release = True
    env.self_.kv_manager.enable_deferred_decode_kv_release = True
    env.fake = {"B", "F"}
    a = DReq("A", need=2000)
    b, c, d = DReq("B"), DReq("C", ready=False), DReq("D", need=1500)
    e = DReq("E")
    env.add(a, b, c, d, e, *(DReq(f"X{i}") for i in range(20)))
    for dreq in env.queue.items_:
        dreq.req.bootstrap_room = dreq.req.rid
    out = []
    for step in range(7):
        if step == 1:
            e.req.finished_reason = FINISH_ABORT()
        if step == 3:
            env.budget = 2500
        if step == 4:
            env.mamba_ok = False
            env.add(DReq("F"), DReq("G", need=9000))
            for dreq in env.queue.items_[-2:]:
                dreq.req.bootstrap_room = dreq.req.rid
        if step == 5:
            env.mamba_ok = True
        if step == 6:
            env.budget = 100000
        admitted, failed = env.round()
        out.append((
            [x.req.rid for x in admitted],
            [x.req.rid for x in failed],
            [x.req.rid for x in env.queue.items_],
        ))
    return out


def _without_times(records):
    keep = []
    for r in records:
        if r["type"] in ("clock", "lookahead"):
            continue
        keep.append({k: v for k, v in r.items() if k not in ("t", "t0", "t1")})
    return keep


class TestLoopUnchanged(unittest.TestCase):
    """1. K=0 and K=16: the same preallocations, removals, calls and records."""

    def run_with(self, k, wrap_verdict=None):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, k)
            env = Env(rec)
            if wrap_verdict is not None:
                wrap_verdict(env)
            out = minimax_scenario(env)
            rec.close()
            return out, list(env.calls), list(env.violations), read(rec), env

    def test_k0_and_k16_same(self):
        out0, calls0, viol0, raw0, env0 = self.run_with(0)
        out16, calls16, viol16, raw16, _ = self.run_with(K)
        self.assertEqual((viol0, viol16), ([], []))
        self.assertEqual(out0, out16)
        self.assertEqual(calls0, calls16)
        # The MiniMax-only paths ran.
        self.assertIn("_reset_window_floors", calls0)
        self.assertIn("clear_deferred_abort_state", calls0)
        self.assertIn("evict_for_alloc", calls0)
        self.assertIn("E", env0.retired)
        # Spans and rounds, KV snapshots included, are the same; no pools key.
        self.assertEqual(_without_times(raw0), _without_times(raw16))
        for r in raw16:
            for key in ("first", "worst"):
                if r.get(key):
                    self.assertNotIn("pools", r[key])
        self.assertEqual((raw0[0]["lookahead"], raw16[0]["lookahead"]), (0, K))
        la = [r for r in raw16 if r["type"] == "lookahead"]
        self.assertTrue(la)
        self.assertEqual(max(len(r["cands"]) for r in la), K)
        judged = {c["verdict"] for r in la for c in r["cands"]}
        self.assertNotIn("error", judged)
        self.assertEqual(lines_of(raw0, "lookahead"), [])

    def test_a_state_change_in_the_lookahead_is_caught(self):
        # Each variant makes the verdict call one state-changing method first:
        # the guard records it, the verdict becomes "error", and K=16 no longer
        # matches K=0's calls.
        _, calls0, _, _, _ = self.run_with(0)
        for owner, name in STATE_CHANGING:
            with self.subTest(call=name):

                def wrap(env, owner=owner, name=name):
                    target = {"alloc": env.alloc, "tree": env.tree, "self_": env.self_}[owner]
                    real = env.self_._hc_lookahead_verdict

                    def bad(candidate, **kw):
                        getattr(target, name)()
                        return real(candidate, **kw)

                    env.self_._hc_lookahead_verdict = bad

                _, calls, viol, raw, _ = self.run_with(K, wrap)
                self.assertIn(name, viol)
                judged = {
                    c["verdict"] for r in lines_of(raw, "lookahead") for c in r["cands"]
                }
                self.assertEqual(judged, {"error"})
                self.assertNotEqual(viol, [])
                self.assertEqual(calls, calls0)  # the guard refused the call


def lines_of(raw, kind):
    return [r for r in raw if r["type"] == kind]


class TestSharedMemory(unittest.TestCase):
    """2. Budgets counted from zero (``shares_memory`` True): the lookahead asks
    the same ``prealloc_fits`` with the refused request's budgets, and its
    verdict is what the loop answers for that request in the same round."""

    FREE = 1000  # owner tokens the chain could still give
    HELD = 300  # what the round holds back: full_allocatable_tokens = -HELD

    def make(self, rec):
        env = Env(rec)
        env.budget = -self.HELD
        asked = []

        def chain_fits(demand, *, full_allocatable_tokens, window_allocatable_tokens):
            # ChainAllocator.prealloc_fits: the held-back tokens join the demand.
            asked.append((full_allocatable_tokens, window_allocatable_tokens))
            if not env.in_lookahead:
                env.calls.append("fits")
            windows_ok = all(
                t + max(0, -window_allocatable_tokens[n]) <= self.FREE
                for n, t in demand.window_tokens.items()
            )
            return (
                demand.full_tokens + max(0, -full_allocatable_tokens) <= self.FREE
                and windows_ok
            )

        env.self_._prealloc_reservation_fits = chain_fits
        # A window budget that also counts from zero, passed through unchanged.
        env.self_._uses_swa_reservation = lambda: True
        env.self_._running_window_retractable_tokens = lambda: {"swa": 0}
        env.self_._window_aware_allocatable_token_budgets = lambda **kw: (
            env.budget, {"swa": -50},
        )
        env.self_._window_allocatable_token_budgets = lambda **kw: {"swa": -50}
        return env, asked

    def test_small_fits_large_does_not_on_the_refused_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, K)
            env, asked = self.make(rec)
            # A needs 2000 + 300 > 1000; B 100 + 300 fits; C 800 + 300 does not.
            env.add(DReq("A", need=2000), DReq("B", need=100), DReq("C", need=800))
            env.round()
            rec.close()
            self.assertEqual(env.violations, [])
            (line,) = lines(rec, "lookahead")
            self.assertEqual(verdicts(line), [("B", "fit"), ("C", "kv")])
            # The refused request and both candidates were asked on one budget.
            self.assertEqual(asked, [(-self.HELD, {"swa": -50})] * 3)

    def test_verdict_equals_the_loops_own_answer(self):
        needs = {"B": 100, "C": 800, "D": 700, "E": 701}
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, K)
            env, asked = self.make(rec)
            env.add(DReq("A", need=2000), *(DReq(r, need=n) for r, n in needs.items()))
            env.round()
            rec.close()
            (line,) = lines(rec, "lookahead")
            judged = dict(verdicts(line))
            lookahead_budget = asked[-1]
        self.assertEqual(sorted(judged.values()), ["fit", "fit", "kv", "kv"])
        for rid, need in needs.items():
            # The loop on the same budgets with ``rid`` in the refused request's place.
            with self.subTest(rid=rid), tempfile.TemporaryDirectory() as tmp:
                rec = make_recorder(tmp, 0)
                env, asked = self.make(rec)
                env.add(DReq(rid, need=need))
                admitted, _ = env.round()
                rec.close()
                self.assertEqual(asked, [lookahead_budget])
                loop = "fit" if [d.req.rid for d in admitted] == [rid] else "kv"
                self.assertEqual(judged[rid], loop)


class TestHowMany(unittest.TestCase):
    """3. The first 16 behind the refused request, or as many as there are."""

    def judged(self, behind):
        with tempfile.TemporaryDirectory() as tmp:
            rec = make_recorder(tmp, K)
            env = Env(rec)
            env.add(DReq("A", need=2000), *(DReq(f"B{i}") for i in range(behind)))
            env.round()
            rec.close()
            self.assertEqual(env.violations, [])
            return [verdicts(l) for l in lines(rec, "lookahead")]

    def test_more_than_k(self):
        (cands,) = self.judged(20)
        self.assertEqual([rid for rid, _ in cands], [f"B{i}" for i in range(K)])

    def test_exactly_k(self):
        (cands,) = self.judged(K)
        self.assertEqual(len(cands), K)

    def test_fewer_than_k(self):
        self.assertEqual(self.judged(3), [[("B0", "fit"), ("B1", "fit"), ("B2", "fit")]])

    def test_none_behind(self):
        self.assertEqual(self.judged(0), [[]])


if __name__ == "__main__":
    unittest.main()
