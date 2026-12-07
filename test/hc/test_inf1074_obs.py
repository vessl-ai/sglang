"""GPU-free checks of the INF-1074 ready observer (SGLANG_HC_DSA_SPLIT_REPLAY_OBS=1).

    uv run --python 3.12 --with torch --with numpy python test/hc/test_inf1074_obs.py
"""

import os
import threading
import unittest
from unittest import mock

from test_inf1074_replay import BASE, FULL, TP, FakeEvent, ReplayTest, three_requests

OBS = {"SGLANG_HC_DSA_SPLIT_REPLAY_OBS": "1"}


class Clock:
    """A fake CLOCK_MONOTONIC that moves `step` ns at every reading."""

    def __init__(self, step=10, start=0):
        self.t, self.step = start - step, step

    def __call__(self):
        self.t += self.step
        return self.t


class Event:
    """query() says no `no_count` times, then yes (or raises / never says yes)."""

    def __init__(self, no_count=0, error=None):
        self.no_left, self.error = no_count, error

    def query(self):
        if self.error:
            raise self.error
        if self.no_left > 0:
            self.no_left -= 1
            return False
        return True


class PollTest(ReplayTest):
    def poll(self, event, l0=5, clock=None, timeout_ms=1000):
        m = self.load({**BASE, **OBS})
        return m.hc_obs_poll(event, l0, clock or Clock(), lambda s: None, timeout_ms)

    def test_done_on_the_third_query_is_bracketed_by_the_second_and_third(self):
        r = self.poll(Event(no_count=2))  # readings: q1 (0, 10), q2 (20, 30), q3 (40, 50)
        self.assertEqual((r["polls"], r["L_ns"], r["U_ns"], r["first_ready"], r["status"]),
                         (3, 20, 50, False, "ok"))

    def test_done_on_the_first_query_starts_at_the_reading_before_the_record(self):
        r = self.poll(Event(), l0=5)
        self.assertEqual((r["polls"], r["L_ns"], r["U_ns"], r["first_ready"]), (1, 5, 10, True))

    def test_a_reading_before_the_record_is_later_than_the_no_it_bounds(self):
        r = self.poll(Event(no_count=1), l0=25)  # the only no began at 0
        self.assertEqual((r["L_ns"], r["first_ready"]), (25, False))

    def test_a_query_error_leaves_the_bracket_open(self):
        r = self.poll(Event(error=RuntimeError("boom")))
        self.assertEqual((r["status"], r["L_ns"], r["U_ns"]), ("error", None, None))
        self.assertIn("boom", r["error"])

    def test_an_event_that_never_completes_times_out(self):
        r = self.poll(Event(no_count=10 ** 9), clock=Clock(step=600_000), timeout_ms=1)
        self.assertEqual((r["status"], r["L_ns"], r["U_ns"]), ("timeout", None, None))
        self.assertGreater(r["polls"], 1)

    def test_a_result_that_never_arrives_is_lost(self):
        m = self.load({**BASE, **OBS})
        obs = m.HcReadyObserver(lambda: None, 0, Clock(), lambda s: None)
        self.assertEqual(obs.wait(m.HcObsItem(), 5)["status"], "lost")

    def test_a_failing_set_device_gives_error_results(self):
        m = self.load({**BASE, **OBS})

        def bad():
            raise RuntimeError("no device")
        obs = m.HcReadyObserver(bad, 1000, Clock(), lambda s: None)
        r = obs.wait(item := obs.submit(Event(), 5), 5)
        self.assertEqual((r["status"], item.result["L_ns"]), ("error", None))
        self.assertIn("no device", r["error"])


class OriginThreadTest(ReplayTest):
    def test_ready_is_handed_over_without_waiting_before_the_gatherv(self):
        trace = [[] for _ in range(TP)]
        FakeEvent.trace = trace

        def hook(r, m):
            rep, group = m._HC_REPLAY, m.group
            now, observer, gatherv = rep.obs_now, rep.observer, group.all_gatherv

            def traced_now():  # the watcher thread reads the same clock; only the origin thread is traced
                if threading.current_thread().name != "hc-ready-observer":
                    trace[r].append("L0")
                return now()
            rep.obs_now = traced_now

            def traced_observer(device):
                o = observer(device)

                class Proxy:
                    def submit(_, event, l0):
                        trace[r].append("submit")
                        return o.submit(event, l0)

                    def wait(_, item, l0):
                        trace[r].append("wait")
                        return o.wait(item, l0)
                return Proxy()
            rep.observer = traced_observer
            group.all_gatherv = lambda *a, **k: (trace[r].append("all_gatherv"), gatherv(*a, **k))[1]
        try:
            self.run_ranks({**BASE, **OBS}, mod_hook=hook)
        finally:
            FakeEvent.trace = None
        for r in range(TP):
            t = trace[r]
            i = t.index("L0")
            self.assertEqual(t[i: i + 6], ["L0", "record", "submit", "all_gatherv", "record", "wait"])


class SetsTest(ReplayTest):
    def test_base_with_the_observer_adds_the_off_and_on_sets(self):
        self.run_ranks(BASE)
        plain = len(self.ops()[0])
        self.run_ranks({**BASE, **OBS})
        for r in range(TP):
            (x,) = self.replays(r)[-1:]
            self.assertEqual(list(x["sets"]), ["base0", "base1", "obs_off", "obs_on"])
            self.assertEqual(x["stop"], "mode_base")
            self.assertIsNone(x["sets"]["obs_off"]["obs"])
            for name in ("base0", "base1", "obs_on"):
                o = x["sets"][name]["obs"]
                self.assertEqual(o["status"], "ok", name)
                self.assertLessEqual(o["L0_ns"], o["L_ns"])
                self.assertLessEqual(o["L_ns"], o["U_ns"])
            for s in x["sets"].values():
                self.assertEqual((s["local_equal"], s["gather_equal"], s["owner_equal"], s["cross_rank"]),
                                 (True, True, True, True))
        ops = self.ops()
        self.assertTrue(all(o == ops[0] for o in ops))
        self.assertEqual(len(ops[0]) - plain, 2 * 4)  # each named set: buffers, sync, gatherv, flags

    def test_full_with_the_observer_observes_every_set_and_adds_none(self):
        cost = [1.0] * 7 + [3.0]
        self.run_ranks(FULL, cost=cost)
        plain = [list(self.replays(r)[0]["sets"]) for r in range(TP)]
        ops_plain = len(self.ops()[0])
        self.dir = os.path.join(self.dir, "obs")
        os.makedirs(self.dir)
        self.run_ranks({**FULL, **OBS}, cost=cost)
        for r in range(TP):
            x = self.replays(r)[0]
            self.assertEqual(list(x["sets"]), plain[r])
            self.assertEqual([s["obs"]["status"] for s in x["sets"].values()], ["ok"] * len(plain[r]))
        self.assertEqual(len(self.ops()[0]), ops_plain)

    def test_a_failing_observer_costs_the_observation_not_the_set(self):
        class Broken:
            def submit(self, event, l0):
                raise RuntimeError("queue gone")

        self.run_ranks({**BASE, **OBS}, mod_hook=lambda r, m: setattr(m._HC_REPLAY, "observer", lambda device: Broken()))
        for r in range(TP):
            (x,) = self.replays(r)
            self.assertEqual(x["stop"], "mode_base")
            for name in ("base0", "base1", "obs_on"):
                self.assertEqual(x["sets"][name]["obs"]["status"], "error", name)
                self.assertIn("queue gone", x["sets"][name]["obs"]["error"])
                self.assertTrue(x["sets"][name]["gather_equal"])

    def test_the_observer_off_leaves_the_lines_as_they_were(self):
        seen = []
        self.run_ranks(BASE, mod_hook=lambda r, m: seen.append(m._HC_REPLAY))
        for r in range(TP):
            for s in self.replays(r)[0]["sets"].values():
                self.assertNotIn("obs", s)
        self.assertTrue(all(rep._observer is None and not rep.obs for rep in seen))
        self.assertIs(self.lines(kind="meta")[0]["dsa_replay_obs"], False)
        self.assertNotIn("obs_clock", self.lines(kind="meta")[0])

    def test_the_variable_needs_a_replay_to_do_anything(self):
        m = self.load({"SGLANG_HC_DSA_SPLIT_LAYERS": "1,3", **OBS})
        self.assertIsNone(m._HC_REPLAY)
        self.assertIs(m._HC_TOPK_COMPARE.extra_meta["dsa_replay_obs"], False)


class MetaTest(ReplayTest):
    def test_the_clock_identity_is_in_meta(self):
        m = self.load({**BASE, **OBS})
        meta = m._HC_TOPK_COMPARE.extra_meta
        self.assertIs(meta["dsa_replay_obs"], True)
        self.assertEqual(meta["obs_clock"], "CLOCK_MONOTONIC")
        for key in ("obs_boot_id", "obs_time_ns", "obs_host"):
            self.assertTrue(meta[key], key)

    def test_what_cannot_be_read_is_null(self):
        m = self.load({**BASE, **OBS})
        with mock.patch("builtins.open", side_effect=OSError), mock.patch("os.readlink", side_effect=OSError):
            meta = m.hc_obs_meta()
        self.assertEqual((meta["obs_boot_id"], meta["obs_time_ns"]), (None, None))
        self.assertEqual(meta["obs_clock"], "CLOCK_MONOTONIC")


if __name__ == "__main__":
    unittest.main()
