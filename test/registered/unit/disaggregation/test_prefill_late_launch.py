"""The prefill late-launch pacer sleeps until shortly before the in-flight
forward ends, and never when it cannot tell when that is."""

import unittest

from sglang.srt.disaggregation.late_launch import (
    MAX_WAIT_S,
    MIN_SAMPLES,
    PrefillLateLaunchPacer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

LEAD_S = 0.08
SECONDS_PER_TOKEN = 1e-5  # a 32,768-token batch takes 0.328 s


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class FakeEvent:
    """A finished CUDA event stamped with the time (seconds) it ran at."""

    def __init__(self, at, done=True):
        self.at = at
        self.done = done

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return (other.at - self.at) * 1000.0


class PacerCase(CustomTestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.pacer = PrefillLateLaunchPacer(LEAD_S, self.clock, self.clock.sleep)

    def run_batch(self, tokens):
        """Launch one forward and see its result right when it ends."""
        start = self.clock()
        self.pacer.on_launch(tokens, FakeEvent(start), FakeEvent(start + tokens * SECONDS_PER_TOKEN))
        self.clock.now += tokens * SECONDS_PER_TOKEN
        self.pacer.on_result(blocked=True)

    def learn(self):
        for _ in range(MIN_SAMPLES):
            self.run_batch(32768)

    def launch(self, tokens):
        start = self.clock()
        self.pacer.on_launch(tokens, FakeEvent(start), FakeEvent(start + 1.0, done=False))


class TestExpectedWait(PacerCase):
    def test_no_wait_before_the_rate_is_known(self):
        for _ in range(MIN_SAMPLES - 1):
            self.run_batch(32768)
        self.launch(32768)
        self.assertEqual(self.pacer.expected_wait_s(), 0.0)

    def test_no_wait_without_a_forward_in_flight(self):
        self.learn()
        self.assertEqual(self.pacer.expected_wait_s(), 0.0)

    def test_no_wait_with_two_forwards_in_flight(self):
        self.learn()
        self.launch(32768)
        self.launch(32768)
        self.assertEqual(self.pacer.expected_wait_s(), 0.0)

    def test_waits_until_lead_before_the_expected_end(self):
        self.learn()
        self.launch(32768)
        self.assertAlmostEqual(
            self.pacer.expected_wait_s(), 32768 * SECONDS_PER_TOKEN - LEAD_S
        )

    def test_wait_shrinks_as_time_passes_and_stops_at_zero(self):
        self.learn()
        self.launch(32768)
        self.clock.now += 0.1
        self.assertAlmostEqual(
            self.pacer.expected_wait_s(), 32768 * SECONDS_PER_TOKEN - LEAD_S - 0.1
        )
        self.clock.now += 1.0
        self.assertEqual(self.pacer.expected_wait_s(), 0.0)

    def test_shorter_batch_waits_proportionally_less(self):
        self.learn()
        self.launch(8192)
        self.assertAlmostEqual(
            self.pacer.expected_wait_s(), 8192 * SECONDS_PER_TOKEN - LEAD_S
        )

    def test_gpu_start_follows_the_newest_result_not_the_launch(self):
        # The forward launched behind a running one starts when that one ends.
        self.learn()
        launched_at = self.clock()
        self.launch(32768)
        self.clock.now += 0.2
        self.pacer.on_result(blocked=True)  # the first forward's result is seen
        self.launch(32768)
        self.assertGreater(self.clock(), launched_at)
        self.assertAlmostEqual(
            self.pacer.expected_wait_s(), 32768 * SECONDS_PER_TOKEN - LEAD_S
        )

    def test_unknown_token_count_never_waits_and_is_not_learned(self):
        self.learn()
        self.launch(None)
        self.assertEqual(self.pacer.expected_wait_s(), 0.0)

    def test_wait_is_capped(self):
        self.learn()
        self.launch(10_000_000)
        self.assertEqual(self.pacer.expected_wait_s(), MAX_WAIT_S)


class TestWait(PacerCase):
    def test_sleeps_to_the_deadline_when_the_forward_keeps_running(self):
        self.learn()
        self.launch(32768)
        start = self.clock()
        expected = self.pacer.expected_wait_s()
        self.pacer.wait(lambda: False)
        self.assertAlmostEqual(self.clock() - start, expected, places=6)

    def test_wakes_as_soon_as_the_forward_has_finished(self):
        self.learn()
        self.launch(32768)
        start = self.clock()
        self.pacer.wait(lambda: self.clock() - start >= 0.05)
        self.assertLess(self.clock() - start, 0.06)

    def test_does_not_sleep_when_nothing_is_known(self):
        self.launch(32768)
        start = self.clock()
        self.pacer.wait(lambda: False)
        self.assertEqual(self.clock(), start)


if __name__ == "__main__":
    unittest.main()
