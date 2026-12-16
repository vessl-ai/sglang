"""Late launch of the second in-flight prefill forward (INF-1217).

The prefill overlap loop keeps two forwards in flight. The second one is
selected right after the first starts, so its batch composition is fixed one
batch time earlier than the GPU needs it. The pacer lets the loop sleep until
shortly before the in-flight forward is expected to finish, then take new
requests and select the next batch. Sleeping is not a decision: it depends only
on the result queue length, so every rank takes the same path and the ranks meet
again at the first collective of intake.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Deque, Optional

logger = logging.getLogger(__name__)

# Batches whose rate is averaged, and the batches needed before sleeping at all.
RATE_WINDOW = 32
MIN_SAMPLES = 4
# Never sleep longer than this, whatever the estimate says.
MAX_WAIT_S = 2.0
# Granularity of the wait for an early finish of the in-flight forward.
POLL_S = 0.001
LOG_EVERY = 200


@dataclass
class _InFlight:
    tokens: Optional[int]
    launched_at: float
    start_event: object
    end_event: object


class PrefillLateLaunchPacer:
    def __init__(
        self,
        lead_s: float,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.lead_s = lead_s
        self._clock = clock
        self._sleep = sleep
        self._in_flight: Deque[_InFlight] = deque()
        # (tokens, seconds on the forward stream) of finished batches.
        self._samples: Deque[tuple] = deque(maxlen=RATE_WINDOW)
        # When the newest finished result was seen: the GPU start of the next batch.
        self._last_seen_at = 0.0
        self._prev_end_event = None
        self._stat = _Stats()

    def on_launch(self, tokens, start_event, end_event) -> None:
        self._in_flight.append(
            _InFlight(tokens, self._clock(), start_event, end_event)
        )

    def on_result(self, blocked: bool) -> None:
        """The oldest forward finished; `blocked` means the wait had to block."""
        seen_at = self._clock()
        done = self._in_flight.popleft()
        if blocked:
            self._stat.blocked += 1
        if done.tokens and done.end_event.query():
            seconds = done.start_event.elapsed_time(done.end_event) / 1000.0
            self._samples.append((done.tokens, seconds))
            self._stat.batch_seconds += seconds
            self._stat.batches += 1
            if self._prev_end_event is not None:
                gap = self._prev_end_event.elapsed_time(done.start_event) / 1000.0
                self._stat.gap_seconds += max(gap, 0.0)
        self._prev_end_event = done.end_event
        self._last_seen_at = seen_at
        if self._stat.batches and self._stat.batches % LOG_EVERY == 0:
            self._stat.log(self.lead_s)
            self._stat = _Stats()

    def expected_wait_s(self) -> float:
        """Seconds to sleep before taking requests; 0 when nothing is known."""
        if len(self._in_flight) != 1 or len(self._samples) < MIN_SAMPLES:
            return 0.0
        flight = self._in_flight[0]
        if not flight.tokens:
            return 0.0
        total_tokens = sum(t for t, _ in self._samples)
        rate = sum(s for _, s in self._samples) / total_tokens
        gpu_start = max(flight.launched_at, self._last_seen_at)
        expected_end = gpu_start + rate * flight.tokens
        return min(max(expected_end - self.lead_s - self._clock(), 0.0), MAX_WAIT_S)

    def wait(self, finished: Callable[[], bool]) -> None:
        """Sleep until shortly before the in-flight forward ends, or until it did."""
        seconds = self.expected_wait_s()
        if seconds <= 0.0:
            return
        deadline = self._clock() + seconds
        slept_from = self._clock()
        early = False
        while True:
            remaining = deadline - self._clock()
            if remaining <= 0.0:
                break
            if finished():
                early = True
                break
            self._sleep(min(POLL_S, remaining))
        self._stat.waits += 1
        self._stat.wait_seconds += self._clock() - slept_from
        self._stat.early += early


@dataclass
class _Stats:
    waits: int = 0
    early: int = 0
    blocked: int = 0
    batches: int = 0
    wait_seconds: float = 0.0
    batch_seconds: float = 0.0
    gap_seconds: float = 0.0

    def log(self, lead_s: float) -> None:
        batches = max(self.batches, 1)
        waits = max(self.waits, 1)
        logger.info(
            "Prefill late launch: batches=%d waits=%d finished_before_deadline=%d "
            "result_waits_blocked=%d mean_wait_ms=%.1f mean_batch_ms=%.1f "
            "mean_gap_before_batch_ms=%.2f lead_ms=%.0f",
            self.batches,
            self.waits,
            self.early,
            self.blocked,
            1000.0 * self.wait_seconds / waits,
            1000.0 * self.batch_seconds / batches,
            1000.0 * self.gap_seconds / batches,
            1000.0 * lead_s,
        )
