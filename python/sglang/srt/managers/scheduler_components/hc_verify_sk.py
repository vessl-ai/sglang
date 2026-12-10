"""Diagnostic record of each VERIFY iteration's summed context length (INF-1080).

Off unless ``SGLANG_HC_VERIFY_SK_DIR`` names a directory, and then it writes
only while the profiler's detailed step-span annotations are on. Under spec v2
overlap with a backend that keeps no CPU ``seq_lens`` (``dsa``), the VERIFY
step span carries no ``g_sk``; this records the same quantity from what the
scheduler already has on CPU when it settles the iteration's result: the sum,
over the iteration's batch rows, of ``req.kv.kv_committed_len`` right before
that iteration's accepted tokens are committed. No CUDA call is made.

One JSON line per spec-v2 decode result into ``<dir>/verify-sk-rank<rank>.jsonl``:

    {"type": "verify_sk", "rank", "iter", "bs", "sk", "n_summed", "missing", "t"}

``iter`` is the batch's ``forward_iter``, which the step span names as
``iter=<n>``. ``sk`` is null when any row's length cannot be read as it was at
that iteration; ``missing`` then names the first such row's reason and
``n_summed`` counts the rows that could be read. The first line of a file
written by one process, at its first recorded iteration, is
``{"type": "clock", "rank", "t", "perf_counter"}``.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import time
from typing import List, Optional

from sglang.srt.model_executor.step_span_utils import detailed_annotations_enabled

logger = logging.getLogger(__name__)

VERIFY_SK_DIR_ENV = "SGLANG_HC_VERIFY_SK_DIR"

# Set on a Req after its row was settled: (epoch, forward_iter, kv_committed_len,
# retraction_count). Read back at the request's next recorded iteration.
_STAMP = "_hc_verify_sk_stamp"


class VerifySkRecorder:
    flush_interval_s = 1.0

    @classmethod
    def from_env(cls, rank: int) -> Optional["VerifySkRecorder"]:
        directory = os.environ.get(VERIFY_SK_DIR_ENV)
        if not directory:
            return None
        return cls(directory, rank)

    def __init__(self, directory: str, rank: int):
        self.rank = rank
        self.path = os.path.join(directory, f"verify-sk-rank{rank}.jsonl")
        self.stopped = False
        self._file = None
        # A recording window is one stretch of detailed annotations; stamps of
        # an earlier window say nothing about lengths in a later one.
        self._epoch = 0
        self._active = False
        self._last_flush = time.monotonic()
        self._directory = directory
        # The file is opened, and its clock line written, at the first recorded
        # iteration: a process that never profiles leaves no file.
        logger.info(
            "%s applied: VERIFY sk of rank %d goes to %s",
            VERIFY_SK_DIR_ENV,
            rank,
            self.path,
        )
        atexit.register(self.close)

    def _open(self) -> None:
        os.makedirs(self._directory, exist_ok=True)
        self._file = open(self.path, "a", encoding="utf-8")
        self._write(
            {
                "type": "clock",
                "rank": self.rank,
                "t": time.time(),
                "perf_counter": time.perf_counter(),
            }
        )

    def _stop(self, exc: BaseException) -> None:
        self.stopped = True
        logger.warning("VERIFY sk record stopped, cannot write %s: %s", self.path, exc)

    def _write(self, line: dict) -> None:
        self._file.write(json.dumps(line, separators=(",", ":")) + "\n")

    def before_commit(self, batch, still_in_batch_rows: List[bool], num_rows: int) -> bool:
        """Called before the iteration's accepted tokens are committed. Writes the
        iteration's line and returns whether ``after_commit`` should stamp rows."""
        if self.stopped:
            return False
        if not detailed_annotations_enabled():
            if self._active:
                # The window closed: its lines reach the file now, not at exit.
                self._active = False
                try:
                    self._file.flush()
                except (OSError, ValueError) as exc:
                    self._stop(exc)
            return False
        if not self._active:
            self._active = True
            self._epoch += 1
        if self._file is None:
            try:
                self._open()
            except OSError as exc:
                self._stop(exc)
                return False

        reqs = batch.reqs
        it = batch.forward_iter
        bs = len(reqs)
        missing = None
        total = 0
        n_summed = 0
        if it is None:
            missing = "no_iter"
        elif num_rows != bs or len(still_in_batch_rows) != bs:
            missing = "bs_mismatch"
        else:
            for req, still in zip(reqs, still_in_batch_rows):
                reason = self._row_reason(req, still, it)
                if not still:
                    # The row leaves; a stamp kept past here would be compared
                    # against a length this request reaches after re-admission.
                    setattr(req, _STAMP, None)
                if reason is None:
                    total += req.kv.kv_committed_len
                    n_summed += 1
                elif missing is None:
                    missing = reason
        line = {
            "type": "verify_sk",
            "rank": self.rank,
            "iter": it,
            "bs": bs,
            "sk": total if missing is None else None,
            "n_summed": n_summed,
            "missing": missing,
            "t": time.time(),
        }
        try:
            self._write(line)
            now = time.monotonic()
            if now - self._last_flush >= self.flush_interval_s:
                self._file.flush()
                self._last_flush = now
        except (OSError, ValueError) as exc:
            self._stop(exc)
            return False
        return it is not None

    def _row_reason(self, req, still: bool, it: int) -> Optional[str]:
        if req.is_retracted:
            return "retracted"
        if not still and not req.finished():
            return "left_batch"
        stamp = getattr(req, _STAMP, None)
        if stamp is not None and stamp[0] == self._epoch and stamp[3] == req.retraction_count:
            if stamp[1] >= it:
                return "overlap_advanced"
            if stamp[2] != req.kv.kv_committed_len:
                return "changed"
        return None

    def after_commit(self, batch, still_in_batch_rows: List[bool]) -> None:
        """Called after the iteration's commits: stamp each row still in the batch
        with the length it now holds, for the check at its next iteration."""
        it = batch.forward_iter
        for req, still in zip(batch.reqs, still_in_batch_rows):
            if still:
                setattr(
                    req,
                    _STAMP,
                    (self._epoch, it, req.kv.kv_committed_len, req.retraction_count),
                )

    def close(self) -> None:
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
            self._file = None
