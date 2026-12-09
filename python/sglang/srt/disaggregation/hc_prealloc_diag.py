"""Diagnostic record of why PD decode requests wait for preallocation. Off unless
``SGLANG_HC_PREALLOC_DIAG_DIR`` names a directory; then the decode process at
attention-TP rank 0 of each attention-DP group writes
``<dir>/prealloc-diag-dp<dp_rank>-pid<pid>.jsonl``.

Each ``move_preallocated`` call is one round. At the end of a round every request
that was in the prealloc queue gets a state; a ``span`` line is written only when
a request's state changes, closing the span of its previous state. States:

- ``handshake``: not ``waiting_for_input`` yet, skipped;
- ``reject:<reason>``: checked, and the loop broke on it (``metadata``,
  ``host_pool``, ``req_slot``, ``mamba``, ``hisparse``, ``kv``);
- ``skip:lora``: the LoRA check continued past it;
- ``behind``: after the request the loop broke on, so not checked
  (``by_rid``, ``by_reason`` name that request and its state);
- ``skip:pp``: not in this round's PP consensus;
- ``admitted``, ``failed`` (``why`` is ``abort`` or ``reclaim``), ``gone``: the
  request left the queue; one line with ``t0 == t1``, and its memory is dropped.

A ``reject:kv`` span carries ``first`` and ``worst`` (the snapshot of its first
round and of its round with the largest ``full_required_for_admission -
full_allocatable_tokens``). What that difference means depends on the
allocator (``mem_cache.capacity.shares_memory``):

- pools of their own (``shares_memory`` False; ``usage`` and ``page_demands``
  are null): ``full_allocatable_tokens`` is the owner's available tokens (plus
  the evictable ones with the decode radix cache) less what the round holds
  back (decode reservations, retracted requests, HiCache restores), and the
  check is ``demand.full_tokens <= full_allocatable_tokens``, so the
  difference is the tokens the request lacked;
- a shared memory (``ChainAllocator``, ``shares_memory`` True): every budget
  counts from zero, so ``full_allocatable_tokens`` is minus what the round
  holds back, ``prealloc_fits`` adds that to the demand, and the difference is
  the owner demand charged (the request's tokens plus the held-back ones), not
  a deficit. Per band, ``page_demands`` (pages charged) against ``usage``
  (``[capacity, available estimate]``) shows which band ran short; that
  estimate counts neither what eviction would reclaim nor whether the layout
  (``feasible``) places the pages.

The first line is a ``clock`` line; ``t``, ``t0`` and ``t1`` are
``time.monotonic_ns()``. A ``round`` line is written when a round's counts differ
from the previous round's; ``same`` counts the rounds skipped since the last one.
Recording never raises into the scheduler: a failure drops the record.

Lookahead (INF-1093), on when ``SGLANG_HC_PREALLOC_LOOKAHEAD=<K>`` is 1 or more
as well (``clock`` carries ``lookahead``: K, 0 when off; a value that is not a
non-negative integer is warned about and taken as 0). In a round whose loop
breaks on a KV reservation refusal, the first K queue entries behind the refused
request (``by_rid``) that the round did not remove are each judged alone, in the
refused request's place, on that round's budgets: the checks the loop would have
made had it continued, in its order, with no budget taken between candidates and
nothing allocated, evicted, locked or reclaimed. A ``lookahead`` line holds
``t0``, ``t1``, ``rounds``, ``by_rid``, ``k``, ``skipped``, ``cands`` (``rid``,
``pos``, ``verdict``, ``queued_t``: the round it was first seen in the queue,
``ready_t``: the first round it was ``waiting_for_input``, or null),
``verdicts`` (count per verdict in one round), ``cost_ns`` and ``cost_max_ns``
(the judging time summed over and the largest in its rounds). Consecutive rounds
with the same ``by_rid``, ``skipped`` and (rid, verdict) list fold into one line;
the line is written when a different one comes, when a round does not break on
KV, and at ``close``. ``skipped`` is null when judged, ``pp`` under PP consensus
or pipeline-stage capacity, ``radix`` with the decode radix cache (a candidate's
prefix would have to be locked), ``error`` when the round's lookahead failed;
skipped rounds have no ``cands``. So the KV-stopped ``round`` count less the
``lookahead`` ``rounds`` is what was not looked at. Verdicts, the first unmet
condition:

- ``handshake``: not ``waiting_for_input`` yet (counted as a candidate);
- ``metadata``, ``req_slot``, ``hisparse``: no free metadata buffer, request
  slot, or HiSparse budget;
- ``lora``: the LoRA drainer holds the adapter; ``lora_unknown``: the adapter is
  not running and asking whether it loads would start loading it;
- ``host_path``: the request would take the host receive path, whose
  preallocation is not tried;
- ``mamba``: its state slots do not fit and nothing evictable holds state;
  ``mamba_unknown``: they do not fit without eviction, or no read answers it
  without changing the allocator;
- ``kv``: the KV reservation does not fit; ``kv_unknown``: the state free group
  holds slots a capacity read would free first, so it was not asked;
- ``fit``: every condition holds; ``error``: judging it raised.
"""

from __future__ import annotations

import atexit
import json
import logging
import os
import time
from typing import Any, Callable, Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

PREALLOC_DIAG_DIR_ENV = "SGLANG_HC_PREALLOC_DIAG_DIR"
PREALLOC_LOOKAHEAD_ENV = "SGLANG_HC_PREALLOC_LOOKAHEAD"

FLUSH_LINES = 256
FLUSH_INTERVAL_NS = 1_000_000_000

TERMINAL = ("admitted", "failed", "gone")


def create(queue) -> Optional["PreallocDiag"]:
    """The recorder of a ``DecodePreallocQueue``, or None when it is off."""
    directory = os.environ.get(PREALLOC_DIAG_DIR_ENV, "")
    if not directory:
        return None
    from sglang.srt.runtime_context import get_disagg, get_parallel

    if get_disagg().disaggregation_mode != "decode":
        return None
    parallel = get_parallel()
    if parallel.attn_tp_rank != 0:
        return None
    try:
        return PreallocDiag(
            directory,
            tp_rank=parallel.tp_rank,
            dp_rank=parallel.attn_dp_rank,
            page_size=queue.token_to_kv_pool_allocator.page_size,
            extra_slots=get_disagg().disaggregation_decode_extra_slots,
            max_running_requests=queue.scheduler.max_running_requests,
            metadata_slots=queue.req_to_metadata_buffer_idx_allocator.size,
            req_slots=queue.req_to_token_pool.size,
            lookahead=lookahead_k(),
        )
    except Exception as exc:
        logger.warning("Prealloc diag off, cannot start: %r", exc)
        return None


def lookahead_k() -> int:
    """K from ``SGLANG_HC_PREALLOC_LOOKAHEAD``: 0 when unset, and when it is not a
    non-negative integer (with a warning)."""
    raw = os.environ.get(PREALLOC_LOOKAHEAD_ENV, "").strip()
    if not raw:
        return 0
    try:
        k = int(raw)
    except ValueError:
        k = -1
    if k < 0:
        logger.warning(
            "%s=%r is not a non-negative integer; lookahead off",
            PREALLOC_LOOKAHEAD_ENV,
            raw,
        )
        return 0
    return k


def state_free_group_open(allocator) -> bool:
    """Whether the allocator's state band holds frees in an open group, which a
    capacity read of a chain allocator settles first (a state change)."""
    state = getattr(allocator, "mamba_allocator", None)
    return bool(state is not None and getattr(state, "free_group", None))


def kv_snapshot(
    allocator,
    evictable: Dict[str, int],
    demand,
    *,
    full_required_for_admission: int,
    required_alloc_tokens: int,
    fill_len: int,
    l1_prefix_len: int,
    decode_prefix_len: int,
    state_slots: int,
    window_admission_tokens: Optional[Dict[str, int]],
    full_allocatable_tokens: int,
    window_allocatable_tokens: Optional[Dict[str, int]],
) -> Dict[str, Any]:
    """The values behind a KV reservation refusal. ``demand`` is what
    ``_prealloc_reservation_fits`` was asked; it is adjusted for negative budgets
    as ``prealloc_fits`` does, without asking ``admits`` again. Call outside any
    ``capacity_decision``: ``usage`` reads availability estimates."""
    windows = dict(demand.window_tokens)
    for name, budget in (window_allocatable_tokens or {}).items():
        windows[name] = windows.get(name, 0) + max(0, -budget)
    adjusted = type(demand)(
        demand.full_tokens + max(0, -full_allocatable_tokens),
        windows,
        demand.state_slots,
        demand.request_rows,
    )
    usage = getattr(allocator, "usage", None)
    page_demands = getattr(allocator, "page_demands", None)
    return {
        "full_required_for_admission": int(full_required_for_admission),
        "required_alloc_tokens": int(required_alloc_tokens),
        "fill_len": int(fill_len),
        "l1_prefix_len": int(l1_prefix_len),
        "decode_prefix_len": int(decode_prefix_len),
        "state_slots": int(state_slots),
        "window_admission_tokens": _ints(window_admission_tokens),
        "full_allocatable_tokens": int(full_allocatable_tokens),
        "window_allocatable_tokens": _ints(window_allocatable_tokens),
        "demand": {
            "full_tokens": int(adjusted.full_tokens),
            "window_tokens": _ints(adjusted.window_tokens),
            "state_slots": int(adjusted.state_slots),
            "request_rows": int(adjusted.request_rows),
        },
        "evictable": _ints(evictable),
        "usage": (
            {name: [int(c), int(a)] for name, (c, a) in usage().items()}
            if usage is not None
            else None
        ),
        "page_demands": _ints(page_demands(adjusted)) if page_demands else None,
    }


def mamba_slots(pool_stats_observer) -> Optional[Dict[str, int]]:
    """The state sub-pool's free and total slots, as the batch log's
    ``mamba num`` and ``mamba usage`` read them; None without one or on error."""
    try:
        for sub_pool in pool_stats_observer.storage.usage():
            if sub_pool.metrics == "mamba":
                return {
                    "available": int(sub_pool.available),
                    "total": int(sub_pool.capacity),
                }
    except Exception:
        logger.debug("Prealloc diag dropped a Mamba read", exc_info=True)
    return None


def _ints(mapping) -> Optional[Dict[str, int]]:
    if mapping is None:
        return None
    return {str(k): int(v) for k, v in mapping.items()}


def _shortfall(snapshot_or_values: Dict[str, int]) -> int:
    return max(
        0,
        snapshot_or_values["full_required_for_admission"]
        - snapshot_or_values["full_allocatable_tokens"],
    )


class _Span:
    __slots__ = ("state", "key", "t0", "rounds", "pos", "qlen", "extra", "worst_short")

    def __init__(self, state, key, t0, pos, qlen, extra):
        self.state = state
        self.key = key
        self.t0 = t0
        self.rounds = 1
        self.pos = pos
        self.qlen = qlen
        self.extra = extra
        self.worst_short = -1


class PreallocDiag:
    def __init__(
        self,
        directory: str,
        *,
        tp_rank: int,
        dp_rank: int,
        page_size: int,
        extra_slots: Optional[int],
        max_running_requests: Optional[int],
        metadata_slots: int,
        req_slots: int,
        lookahead: int = 0,
        clock: Callable[[], int] = time.monotonic_ns,
    ):
        self._clock = clock
        self.lookahead_k = 0
        self.path = os.path.join(
            directory, f"prealloc-diag-dp{dp_rank}-pid{os.getpid()}.jsonl"
        )
        self._lines: List[str] = []
        self._last_flush_ns = clock()
        self._spans: Dict[str, _Span] = {}
        # This round's notes, by rid: (state, extra, counted as checked).
        self._notes: Dict[str, tuple] = {}
        self._stop: Optional[tuple] = None  # (rid, state)
        self._last_round: Optional[tuple] = None
        self._last_round_t = 0
        self._same = 0
        self._file = None
        self._broken = False
        # Lookahead: first-seen and first-ready times by rid, the folded line
        # pending (its key, its record), and whether this round looked.
        self._queued_t: Dict[str, int] = {}
        self._ready_t: Dict[str, int] = {}
        self._la: Optional[tuple] = None
        self._looked = False
        try:
            self._file = open(self.path, "a", encoding="utf-8")
        except OSError as exc:
            self._broken = True
            logger.warning("Prealloc diag off, cannot open %s: %s", self.path, exc)
            return
        self._append(
            {
                "type": "clock",
                "pid": os.getpid(),
                "tp_rank": tp_rank,
                "dp_rank": dp_rank,
                "wall_minus_mono_ns": time.time_ns() - time.monotonic_ns(),
                "page_size": page_size,
                "extra_slots": extra_slots,
                "max_running_requests": max_running_requests,
                "metadata_slots": metadata_slots,
                "req_slots": req_slots,
                "lookahead": lookahead,
            }
        )
        logger.info(
            "%s applied: prealloc wait diagnosis of DP rank %d goes to %s",
            PREALLOC_DIAG_DIR_ENV,
            dp_rank,
            self.path,
        )
        if lookahead > 0:
            self.lookahead_k = lookahead
            logger.info(
                "%s applied: KV-stopped rounds judge the next %d requests of DP rank %d",
                PREALLOC_LOOKAHEAD_ENV,
                lookahead,
                dp_rank,
            )
        atexit.register(self.close)

    # -- writing --------------------------------------------------------------

    def _append(self, record: dict) -> None:
        self._lines.append(json.dumps(record, separators=(",", ":")))
        if (
            len(self._lines) >= FLUSH_LINES
            or self._clock() - self._last_flush_ns >= FLUSH_INTERVAL_NS
        ):
            self.flush()

    def flush(self) -> None:
        self._last_flush_ns = self._clock()
        if self._broken or not self._lines:
            self._lines.clear()
            return
        try:
            self._file.write("\n".join(self._lines) + "\n")
            self._file.flush()
        except (OSError, ValueError) as exc:
            self._broken = True
            logger.warning("Prealloc diag stopped, cannot write %s: %s", self.path, exc)
        self._lines.clear()

    def close(self) -> None:
        if self._same and not self._broken:
            # The last skipped round, so the rounds the lines count stay whole.
            self._write_round(self._last_round_t, self._last_round, self._same - 1)
        if not self._broken:
            self._flush_lookahead()
        self.flush()
        if self._file is not None:
            try:
                self._file.close()
            except OSError:
                pass
        self._broken = True

    # -- one round's notes, from move_preallocated ------------------------------

    def begin_round(self) -> None:
        self._notes = {}
        self._stop = None
        self._looked = False

    def failed(self, rid: str, why: str) -> None:
        self._notes[rid] = ("failed", {"why": why}, why != "abort")

    def skip_lora(self, rid: str) -> None:
        self._notes[rid] = ("skip:lora", {}, True)

    def reject(self, rid: str, reason: str, **extra) -> None:
        state = "reject:" + reason
        self._notes[rid] = (state, extra, True)
        self._stop = (rid, state)

    def reject_kv(self, rid: str, values: Dict[str, int], snapshot: Callable[[], dict]) -> None:
        """``values`` holds the two budgets the shortfall is computed from;
        ``snapshot`` is called only for a span's first round or a larger shortfall."""
        try:
            short = _shortfall(values)
            span = self._spans.get(rid)
            if span is None or span.state != "reject:kv" or short > span.worst_short:
                taken = snapshot()
            else:
                taken = None
            self.reject(rid, "kv", _kv=(short, taken))
        except Exception:
            self.reject(rid, "kv")

    def admitted(
        self,
        rid: str,
        fill_len: int,
        l1_prefix_len: Optional[int],
        decode_prefix_len: Optional[int],
    ) -> None:
        self._notes[rid] = (
            "admitted",
            {
                "fill_len": fill_len,
                "l1_prefix_len": l1_prefix_len,
                "decode_prefix_len": decode_prefix_len,
            },
            True,
        )

    def end_round(self, queue: Iterable, rids_to_check: Optional[set]) -> None:
        try:
            self._end_round(list(queue), rids_to_check)
        except Exception:
            logger.debug("Prealloc diag dropped a round", exc_info=True)
        if self.lookahead_k:
            try:
                self._lookahead_end_round(list(queue))
            except Exception:
                logger.debug("Prealloc diag dropped a lookahead round", exc_info=True)

    # -- lookahead ----------------------------------------------------------------

    def lookahead(
        self,
        by_rid: str,
        candidates: Callable[[], Any],
        verdict: Callable[[Any], str],
    ) -> None:
        """One KV-stopped round's lookahead. ``candidates`` returns a skip reason
        or the (position, decode request) pairs to judge; ``verdict`` judges one.
        Never raises."""
        try:
            t0 = self._clock()
            self._looked = True
            try:
                found = candidates()
                if isinstance(found, str):
                    skipped, cands = found, []
                else:
                    skipped, cands = None, []
                    for pos, decode_req in found:
                        cands.append(self._judge(pos, decode_req, verdict, t0))
            except Exception:
                logger.debug("Prealloc diag lookahead failed", exc_info=True)
                skipped, cands = "error", []
            self._fold_lookahead(by_rid, skipped, cands, t0, self._clock() - t0)
        except Exception:
            logger.debug("Prealloc diag dropped a lookahead", exc_info=True)

    def _judge(self, pos, decode_req, verdict, t) -> Dict[str, Any]:
        rid = decode_req.req.rid
        try:
            judged = verdict(decode_req)
        except Exception:
            logger.debug("Prealloc diag lookahead verdict failed", exc_info=True)
            judged = "error"
        queued_t = self._queued_t.setdefault(rid, t)
        if decode_req.waiting_for_input:
            self._ready_t.setdefault(rid, t)
        return {
            "rid": rid,
            "pos": pos,
            "verdict": judged,
            "queued_t": queued_t,
            "ready_t": self._ready_t.get(rid),
        }

    def _fold_lookahead(self, by_rid, skipped, cands, t, cost) -> None:
        key = (by_rid, skipped, tuple((c["rid"], c["verdict"]) for c in cands))
        if self._la is not None and self._la[0] == key:
            record = self._la[1]
            record["rounds"] += 1
            record["t1"] = t
            record["cost_ns"] += cost
            record["cost_max_ns"] = max(record["cost_max_ns"], cost)
            return
        self._flush_lookahead()
        verdicts: Dict[str, int] = {}
        for c in cands:
            verdicts[c["verdict"]] = verdicts.get(c["verdict"], 0) + 1
        self._la = (
            key,
            {
                "type": "lookahead",
                "t0": t,
                "t1": t,
                "rounds": 1,
                "by_rid": by_rid,
                "k": self.lookahead_k,
                "skipped": skipped,
                "cands": cands,
                "verdicts": verdicts,
                "cost_ns": cost,
                "cost_max_ns": cost,
            },
        )

    def _flush_lookahead(self) -> None:
        if self._la is not None:
            record, self._la = self._la[1], None
            self._append(record)

    def _lookahead_end_round(self, queue: List) -> None:
        if not self._looked:
            # Not broken on KV, or ran to its end: the folded line is complete.
            self._flush_lookahead()
        t = self._clock()
        notes = self._notes
        present = set()
        for decode_req in queue:
            rid = decode_req.req.rid
            note = notes.get(rid)
            if note is not None and note[0] in TERMINAL:
                continue
            present.add(rid)
            self._queued_t.setdefault(rid, t)
            if decode_req.waiting_for_input:
                self._ready_t.setdefault(rid, t)
        for times in (self._queued_t, self._ready_t):
            for rid in [r for r in times if r not in present]:
                del times[rid]

    # -- the state machine ------------------------------------------------------

    def _end_round(self, queue: List, rids_to_check: Optional[set]) -> None:
        t = self._clock()
        qlen = len(queue)
        notes = self._notes
        ready = checked = admitted = 0
        seen = set()
        for pos, decode_req in enumerate(queue):
            rid = decode_req.req.rid
            seen.add(rid)
            waiting = bool(decode_req.waiting_for_input)
            ready += waiting
            note = notes.get(rid)
            if note is not None:
                state, extra, counted = note
                checked += counted
                admitted += state == "admitted"
            elif rids_to_check is not None and rid not in rids_to_check:
                state, extra = "skip:pp", {}
            elif not waiting:
                state, extra = "handshake", {}
            elif self._stop is not None:
                state = "behind"
                extra = {"by_rid": self._stop[0], "by_reason": self._stop[1]}
            else:
                # Not reached by a loop that ran to its end; keep the old span.
                continue
            self._advance(rid, state, extra, t, pos, qlen)
        for rid in [r for r in self._spans if r not in seen]:
            self._advance(rid, "gone", {}, t, None, qlen)

        stop = self._stop[1][len("reject:") :] if self._stop is not None else None
        counts = (qlen, ready, checked, admitted, stop)
        self._last_round_t = t
        if counts == self._last_round:
            self._same += 1
            return
        self._write_round(t, counts, self._same)
        self._last_round = counts
        self._same = 0

    def _write_round(self, t: int, counts: tuple, same: int) -> None:
        qlen, ready, checked, admitted, stop = counts
        self._append(
            {
                "type": "round",
                "t": t,
                "qlen": qlen,
                "ready": ready,
                "checked": checked,
                "admitted": admitted,
                "stop": stop,
                "same": same,
            }
        )

    def _advance(self, rid, state, extra, t, pos, qlen) -> None:
        kv = extra.pop("_kv", None) if state == "reject:kv" else None
        key = (state, extra.get("by_rid"), extra.get("by_reason"))
        span = self._spans.get(rid)
        if span is not None and span.key == key and state not in TERMINAL:
            span.rounds += 1
            if kv is not None and kv[1] is not None and kv[0] > span.worst_short:
                span.extra["worst"] = kv[1]
                span.worst_short = kv[0]
            return
        if span is not None:
            self._close(rid, span, t)
        if state in TERMINAL:
            self._spans.pop(rid, None)
            self._append(
                dict(
                    type="span", rid=rid, state=state, t0=t, t1=t, rounds=1,
                    pos=pos, qlen=qlen, **extra,
                )
            )
            return
        span = _Span(state, key, t, pos, qlen, dict(extra))
        if state == "reject:kv":
            snap = kv[1] if kv is not None else None
            span.extra["first"] = snap
            span.extra["worst"] = snap
            span.worst_short = kv[0] if kv is not None else -1
        self._spans[rid] = span

    def _close(self, rid, span: _Span, t: int) -> None:
        self._append(
            dict(
                type="span", rid=rid, state=span.state, t0=span.t0, t1=t,
                rounds=span.rounds, pos=span.pos, qlen=span.qlen, **span.extra,
            )
        )
