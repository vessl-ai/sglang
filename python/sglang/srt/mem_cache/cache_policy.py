"""Statistics-driven cache placement policy, stage 1 (INF-1099): the scheduler
side of the per-node reuse statistics. No cache decision changes.

What it does (only with SGLANG_CACHE_POLICY_STATS=1 and a tree core that keeps
the statistics, i.e. the unified radix cache's Rust or Python tree core):

- clock: attention-TP rank 0 stamps ``TokenizedGenerateReqInput.cache_ts``
  (``time.monotonic()``) on every request before broadcasting it, so every
  rank sees the same value; the scheduler advances the cache clock to the
  largest stamp it has taken, in the same order on every rank. Never the
  per-rank ``scheduler_recv_time``.
- reuse: each request is credited once, at its first admission
  (``PrefillAdder._commit_prefill_admission``), along the root path of the
  node its last KV walk ended on. Matches are probes (SPF re-matches the
  whole queue every pass) and count nothing but ``probe_ts``.
- fan-out: an admitted request whose prompt continues past that node is a new
  continuation there (PD prefill below checkpoint level 3 never inserts it).
- release: a finished request stamps its prompt-end node with the cache clock
  and its prompt-tail class.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import math
import time
from collections import defaultdict
from typing import Any, Optional

from sglang.srt.environ import envs
from sglang.srt.utils.rank_consensus_checker import rank_consensus

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class CachePolicyParams:
    """Policy constants. Stage 1 reads the statistics constants and the
    dry-run thresholds; later stages add their rules here, all off by
    default."""

    # Decayed admission count half-life (s) and gap EWMA weight.
    half_life_s: float = 600.0
    gap_alpha: float = 0.25
    # Observer: rows in the nodestats top list; eviction rows buffered by the
    # tree core between drains.
    snapshot_top_k: int = 16
    evicted_cap: int = 65536
    # Dry run: a node is hot when its decayed count >= y_on or its fan-out
    # >= f_on; S1 pins at most state_pin_slots states; K1 pins root paths
    # within these token budgets (GPU first, then DRAM); S2 would add a state
    # at a boundary with fan-out >= s2_min_fanout that holds none.
    y_on: float = 4.0
    f_on: int = 2
    state_pin_slots: int = 256
    kv_pin_tokens_device: int = 2_000_000
    kv_pin_tokens_host: int = 8_000_000
    s2_min_fanout: int = 2

    def __post_init__(self):
        if not self.half_life_s > 0:
            raise ValueError("half_life_s must be positive")
        if not 0.0 <= self.gap_alpha <= 1.0:
            raise ValueError("gap_alpha must be in [0, 1]")
        for name in (
            "snapshot_top_k",
            "evicted_cap",
            "f_on",
            "state_pin_slots",
            "kv_pin_tokens_device",
            "kv_pin_tokens_host",
            "s2_min_fanout",
        ):
            if int(getattr(self, name)) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.f_on > 0xFFFF or self.s2_min_fanout > 0xFFFF:
            raise ValueError("f_on and s2_min_fanout must fit in 16 bits")

    def canonical_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]


def load_cache_policy_params(raw: Optional[str]) -> CachePolicyParams:
    """Parse SGLANG_CACHE_POLICY: empty = defaults, ``@path`` = a JSON file,
    else inline JSON. Unknown keys are an error."""
    raw = (raw or "").strip()
    if not raw:
        return CachePolicyParams()
    if raw.startswith("@"):
        with open(raw[1:]) as f:
            raw = f.read()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("SGLANG_CACHE_POLICY must be a JSON object")
    known = {f.name for f in dataclasses.fields(CachePolicyParams)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown SGLANG_CACHE_POLICY keys: {unknown}")
    return CachePolicyParams(**data)


# ---- prompt tail class (stored in the prompt-end node, u8) ----

_TAIL_ROLES = {None: 0, "user": 1, "observation": 2, "system": 3, "assistant": 4}
_TAIL_NAMES = {v: k or "unknown" for k, v in _TAIL_ROLES.items()}
TAIL_PREV_TOOL_CALL = 8


def tail_code(tail: Optional[dict]) -> int:
    """The observer's prompt-tail dict as a small int: role of the last
    message (0 unknown, 1 user, 2 observation = a tool result, 3 system,
    4 assistant) plus 8 when the assistant message before it called a tool."""
    if not tail:
        return 0
    code = _TAIL_ROLES.get(tail.get("last"), 0)
    if tail.get("prev_tool_call"):
        code |= TAIL_PREV_TOOL_CALL
    return code


def tail_name(code: int) -> str:
    name = _TAIL_NAMES.get(code & 7, "unknown")
    return name + ("+tc" if code & TAIL_PREV_TOOL_CALL else "")


def _log2_bin(x: float) -> int:
    if x is None or not x > 0 or math.isinf(x):
        return -1
    return int(math.floor(math.log2(x)))


class _Hist:
    def __init__(self):
        self.n: dict[int, int] = defaultdict(int)
        self.tokens: dict[int, int] = defaultdict(int)

    def add(self, value: float, tokens: int = 0) -> None:
        b = _log2_bin(value)
        self.n[b] += 1
        self.tokens[b] += tokens

    def dump(self, with_tokens: bool = True) -> dict:
        out = {"n": {str(k): v for k, v in sorted(self.n.items())}}
        if with_tokens:
            out["tokens"] = {str(k): v for k, v in sorted(self.tokens.items())}
        return out


_STAMP_ON: Optional[bool] = None


def stamp_cache_ts(recv_reqs) -> None:
    """Attention-TP rank 0, before the broadcast: stamp each generate request
    that has no stamp yet (a later PP stage keeps the first stage's)."""
    global _STAMP_ON
    if _STAMP_ON is None:
        _STAMP_ON = bool(envs.SGLANG_CACHE_POLICY_STATS.get())
    if not _STAMP_ON or not recv_reqs:
        return
    from sglang.srt.managers.io_struct import (
        BatchTokenizedGenerateReqInput,
        TokenizedGenerateReqInput,
    )

    now = time.monotonic()
    for req in recv_reqs:
        if isinstance(req, TokenizedGenerateReqInput):
            if req.cache_ts is None:
                req.cache_ts = now
        elif isinstance(req, BatchTokenizedGenerateReqInput):
            for sub in req.batch:
                if sub.cache_ts is None:
                    sub.cache_ts = now


class CachePolicyRuntime:
    def __init__(self, stats_on: bool, dryrun_on: bool, raw_params: Optional[str]):
        self.stats_on = stats_on
        self.dryrun_on = dryrun_on and stats_on
        self.params = (
            load_cache_policy_params(raw_params) if stats_on else CachePolicyParams()
        )
        self.enabled = False
        self.tree_core = None
        self.clock = 0.0
        self.export_evictions = False
        self.counters: dict[str, int] = defaultdict(int)
        self.ns: dict[str, int] = defaultdict(int)
        self.gap_by_tail: dict[str, _Hist] = defaultdict(_Hist)
        self.evict_idle: dict[str, _Hist] = defaultdict(_Hist)
        self.evict_value: dict[str, _Hist] = defaultdict(_Hist)
        self.evict_fanout: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.evict_class: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self.evict_never_reused_tokens: dict[str, int] = defaultdict(int)
        self._started = time.monotonic()

    # ---- setup ----

    def attach(self, tree_cache) -> bool:
        """Turn the statistics on in ``tree_cache``'s tree core. A cache
        without statistics (another cache type, an old extension) stays off."""
        if not self.stats_on or tree_cache is None:
            return False
        tree_core = getattr(tree_cache, "tree_core", None)
        if tree_core is None or not hasattr(tree_core, "set_policy_params"):
            logger.warning(
                "SGLANG_CACHE_POLICY_STATS=1 but %s keeps no node statistics; off",
                type(tree_cache).__name__,
            )
            return False
        p = self.params
        try:
            tree_core.set_policy_params(
                True, False, p.half_life_s, p.gap_alpha, p.evicted_cap
            )
        except (AttributeError, NotImplementedError) as e:
            logger.warning(
                "SGLANG_CACHE_POLICY_STATS=1 but the tree core lacks the "
                "statistics (%s); off. Overlay the matching TreeCore module.",
                e,
            )
            return False
        self.tree_core = tree_core
        self.enabled = True
        logger.info(
            "Cache policy statistics on (stage 1, no behaviour change): "
            "params %s digest %s",
            p.canonical_json(),
            p.digest(),
        )
        return True

    # ---- hooks (scheduler thread, every rank, same order) ----

    def on_intake(self, recv_req) -> None:
        if not self.enabled:
            return
        ts = getattr(recv_req, "cache_ts", None)
        if ts is None:
            self.counters["intake_unstamped"] += 1
            return
        if ts > self.clock:
            t0 = time.perf_counter_ns()
            self.clock = self._set_clock(ts)
            self.ns["clock"] += time.perf_counter_ns() - t0
            self.counters["clock_updates"] += 1

    @rank_consensus(same_params=True, same_results=True)
    def _set_clock(self, ts: float) -> float:
        return self.tree_core.set_policy_clock(ts)

    def on_match(self, req, match_result) -> None:
        if not self.enabled:
            return
        req.policy_match = match_result.last_visited_node_id

    def on_admit(self, req) -> None:
        """Once per request, at its first admission; retraction and
        re-admission do not count again."""
        if not self.enabled or req.policy_admitted:
            return
        req.policy_admitted = True
        fallback = req.last_node
        if not isinstance(fallback, int):
            return
        t0 = time.perf_counter_ns()
        rec = self._record_admission(
            req.policy_match, fallback, len(req.origin_input_ids)
        )
        self.ns["admit"] += time.perf_counter_ns() - t0
        self.counters["admissions"] += 1
        if rec is None:
            self.counters["admissions_no_match"] += 1
            return
        req.policy_admission = rec
        (_, _, credited, continues, _, _, _, gap, end_tail, _) = rec
        self.counters["credited_nodes"] += credited
        if continues:
            self.counters["admissions_continue"] += 1
        if gap is not None:
            self.counters["returns_to_prompt_end"] += 1
            self.gap_by_tail[tail_name(end_tail)].add(gap)

    @rank_consensus(same_params=True, same_results=True)
    def _record_admission(self, last_visited, fallback, key_len):
        return self.tree_core.record_policy_admission(last_visited, fallback, key_len)

    def on_release(self, req) -> None:
        if not self.enabled or not req.finished():
            return
        node = req.last_node
        if not isinstance(node, int):
            return
        t0 = time.perf_counter_ns()
        tail = getattr(req, "obs_tail", None)
        if tail is None:
            from sglang.srt.mem_cache.cache_observer import get_cache_observer

            tail = get_cache_observer().classify_tail(req.origin_input_ids)
        self.ns["tail"] += time.perf_counter_ns() - t0
        t0 = time.perf_counter_ns()
        ok = self._record_release(node, tail_code(tail))
        self.ns["release"] += time.perf_counter_ns() - t0
        self.counters["releases"] += 1
        if not ok:
            self.counters["releases_unrecorded"] += 1

    @rank_consensus(same_params=True, same_results=True)
    def _record_release(self, node_id, tail):
        return self.tree_core.record_policy_release(node_id, tail)

_RUNTIME: Optional[CachePolicyRuntime] = None


def get_cache_policy() -> CachePolicyRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = CachePolicyRuntime(
            bool(envs.SGLANG_CACHE_POLICY_STATS.get()),
            bool(envs.SGLANG_CACHE_POLICY_DRYRUN.get()),
            envs.SGLANG_CACHE_POLICY.get(),
        )
    return _RUNTIME


def reset_cache_policy_for_test(
    stats_on: bool, dryrun_on: bool = False, raw_params: Optional[str] = None
) -> CachePolicyRuntime:
    global _RUNTIME, _STAMP_ON
    _RUNTIME = CachePolicyRuntime(stats_on, dryrun_on, raw_params)
    _STAMP_ON = stats_on
    return _RUNTIME
