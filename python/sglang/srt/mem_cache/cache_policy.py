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
- fan-out: an admitted request whose prompt continues past that node with a
  first page not seen there before is a new continuation (PD prefill below
  checkpoint level 3 never inserts it, so the node remembers a few first-page
  hashes to tell a repeat from a new one).
- release: a finished request stamps its prompt-end node with the cache clock
  and its prompt-tail class.

Output, with SGLANG_CACHE_OBS=1, on the observer's writer rank: a ``reuse``
block on each prefill ``kind=req`` line and ``nodestats``/``policy`` blocks
on each summary line (eviction histograms from the tree core's eviction
export, per-tail-class return-gap histograms, the cost of these hooks, and
with SGLANG_CACHE_POLICY_DRYRUN=1 what S1/K1 would pin and which S2
boundaries would be created).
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
    # S1 (SGLANG_CACHE_POLICY_STATE_PIN=1) reads y_on, f_on and
    # state_pin_slots above and: a candidate was reused within x_s seconds;
    # a pinned state stays pinned while its decayed count >= y_off or its
    # distinct continuations >= f_off; the pin set is recomputed every
    # pin_period_s of cache clock; under --radix-eviction-policy state_cost a
    # pinned state's priority rises by pin_cost_bonus. Defaults and their
    # evidence: w24 REPORT.md section 3.
    x_s: float = 900.0
    y_off: float = 2.0
    f_off: int = 2
    pin_period_s: float = 5.0
    pin_cost_bonus: float = 1e12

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
        if not 0.0 <= self.y_off <= self.y_on:
            raise ValueError("need 0 <= y_off <= y_on")
        if not 1 <= self.f_off <= self.f_on:
            raise ValueError("need 1 <= f_off <= f_on")
        if not (self.x_s >= 0 and self.pin_period_s >= 0 and self.pin_cost_bonus >= 0):
            raise ValueError("x_s, pin_period_s and pin_cost_bonus must be >= 0")

    def canonical_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), sort_keys=True, separators=(",", ":"))

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_json().encode()).hexdigest()[:16]


def _compact_value(text: str):
    """A ``key:value`` value: int, then float, then bool (true/false), else the
    string itself."""
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    if text.lower() in ("true", "false"):
        return text.lower() == "true"
    return text


def load_cache_policy_params(raw: Optional[str]) -> CachePolicyParams:
    """Parse SGLANG_CACHE_POLICY: empty = defaults, ``@path`` = a JSON file,
    ``{...}`` = inline JSON, else a compact ``key:value,key:value`` list (the
    only form a launcher whose env values allow just ``[A-Za-z0-9._,:-]``
    can pass). Unknown keys are an error."""
    raw = (raw or "").strip()
    if not raw:
        return CachePolicyParams()
    if raw.startswith("@"):
        with open(raw[1:]) as f:
            raw = f.read()
    if raw.lstrip().startswith("{"):
        data = json.loads(raw)
    else:
        data = {}
        for item in raw.split(","):
            if not item.strip():
                continue
            key, sep, value = item.partition(":")
            if not sep or not key.strip():
                raise ValueError(f"SGLANG_CACHE_POLICY item {item!r} is not key:value")
            data[key.strip()] = _compact_value(value.strip())
    if not isinstance(data, dict):
        raise ValueError("SGLANG_CACHE_POLICY must be a JSON object")
    known = {f.name for f in dataclasses.fields(CachePolicyParams)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValueError(f"unknown SGLANG_CACHE_POLICY keys: {unknown}")
    return CachePolicyParams(**data)


def agree_across_ranks(digest_hex: str, cpu_group) -> None:
    """Abort unless every rank of ``cpu_group`` computed the same decision
    config digest (design Q7): MIN and MAX of its first 60 bits, all-reduced
    over the CPU group, must match. A rule that changes cache decisions
    must decide the same thing on every rank, so its parameters (and every
    derived input such as resolved token ids) must be identical; a rank that
    read another file or tokenizer stops the server here instead of
    diverging silently later."""
    if cpu_group is None:
        return
    import torch
    import torch.distributed as dist

    if not dist.is_initialized() or dist.get_world_size(group=cpu_group) <= 1:
        return
    value = int(digest_hex[:15], 16)
    lo = torch.tensor([value], dtype=torch.int64)
    hi = torch.tensor([value], dtype=torch.int64)
    dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=cpu_group)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=cpu_group)
    if int(lo.item()) != value or int(hi.item()) != value:
        raise RuntimeError(
            "SGLANG_CACHE_POLICY decision config differs across ranks "
            f"(this rank {digest_hex[:15]}, min {int(lo.item()):015x}, "
            f"max {int(hi.item()):015x}); every rank must read the same "
            "SGLANG_CACHE_POLICY* env, files and tokenizer"
        )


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


def _component_name(ct) -> str:
    return str(getattr(ct, "_name", int(ct)))


_STAMP_ON: Optional[bool] = None


def stats_wanted() -> bool:
    """The statistics are on when asked for or when a rule needs them."""
    return bool(
        envs.SGLANG_CACHE_POLICY_STATS.get() or envs.SGLANG_CACHE_POLICY_STATE_PIN.get()
    )


def stamp_cache_ts(recv_reqs) -> None:
    """Attention-TP rank 0, before the broadcast: stamp each generate request
    that has no stamp yet (a later PP stage keeps the first stage's)."""
    global _STAMP_ON
    if _STAMP_ON is None:
        _STAMP_ON = stats_wanted()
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
    def __init__(
        self,
        stats_on: bool,
        dryrun_on: bool,
        raw_params: Optional[str],
        state_pin: bool = False,
    ):
        # A rule needs the statistics, so it turns them on.
        stats_on = stats_on or state_pin
        self.stats_on = stats_on
        self.state_pin = state_pin
        self._last_pin_clock: Optional[float] = None
        self.last_pins: Optional[tuple] = None
        self.dryrun_on = dryrun_on and stats_on
        self.params = (
            load_cache_policy_params(raw_params) if stats_on else CachePolicyParams()
        )
        self.enabled = False
        self.tree_core = None
        self.clock = 0.0
        self.export_evictions = False
        self.page_size = 1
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

    def decision_config(self) -> dict[str, Any]:
        """Everything a rank-replicated decision depends on besides the tree
        and the request stream: the parameters and the rule switches."""
        return {
            "params": dataclasses.asdict(self.params),
            "rules": {"state_pin": self.state_pin},
        }

    def decision_digest(self) -> str:
        blob = json.dumps(self.decision_config(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    def attach(self, tree_cache, cpu_group=None) -> bool:
        """Turn the statistics on in ``tree_cache``'s tree core. A cache
        without statistics (another cache type, an old extension) stays off.
        ``cpu_group``: the TP CPU group whose ranks must agree on the decision
        config (``agree_across_ranks``); None skips the check (one rank,
        tests)."""
        if not self.stats_on or tree_cache is None:
            return False
        tree_core = getattr(tree_cache, "tree_core", None)
        if tree_core is None or not hasattr(tree_core, "set_policy_params"):
            logger.warning(
                "SGLANG_CACHE_POLICY_STATS=1 but %s keeps no node statistics; off",
                type(tree_cache).__name__,
            )
            return False
        from sglang.srt.mem_cache.cache_observer import get_cache_observer

        obs = get_cache_observer()
        # Only the observer's writer drains the export, so only it fills it.
        self.export_evictions = bool(obs.enabled and obs.writer())
        p = self.params
        try:
            tree_core.set_policy_params(
                True, self.export_evictions, p.half_life_s, p.gap_alpha, p.evicted_cap
            )
        except (AttributeError, NotImplementedError) as e:
            logger.warning(
                "SGLANG_CACHE_POLICY_STATS=1 but the tree core lacks the "
                "statistics (%s); off. Overlay the matching TreeCore module.",
                e,
            )
            return False
        self.tree_core = tree_core
        self.page_size = max(1, int(getattr(tree_cache, "page_size", 1) or 1))
        # Before any decision: every rank must hold the same config.
        agree_across_ranks(self.decision_digest(), cpu_group)
        if self.state_pin:
            try:
                tree_core.set_policy_rules(
                    True,
                    False,
                    p.x_s,
                    p.y_on,
                    p.y_off,
                    p.f_on,
                    p.f_off,
                    p.state_pin_slots,
                    p.pin_cost_bonus,
                )
            except (AttributeError, NotImplementedError) as e:
                # Every rank loads the same module, so every rank lands here.
                logger.warning(
                    "SGLANG_CACHE_POLICY_STATE_PIN=1 but the tree core lacks the "
                    "stage-2 rules (%s); S1 off. Overlay the matching TreeCore module.",
                    e,
                )
                self.state_pin = False
        self.enabled = True
        obs.summary_hooks.append(self.summary_blocks)
        logger.info(
            "Cache policy statistics on: params %s digest %s decision digest %s "
            "(agreed across ranks: %s) dryrun=%s export_evictions=%s",
            p.canonical_json(),
            p.digest(),
            self.decision_digest()[:16],
            cpu_group is not None,
            self.dryrun_on,
            self.export_evictions,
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
        req.policy_match_len = int(match_result.full_kv_hit_length)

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
        continuation = None
        pos = req.policy_match_len
        ids = req.origin_input_ids
        if req.policy_match is not None and pos is not None and pos < len(ids):
            # The first page past the KV hit, plus one token for a bigram key.
            continuation = (pos, list(ids[pos : pos + self.page_size + 1]))
        rec = self._record_admission(
            req.policy_match, fallback, len(ids), continuation
        )
        self.ns["admit"] += time.perf_counter_ns() - t0
        self.counters["admissions"] += 1
        if rec is None:
            self.counters["admissions_no_match"] += 1
            return
        req.policy_admission = rec
        (_, _, credited, continues, _, _, _, gap, end_tail, _, distinct) = rec
        self.counters["credited_nodes"] += credited
        if continues:
            self.counters["admissions_continue"] += 1
            if distinct:
                self.counters["admissions_new_continuation"] += 1
        if gap is not None:
            self.counters["returns_to_prompt_end"] += 1
            self.gap_by_tail[tail_name(end_tail)].add(gap)

    @rank_consensus(same_params=True, same_results=True)
    def _record_admission(self, last_visited, fallback, key_len, continuation):
        return self.tree_core.record_policy_admission(
            last_visited, fallback, key_len, continuation
        )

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
        if self.export_evictions and self.counters["releases"] % 64 == 0:
            self.drain_evictions()

    @rank_consensus(same_params=True, same_results=True)
    def _record_release(self, node_id, tail):
        return self.tree_core.record_policy_release(node_id, tail)

    # ---- stage-2 rules (scheduler loop, every rank, same step) ----

    def tick(self, tree_cache) -> None:
        """Called once per scheduler step after the HiCache events. S1:
        recompute the pin set every ``pin_period_s`` of cache clock (the clock
        advances only at intake, so every rank crosses the period at the
        same step) and secure a DRAM copy of each pinned GPU-only state."""
        if not self.enabled or not self.state_pin:
            return
        last = self._last_pin_clock
        if last is not None and self.clock - last < self.params.pin_period_s:
            return
        self._last_pin_clock = self.clock
        t0 = time.perf_counter_ns()
        rec = self._recompute_pins()
        self.ns["pins"] += time.perf_counter_ns() - t0
        candidates, pinned, newly, unpinned, need_host, without_host, _ = rec
        self.counters["pin_newly"] += newly
        self.counters["pin_unpinned"] += unpinned
        issued = pending = failed = 0
        if need_host:
            t0 = time.perf_counter_ns()
            backup = getattr(tree_cache, "policy_back_up_pinned_states", None)
            if backup is None:
                failed = len(need_host)
            else:
                issued, pending, failed = backup(need_host)
            self.ns["pin_backup"] += time.perf_counter_ns() - t0
        self.counters["pin_host_backups"] += issued
        self.counters["pin_host_pending"] += pending
        # A pinned GPU-only state whose DRAM copy could not be issued.
        self.counters["pin_without_host"] += failed
        self.last_pins = (candidates, pinned, newly, unpinned, without_host - issued)

    @rank_consensus(same_params=True, same_results=True)
    def _recompute_pins(self):
        return self.tree_core.policy_recompute_state_pins()

    def rules_block(self) -> Optional[dict[str, Any]]:
        if not self.state_pin:
            return None
        from sglang.srt.mem_cache.unified_cache.cache_policy_stats import (
            RULE_COUNTER_FIELDS,
        )

        block: dict[str, Any] = dict(
            zip(RULE_COUNTER_FIELDS, self.tree_core.policy_rule_counters())
        )
        if self.last_pins is not None:
            candidates, pinned, newly, unpinned, without_host = self.last_pins
            block["pins"] = {
                "candidates": candidates,
                "pinned": pinned,
                "newly": newly,
                "unpinned": unpinned,
                "without_host_now": without_host,
            }
        return block

    # ---- observer output (writer rank) ----

    def drain_evictions(self) -> None:
        if not self.export_evictions:
            return
        t0 = time.perf_counter_ns()
        rows, dropped = self.tree_core.take_policy_evicted_stats()
        self.counters["evicted_rows_dropped"] += dropped
        for (
            _node,
            ct,
            dev_tokens,
            host_tokens,
            _depth,
            _len,
            count,
            value,
            _gap,
            idle,
            fanout,
            klass,
        ) in rows:
            tier = "dev" if dev_tokens else "host"
            key = f"{tier}:{_component_name(ct)}"
            tokens = dev_tokens or host_tokens
            self.counters["evicted_rows"] += 1
            if count == 0:
                self.evict_never_reused_tokens[key] += tokens
                self.evict_idle[key].add(-1, tokens)
            else:
                self.evict_idle[key].add(idle, tokens)
            self.evict_value[key].add(value, tokens)
            self.evict_fanout[key][min(fanout, 9)] += tokens
            self.evict_class[key][klass] += tokens
        self.ns["drain"] += time.perf_counter_ns() - t0

    def summary_blocks(self) -> dict[str, Any]:
        if not self.enabled:
            return {}
        out: dict[str, Any] = {}
        p = self.params
        t0 = time.perf_counter_ns()
        nodes, with_reuse, fanout_hist, class_hist, decayed, top = (
            self.tree_core.policy_stats_snapshot(p.snapshot_top_k)
        )
        snap_ns = time.perf_counter_ns() - t0
        out["nodestats"] = {
            "clock": round(self.clock, 3),
            "nodes": nodes,
            "reused": with_reuse,
            "fanout": dict(zip(("0", "1", "2", "3-4", "5-8", "9+"), fanout_hist)),
            "class": dict(zip(("unknown", "shared", "prompt_end", "other"), class_hist)),
            "decayed_log2": {str(b): n for b, n in decayed},
            "top": [
                {
                    "node": r[0],
                    "depth": r[1],
                    "len": r[2],
                    "value": round(r[3], 3),
                    "count": r[4],
                    "gap": None if math.isnan(r[5]) else round(r[5], 3),
                    "fanout": r[6],
                    "class": r[7],
                    "tail": tail_name(r[8]),
                    "idle": None if math.isnan(r[9]) else round(r[9], 3),
                    "state": ("d" if r[10] & 1 else "") + ("h" if r[10] & 2 else ""),
                    "kv": ("d" if r[10] & 4 else "") + ("h" if r[10] & 8 else ""),
                    "pin": ("s" if r[10] & 16 else "") + ("b" if r[10] & 32 else ""),
                }
                for r in top
            ],
        }
        self.drain_evictions()
        block: dict[str, Any] = {
            "params_digest": p.digest(),
            "decision_digest": self.decision_digest()[:16],
            "counters": dict(self.counters),
            "us": {k: round(v / 1000.0, 1) for k, v in self.ns.items()},
            "snapshot_us": round(snap_ns / 1000.0, 1),
            "wall_s": round(time.monotonic() - self._started, 1),
            "gap_by_tail_s": {k: h.dump(False) for k, h in sorted(self.gap_by_tail.items())},
            "evict": {
                key: {
                    "idle_s": self.evict_idle[key].dump(),
                    "value": self.evict_value[key].dump(),
                    "fanout_tokens": {str(k): v for k, v in sorted(self.evict_fanout[key].items())},
                    "class_tokens": {str(k): v for k, v in sorted(self.evict_class[key].items())},
                    "never_reused_tokens": self.evict_never_reused_tokens[key],
                }
                for key in sorted(self.evict_idle)
            },
        }
        rules = self.rules_block()
        if rules is not None:
            block["rules"] = rules
        if self.dryrun_on:
            from sglang.srt.mem_cache.unified_cache.cache_policy_stats import (
                DRYRUN_FIELDS,
            )

            t0 = time.perf_counter_ns()
            values = self.tree_core.policy_dryrun(
                p.y_on,
                p.f_on,
                p.state_pin_slots,
                p.kv_pin_tokens_device,
                p.kv_pin_tokens_host,
                p.s2_min_fanout,
            )
            block["dryrun"] = {
                name: (f"{v:016x}" if name.endswith("digest") else v)
                for name, v in zip(DRYRUN_FIELDS, values)
            }
            block["dryrun_us"] = round((time.perf_counter_ns() - t0) / 1000.0, 1)
        out["policy"] = block
        return out

    @staticmethod
    def req_block(req) -> Optional[dict]:
        rec = getattr(req, "policy_admission", None)
        if rec is None:
            return None
        (
            anchor,
            depth,
            credited,
            continues,
            fanout,
            count,
            decayed,
            gap,
            end_tail,
            klass,
            distinct,
        ) = rec
        return {
            "anchor": anchor,
            "depth": depth,
            "credited": credited,
            "continues": continues,
            "new_continuation": distinct,
            "fanout": fanout,
            "count": count,
            "decayed": round(decayed, 3),
            "gap_s": None if gap is None else round(gap, 3),
            "prev_tail": tail_name(end_tail) if gap is not None else None,
            "class": klass,
        }


_RUNTIME: Optional[CachePolicyRuntime] = None


def get_cache_policy() -> CachePolicyRuntime:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = CachePolicyRuntime(
            bool(envs.SGLANG_CACHE_POLICY_STATS.get()),
            bool(envs.SGLANG_CACHE_POLICY_DRYRUN.get()),
            envs.SGLANG_CACHE_POLICY.get(),
            state_pin=bool(envs.SGLANG_CACHE_POLICY_STATE_PIN.get()),
        )
    return _RUNTIME


def reset_cache_policy_for_test(
    stats_on: bool,
    dryrun_on: bool = False,
    raw_params: Optional[str] = None,
    **rules,
) -> CachePolicyRuntime:
    global _RUNTIME, _STAMP_ON
    _RUNTIME = CachePolicyRuntime(stats_on, dryrun_on, raw_params, **rules)
    _STAMP_ON = _RUNTIME.stats_on
    return _RUNTIME
