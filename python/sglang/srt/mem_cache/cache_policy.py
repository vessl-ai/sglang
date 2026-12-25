"""Statistics-driven cache placement policy: the scheduler side of the
per-node reuse statistics (stage 1) and of the rules that act on them (stage
2).

The statistics only add output: with SGLANG_CACHE_POLICY_STATS=1 alone no
cache decision changes. That output is the cache observer's
(SGLANG_CACHE_OBS=1), so SGLANG_CACHE_POLICY_STATS=1 and the dry run stop the
server at startup while it is unset (a PD decode server with a rule turns the
rules and the statistics off instead). The stage-2 rules change cache
decisions: S1 (SGLANG_CACHE_POLICY_STATE_PIN) pins the states of hot
boundaries as an eviction class; S2 (SGLANG_CACHE_POLICY_BOUNDARY_STATES)
and S4 (SGLANG_CACHE_POLICY_MID_STATES) cut extends and publish extra states
at structural boundaries and at fixed intervals, and boundary kind p keeps
those states out of the per-path state cap. Every rank must make the same rule
decisions, so the config is checked across ranks at startup
(`CachePolicyRuntime.attach`).

What the statistics do (with SGLANG_CACHE_POLICY_STATS=1 or any rule, and a
tree core that keeps the statistics, i.e. the unified radix cache's Rust or
Python tree core):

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
- release: a finished request stamps ``req.last_node`` after its release
  insert with the cache clock and its prompt-tail class (only with
  SGLANG_CACHE_OBS=1, whose output alone reads it; else 0). That is the end of
  the inserted span (prompt plus output, cut back to where every component
  stores a state; with the Mamba extra buffer, the last tracked state, often
  inside the output), not the prompt end; with nothing inserted, the node set
  before. The class this stamps is named ``CLASS_PROMPT_END`` (``prompt_end``
  in the output) for history.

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
from typing import Any, NamedTuple, Optional

import numpy as np

from sglang.srt.environ import envs
from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
    POLICY_METHODS,
)
from sglang.srt.utils.rank_consensus_checker import rank_consensus

logger = logging.getLogger(__name__)


# The upper bound (exclusive) of `CachePolicyParams.pin_cost_bonus`. Under
# --radix-eviction-policy state_cost a state's priority is its stamp plus its
# restore cost, in seconds of prefill (`StateCostStrategy.restore_cost`; the
# default fit costs d = 1.862e-5 s per token). S1 adds the bonus to a pinned
# state's priority, so pinned states keep their own order only to the float
# step (ulp) of bonus + priority; the same step bounds how far the eviction
# watermark (`current - bonus`) can drift after a forced pinned eviction.
# Below 2**40 (about 1.1e12) that step is at most 2**-13 s (about 122 us: the
# prefill of under 7 tokens at the default fit, about a tenth of the restore
# cost of one 64-token Mamba state chunk, the finest checkpoint spacing). Each
# doubling of the bonus doubles the step: at 1e18 it is 128 s, and pinned
# priorities collapse into 128 s buckets. The default 1e12 is below the bound
# and still far above every unpinned priority (the watermark rises by at most
# one restore cost per eviction).
PIN_COST_BONUS_LIMIT = 2.0**40

# The upper bound (inclusive) of every integer `CachePolicyParams` field. The
# fields are counts, token budgets and token intervals, all far below it. The
# Rust tree core takes them as 64-bit unsigned integers (usize), so a larger
# value the Python core accepted would fail only there: at setup, or, for a
# value read only by the observer's summary, by dropping that block. 2**53
# also keeps every value exact as a float.
INT_PARAM_LIMIT = 2**53


@dataclasses.dataclass(frozen=True)
class CachePolicyParams:
    """Policy constants. Stage 1 reads the statistics constants and the
    dry-run thresholds; later stages add their rules here, all off by
    default.

    Every field is an ``int`` or a ``float``; `__post_init__` checks each
    and raises ``TypeError`` for a field of another type, so a new field
    cannot skip the checks. An int field is at most `INT_PARAM_LIMIT`
    (2**53). A float field takes an int or a float and
    stores it as a float, so ``900`` and ``900.0`` give the same digest.
    Every float field must be finite: no field gives NaN or inf a meaning,
    and inf breaks the arithmetic the rules do (``inf - inf`` and
    ``0 * inf`` are NaN). Where a limit should not bind (``x_s``, ``y_on``,
    ``half_life_s``, ``s4_states_per_s``, ``s4_burst``), give a large finite
    value such as ``1e18``. Not ``pin_cost_bonus``: it is added to cost
    priorities and has an upper bound (`PIN_COST_BONUS_LIMIT`)."""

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
    # pinned state's priority rises by pin_cost_bonus (0 <= it <
    # PIN_COST_BONUS_LIMIT). The defaults are starting points to tune: x_s
    # = 900 s should cover the typical gap before a long agentic session
    # returns; y_on = 4 decayed reuses marks a hot node, and y_off = 2 is
    # that count after one half-life, a hysteresis of one half-life; f_on =
    # 2 distinct continuations marks a shared boundary; state_pin_slots =
    # 256 keeps the pins to a small share of a GPU Mamba pool; pin_period_s
    # = 5 s keeps the recompute off the admission path.
    x_s: float = 900.0
    y_off: float = 2.0
    f_off: int = 2
    pin_period_s: float = 5.0
    pin_cost_bonus: float = 1e12
    # S4 (SGLANG_CACHE_POLICY_MID_STATES=1): a state at every multiple of
    # s4_interval tokens a prefill crosses, within a budget of s4_states_per_s
    # published states (bucket of s4_burst) on the cache clock. The 32k
    # interval is a starting point to tune: a smaller interval saves more
    # recompute after a miss inside a long prompt, and costs more state
    # copies (host Mamba slots, L3 bytes).
    s4_interval: int = 32768
    s4_states_per_s: float = 4.0
    s4_burst: float = 16.0

    def __post_init__(self):
        # Types first: a float such as 32768.0 in an integer field would pass
        # the range checks below and fail at the first request instead, and
        # bool is an int subclass (true would read as 1). NaN passes a range
        # check written as `x < 0` (every comparison with NaN is False). A
        # bad value raises here, while the runtime reads its config, so every
        # rank reports it at the startup check (`get_cache_policy`,
        # STARTUP_CONFIG).
        for field in dataclasses.fields(self):
            value = getattr(self, field.name)
            if field.type in (int, "int"):
                ok, want = type(value) is int, "an integer"
            elif field.type in (float, "float"):
                ok, want = type(value) in (int, float), "a number"
            else:
                # A field of another type would skip every check here.
                raise TypeError(
                    f"CachePolicyParams.{field.name}: add a type check for "
                    f"{field.type!r} to __post_init__"
                )
            if not ok:
                raise ValueError(
                    f"{field.name} must be {want}, got {type(value).__name__} {value!r}"
                )
            if want == "an integer" and value > INT_PARAM_LIMIT:
                raise ValueError(
                    f"{field.name} must be <= 2**53 ({INT_PARAM_LIMIT}), got "
                    f"{value!r}: the Rust tree core takes it as a 64-bit "
                    "unsigned integer, and no count or token budget comes near"
                )
            if want == "a number":
                try:
                    as_float = float(value)
                except OverflowError:  # an int beyond the float range
                    as_float = math.inf
                if not math.isfinite(as_float):
                    raise ValueError(f"{field.name} must be finite, got {value!r}")
                # One spelling per value, so 900 and 900.0 give the same
                # digest (`canonical_json`, `decision_config`). The dataclass
                # is frozen.
                object.__setattr__(self, field.name, as_float)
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
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")
        if self.f_on > 0xFFFF or self.s2_min_fanout > 0xFFFF:
            raise ValueError("f_on and s2_min_fanout must fit in 16 bits")
        if not 0.0 <= self.y_off <= self.y_on:
            raise ValueError("need 0 <= y_off <= y_on")
        if not 1 <= self.f_off <= self.f_on:
            raise ValueError("need 1 <= f_off <= f_on")
        if not (self.x_s >= 0 and self.pin_period_s >= 0 and self.pin_cost_bonus >= 0):
            raise ValueError("x_s, pin_period_s and pin_cost_bonus must be >= 0")
        if not self.pin_cost_bonus < PIN_COST_BONUS_LIMIT:
            raise ValueError(
                f"pin_cost_bonus must be < 2**40 ({PIN_COST_BONUS_LIMIT:.6g}), "
                f"got {self.pin_cost_bonus!r}: it is added to state_cost "
                "priorities (seconds of prefill), and from 2**40 up its float "
                "step is 2**-12 s or more, so pinned states lose their own "
                "cost order"
            )
        if self.s4_interval <= 0 or self.s4_states_per_s < 0 or self.s4_burst < 1:
            raise ValueError(
                "need s4_interval > 0, s4_states_per_s >= 0, s4_burst >= 1"
            )

    def canonical_json(self) -> str:
        return json.dumps(
            dataclasses.asdict(self), sort_keys=True, separators=(",", ":")
        )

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
    return CachePolicyParams(**read_cache_policy_keys(raw))


def read_cache_policy_keys(raw: Optional[str]) -> dict[str, Any]:
    """The keys SGLANG_CACHE_POLICY sets, with their values as given (the
    forms of `load_cache_policy_params`; `CachePolicyParams` checks the
    values); empty sets none. Raises for a value that cannot be read and
    for an unknown key."""
    raw = (raw or "").strip()
    if not raw:
        return {}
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
    return data


# What reads each SGLANG_CACHE_POLICY key while serving, for
# `CachePolicyRuntime._check_inert_switches`. A key takes effect when one of
# its readers is on:
# - "observer": the cache observer (SGLANG_CACHE_OBS=1), with the statistics
#   on. The statistics have no output but the observer's lines (the req
#   line's reuse block, the summary's nodestats and policy blocks,
#   `summary_blocks`, and the eviction export they drain), and no rule reads
#   these keys.
# - "dryrun": SGLANG_CACHE_POLICY_DRYRUN=1 (`summary_blocks`). Its output is
#   a block of the observer's summary, so it needs SGLANG_CACHE_OBS=1 too.
# - "state_pin": S1 (`_apply_rules`, `tick`, the tree core's pin and
#   path-cap code; half_life_s through the decayed counts S1 pins by).
# - "mid_states": S4 (`_boundaries_of`, `_s4_budget_left`).
# Boundary kinds c, m, h and p read no key. pin_cost_bonus also needs
# --radix-eviction-policy state_cost (only the state_cost Mamba walk reads
# it), which the server's cache tells, so `_check_state_pin_inputs` checks
# that. Every `CachePolicyParams` field is listed.
PARAM_READERS: dict[str, tuple[str, ...]] = {
    "half_life_s": ("state_pin", "observer"),
    "gap_alpha": ("observer",),
    "snapshot_top_k": ("observer",),
    "evicted_cap": ("observer",),
    "y_on": ("state_pin", "dryrun"),
    "f_on": ("state_pin", "dryrun"),
    "state_pin_slots": ("state_pin", "dryrun"),
    "kv_pin_tokens_device": ("dryrun",),
    "kv_pin_tokens_host": ("dryrun",),
    "s2_min_fanout": ("dryrun",),
    "x_s": ("state_pin",),
    "y_off": ("state_pin",),
    "f_off": ("state_pin",),
    "pin_period_s": ("state_pin",),
    "pin_cost_bonus": ("state_pin",),
    "s4_interval": ("mid_states",),
    "s4_states_per_s": ("mid_states",),
    "s4_burst": ("mid_states",),
}
_READER_SWITCHES = {
    "observer": "SGLANG_CACHE_OBS=1 (the only output of the statistics)",
    "state_pin": "SGLANG_CACHE_POLICY_STATE_PIN=1 (S1)",
    "dryrun": "SGLANG_CACHE_POLICY_DRYRUN=1 (with SGLANG_CACHE_OBS=1)",
    "mid_states": "SGLANG_CACHE_POLICY_MID_STATES=1 (S4)",
}


# The digest a rank offers when the policy stays off on it and no switch of
# `env_decision_switches` is set (`attach`).
OFF_DIGEST = "0" * 64


def env_decision_switches() -> dict[str, bool]:
    """The switches outside SGLANG_CACHE_POLICY* that change rank-replicated
    cache decisions, with the policy on or off: SGLANG_MAMBA_KEEP_FORK_STATES
    (an ack backs up the Mamba states taken during a pending write-through
    and defers the node's L3 write) and SGLANG_HICACHE_GUARD_LOADED_SPAN
    (admission issues an L3 lookup again, a collective)."""
    return {
        "mamba_keep_fork_states": bool(envs.SGLANG_MAMBA_KEEP_FORK_STATES.get()),
        "hicache_guard_loaded_span": bool(envs.SGLANG_HICACHE_GUARD_LOADED_SPAN.get()),
    }


_L3_SKIPPED_PRUNE_MIN = 4096


def _has_boundary_mark(tree_core, node_id) -> bool:
    """Whether ``node_id`` is live and holds an extra S2/S4 state
    (``PIN_BOUNDARY``)."""
    flags = tree_core.policy_pin_flags(node_id)
    return flags is not None and bool(flags & 2)  # PIN_BOUNDARY


def off_digest() -> str:
    """The digest a rank whose policy stays off offers: `OFF_DIGEST` with
    every `env_decision_switches` switch unset (the default), else a digest
    of the switches, so ranks that disagree on one stop the server too."""
    switches = env_decision_switches()
    if not any(switches.values()):
        return OFF_DIGEST
    blob = json.dumps(
        {"policy": "off", "switches": switches}, sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(blob.encode()).hexdigest()


# ---- startup failures (`CachePolicyRuntime.attach`) ----

# Why a rank could not start the policy. Each is rank-local (a node's own
# files, env and TreeCore module), so a rank that fails offers its code to the
# agreement check instead of raising before it (`agree_across_ranks`), and
# every rank raises the same error after the check.
STARTUP_CONFIG = 1
STARTUP_TREE_CORE = 2
STARTUP_SETUP = 3
_STARTUP_REASONS = {
    STARTUP_CONFIG: (
        "a rank could not read its SGLANG_CACHE_POLICY* config (a switch "
        "value, the SGLANG_CACHE_POLICY parameters or the file it names), "
        "lacks an input a requested rule needs (the role tokens of "
        "boundary kinds m and h, a Mamba state in the tree for S1, S2 and "
        "S4), requests a rule that cannot act with the other switches "
        "(boundary kind p without m, h or S4; kind c with "
        "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE=0), sets a switch that does "
        "nothing without another (EXTRA_STATES_L3 without m, h or S4; "
        "ROLE_TOKENS without m or h; DRYRUN without the statistics; "
        "STATS=1 or DRYRUN=1 while SGLANG_CACHE_OBS is unset, since the "
        "observer writes their only output (except STATS=1 with a rule on "
        "a PD decode server); BOUNDARY_TRUNCATE=0 without c, m, h or S4; "
        "SGLANG_CACHE_POLICY without the statistics, or with a key whose "
        "only readers (S1, S4, the dry run, the cache observer) are off), "
        "runs a cache or server "
        "option on which a requested rule cannot act (no tree core, "
        "--disable-radix-cache, S2/S4 without chunked prefill, S1 with "
        "--enable-session-radix-cache, S1 with HiCache buffer mode or the "
        "external cache linker, S1 with pin_cost_bonus set but without "
        "--radix-eviction-policy state_cost, EXTRA_STATES_L3 on a server "
        "with no L3 writer), or is an elastic-EP recover joiner with a "
        "rule requested; every rank must read the same, readable config, and "
        "a requested rule must be able to act"
    ),
    STARTUP_TREE_CORE: (
        "a rank's tree core lacks methods the requested cache-policy rules "
        "call; load the TreeCore module that matches the Python overlay on "
        "every node of a server that runs the rules, or unset "
        "SGLANG_CACHE_POLICY_STATE_PIN, SGLANG_CACHE_POLICY_BOUNDARY_STATES "
        "and SGLANG_CACHE_POLICY_MID_STATES"
    ),
    STARTUP_SETUP: "a rank's cache-policy setup raised",
}
# The 60-bit value a failed rank offers instead of its digest: code + base,
# above every digest value (`_digest_value`), so the MAX of the check names a
# failure on every rank.
_FAILURE_BASE = (1 << 60) - 256


@dataclasses.dataclass
class StartupFailure:
    """A rank-local startup failure: its code, what went wrong on this rank,
    and the exception, if any."""

    code: int
    detail: str
    exc: Optional[BaseException] = None

    @classmethod
    def of(cls, code: int, exc: BaseException) -> StartupFailure:
        return cls(code, f"{type(exc).__name__}: {exc}", exc)


class _StartupFailed(Exception):
    """Raised inside `CachePolicyRuntime._prepare` to stop it with a
    `StartupFailure`; `attach` keeps it for the check instead."""

    def __init__(self, failure: StartupFailure):
        super().__init__(failure.detail)
        self.failure = failure


def startup_error(code: int, own: Optional[StartupFailure]) -> RuntimeError:
    """The error every rank raises when the check saw a failed rank: the same
    first sentence everywhere, then this rank's own failure, if any."""
    reason = _STARTUP_REASONS.get(code, f"startup failure code {code}")
    mine = (
        f"This rank: {own.detail}."
        if own is not None
        else "This rank started fine; the log of the failed rank has the cause."
    )
    return RuntimeError(f"Cache policy startup failed on a rank: {reason}. {mine}")


def _digest_value(digest_hex: str) -> int:
    """The first 60 bits of a digest, kept below the failure values (a
    digest lands there with probability 2^-52)."""
    value = int(digest_hex[:15], 16)
    return value if value < _FAILURE_BASE else value - 256


def agree_across_ranks(
    digest_hex: str, cpu_groups, failure: Optional[StartupFailure] = None
) -> bool:
    """Abort unless every rank of ``cpu_groups`` computed the same decision
    config digest (the startup agreement check): MIN and MAX of its first 60
    bits must match. A rule that changes cache decisions must decide the same
    thing on every rank, so its parameters (and every derived input such as
    resolved token ids) must be identical; a rank that read another file or
    tokenizer stops the server here instead of diverging silently later.

    ``failure``: this rank could not start the policy (`StartupFailure`). It
    offers a failure value above every digest instead, so the MAX tells every
    rank that some rank failed, and every rank raises `startup_error` here,
    the failed ones with their own cause; no rank waits in the collective
    for a rank that raised before it.

    ``cpu_groups``: one CPU group, or a sequence of them that together
    connect every rank to check, such as a server's TP group and PP group
    (`Scheduler.cache_policy_agreement_groups`). MIN and MAX are all-reduced
    over each group in turn, every rank taking part in every group it
    belongs to, so on a TP x PP grid every rank ends with the MIN and MAX of
    the whole grid and every rank raises or none does. None, an empty
    sequence or groups of one rank skip the check (the caller then raises
    its own failure alone). Returns whether another rank was checked."""
    if cpu_groups is None:
        return False
    if not isinstance(cpu_groups, (list, tuple)):
        cpu_groups = (cpu_groups,)
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        return False
    groups = [
        g for g in cpu_groups if g is not None and dist.get_world_size(group=g) > 1
    ]
    if not groups:
        return False
    if failure is not None:
        value = _FAILURE_BASE + failure.code
    else:
        value = _digest_value(digest_hex)
    lo = torch.tensor([value], dtype=torch.int64)
    hi = torch.tensor([value], dtype=torch.int64)
    for group in groups:
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
    lo_v, hi_v = int(lo.item()), int(hi.item())
    if hi_v >= _FAILURE_BASE:
        raise startup_error(hi_v - _FAILURE_BASE, failure) from (
            failure.exc if failure is not None else None
        )
    if lo_v != value or hi_v != value:
        raise RuntimeError(
            "SGLANG_CACHE_POLICY decision config differs across ranks "
            f"(this rank {value:015x}, min {lo_v:015x}, max {hi_v:015x}; all "
            "zeros = a rank with the policy off and "
            "SGLANG_MAMBA_KEEP_FORK_STATES and SGLANG_HICACHE_GUARD_LOADED_SPAN "
            "unset); every rank must read the same SGLANG_CACHE_POLICY*, "
            "SGLANG_MAMBA_KEEP_FORK_STATES and SGLANG_HICACHE_GUARD_LOADED_SPAN "
            "env, files and tokenizer, and, with the policy on, the same "
            "SGLANG_CACHE_OBS, and run the same "
            "tree core (Python or Rust, see the 'Using the Python TreeCore' "
            "log line) with the same cache-policy ABI version "
            "(CACHE_POLICY_ABI)"
        )
    return True


# ---- tree-core capabilities ----

# The tree-core methods (`POLICY_METHODS`) each part of the policy calls
# while serving. Derived from every tree-core call of this module and of the
# paths outside it that reach the tree core for the policy:
# `UnifiedRadixCache.policy_back_up_pinned_states` (S1) and, through
# `skip_l3_state` and `count_l3_skip`, the L3 writes of `write_backup_storage`,
# the buffer pipeline and the external linker (S2/S4). The rest of those
# paths calls base tree-core methods every core has. `_prepare` checks them
# before it calls any.
CORE_METHODS_STATS = (
    "set_policy_params",  # _prepare
    "set_policy_clock",  # on_intake
    "record_policy_admission",  # on_admit
    "record_policy_release",  # on_release
    "policy_stats_snapshot",  # summary_blocks
    "take_policy_evicted_stats",  # drain_evictions
)
CORE_METHODS_DRYRUN = ("policy_dryrun",)  # summary_blocks
# Any S1, S2 or S4 switch: the rule counters (rules_block).
CORE_METHODS_ANY_RULE = ("policy_rule_counters",)
# S1: the rules (_apply_rules), the pin recompute (tick) and the pin flags
# (UnifiedRadixCache.policy_back_up_pinned_states).
CORE_METHODS_STATE_PIN = (
    "set_policy_rules",
    "policy_recompute_state_pins",
    "policy_pin_flags",
)
# Kind p: the path-cap exemption (_apply_rules).
CORE_METHODS_PATH_CAP = ("set_policy_rules",)
# S2/S4 states (kinds c, m, h; MID_STATES): the mark (on_checkpoint_insert)
# and the mark test on every L3 write (skip_l3_state, count_l3_skip), which
# runs for kind c too.
CORE_METHODS_BOUNDARY = ("policy_mark_boundary", "policy_pin_flags")


def _setup_call(fn, *args):
    """Call a tree-core setup method in `CachePolicyRuntime._prepare`; one
    that turns out missing or a stub after the capability check passed
    (``AttributeError``, ``NotImplementedError``) is a tree-core failure."""
    try:
        return fn(*args)
    except (AttributeError, NotImplementedError) as e:
        raise _StartupFailed(StartupFailure.of(STARTUP_TREE_CORE, e)) from e


def _mamba_component(tree_cache):
    """The tree's Mamba component, or None for a tree without Mamba state."""
    from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

    components = getattr(tree_cache, "components", None) or {}
    return components.get(ComponentType.MAMBA)


def tree_core_policy_methods(tree_core) -> frozenset:
    """The `POLICY_METHODS` ``tree_core`` implements: its own report
    (`UnifiedTreeCoreInterface.policy_methods`, which for the Rust adapter
    also asks the loaded module), or, for an object outside that interface,
    the callable attributes it has."""
    report = getattr(tree_core, "policy_methods", None)
    if callable(report):
        return frozenset(report())
    return frozenset(
        name for name in POLICY_METHODS if callable(getattr(tree_core, name, None))
    )


def tree_core_identity(tree_core) -> Optional[dict[str, Any]]:
    """Which tree core ``tree_core`` is: its class (the Python core, the
    Rust adapter, or another) and the cache-policy ABI version it reports
    (`UnifiedTreeCoreInterface.policy_abi`: the Python core's constant, or
    the one the loaded Rust module exports; None for a core that reports
    none). Part of the decision digest; None before `_prepare` sets it."""
    if tree_core is None:
        return None
    report = getattr(tree_core, "policy_abi", None)
    return {
        "backend": type(tree_core).__name__,
        "policy_abi": report() if callable(report) else None,
    }


# ---- prompt tail class (stored in the node a release stamps, u8) ----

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
        envs.SGLANG_CACHE_POLICY_STATS.get()
        or envs.SGLANG_CACHE_POLICY_STATE_PIN.get()
        or (envs.SGLANG_CACHE_POLICY_BOUNDARY_STATES.get() or "").strip()
        or envs.SGLANG_CACHE_POLICY_MID_STATES.get()
    )


# S2 boundary kinds: c = cut a final extend at its branch point so
# the prompt end is published and inserted too; m = the newest message's
# start; h = the end of the system part (shared harness); p = keep the extra
# states of m, h and S4 out of the per-path state cap (so p needs one of them).
BOUNDARY_KINDS = ("c", "m", "h", "p")


def parse_boundary_kinds(raw: Optional[str]) -> frozenset:
    """SGLANG_CACHE_POLICY_BOUNDARY_STATES: a comma list of BOUNDARY_KINDS;
    empty = none."""
    kinds = frozenset(k.strip() for k in (raw or "").split(",") if k.strip())
    unknown = sorted(kinds - set(BOUNDARY_KINDS))
    if unknown:
        raise ValueError(
            f"SGLANG_CACHE_POLICY_BOUNDARY_STATES: unknown kinds {unknown}; "
            f"use a comma list of {','.join(BOUNDARY_KINDS)}"
        )
    return kinds


def parse_role_tokens(raw: Optional[str]) -> Optional[tuple[int, ...]]:
    """SGLANG_CACHE_POLICY_ROLE_TOKENS: comma-separated token ids, the first
    being the user role token (the end of the system part), the rest the other
    message-start tokens; empty = None (resolve the GLM set from the
    tokenizer)."""
    raw = (raw or "").strip()
    if not raw:
        return None
    ids = tuple(int(x) for x in raw.split(",") if x.strip())
    if not ids or any(i < 0 for i in ids):
        raise ValueError(f"SGLANG_CACHE_POLICY_ROLE_TOKENS={raw!r}: need token ids")
    return ids


def glm_role_tokens() -> tuple[int, ...]:
    """The GLM chat template's ``<|user|>`` and ``<|observation|>`` ids from the
    model's tokenizer.json; () when it has no ``<|user|>``. Raises when the
    file cannot be read (`read_special_ids`), so the caller reports the cause
    instead of an empty set (the observer's own lookup swallows it)."""
    from sglang.srt.mem_cache.cache_observer import read_special_ids

    sp = read_special_ids()
    if "<|user|>" not in sp:
        return ()
    return tuple(sp[t] for t in ("<|user|>", "<|observation|>") if t in sp)


def structural_boundaries(
    token_ids,
    role_ids: tuple[int, ...],
    grid: int,
    kinds,
    mid_interval: int = 0,
) -> tuple[tuple[int, str], ...]:
    """The prompt's static S2/S4 positions, a pure function of its token ids
    and the params (so every rank computes the same), as sorted (position,
    kind) pairs strictly inside the prompt, each floored onto the checkpoint
    grid: "h" the system part's end (the first ``role_ids[0]``), "m" the
    newest message's start (the last of ``role_ids``), "s" every multiple of
    ``mid_interval`` (S4; 0 = none). A position named twice keeps the first
    kind in h, m, s order."""
    n = len(token_ids)
    if n == 0 or grid <= 0:
        return ()
    found: dict[int, str] = {}
    if role_ids and ("h" in kinds or "m" in kinds):
        if hasattr(token_ids, "itemsize") and not isinstance(token_ids, list):
            arr = np.frombuffer(token_ids, dtype=np.int64)
        else:
            arr = np.asarray(token_ids, dtype=np.int64)
        if "h" in kinds:
            first = np.flatnonzero(arr == role_ids[0])
            if len(first):
                found.setdefault(int(first[0]) // grid * grid, "h")
        if "m" in kinds:
            starts = np.flatnonzero(np.isin(arr, role_ids))
            if len(starts):
                found.setdefault(int(starts[-1]) // grid * grid, "m")
    if mid_interval > 0:
        step = max(mid_interval // grid * grid, grid)
        for b in range(step, n, step):
            found.setdefault(b, "s")
    return tuple(sorted((b, k) for b, k in found.items() if 0 < b < n))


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


class S2Cut(NamedTuple):
    """A cut `CachePolicyRuntime.truncate_extend` proposes: the extend
    length that ends the extend at ``position`` (of ``kind``). Nothing is
    recorded or spent until the adder commits the request (`commit_cut`)."""

    extend_len: int
    position: int
    kind: str


class CachePolicyRuntime:
    def __init__(
        self,
        stats_on: bool,
        dryrun_on: bool,
        raw_params: Optional[str],
        state_pin: bool = False,
        boundary_kinds=(),
        boundary_truncate: bool = True,
        role_tokens: Optional[tuple[int, ...]] = None,
        mid_states: bool = False,
        extra_states_l3: bool = False,
        observer_on: bool = False,
    ):
        kinds = frozenset(boundary_kinds)
        # The statistics as asked for (SGLANG_CACHE_POLICY_STATS). A rule
        # needs them, so it turns them on too; a PD decode server that turns
        # the rules off goes back to this, or to off without the cache
        # observer (`_rules_off_on_decode`).
        self.stats_requested = stats_on
        # DRYRUN and BOUNDARY_TRUNCATE as set, for `_check_inert_switches`
        # (the fields below combine them with other switches).
        self.dryrun_requested = dryrun_on
        self.truncate_requested = boundary_truncate
        # Whether the cache observer is on (SGLANG_CACHE_OBS=1): the
        # statistics and the dry run write their output only through it. The
        # env value, the same on every rank, not whether this rank writes.
        self.observer_on = observer_on
        stats_on = stats_on or state_pin or bool(kinds) or mid_states
        self.stats_on = stats_on
        self.state_pin = state_pin
        self.boundary_kinds = kinds
        self.mid_states = mid_states
        # Positions S2/S4 add (h, m, s), and whether any S2/S4 work runs.
        self.boundary_states = bool(kinds & {"c", "m", "h"}) or mid_states
        self.boundary_truncate = self.boundary_states and boundary_truncate
        # Whether the extra states (m, h, S4) are also written to L3.
        self.extra_states_l3 = extra_states_l3
        # None: the GLM set, resolved from the tokenizer at attach.
        self.role_tokens = role_tokens
        self.s2_grid = 1
        self.s2_chunk = 1
        self._warned_no_chunking = False
        self._s4_tokens = 0.0
        self._s4_clock: Optional[float] = None
        self._last_pin_clock: Optional[float] = None
        self.last_pins: Optional[tuple] = None
        # Whether S1 also gives pinned GPU-only states a DRAM copy: not
        # without HiCache (`_check_state_pin_inputs`).
        self.pin_dram_copy = True
        # Why this rank cannot start the policy (`attach`); None when it can.
        self.startup_failure: Optional[StartupFailure] = None
        # Nodes whose left-out L3 state was counted (`count_l3_skip`).
        self._l3_skipped_nodes: set = set()
        self._l3_skipped_prune_at = _L3_SKIPPED_PRUNE_MIN
        self.dryrun_on = dryrun_on and stats_on
        # Read whenever set, also with the statistics off, so a value that
        # cannot be read always stops the server at startup (STARTUP_CONFIG,
        # `get_cache_policy`). Whether it is set and the keys it sets are
        # kept for `_check_inert_switches`.
        self.params_set = bool((raw_params or "").strip())
        given = read_cache_policy_keys(raw_params)
        self.params = CachePolicyParams(**given)
        self.params_keys = frozenset(given)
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
        self.evict_fanout: dict[str, dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.evict_class: dict[str, dict[int, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        self.evict_never_reused_tokens: dict[str, int] = defaultdict(int)
        self._started = time.monotonic()

    # ---- setup ----

    def decision_config(self) -> dict[str, Any]:
        """Everything a rank-replicated decision depends on besides the tree
        and the request stream: the parameters, the rule switches, the cache
        switches outside the policy (`env_decision_switches`) and, once
        `_prepare` holds it, which tree core runs and its cache-policy ABI
        version (`tree_core_identity`): each node picks its tree core on its
        own (the Rust core falls back to the Python one when its module or
        toolchain is missing), and two cores, or two builds of one, may
        decide differently."""
        return {
            "params": dataclasses.asdict(self.params),
            "tree_core": tree_core_identity(self.tree_core),
            "rules": {
                "state_pin": self.state_pin,
                "boundary_kinds": sorted(self.boundary_kinds),
                "boundary_truncate": self.boundary_truncate,
                "mid_states": self.mid_states,
                "extra_states_l3": self.extra_states_l3,
                "role_tokens": list(self.role_tokens or ()),
                "s2_grid": self.s2_grid,
                "s2_chunk": self.s2_chunk,
                # Decides whether a release classifies the prompt tail it
                # stamps into the tree (`on_release`).
                "observer_on": self.observer_on,
                **env_decision_switches(),
            },
        }

    @property
    def s2_truncate_on(self) -> bool:
        return self.enabled and self.boundary_truncate

    def s2_truncate_allowed(self, rem_chunk_tokens: Optional[int]) -> bool:
        """Whether the adder may cut an extend: the rule is on and chunked
        prefill is on (``rem_chunk_tokens`` is None without it, and a cut
        request is a chunked request whose next chunk the budget sizes from
        ``rem_chunk_tokens``). S2/S4 without chunked prefill stop a server
        that extends at startup (`_prepare`), so this is a backstop: warned
        once, and no extend is cut."""
        if not self.s2_truncate_on:
            return False
        if rem_chunk_tokens is None:
            if not self._warned_no_chunking:
                self._warned_no_chunking = True
                logger.warning(
                    "SGLANG_CACHE_POLICY_BOUNDARY_STATES/MID_STATES cut extends, "
                    "which needs chunked prefill; it is off "
                    "(--chunked-prefill-size <= 0 or a backend override), so no "
                    "extend is cut and no boundary or mid state is published"
                )
            return False
        return True

    def decision_digest(self) -> str:
        blob = json.dumps(self.decision_config(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode()).hexdigest()

    @property
    def rules_requested(self) -> bool:
        """Whether a switch that changes cache decisions is set (S1, a
        boundary kind or S4), as asked for, before `_setup_boundaries`."""
        return bool(self.state_pin or self.boundary_kinds or self.mid_states)

    def required_core_methods(self) -> tuple[frozenset, frozenset]:
        """(observe, rules): the tree-core methods the statistics and the dry
        run call while serving, and those the requested rules call besides
        (the ``CORE_METHODS_*`` tables). From the switches as asked for, so
        every rank with the same env requires the same."""
        observe = set(CORE_METHODS_STATS)
        if self.dryrun_on:
            observe.update(CORE_METHODS_DRYRUN)
        rules = set()
        if self.rules_requested:
            rules.update(CORE_METHODS_ANY_RULE)
        if self.state_pin:
            rules.update(CORE_METHODS_STATE_PIN)
        if "p" in self.boundary_kinds:
            rules.update(CORE_METHODS_PATH_CAP)
        if self.boundary_states:
            rules.update(CORE_METHODS_BOUNDARY)
        return frozenset(observe), frozenset(rules)

    def attach(
        self,
        tree_cache,
        cpu_groups=None,
        *,
        pd_decode: bool = False,
        chunked_prefill: bool = True,
        recover_joiner: bool = False,
    ) -> bool:
        """Turn the statistics and the requested rules on in ``tree_cache``'s
        tree core. ``cpu_groups``: the CPU group, or the groups, whose ranks
        must agree on the decision config (``agree_across_ranks``; the
        scheduler passes its TP and PP groups); None skips the check (one
        rank, tests). ``pd_decode``: this is a PD decode server, which never
        runs the rules' code and turns every requested rule off instead of
        stopping (`_rules_off_on_decode`), unless the switches contradict
        each other (`_check_kind_combinations`). ``chunked_prefill``: whether
        chunked prefill is on (S2/S4 need it). The scheduler passes both once
        they are set up; the defaults are a normal server with chunked
        prefill (tests). ``recover_joiner``: this rank is an elastic-EP
        recover joiner, whose peers are already serving and take part in no
        startup collective (the scheduler passes no groups): it cannot be
        checked against them, so a requested rule stops it (`_prepare`), and
        otherwise it logs its digest once at INFO for an operator to compare,
        unless every switch is unset (``OFF_DIGEST``), when it logs nothing.

        Every rank takes part in the check, also one where the policy stays
        off (it offers `off_digest`: ``OFF_DIGEST`` unless a switch of
        `env_decision_switches` is set) and one that failed before it (a
        config it could not read, `get_cache_policy`; a requested rule that
        cannot act on this server or lacks an input, `_prepare`; a tree core
        without a method the requested rules call, `_prepare`; any error
        while preparing): such a rank offers its `StartupFailure` instead of
        a digest, and after the check every rank raises the same
        `startup_error`. So no rank waits in the collective for a rank that
        raised, no rank runs with rules it was asked for turned off (except a
        PD decode server, as above, with one warning), and ranks that disagree
        on the config or on whether the policy is on stop the server instead
        of diverging later. A stats-only run on a cache without a tree core,
        or on a tree core without the statistics, stays off."""
        on = False
        if self.startup_failure is None:
            try:
                on = self._prepare(
                    tree_cache, pd_decode, chunked_prefill, recover_joiner
                )
            except _StartupFailed as e:
                self.startup_failure = e.failure
            except Exception as e:
                self.startup_failure = StartupFailure.of(STARTUP_SETUP, e)
        digest = OFF_DIGEST
        if self.startup_failure is None:
            try:
                digest = self.decision_digest() if on else off_digest()
            except Exception as e:
                # The switches outside the policy are env values too.
                self.startup_failure = StartupFailure.of(STARTUP_CONFIG, e)
        failure = self.startup_failure
        # With every switch unset the digest is OFF_DIGEST and a joiner logs
        # nothing, as without the policy.
        if failure is None and recover_joiner and digest != OFF_DIGEST:
            logger.info(
                "Cache policy: this elastic-EP recover joiner skips the startup "
                "agreement check (its peers are already serving); its decision "
                "digest is %s (policy %s). Compare it with the digest the other "
                "ranks logged at startup; a rank with the policy off logs none",
                digest[:16],
                "on" if on else "off",
            )
        if failure is not None:
            logger.error(
                "Cache policy cannot start on this rank (%s); the startup "
                "check stops the server",
                failure.detail,
            )
        # Before any decision: every rank must hold the same config (the
        # resolved role tokens and checkpoint grid included), be off, or
        # have failed, which every rank then reports.
        agreed = agree_across_ranks(digest, cpu_groups, failure)
        if failure is not None:
            # No other rank was checked: this rank raises alone.
            raise startup_error(failure.code, failure) from failure.exc
        if not on:
            return False
        p = self.params
        self.enabled = True
        from sglang.srt.mem_cache.cache_observer import get_cache_observer

        get_cache_observer().summary_hooks.append(self.summary_blocks)
        logger.info(
            "Cache policy statistics on: params %s digest %s decision digest %s "
            "(agreed across ranks: %s) dryrun=%s export_evictions=%s",
            p.canonical_json(),
            p.digest(),
            self.decision_digest()[:16],
            agreed,
            self.dryrun_on,
            self.export_evictions,
        )
        return True

    def requested_rules(self, s2_s4_only: bool = False) -> str:
        """The requested rule switches as an operator sets them, for a log
        line or an error; only the S2/S4 ones with ``s2_s4_only``."""
        names = []
        if self.state_pin and not s2_s4_only:
            names.append("SGLANG_CACHE_POLICY_STATE_PIN (S1)")
        if self.boundary_kinds:
            names.append(
                "SGLANG_CACHE_POLICY_BOUNDARY_STATES="
                + ",".join(sorted(self.boundary_kinds))
            )
        if self.mid_states:
            names.append("SGLANG_CACHE_POLICY_MID_STATES (S4)")
        return ", ".join(names)

    def _rules_off_on_decode(self) -> None:
        """A PD decode server admits no request through the prefill adder
        (the only caller of `on_admit`) and extends no prompt, so no requested
        rule can act on it, whatever its cache and chunked prefill: no node
        gets a reuse count for S1 to pin, and S2/S4 have no extend to cut or
        track. It turns every requested rule off with one warning naming them
        and the reason, and the statistics the rules turned on with them; the
        statistics stay on only when SGLANG_CACHE_POLICY_STATS asked for
        them and the cache observer (SGLANG_CACHE_OBS=1), their only output
        once no rule runs, is on. Requested statistics without the observer
        go too, and the same warning says so. Every other role stops at
        startup where a rule cannot act (`_prepare`), and on
        SGLANG_CACHE_POLICY_STATS=1 without the observer
        (`_check_inert_switches`). A config that
        contradicts itself whatever the role (`_check_kind_combinations`)
        stops decode too, before this. Every decode rank has the same role
        and the same env, so every rank turns off the same."""
        global _STAMP_ON
        stats = self.stats_requested and self.observer_on
        if stats:
            kept = "stay on (SGLANG_CACHE_POLICY_STATS=1)"
        elif self.stats_requested:
            kept = (
                "off: SGLANG_CACHE_POLICY_STATS=1 writes them only through "
                "the cache observer (SGLANG_CACHE_OBS=1), which is not set"
            )
        else:
            kept = "off"
        logger.warning(
            "Cache policy: %s off on this PD decode server: it admits no "
            "request through the prefill adder and extends no prompt, so S1 "
            "gets no reuse to pin and S2/S4 nothing to cut or track; "
            "statistics %s",
            self.requested_rules(),
            kept,
        )
        self.state_pin = False
        self.boundary_kinds = frozenset()
        self.mid_states = False
        self.boundary_states = False
        self.boundary_truncate = False
        self.stats_on = stats
        self.dryrun_on = self.dryrun_on and stats
        if not stats:
            # No cache clock either (`stamp_cache_ts`, same process).
            _STAMP_ON = False

    def _rules_cannot_act(self, reason: str, fix: str) -> None:
        """Every requested rule can never act on this server (``reason``): a
        STARTUP_CONFIG failure."""
        raise _StartupFailed(
            StartupFailure(
                STARTUP_CONFIG,
                f"{self.requested_rules()} requested, but {reason}; {fix}",
            )
        )

    def _check_inert_switches(self, pd_decode: bool) -> None:
        """Switches that only modify another switch stop the server
        (`_StartupFailed`, STARTUP_CONFIG) when that other switch is unset,
        and so do SGLANG_CACHE_POLICY_STATS=1 and the dry run while the
        cache observer, their only output, is off, and SGLANG_CACHE_POLICY
        keys whose readers are all off (`_inert_params`). This holds on
        every role, PD decode included, and also when the policy is off:
        such a switch does nothing, and an operator who set it expects it
        to. One exception: on a PD decode server (``pd_decode``) with a rule
        requested, SGLANG_CACHE_POLICY_STATS=1 without the observer does not
        stop; `_rules_off_on_decode` turns the rules and the statistics off
        with one warning that says why. From the switches as set, before
        anything else in `_prepare`; nothing here applies while these
        switches are unset."""
        kinds = self.boundary_kinds
        extra = bool(kinds & {"m", "h"}) or self.mid_states
        inert = []
        if self.extra_states_l3 and not extra:
            inert.append(
                "SGLANG_CACHE_POLICY_EXTRA_STATES_L3=1 writes the extra states "
                "of kinds m and h and of SGLANG_CACHE_POLICY_MID_STATES (S4) "
                "to L3 (kind c states are not extra states), and none of them "
                "is requested"
            )
        if self.role_tokens is not None and not kinds & {"m", "h"}:
            inert.append(
                "SGLANG_CACHE_POLICY_ROLE_TOKENS is read only by boundary "
                "kinds m and h, and neither is requested"
            )
        if self.dryrun_requested and not self.stats_on:
            inert.append(
                "SGLANG_CACHE_POLICY_DRYRUN=1 logs what the rules would do "
                "with the statistics, which are off (neither "
                "SGLANG_CACHE_POLICY_STATS=1 nor a rule is set)"
            )
        # With a rule, the rule turns the statistics on by itself, so
        # STATS=1 adds only the observer's output. A PD decode server turns
        # the rules off instead (`_rules_off_on_decode`).
        decode_downgrade = pd_decode and self.rules_requested
        if self.stats_requested and not self.observer_on and not decode_downgrade:
            inert.append(
                "SGLANG_CACHE_POLICY_STATS=1 writes the statistics only "
                "through the cache observer (SGLANG_CACHE_OBS=1), which is "
                "not set (a rule turns the statistics on by itself, without "
                "SGLANG_CACHE_POLICY_STATS)"
            )
        if self.dryrun_requested and not self.observer_on:
            inert.append(
                "SGLANG_CACHE_POLICY_DRYRUN=1 writes what the rules would do "
                "only through the cache observer (SGLANG_CACHE_OBS=1), which "
                "is not set"
            )
        if not self.truncate_requested and not self.boundary_states:
            inert.append(
                "SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE=0 changes only how "
                "boundary kinds c, m and h and SGLANG_CACHE_POLICY_MID_STATES "
                "(S4) cut extends, and none of them is requested"
            )
        inert.extend(self._inert_params())
        if inert:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "; ".join(inert)
                    + "; request what the switch acts on or unset the switch",
                )
            )

    def _inert_params(self) -> list[str]:
        """What `_check_inert_switches` reports for SGLANG_CACHE_POLICY: set
        while the statistics are off (nothing reads any key), or setting a
        key whose readers (`PARAM_READERS`: a switch, or the cache observer)
        are all off. A key set to its default value counts as set."""
        if not self.params_set:
            return []
        if not self.stats_on:
            return [
                "SGLANG_CACHE_POLICY sets the parameters of the statistics "
                "and the rules, which are off (neither "
                "SGLANG_CACHE_POLICY_STATS=1 nor a rule is set)"
            ]
        on = {
            "observer": self.observer_on,
            "dryrun": self.dryrun_on and self.observer_on,
            "state_pin": self.state_pin,
            "mid_states": self.mid_states,
        }
        unread: dict[tuple[str, ...], list[str]] = {}
        for key in sorted(self.params_keys):
            readers = PARAM_READERS[key]
            if not any(on[r] for r in readers):
                unread.setdefault(readers, []).append(key)
        out = []
        for readers, keys in unread.items():
            needs = " or ".join(_READER_SWITCHES[r] for r in readers)
            unset = (
                "which is not set" if len(readers) == 1 else "neither of which is set"
            )
            out.append(
                f"SGLANG_CACHE_POLICY sets {', '.join(keys)}, read only with "
                f"{needs}, {unset}"
            )
        return out

    def _check_kind_combinations(self) -> None:
        """Boundary kinds that cannot act with the rest of the switches stop
        the server (`_StartupFailed`, STARTUP_CONFIG) on every role, PD
        decode included: the contradiction is in the env alone, so the same
        env gets the same verdict on every server it is given to. Kind p only
        keeps the extra states of m, h and S4 out of the per-path cap (c
        states are not marked), so p without one of them exempts nothing;
        kind c publishes its state only by cutting the final extend
        (`truncate_extend`), so c with SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE=0
        publishes nothing. Runs before the decode downgrade, while every
        switch is still as set."""
        kinds = self.boundary_kinds
        if "p" in kinds and not (kinds & {"m", "h"} or self.mid_states):
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    f"{self.requested_rules()} requested, but kind p keeps the "
                    "extra states of kinds m and h and of "
                    "SGLANG_CACHE_POLICY_MID_STATES (S4) out of the per-path "
                    "state cap, and none of them is requested, so p exempts "
                    "nothing; request one of them or drop p",
                )
            )
        # With c requested, boundary_truncate is the switch as set.
        if "c" in kinds and not self.boundary_truncate:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    f"{self.requested_rules()} requested, but kind c publishes "
                    "its state only by cutting the final extend at its branch "
                    "point, and SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE=0 forbids "
                    "the cut, so c publishes nothing; set it to 1 or drop c",
                )
            )

    def _prepare(
        self,
        tree_cache,
        pd_decode: bool,
        chunked_prefill: bool,
        recover_joiner: bool = False,
    ) -> bool:
        """The rank-local part of `attach`: whether the policy can be on here,
        with the tree core's statistics and rules on and the S2/S4 inputs
        resolved.

        First the switches that do nothing or contradict each other whatever
        the server, from the env alone: a switch whose only reader is off
        (`_check_inert_switches`, before anything else, also with the policy
        off), kind p without m, h or S4 and kind c without the cut
        (`_check_kind_combinations`); each stops every rank at startup on
        every role, except STATS=1 without the observer on a PD decode server
        with a rule, which the downgrade below turns off. Then a PD decode
        server (``pd_decode``), which never runs the code the rules need: it
        turns every requested rule off with one warning
        (`_rules_off_on_decode`), the only downgrade. Then an
        elastic-EP recover joiner (``recover_joiner``) with a rule still on
        stops: nothing can compare its config with its serving peers. Then
        whether the requested rules can act on this server. A rule the
        operator asked for either works or stops every rank at startup
        (`_StartupFailed`, STARTUP_CONFIG; every input here is
        rank-identical): a cache without a tree core, a disabled radix cache
        (nothing is inserted), S2/S4 without chunked prefill (nothing is cut),
        and below, S1 with the session radix cache, S1 or S2/S4 on a tree
        without Mamba state, and EXTRA_STATES_L3 on a server with no L3
        writer.

        Then the capability check: every tree-core method the switches still
        on call while serving (`required_core_methods`) must be there, before
        any is called. A missing one stops the server when a rule is asked
        for, and leaves a stats-only run off. Raises instead of returning
        False for anything that must stop the server; `attach` keeps it for
        the check."""
        self._check_inert_switches(pd_decode)
        if not self.stats_on:
            return False
        if self.rules_requested:
            self._check_kind_combinations()
        if pd_decode and self.rules_requested:
            self._rules_off_on_decode()
            if not self.stats_on:
                return False
        if recover_joiner and self.rules_requested:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    f"{self.requested_rules()} requested on an elastic-EP "
                    "recover joiner: its peers are already serving, so its "
                    "config cannot be checked against theirs, and a rule that "
                    "decides differently on one rank makes the trees diverge; "
                    "restart the whole server to recover this rank with the "
                    "rules on",
                )
            )
        tree_core = (
            getattr(tree_cache, "tree_core", None) if tree_cache is not None else None
        )
        name = type(tree_cache).__name__
        if tree_core is None:
            if self.rules_requested:
                self._rules_cannot_act(
                    f"{name} keeps no tree core, which every rule acts on",
                    "use the unified radix cache or unset them",
                )
            logger.warning(
                "SGLANG_CACHE_POLICY_STATS=1 but %s keeps no tree core; off",
                name,
            )
            return False
        if self.rules_requested and getattr(tree_cache, "disable", False) is True:
            self._rules_cannot_act(
                f"the radix cache is disabled (--disable-radix-cache, or turned "
                f"off for this model or role), so {name} inserts no node: S1 "
                "pins nothing and S2/S4 publish nothing",
                "enable the radix cache or unset them",
            )
        if self.boundary_states and not chunked_prefill:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    f"{self.requested_rules(s2_s4_only=True)} requested, but "
                    "chunked prefill is off (--chunked-prefill-size <= 0, or "
                    "turned off for this model): S2/S4 publish a state inside "
                    "the prompt only at a cut or at the end of a non-final "
                    "chunk, and without chunked prefill every extend is "
                    "final, so they would publish nothing; turn chunked "
                    "prefill on or unset them",
                )
            )
        observe, rules = self.required_core_methods()
        missing = sorted((observe | rules) - tree_core_policy_methods(tree_core))
        if missing:
            detail = f"{type(tree_core).__name__} lacks {', '.join(missing)}"
            if self.rules_requested:
                raise _StartupFailed(StartupFailure(STARTUP_TREE_CORE, detail))
            logger.warning(
                "SGLANG_CACHE_POLICY_STATS=1 but the tree core lacks the "
                "statistics (%s); off. Overlay the matching TreeCore module.",
                detail,
            )
            return False
        from sglang.srt.mem_cache.cache_observer import get_cache_observer

        obs = get_cache_observer()
        # Only the observer's writer drains the export, so only it fills it.
        self.export_evictions = bool(obs.enabled and obs.writer())
        if self.observer_on:
            # The prompt-tail class a release stamps feeds only the observer's
            # output, so releases classify it only with the observer on
            # (`on_release`). Every rank stamps it, and the startup check
            # makes every rank hold the same SGLANG_CACHE_OBS
            # (`decision_config`), so the ranks' trees stay the same. Each
            # rank reads the chat tokens for it here, once, instead of
            # reading tokenizer.json on the serving path. Only the rank that
            # writes the observer's lines warns about missing tokens.
            obs.special_ids(quiet=not obs.writer())
        p = self.params
        _setup_call(
            tree_core.set_policy_params,
            True,
            self.export_evictions,
            p.half_life_s,
            p.gap_alpha,
            p.evicted_cap,
        )
        self.tree_core = tree_core
        self.page_size = max(1, int(getattr(tree_cache, "page_size", 1) or 1))
        if self.state_pin:
            self._check_state_pin_inputs(tree_cache, tree_core)
        if self.boundary_states:
            self._setup_boundaries(tree_cache)
        self._apply_rules(tree_core)
        return True

    def _check_state_pin_inputs(self, tree_cache, tree_core) -> None:
        """S1 inputs: a tree with Mamba state (S1 pins Mamba states, as
        S2/S4 add them), the state_cost Mamba walk when SGLANG_CACHE_POLICY
        sets pin_cost_bonus (the default LRU walk never reads it), and no
        session radix cache. With session references
        (Python tree core only; the Rust core refuses them) the device and
        host Mamba walks take the base path and evict pinned states like any
        other, so S1 would run without protecting a pin. Each stops the
        server (`_StartupFailed`, STARTUP_CONFIG).

        S1 also backs up each pinned GPU-only state to DRAM
        (`UnifiedRadixCache.policy_back_up_pinned_states`). HiCache buffer
        mode and the external cache linker never issue that copy, so S1
        with either stops the server too. Without HiCache there is no DRAM
        tier: S1 pins only, which is logged once here, and the tick does not
        count those states as missing a copy (``pin_dram_copy``)."""
        name = type(tree_cache).__name__
        mamba = _mamba_component(tree_cache)
        if mamba is None:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "SGLANG_CACHE_POLICY_STATE_PIN (S1) pins Mamba states, but "
                    f"{name} holds no Mamba state; unset it for this model",
                )
            )
        if (
            "pin_cost_bonus" in self.params_keys
            and getattr(mamba, "state_cost", None) is None
        ):
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "SGLANG_CACHE_POLICY sets pin_cost_bonus, which S1 adds to "
                    "a pinned state's eviction priority only under "
                    "--radix-eviction-policy state_cost, and this server runs "
                    "the LRU Mamba eviction walk, which never reads it; run "
                    "state_cost or drop the key",
                )
            )
        if (
            getattr(tree_cache, "enable_session_radix_cache", False) is True
            or getattr(tree_core, "enable_session_radix_cache", False) is True
        ):
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "SGLANG_CACHE_POLICY_STATE_PIN (S1) is not supported with "
                    "--enable-session-radix-cache: the Mamba eviction walks of "
                    "the session radix cache do not skip pinned states; drop "
                    "one of them",
                )
            )
        no_copy = []
        if getattr(tree_cache, "buffer_pipeline", None) is not None:
            no_copy.append(
                "HiCache buffer mode (--hicache-host-memory-mode buffer_only)"
            )
        if getattr(tree_cache, "linker", None) is not None:
            no_copy.append("the external cache linker")
        if no_copy:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "SGLANG_CACHE_POLICY_STATE_PIN (S1) pins hot states and "
                    "backs up each pinned GPU-only state to DRAM, but "
                    f"{' and '.join(no_copy)} never issues that copy; unset "
                    "S1 or run HiCache in cache mode",
                )
            )
        if getattr(tree_cache, "cache_controller", None) is None:
            self.pin_dram_copy = False
            logger.info(
                "Cache policy: S1 pins states on GPU only; without HiCache "
                "there is no DRAM tier for the copy of a pinned GPU-only state"
            )

    def _apply_rules(self, tree_core) -> None:
        """Hand S1 and the `p` kind to the tree core (``set_policy_rules``)
        before the agreement check. An error raises into `attach`, which
        keeps it for the check (raising here would leave the other ranks
        waiting in the collective)."""
        if not (self.state_pin or "p" in self.boundary_kinds):
            return
        p = self.params
        _setup_call(
            tree_core.set_policy_rules,
            self.state_pin,
            "p" in self.boundary_kinds,
            p.x_s,
            p.y_on,
            p.y_off,
            p.f_on,
            p.f_off,
            p.state_pin_slots,
            p.pin_cost_bonus,
        )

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
        rec = self._record_admission(req.policy_match, fallback, len(ids), continuation)
        self.ns["admit"] += time.perf_counter_ns() - t0
        self.counters["admissions"] += 1
        if rec is None:
            self.counters["admissions_no_match"] += 1
            return
        req.policy_admission = rec
        self._output_only(self._count_admission, rec)

    def _count_admission(self, rec) -> None:
        (_, _, credited, continues, _, _, _, gap, end_tail, _, distinct) = rec
        self.counters["credited_nodes"] += credited
        if continues:
            self.counters["admissions_continue"] += 1
            if distinct:
                self.counters["admissions_new_continuation"] += 1
        if gap is not None:
            self.counters["returns_to_prompt_end"] += 1
            self.gap_by_tail[tail_name(end_tail)].add(gap)

    def _output_only(self, fn, *args) -> None:
        """Run bookkeeping that only feeds the observer's output (counters,
        histograms, the writer rank's eviction drain), never a decision. An
        error there is logged once and counted (``policy_errors``) instead of
        raised: the drain runs on the writer rank only, so raising would stop
        that rank alone and leave the others blocked in the next collective.
        The tree-core calls (rank-replicated state) stay unguarded: their
        inputs are rank-identical, so an error there raises on every rank and
        stops the server, where swallowing it on some ranks would leave the
        ranks' trees different."""
        try:
            fn(*args)
        except Exception:
            self.counters["policy_errors"] += 1
            if self.counters["policy_errors"] == 1:
                logger.exception(
                    "Cache policy output hook %s failed; counted in "
                    "policy_errors from now on",
                    getattr(fn, "__name__", fn),
                )

    @rank_consensus(same_params=True, same_results=True)
    def _record_admission(self, last_visited, fallback, key_len, continuation):
        return self.tree_core.record_policy_admission(
            last_visited, fallback, key_len, continuation
        )

    def on_release(self, req) -> None:
        """A finished request, after its release insert: stamp
        ``req.last_node``, the end of the inserted span (or, with nothing
        inserted, the node set before), with the clock and the prompt-tail
        class (module docstring, "release"). Output only: the stamp feeds the
        return gaps and the class counts, no decision. Only the observer's
        output reads the class, so it is classified only with the observer
        on (every rank, from the chat tokens `_prepare` read; the writer
        reuses the observer's own result, ``req.obs_tail``), and is 0
        (unknown) otherwise."""
        if not self.enabled or not req.finished():
            return
        node = req.last_node
        if not isinstance(node, int):
            return
        tail = 0
        if self.observer_on:
            t0 = time.perf_counter_ns()
            classes = getattr(req, "obs_tail", None)
            if classes is None:
                from sglang.srt.mem_cache.cache_observer import get_cache_observer

                classes = get_cache_observer().classify_tail(req.origin_input_ids)
            tail = tail_code(classes)
            self.ns["tail"] += time.perf_counter_ns() - t0
        t0 = time.perf_counter_ns()
        ok = self._record_release(node, tail)
        self.ns["release"] += time.perf_counter_ns() - t0
        self.counters["releases"] += 1
        if not ok:
            self.counters["releases_unrecorded"] += 1
        if self.export_evictions and self.counters["releases"] % 64 == 0:
            self._output_only(self.drain_evictions)

    @rank_consensus(same_params=True, same_results=True)
    def _record_release(self, node_id, tail):
        return self.tree_core.record_policy_release(node_id, tail)

    def _setup_boundaries(self, tree_cache) -> None:
        """S2/S4 inputs: the role tokens (h, m), the cache's checkpoint grid (a
        position must land where the tree can name a state) and the state
        chunk (where a kernel snapshot exists). A requested kind whose input
        is missing (a tree without Mamba state; m or h without role tokens)
        stops the server (`_StartupFailed`, STARTUP_CONFIG) instead of
        turning off, with the cause in this rank's error. So does
        SGLANG_CACHE_POLICY_EXTRA_STATES_L3=1 on a server with no L3 writer:
        it changes only what HiCache storage (cache or buffer mode) and the
        external cache linker write to L3. The check sees only the writers
        configured at startup; a storage backend attached later through the
        runtime attach API does not count."""
        mamba = _mamba_component(tree_cache)
        if mamba is None:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "SGLANG_CACHE_POLICY_BOUNDARY_STATES (kinds c, m, h) and "
                    "SGLANG_CACHE_POLICY_MID_STATES add Mamba states, but "
                    f"{type(tree_cache).__name__} holds no Mamba state; unset "
                    "them for this model",
                )
            )
        self.s2_grid = int(mamba.mamba_checkpoint_grid)
        self.s2_chunk = int(mamba.mamba_cache_chunk_size)
        # Buffer mode runs only with a storage backend, so enable_storage
        # covers it.
        has_l3_writer = (
            getattr(tree_cache, "enable_storage", False) is True
            or getattr(tree_cache, "linker", None) is not None
        )
        if self.extra_states_l3 and not has_l3_writer:
            raise _StartupFailed(
                StartupFailure(
                    STARTUP_CONFIG,
                    "SGLANG_CACHE_POLICY_EXTRA_STATES_L3=1 writes the extra "
                    "states of kinds m and h and of S4 to L3, but this server "
                    "has no L3 writer (no HiCache storage backend at startup, "
                    "--hicache-storage-backend, and no external cache "
                    "linker), so nothing reaches L3; start with one of them "
                    "or unset it (a storage backend attached later through "
                    "the runtime attach API does not satisfy this startup "
                    "check)",
                )
            )
        if self.boundary_kinds & {"m", "h"} and self.role_tokens is None:
            hint = (
                "; set SGLANG_CACHE_POLICY_ROLE_TOKENS to the user role token "
                "id, then the other message-start token ids"
            )
            try:
                self.role_tokens = glm_role_tokens()
            except Exception as e:
                raise _StartupFailed(
                    StartupFailure(
                        STARTUP_CONFIG,
                        "boundary kinds m and h need role tokens and "
                        f"SGLANG_CACHE_POLICY_ROLE_TOKENS is unset: {e}{hint}",
                        e,
                    )
                ) from e
            if not self.role_tokens:
                raise _StartupFailed(
                    StartupFailure(
                        STARTUP_CONFIG,
                        "boundary kinds m and h need role tokens and "
                        "SGLANG_CACHE_POLICY_ROLE_TOKENS is unset: the "
                        "tokenizer.json has no <|user|> token" + hint,
                    )
                )

    # ---- S2/S4: boundary and mid states (every rank, same order) ----

    def s2_boundaries(self, req) -> tuple[tuple[int, str], ...]:
        """The request's static positions (h, m, S4) as sorted (position,
        kind), computed once from its prompt and cached on it; () when off."""
        if not self.enabled or not self.boundary_states:
            return ()
        bounds = getattr(req, "policy_bounds", None)
        if bounds is None:
            t0 = time.perf_counter_ns()
            bounds = self._boundaries_of(req.rid, req.origin_input_ids)
            self.ns["s2_scan"] += time.perf_counter_ns() - t0
            req.policy_bounds = bounds
        return bounds

    @rank_consensus(same_params=["rid"], same_results=True)
    def _boundaries_of(self, rid, token_ids) -> tuple[tuple[int, str], ...]:
        return structural_boundaries(
            token_ids,
            self.role_tokens or (),
            self.s2_grid,
            self.boundary_kinds,
            self.params.s4_interval if self.mid_states else 0,
        )

    def _s4_budget_left(self) -> bool:
        """Whether the S4 bucket holds a state; refilled on the cache clock
        (rank-identical), spent when an S4 position is picked (`_pick`: a
        committed cut, a tracked position, a checkpoint at a position) and
        refunded once, with the pick forgotten, when its checkpoint publishes
        nothing (no free state slot, `on_no_slot`; the state exists already,
        `on_checkpoint_insert`). A pick that publishes leaves the picks for
        the request's published positions (`req.policy_published`), so a
        later checkpoint at the same position is neither forced (it is
        deferred as without the policy) nor refunded. The bucket never goes
        below zero and never over-spends. It can under-spend: a picked
        position whose request ends (finishes, aborts) or moves on before
        the checkpoint at it is taken is not refunded, since the finished
        insert does not report which picks it published."""
        p = self.params
        if self._s4_clock is None:
            self._s4_clock, self._s4_tokens = self.clock, p.s4_burst
        elif self.clock > self._s4_clock:
            self._s4_tokens = min(
                p.s4_burst,
                self._s4_tokens + (self.clock - self._s4_clock) * p.s4_states_per_s,
            )
            self._s4_clock = self.clock
        return self._s4_tokens >= 1.0

    def _candidates(self, req, lo: int, hi: int) -> list[tuple[int, str]]:
        """Positions strictly inside (lo, hi): the static ones (S4 only while
        its budget lasts or already picked for this request) and, for kind c,
        the request's branch point. An S4 position dropped for the budget is
        counted once per request and position (``s4_skipped_budget``), as the
        S2 skips are counted once per request and reason, although every
        admission attempt asks again."""
        picked = getattr(req, "policy_picked", None) or ()
        out = []
        s4_ok = None
        for b, kind in self.s2_boundaries(req):
            if not lo < b < hi:
                continue
            if kind == "s" and b not in picked:
                if s4_ok is None:
                    s4_ok = self._s4_budget_left()
                if not s4_ok:
                    skipped = getattr(req, "policy_s4_skipped", None)
                    if skipped is None:
                        skipped = req.policy_s4_skipped = set()
                    if b not in skipped:
                        skipped.add(b)
                        self.counters["s4_skipped_budget"] += 1
                    continue
            out.append((b, kind))
        if "c" in self.boundary_kinds:
            branch = getattr(req, "mamba_branching_seqlen", None)
            if branch is not None and lo < branch < hi:
                out.append((branch, "c"))
                out.sort()
        return out

    def _pick(self, req, b: int, kind: str) -> None:
        """Record position ``b`` for the request. A new S4 position spends
        its state from the bucket now (callers pick one only while the bucket
        holds one and nothing was picked since they checked), so several
        requests in one pass cannot overspend it."""
        picked = getattr(req, "policy_picked", None)
        if picked is None:
            picked = req.policy_picked = {}
        if kind == "s" and b not in picked:
            self._s4_budget_left()
            self._s4_tokens -= 1.0
        picked[b] = kind

    def _unpick(self, req, b: int) -> Optional[str]:
        """Forget the pick at ``b``, refunding an S4 state; its kind, or None
        when ``b`` was not picked (nothing to refund)."""
        picked = getattr(req, "policy_picked", None)
        kind = picked.pop(b, None) if picked else None
        if kind == "s":
            self._s4_budget_left()
            self._s4_tokens = min(self.params.s4_burst, self._s4_tokens + 1.0)
        return kind

    def boundary_in_extend(
        self, req, prefix_len: int, track_seqlen: int, chunk: int
    ) -> Optional[int]:
        """The position an extend over (prefix_len, track_seqlen) tracks
        instead of its own checkpoint: the deepest static position inside it
        on the state-chunk grid past the prefix (as `branch_checkpoint`
        requires). None when its own checkpoint is itself a position (it is
        published as is) or nothing qualifies."""
        if not self.enabled or not self.boundary_states:
            return None
        cands = [
            (b, k)
            for b, k in self._candidates(req, prefix_len, track_seqlen)
            if k != "c" and (b - prefix_len) % chunk == 0
        ]
        if not cands:
            return None
        b, kind = cands[-1]
        self._pick(req, b, kind)
        self.counters[f"s2_tracked_{kind}"] += 1
        return b

    def is_boundary(self, req, checkpoint_len: int) -> bool:
        """Whether a running request's checkpoint at ``checkpoint_len`` is an
        S2/S4 state to publish (never deferred). Not at a position whose
        state this request published already and has not picked again: a
        checkpoint there is deferred as without the policy, and nothing is
        picked, spent or refunded for it. (A published checkpoint clears
        the tracked position, so today a running checkpoint comes back to a
        published position only after a new pick there, such as an extend
        that crosses it again after a retraction; this keeps the budget
        exact if another path ever does.)"""
        if not self.enabled or not self.boundary_states:
            return False
        picked = getattr(req, "policy_picked", None)
        if picked and checkpoint_len in picked:
            return True
        published = getattr(req, "policy_published", None)
        if published and checkpoint_len in published:
            return False
        for b, kind in self.s2_boundaries(req):
            if b == checkpoint_len:
                if kind == "s" and not self._s4_budget_left():
                    return False
                self._pick(req, b, kind)
                return True
        return False

    def truncate_extend(
        self,
        req,
        prefix_len: int,
        extend_len: int,
        aligns,
        busy: bool,
        busy_reason: str = "s2_skipped_chunk_busy",
    ) -> Optional[S2Cut]:
        """Voluntary truncation: the cut that ends this final extend at its
        first position (c, m, h or S4), or None. The adder asks only once
        admission is over (`PrefillAdder.cut_after_admission`), so a cut
        never takes the one chunked slot in that pass from a request that
        needs a chunk. Refused (counted once per request and reason) when the
        pass's chunked slot is taken (``busy``: only one unfinished chunked
        request can be tracked; counted as ``busy_reason``, by default a
        chunked request of the pass, ``s2_skipped_slot_used_by_cut`` when an
        earlier cut of the pass took it) or when the cut would leave the
        grids. Records nothing; the adder calls `commit_cut` once it
        shortens the extend."""
        if not self.boundary_truncate:
            return None
        cands = self._candidates(req, prefix_len, prefix_len + extend_len)
        if not cands:
            return None
        b, kind = cands[0]
        cut = b - prefix_len
        reason = None
        if busy:
            reason = busy_reason
        elif cut % self.s2_grid or any(a and cut % a for a in aligns):
            reason = "s2_skipped_unaligned"
        if reason is not None:
            key = f"{reason}_{kind}"
            if getattr(req, "policy_s2_skip", None) != key:
                req.policy_s2_skip = key
                self.counters[key] += 1
            return None
        return S2Cut(cut, b, kind)

    def commit_cut(self, req, cut: S2Cut) -> None:
        """The adder committed a cut `truncate_extend` proposed: pick its
        position (spending an S4 state) and count it. Between the proposal
        and this call nothing else picks, so an S4 state the proposal saw is
        still in the bucket."""
        self._pick(req, cut.position, cut.kind)
        self.counters[f"s2_truncations_{cut.kind}"] += 1

    def count(self, name: str, n: int = 1) -> None:
        if self.enabled:
            self.counters[name] += n

    def on_no_slot(self, req, checkpoint_len: int) -> None:
        """A picked position's checkpoint publishes nothing (no free state
        slot, or no source slot for a host-only copy;
        `MambaComponent._checkpoint_found_no_slot`): count it, forget the
        pick and refund an S4 state. A later checkpoint at the position picks
        (and spends) again through `is_boundary`, so each spent state is
        refunded at most once."""
        if not self.enabled or not self.boundary_states:
            return
        if self._unpick(req, checkpoint_len) is not None:
            self.counters["s2_skipped_no_slot"] += 1

    def on_checkpoint_insert(
        self, req, tree_cache, node_id, cache_len: int, existed: bool
    ) -> None:
        """After a running request's checkpoint insert at a picked position:
        count it; an extra state (m, h, S4) is marked on its node (class 3:
        kept out of L3 unless SGLANG_CACHE_POLICY_EXTRA_STATES_L3=1, and out
        of the path cap with kind p). A state that existed already gives its
        S4 state back and the pick is forgotten. A published state keeps
        what it spent: its pick moves to ``req.policy_published``, so no
        later checkpoint at the position finds it picked and refunds it
        (`is_boundary`, `on_no_slot`)."""
        if not self.enabled or not self.boundary_states:
            return
        picked = getattr(req, "policy_picked", None)
        kind = picked.get(cache_len) if picked else None
        if kind is None:
            return
        if existed:
            self.counters[f"s2_skipped_exists_{kind}"] += 1
            self._unpick(req, cache_len)
            return
        del picked[cache_len]
        published = getattr(req, "policy_published", None)
        if published is None:
            published = req.policy_published = set()
        published.add(cache_len)
        self.counters[f"s2_published_{kind}"] += 1
        if kind != "c":
            self._mark_boundary(node_id)

    @rank_consensus(same_params=True, same_results=True)
    def _mark_boundary(self, node_id) -> bool:
        return self.tree_core.policy_mark_boundary(node_id)

    def skip_l3_state(self, tree_core, node_id) -> bool:
        """Whether the L3 write of ``node_id`` leaves out its Mamba state: an
        extra state (m, h, S4) while SGLANG_CACHE_POLICY_EXTRA_STATES_L3=0.
        Its KV is written as before."""
        if not self.enabled or not self.boundary_states or self.extra_states_l3:
            return False
        if _has_boundary_mark(tree_core, node_id):
            self.count_l3_skip(tree_core, node_id)
            return True
        return False

    def count_l3_skip(self, tree_core, node_id) -> None:
        """Count ``l3_state_skipped`` once per node whose state is left out,
        on every write path. Buffer mode asks again at each hit that queues
        the node, because a state left out is never believed stored; the
        cache-mode write and the linker ask once per write or offload of the
        node. Output only. A node id is never reused; ids whose boundary mark
        is gone (the state left the node) are dropped whenever the set
        doubles, so it holds about the marked nodes."""
        seen = self._l3_skipped_nodes
        if node_id in seen:
            return
        if len(seen) >= self._l3_skipped_prune_at:
            seen = {n for n in seen if _has_boundary_mark(tree_core, n)}
            self._l3_skipped_nodes = seen
            self._l3_skipped_prune_at = max(_L3_SKIPPED_PRUNE_MIN, 2 * len(seen))
        seen.add(node_id)
        self.counters["l3_state_skipped"] += 1

    def extra_state_pending(self, req, cache_len: int) -> bool:
        """Whether the running request's checkpoint at ``cache_len``, about
        to be inserted, publishes an extra state (m, h, S4) that stays out of
        L3. For a writer that offloads during the insert, before
        `on_checkpoint_insert` marks the node (the external linker)."""
        if not self.enabled or not self.boundary_states or self.extra_states_l3:
            return False
        picked = getattr(req, "policy_picked", None)
        kind = picked.get(cache_len) if picked else None
        return kind is not None and kind != "c"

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
        # Without HiCache no copy applies (`pin_dram_copy`), so none failed.
        if need_host and self.pin_dram_copy:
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
        if not self.state_pin and not self.boundary_states and not self.boundary_kinds:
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
            # "prompt_end" = a release stamped the node (CLASS_PROMPT_END).
            "class": dict(
                zip(("unknown", "shared", "prompt_end", "other"), class_hist)
            ),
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
            "gap_by_tail_s": {
                k: h.dump(False) for k, h in sorted(self.gap_by_tail.items())
            },
            "evict": {
                key: {
                    "idle_s": self.evict_idle[key].dump(),
                    "value": self.evict_value[key].dump(),
                    "fanout_tokens": {
                        str(k): v for k, v in sorted(self.evict_fanout[key].items())
                    },
                    "class_tokens": {
                        str(k): v for k, v in sorted(self.evict_class[key].items())
                    },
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
    """The process's runtime, built from the env on first use. A config that
    cannot be read (a bad switch value, SGLANG_CACHE_POLICY with unknown keys,
    a missing or unparsable ``@file``) does not raise here: the runtime stays
    off and holds the failure, which `CachePolicyRuntime.attach` reports on
    every rank after the agreement check. Raising here, before the check,
    would stop this rank alone and leave the others waiting in it."""
    global _RUNTIME
    if _RUNTIME is None:
        try:
            _RUNTIME = _runtime_from_env()
        except Exception as e:
            runtime = CachePolicyRuntime(False, False, None)
            runtime.startup_failure = StartupFailure.of(STARTUP_CONFIG, e)
            logger.error("Cannot read the cache policy config: %s", e)
            _RUNTIME = runtime
    return _RUNTIME


def tick_cache_policy(scheduler) -> None:
    """Cache policy stage 2: the periodic S1 pin recompute (only with
    SGLANG_CACHE_POLICY_STATE_PIN=1). Every loop's batch selection calls
    it once per step, after the HiCache events and before any rank-local
    decision: normal and overlap (`get_next_batch_to_run`), PD prefill
    (`get_next_disagg_prefill_batch_to_run` and the PP PD prefill loop)
    and PD decode (`get_next_disagg_decode_batch_to_run`; a PD decode
    server never has S1 on, so there it returns at once). Every rank of
    a loop reaches it at the same step, so the pins agree across ranks.
    Not from `_process_hicache_events`: the PD prefill loop also pumps
    those while it waits for a batch result, which is rank-local."""
    policy = get_cache_policy()
    if policy.enabled and policy.state_pin:
        policy.tick(scheduler.tree_cache)


def _runtime_from_env() -> CachePolicyRuntime:
    return CachePolicyRuntime(
        bool(envs.SGLANG_CACHE_POLICY_STATS.get()),
        bool(envs.SGLANG_CACHE_POLICY_DRYRUN.get()),
        envs.SGLANG_CACHE_POLICY.get(),
        state_pin=bool(envs.SGLANG_CACHE_POLICY_STATE_PIN.get()),
        boundary_kinds=parse_boundary_kinds(
            envs.SGLANG_CACHE_POLICY_BOUNDARY_STATES.get()
        ),
        boundary_truncate=bool(envs.SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE.get()),
        role_tokens=parse_role_tokens(envs.SGLANG_CACHE_POLICY_ROLE_TOKENS.get()),
        mid_states=bool(envs.SGLANG_CACHE_POLICY_MID_STATES.get()),
        extra_states_l3=bool(envs.SGLANG_CACHE_POLICY_EXTRA_STATES_L3.get()),
        observer_on=bool(envs.SGLANG_CACHE_OBS.get()),
    )


def reset_cache_policy_for_test(
    stats_on: bool,
    dryrun_on: bool = False,
    raw_params: Optional[str] = None,
    observer_on: bool = True,
    **rules,
) -> CachePolicyRuntime:
    """A fresh process runtime. ``observer_on`` (SGLANG_CACHE_OBS) defaults
    to on, as on a server that writes the statistics; a test of what needs
    the observer passes False."""
    global _RUNTIME, _STAMP_ON
    _RUNTIME = CachePolicyRuntime(
        stats_on, dryrun_on, raw_params, observer_on=observer_on, **rules
    )
    _STAMP_ON = _RUNTIME.stats_on
    return _RUNTIME
