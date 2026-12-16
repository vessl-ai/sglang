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
- release: a finished request stamps ``req.last_node`` after its release
  insert with the cache clock and its prompt-tail class. That is the end of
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
    # S4 (SGLANG_CACHE_POLICY_MID_STATES=1): a state at every multiple of
    # s4_interval tokens a prefill crosses, within a budget of s4_states_per_s
    # published states (bucket of s4_burst) on the cache clock. Defaults and
    # their evidence: w24 REPORT.md (w23 simulation: N = 32k, range 16k-64k).
    s4_interval: int = 32768
    s4_states_per_s: float = 4.0
    s4_burst: float = 16.0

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
        if self.s4_interval <= 0 or self.s4_states_per_s < 0 or self.s4_burst < 1:
            raise ValueError("need s4_interval > 0, s4_states_per_s >= 0, s4_burst >= 1")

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
        "hicache_guard_loaded_span": bool(
            envs.SGLANG_HICACHE_GUARD_LOADED_SPAN.get()
        ),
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


def agree_across_ranks(digest_hex: str, cpu_groups) -> bool:
    """Abort unless every rank of ``cpu_groups`` computed the same decision
    config digest (design Q7): MIN and MAX of its first 60 bits must match.
    A rule that changes cache decisions must decide the same thing on every
    rank, so its parameters (and every derived input such as resolved token
    ids) must be identical; a rank that read another file or tokenizer stops
    the server here instead of diverging silently later.

    ``cpu_groups``: one CPU group, or a sequence of them that together
    connect every rank to check, such as a server's TP group and PP group
    (`Scheduler.cache_policy_agreement_groups`). MIN and MAX are all-reduced
    over each group in turn, every rank taking part in every group it
    belongs to, so on a TP x PP grid every rank ends with the MIN and MAX of
    the whole grid and every rank raises or none does. None, an empty
    sequence or groups of one rank skip the check. Returns whether another
    rank was checked."""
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
    value = int(digest_hex[:15], 16)
    lo = torch.tensor([value], dtype=torch.int64)
    hi = torch.tensor([value], dtype=torch.int64)
    for group in groups:
        dist.all_reduce(lo, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(hi, op=dist.ReduceOp.MAX, group=group)
    if int(lo.item()) != value or int(hi.item()) != value:
        raise RuntimeError(
            "SGLANG_CACHE_POLICY decision config differs across ranks "
            f"(this rank {digest_hex[:15]}, min {int(lo.item()):015x}, "
            f"max {int(hi.item()):015x}; all zeros = a rank with the policy "
            "off and SGLANG_MAMBA_KEEP_FORK_STATES and "
            "SGLANG_HICACHE_GUARD_LOADED_SPAN unset); every rank must read the "
            "same SGLANG_CACHE_POLICY*, SGLANG_MAMBA_KEEP_FORK_STATES and "
            "SGLANG_HICACHE_GUARD_LOADED_SPAN env, files and tokenizer, and "
            "load the same TreeCore module"
        )
    return True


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


# S2 boundary kinds (w23 names): c = cut a final extend at its branch point so
# the prompt end is published and inserted too; m = the newest message's
# start; h = the end of the system part (shared harness); p = keep S2/S4
# states out of the per-path state cap.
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
    model's tokenizer.json (the observer's lookup); () when unavailable."""
    from sglang.srt.mem_cache.cache_observer import get_cache_observer

    sp = get_cache_observer().special_ids()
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
    ):
        kinds = frozenset(boundary_kinds)
        # A rule needs the statistics, so it turns them on.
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
        # Why this rank's tree core could not take the S1/`p` rules
        # (`_apply_rules`); None when it took them or none were asked for.
        self.rules_error: Optional[str] = None
        # Nodes whose left-out L3 state was counted (`count_l3_skip`).
        self._l3_skipped_nodes: set = set()
        self._l3_skipped_prune_at = _L3_SKIPPED_PRUNE_MIN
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
        and the request stream: the parameters, the rule switches and the
        cache switches outside the policy (`env_decision_switches`)."""
        return {
            "params": dataclasses.asdict(self.params),
            "rules": {
                "state_pin": self.state_pin,
                "boundary_kinds": sorted(self.boundary_kinds),
                "boundary_truncate": self.boundary_truncate,
                "mid_states": self.mid_states,
                "extra_states_l3": self.extra_states_l3,
                "role_tokens": list(self.role_tokens or ()),
                "s2_grid": self.s2_grid,
                "s2_chunk": self.s2_chunk,
                # Whether the tree core took the S1/`p` rules: a fact of the
                # module this rank loaded, not of its env (`_apply_rules`).
                "tree_core_rules": self.rules_error is None,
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
        ``rem_chunk_tokens``). Without chunked prefill no extend is cut, so
        S2/S4 publish nothing; warned once."""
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

    def attach(self, tree_cache, cpu_groups=None) -> bool:
        """Turn the statistics on in ``tree_cache``'s tree core. A cache
        without statistics (another cache type, an old extension) stays off.
        ``cpu_groups``: the CPU group, or the groups, whose ranks must agree
        on the decision config (``agree_across_ranks``; the scheduler passes
        its TP and PP groups); None skips the check (one rank, tests). Every
        rank takes part in the check, also one where the policy
        stays off (it offers `off_digest`: ``OFF_DIGEST`` unless a switch of
        `env_decision_switches` is set), so ranks that disagree on whether
        the policy is on, or on one of those switches, stop the server
        instead of blocking in the collective or diverging later. S1 and the
        `p` kind are handed to the tree core before the check
        (`_apply_rules`); a core that cannot take them stops the server
        instead of running without them."""
        on = self._prepare(tree_cache)
        # Before any decision: every rank must hold the same config (the
        # resolved role tokens and checkpoint grid, and whether the tree core
        # took the rules, included), or be off.
        agreed = agree_across_ranks(
            self.decision_digest() if on else off_digest(), cpu_groups
        )
        if not on:
            return False
        if self.rules_error is not None:
            # The check passed, so every rank it covered failed here too and
            # raises with this one: none runs without the rules it was given.
            raise RuntimeError(
                "SGLANG_CACHE_POLICY_STATE_PIN=1 or SGLANG_CACHE_POLICY_BOUNDARY_STATES "
                "with p is set, but the tree core cannot apply these rules "
                f"({self.rules_error}). Overlay the matching TreeCore module "
                "or unset them."
            )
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

    def _prepare(self, tree_cache) -> bool:
        """The rank-local part of `attach`: whether the policy can be on here,
        with the tree core's statistics on and the S2/S4 inputs resolved."""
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
        if self.boundary_states:
            self._setup_boundaries(tree_cache)
        # After _setup_boundaries, which can drop the `p` kind.
        self._apply_rules(tree_core)
        return True

    def _apply_rules(self, tree_core) -> None:
        """Hand S1 and the `p` kind to the tree core (``set_policy_rules``)
        before the agreement check. Whether the loaded TreeCore module has the
        rules is a fact of this rank: each node loads its own module. So the
        outcome goes into `decision_config` (``tree_core_rules``) instead of
        turning the rules off on this rank alone: ranks whose modules differ
        stop at the check, and when every rank failed, `attach` raises on
        every rank. Any error is kept for the check, not raised here, where
        it would leave the other ranks waiting in the collective."""
        self.rules_error = None
        if not (self.state_pin or "p" in self.boundary_kinds):
            return
        p = self.params
        try:
            tree_core.set_policy_rules(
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
        except Exception as e:
            self.rules_error = f"{type(e).__name__}: {e}"
            logger.error(
                "The tree core cannot apply the S1/p rules (%s); the startup "
                "check stops the server",
                self.rules_error,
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
        rec = self._record_admission(
            req.policy_match, fallback, len(ids), continuation
        )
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
        return gaps and the class counts, no decision."""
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
            self._output_only(self.drain_evictions)

    @rank_consensus(same_params=True, same_results=True)
    def _record_release(self, node_id, tail):
        return self.tree_core.record_policy_release(node_id, tail)

    def _setup_boundaries(self, tree_cache) -> None:
        """S2/S4 inputs: the role tokens (h, m), the cache's checkpoint grid (a
        position must land where the tree can name a state) and the state
        chunk (where a kernel snapshot exists)."""
        from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

        components = getattr(tree_cache, "components", None) or {}
        mamba = components.get(ComponentType.MAMBA)
        if mamba is None:
            logger.warning("A boundary or mid-state rule is on but the tree has no Mamba state; off")
            self.boundary_kinds = frozenset()
            self.mid_states = self.boundary_states = self.boundary_truncate = False
            return
        self.s2_grid = int(mamba.mamba_checkpoint_grid)
        self.s2_chunk = int(mamba.mamba_cache_chunk_size)
        if self.boundary_kinds & {"m", "h"}:
            if self.role_tokens is None:
                self.role_tokens = glm_role_tokens()
            if not self.role_tokens:
                logger.warning("Boundary kinds m/h need role tokens; none resolved; m and h off")
                self.boundary_kinds = self.boundary_kinds - {"m", "h"}
                self.boundary_states = bool(self.boundary_kinds & {"c"}) or self.mid_states
                self.boundary_truncate = self.boundary_truncate and self.boundary_states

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
        `on_checkpoint_insert`). The bucket never goes below zero and never
        over-spends. It can under-spend: a picked position whose request
        ends (finishes, aborts) or moves on before the checkpoint at it is
        taken is not refunded, since the finished insert does not report
        which picks it published."""
        p = self.params
        if self._s4_clock is None:
            self._s4_clock, self._s4_tokens = self.clock, p.s4_burst
        elif self.clock > self._s4_clock:
            self._s4_tokens = min(
                p.s4_burst, self._s4_tokens + (self.clock - self._s4_clock) * p.s4_states_per_s
            )
            self._s4_clock = self.clock
        return self._s4_tokens >= 1.0

    def _candidates(self, req, lo: int, hi: int) -> list[tuple[int, str]]:
        """Positions strictly inside (lo, hi): the static ones (S4 only while
        its budget lasts or already picked for this request) and, for kind c,
        the request's branch point."""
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
        S2/S4 state to publish (never deferred)."""
        if not self.enabled or not self.boundary_states:
            return False
        picked = getattr(req, "policy_picked", None)
        if picked and checkpoint_len in picked:
            return True
        for b, kind in self.s2_boundaries(req):
            if b == checkpoint_len:
                if kind == "s" and not self._s4_budget_left():
                    return False
                self._pick(req, b, kind)
                return True
        return False

    def truncate_extend(
        self, req, prefix_len: int, extend_len: int, aligns, busy: bool
    ) -> Optional[S2Cut]:
        """Voluntary truncation: the cut that ends this final extend at its
        first position (c, m, h or S4), or None. Refused (counted once per
        request and reason) when another chunked request exists or was made
        in this pass (only one unfinished chunked request can be tracked) or
        when the cut would leave the grids. Records nothing: an admission
        rejected after this, or a shape chosen again, leaves no pick and
        spends no S4 state; the adder calls `commit_cut` once the request
        runs with the cut."""
        if not self.boundary_truncate:
            return None
        cands = self._candidates(req, prefix_len, prefix_len + extend_len)
        if not cands:
            return None
        b, kind = cands[0]
        cut = b - prefix_len
        reason = None
        if busy:
            reason = "s2_skipped_chunk_busy"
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
        of the path cap with kind p); an S4 state spends its budget."""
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
            boundary_kinds=parse_boundary_kinds(
                envs.SGLANG_CACHE_POLICY_BOUNDARY_STATES.get()
            ),
            boundary_truncate=bool(envs.SGLANG_CACHE_POLICY_BOUNDARY_TRUNCATE.get()),
            role_tokens=parse_role_tokens(envs.SGLANG_CACHE_POLICY_ROLE_TOKENS.get()),
            mid_states=bool(envs.SGLANG_CACHE_POLICY_MID_STATES.get()),
            extra_states_l3=bool(envs.SGLANG_CACHE_POLICY_EXTRA_STATES_L3.get()),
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
