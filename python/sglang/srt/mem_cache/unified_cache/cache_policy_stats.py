"""Per-node reuse statistics and the cache clock for the statistics-driven cache
placement policy (stage 1), and the stage-2 rules that act on them, Python tree
core side.

This mirrors ``rust/sglang-radix-tree/src/cache_policy.rs`` field by field and
operation by operation; both tree cores must give the same statistics and the
same rule decisions for the same sequence of tree operations (the parity tests
check it). The statistics change no cache decision; off, no node field is
written. The rules do: S1 state pins (an eviction class the Mamba walks and
the ``state_cost`` priority honour), the per-path state cap exemption
(`PolicyCore.cap_exempt`), the pass-2 walk helper (`PolicyCore.next_pinned`)
and the boundary marks of S2/S4 states.

Rank agreement: inputs are the tree state, the admission order and the cache
clock (advanced from a timestamp stamped once on attention-TP rank 0). Nothing
iterates a set or a string-keyed dict to order or select; candidates sort by
``(value, node id)``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode

NAN = float("nan")

CLASS_UNKNOWN = 0
CLASS_SHARED_BOUNDARY = 1
# A finished request's release stamped the node: the end of its inserted span
# (prompt plus output), so usually past the prompt end. The name is historical.
CLASS_PROMPT_END = 2
CLASS_POLICY_BOUNDARY = 3

# pin_flags bits; see PIN_* in cache_policy.rs.
PIN_STATE = 1
PIN_BOUNDARY = 2

RULE_COUNTER_FIELDS = (
    "pin_forced_evictions",
    "pin_evicted_device",
    "pin_evicted_host",
    "cap_exempt_skips",
    "pin_recomputes",
)

# Distinct continuations remembered per node; see FANOUT_HASH_SLOTS in
# cache_policy.rs.
FANOUT_HASH_SLOTS = 4

DRYRUN_FIELDS = (
    "s1_candidates",
    "s1_pinned",
    "s1_pinned_dev",
    "s1_pinned_host_only",
    "s1_digest",
    "k1_hot",
    "k1_nodes",
    "k1_tokens_dev",
    "k1_tokens_host",
    "k1_skipped",
    "k1_digest",
    "s2_boundaries",
    "s2_tokens",
    "s2_digest",
)

_U64 = (1 << 64) - 1
_U16_MAX = (1 << 16) - 1
_U32_MAX = (1 << 32) - 1


class PolicyStats:
    """Reuse statistics of one node; see ``PolicyStats`` in cache_policy.rs."""

    __slots__ = (
        "reuse_last_ts",
        "reuse_decayed",
        "reuse_gap_ewma",
        "reuse_count",
        "fanout_seen",
        "fanout_hashes",
        "depth",
        "pin_flags",
        "klass",
        "end_tail",
        "end_ts",
        "probe_ts",
    )

    def __init__(self):
        self.reuse_last_ts = NAN
        self.reuse_decayed = 0.0
        self.reuse_gap_ewma = NAN
        self.reuse_count = 0
        self.fanout_seen = 0
        self.fanout_hashes = [0] * FANOUT_HASH_SLOTS
        self.depth = 0
        self.pin_flags = 0
        self.klass = CLASS_UNKNOWN
        self.end_tail = 0
        self.end_ts = NAN
        self.probe_ts = NAN

    def add_continuation(self, h: int) -> bool:
        """Count the continuation ``h`` at this node's end; False when it was
        already counted."""
        if h in self.fanout_hashes:
            return False
        self.fanout_hashes[self.fanout_seen % FANOUT_HASH_SLOTS] = h
        self.fanout_seen = min(self.fanout_seen + 1, _U16_MAX)
        return True


def continuation_hash(token_ids) -> int:
    """FNV-1a over a continuation's first-page token ids, never 0 (an empty
    slot); see continuation_hash in cache_policy.rs."""
    h = 0xCBF29CE484222325
    for t in token_ids:
        for b in (int(t) & _U64).to_bytes(8, "little"):
            h ^= b
            h = (h * 0x100000001B3) & _U64
    return h or 1


def fnv1a_words(words) -> int:
    """FNV-1a over the little-endian bytes of each 64-bit word."""
    h = 0xCBF29CE484222325
    for w in words:
        for b in (int(w) & _U64).to_bytes(8, "little"):
            h ^= b
            h = (h * 0x100000001B3) & _U64
    return h


def clear_boundary_mark(s: "PolicyStats") -> None:
    """The node's S2/S4 state left both tiers: the mark said "this node's
    state is an extra state", so it goes with it (a later state landing here,
    such as a fork state, is an ordinary one: written to L3 and under the
    path cap). The class the mark replaced is restored from the fan-out
    (see clear_boundary_mark in cache_policy.rs)."""
    s.pin_flags &= ~PIN_BOUNDARY
    if s.klass == CLASS_POLICY_BOUNDARY:
        s.klass = CLASS_SHARED_BOUNDARY if s.fanout_seen >= 2 else CLASS_UNKNOWN


def _fanout_bucket(f: int) -> int:
    if f <= 2:
        return f
    if f <= 4:
        return 3
    if f <= 8:
        return 4
    return 5


class PolicyRules:
    """S1/S2 rule settings; see PolicyRules in cache_policy.rs."""

    __slots__ = (
        "state_pin",
        "boundary_states",
        "x_s",
        "y_on",
        "y_off",
        "f_on",
        "f_off",
        "state_pin_slots",
        "pin_cost_bonus",
    )

    def __init__(
        self,
        state_pin: bool = False,
        boundary_states: bool = False,
        x_s: float = 900.0,
        y_on: float = 4.0,
        y_off: float = 2.0,
        f_on: int = 2,
        f_off: int = 2,
        state_pin_slots: int = 256,
        pin_cost_bonus: float = 1e12,
    ):
        if not (
            x_s >= 0.0
            and 0.0 <= y_off <= y_on
            and 1 <= f_off <= f_on
            and pin_cost_bonus >= 0.0
        ):
            raise ValueError(
                f"invalid policy rules: x_s={x_s} y_on={y_on} y_off={y_off} "
                f"f_on={f_on} f_off={f_off} pin_cost_bonus={pin_cost_bonus}"
            )
        self.state_pin = bool(state_pin)
        self.boundary_states = bool(boundary_states)
        self.x_s = float(x_s)
        self.y_on = float(y_on)
        self.y_off = float(y_off)
        self.f_on = int(f_on)
        self.f_off = int(f_off)
        self.state_pin_slots = int(state_pin_slots)
        self.pin_cost_bonus = float(pin_cost_bonus)


class PolicyCore:
    """Settings, the cache clock and the eviction export buffer."""

    def __init__(self):
        self.enabled = False
        self.export_evictions = False
        self.half_life_s = 600.0
        self.gap_alpha = 0.25
        self.now = 0.0
        self.evicted: list[tuple] = []
        self.evicted_cap = 65_536
        self.evicted_dropped = 0
        # Stage-2 rules, their counters, the S1 pin set (best first, node ids)
        # and the device Mamba walk's pass state.
        self.rules = PolicyRules()
        self.counters = dict.fromkeys(RULE_COUNTER_FIELDS, 0)
        self.pinned: list[int] = []
        self.walk_skipped = False
        self.walk_pass2: Optional[int] = None

    def set_params(
        self,
        enabled: bool,
        export_evictions: bool,
        half_life_s: float,
        gap_alpha: float,
        evicted_cap: int,
    ) -> None:
        if not half_life_s > 0.0 or not 0.0 <= gap_alpha <= 1.0:
            raise ValueError(
                f"invalid policy params: half_life_s={half_life_s}, gap_alpha={gap_alpha}"
            )
        self.enabled = bool(enabled)
        self.export_evictions = self.enabled and bool(export_evictions)
        self.half_life_s = float(half_life_s)
        self.gap_alpha = float(gap_alpha)
        self.evicted_cap = int(evicted_cap)

    def set_clock(self, now: float) -> float:
        now = float(now)
        if math.isfinite(now) and now > self.now:
            self.now = now
        return self.now

    def value_now(self, s: PolicyStats) -> float:
        if math.isnan(s.reuse_last_ts):
            return 0.0
        dt = max(self.now - s.reuse_last_ts, 0.0)
        return s.reuse_decayed * math.exp2(-dt / self.half_life_s)

    def idle(self, s: PolicyStats) -> float:
        if math.isnan(s.reuse_last_ts):
            return NAN
        return max(self.now - s.reuse_last_ts, 0.0)

    def credit(self, s: PolicyStats) -> None:
        if math.isnan(s.reuse_last_ts):
            s.reuse_decayed = 1.0
        else:
            dt = max(self.now - s.reuse_last_ts, 0.0)
            s.reuse_decayed = s.reuse_decayed * math.exp2(-dt / self.half_life_s) + 1.0
            if math.isnan(s.reuse_gap_ewma):
                s.reuse_gap_ewma = dt
            else:
                s.reuse_gap_ewma = s.reuse_gap_ewma + self.gap_alpha * (
                    dt - s.reuse_gap_ewma
                )
        s.reuse_last_ts = self.now
        s.reuse_count = min(s.reuse_count + 1, _U32_MAX)

    # ---- node hooks (the tree core calls these) ----

    def on_new_node(self, node: "UnifiedTreeNode") -> None:
        if not self.enabled:
            return
        parent_depth = node.parent.policy.depth if node.parent is not None else 0
        node.policy.depth = min(parent_depth + len(node.key), _U32_MAX)

    def on_split(
        self, prefix: "UnifiedTreeNode", child: "UnifiedTreeNode", suffix_page
    ) -> None:
        """``suffix_page``: a zero-argument callable giving the raw token ids
        of the suffix's first page (only called while enabled)."""
        if not self.enabled:
            return
        src, dst = child.policy, prefix.policy
        dst.reuse_last_ts = src.reuse_last_ts
        dst.reuse_decayed = src.reuse_decayed
        dst.reuse_gap_ewma = src.reuse_gap_ewma
        dst.reuse_count = src.reuse_count
        dst.probe_ts = src.probe_ts
        dst.fanout_seen = 1
        dst.fanout_hashes = [continuation_hash(suffix_page())] + [0] * (
            FANOUT_HASH_SLOTS - 1
        )
        dst.klass = CLASS_UNKNOWN
        dst.end_tail = 0
        dst.end_ts = NAN

    def on_match(self, end: "UnifiedTreeNode") -> None:
        if not self.enabled:
            return
        now = self.now
        node = end
        while node is not None and node.parent is not None:
            node.policy.probe_ts = now
            node = node.parent

    def on_evict(
        self,
        node: "UnifiedTreeNode",
        component_type: int,
        device_tokens: int,
        host_tokens: int,
        is_state: bool = False,
    ) -> None:
        if device_tokens == 0 and host_tokens == 0:
            return
        if is_state and node.policy.pin_flags & PIN_STATE:
            if device_tokens:
                self.counters["pin_evicted_device"] += 1
            if host_tokens:
                self.counters["pin_evicted_host"] += 1
        if is_state and node.policy.pin_flags & PIN_BOUNDARY:
            cd = node.component_data[component_type]
            if cd.value is None and cd.host_value is None:
                clear_boundary_mark(node.policy)
        if not self.export_evictions:
            return
        if len(self.evicted) >= self.evicted_cap:
            self.evicted_dropped += 1
            return
        s = node.policy
        self.evicted.append(
            (
                node.id,
                int(component_type),
                int(device_tokens),
                int(host_tokens),
                s.depth,
                len(node.key),
                s.reuse_count,
                self.value_now(s),
                s.reuse_gap_ewma,
                self.idle(s),
                s.fanout_seen,
                s.klass,
            )
        )

    # ---- operations ----

    def record_admission(
        self,
        anchor: Optional["UnifiedTreeNode"],
        key_len: int,
        page_size: int,
        continuation_hash_: Optional[int] = None,
    ) -> Optional[tuple]:
        """``continuation_hash_``: the hash of the prompt's first page past
        the anchor, or None when the continuation is not identified (then no
        fan-out is counted)."""
        if not self.enabled or anchor is None or anchor.parent is None:
            return None
        aligned = key_len // page_size * page_size
        credited = 0
        node = anchor
        while node is not None and node.parent is not None:
            self.credit(node.policy)
            credited += 1
            node = node.parent
        s = anchor.policy
        continues = aligned > s.depth
        distinct = bool(
            continues
            and continuation_hash_ is not None
            and s.add_continuation(continuation_hash_)
        )
        if distinct and s.fanout_seen >= 2 and s.klass == CLASS_UNKNOWN:
            s.klass = CLASS_SHARED_BOUNDARY
        gap = None if math.isnan(s.end_ts) else max(self.now - s.end_ts, 0.0)
        return (
            anchor.id,
            s.depth,
            credited,
            continues,
            s.fanout_seen,
            s.reuse_count,
            s.reuse_decayed,
            gap,
            s.end_tail,
            s.klass,
            distinct,
        )

    def record_release(self, node: Optional["UnifiedTreeNode"], tail: int) -> bool:
        if not self.enabled or node is None or node.parent is None:
            return False
        s = node.policy
        s.end_ts = self.now
        s.end_tail = int(tail)
        s.klass = CLASS_PROMPT_END
        return True

    @staticmethod
    def stats_tuple(node: "UnifiedTreeNode") -> tuple:
        s = node.policy
        return (
            s.depth,
            len(node.key),
            s.reuse_last_ts,
            s.reuse_decayed,
            s.reuse_gap_ewma,
            s.reuse_count,
            s.fanout_seen,
            s.klass,
            s.end_tail,
            s.end_ts,
            s.probe_ts,
        )

    def _sorted_values(self, nodes) -> list[tuple[float, int, "UnifiedTreeNode"]]:
        rows = [(self.value_now(n.policy), n.id, n) for n in nodes]
        rows.sort(key=lambda r: (-r[0], r[1]))
        return rows

    def snapshot(self, nodes, top_k: int, presence) -> tuple:
        fanout_hist = [0] * 6
        class_hist = [0] * 4
        decayed_bins: dict[int, int] = {}
        with_reuse = 0
        rows = self._sorted_values(nodes)
        for value, _, n in rows:
            s = n.policy
            fanout_hist[_fanout_bucket(s.fanout_seen)] += 1
            class_hist[min(s.klass, 3)] += 1
            if s.reuse_count > 0:
                with_reuse += 1
                if value > 0.0:
                    b = math.floor(math.log2(value))
                    decayed_bins[b] = decayed_bins.get(b, 0) + 1
        top = []
        for value, _, n in rows[:top_k]:
            s = n.policy
            top.append(
                (
                    n.id,
                    s.depth,
                    len(n.key),
                    value,
                    s.reuse_count,
                    s.reuse_gap_ewma,
                    s.fanout_seen,
                    s.klass,
                    s.end_tail,
                    self.idle(s),
                    presence(n),
                )
            )
        return (
            len(rows),
            with_reuse,
            fanout_hist,
            class_hist,
            sorted(decayed_bins.items()),
            top,
        )

    def dryrun(
        self,
        nodes,
        presence,
        y_on: float,
        f_on: int,
        state_pin_slots: int,
        kv_pin_tokens_device: int,
        kv_pin_tokens_host: int,
        s2_min_fanout: int,
    ) -> list[int]:
        rows = self._sorted_values(nodes)
        s1_candidates = s1_pinned = s1_dev = s1_host_only = 0
        s1_words: list[int] = []
        k1_hot = k1_nodes = k1_dev = k1_host = k1_skipped = 0
        k1_words: list[int] = []
        covered: set[int] = set()  # membership only, never iterated
        s2_boundaries = s2_tokens = 0
        s2_words: list[int] = []
        for value, _, n in rows:
            s = n.policy
            flags = presence(n)
            if s.fanout_seen >= s2_min_fanout and s.reuse_count > 0 and flags & 3 == 0:
                s2_boundaries += 1
                s2_tokens += s.depth
                s2_words += [s.depth, len(n.key)]
            if not (s.reuse_count > 0 and (value >= y_on or s.fanout_seen >= f_on)):
                continue
            if flags & 3:
                s1_candidates += 1
                if s1_pinned < state_pin_slots:
                    s1_pinned += 1
                    if flags & 1:
                        s1_dev += 1
                    else:
                        s1_host_only += 1
                    s1_words += [s.depth, len(n.key)]
            k1_hot += 1
            path_tokens = 0
            path: list["UnifiedTreeNode"] = []
            cur = n
            while cur is not None and cur.parent is not None and cur.id not in covered:
                path_tokens += len(cur.key)
                path.append(cur)
                cur = cur.parent
            if k1_dev + path_tokens <= kv_pin_tokens_device:
                k1_dev += path_tokens
                tier = 1
            elif k1_host + path_tokens <= kv_pin_tokens_host:
                k1_host += path_tokens
                tier = 2
            else:
                k1_skipped += 1
                continue
            k1_nodes += len(path)
            covered.update(p.id for p in path)
            k1_words += [s.depth, len(n.key), tier]
        return [
            s1_candidates,
            s1_pinned,
            s1_dev,
            s1_host_only,
            fnv1a_words(s1_words),
            k1_hot,
            k1_nodes,
            k1_dev,
            k1_host,
            k1_skipped,
            fnv1a_words(k1_words),
            s2_boundaries,
            s2_tokens,
            fnv1a_words(s2_words),
        ]

    # ---- stage 2 (S1 pins, S2 boundaries) ----

    def state_pinned(self, node: "UnifiedTreeNode") -> bool:
        return self.rules.state_pin and bool(node.policy.pin_flags & PIN_STATE)

    def cap_exempt(self, node: "UnifiedTreeNode") -> bool:
        """See policy_cap_exempt_ in cache_policy.rs."""
        r, s = self.rules, node.policy
        exempt = (
            r.state_pin
            and (bool(s.pin_flags & PIN_STATE) or s.fanout_seen >= r.f_on)
        ) or (r.boundary_states and bool(s.pin_flags & PIN_BOUNDARY))
        if exempt:
            self.counters["cap_exempt_skips"] += 1
        return exempt

    def next_pinned(self, arena, pos: int, usable) -> tuple[Optional["UnifiedTreeNode"], int]:
        """The next pinned node, lowest value first, that ``usable`` accepts,
        and the advanced position (counting down)."""
        pos = min(pos, len(self.pinned))
        while pos > 0:
            pos -= 1
            node = arena.get(self.pinned[pos])
            if node is not None and node.policy.pin_flags & PIN_STATE and usable(node):
                return node, pos
        return None, pos

    def take_evicted(self) -> tuple[list[tuple], int]:
        rows, dropped = self.evicted, self.evicted_dropped
        self.evicted, self.evicted_dropped = [], 0
        return rows, dropped
