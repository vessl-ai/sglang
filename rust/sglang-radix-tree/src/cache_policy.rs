//! Per-node reuse statistics and the cache clock for the statistics-driven
//! cache placement policy (stage 1), and the stage-2 rules that act on them.
//! The statistics change no cache decision: their fields are written only
//! while the statistics are enabled and are read by the observer, the dry-run
//! evaluator and the rules. The rules do change cache decisions: S1 state pins
//! (an eviction class the Mamba walks and the `state_cost` priority honour),
//! the per-path state cap exemption (`policy_cap_exempt_`), the pass-2 walk
//! helpers (`policy_next_pinned_`) and the boundary marks of S2/S4 states.
//! The Python tree core (`cache_policy_stats.py`) must match this module.
//!
//! Rank agreement: every input is rank-identical (tree state, the admission
//! order, and the cache clock, which the scheduler advances from a timestamp
//! stamped once on attention-TP rank 0). Nothing iterates a `HashMap` to
//! order or select; candidates sort by `(value, node id)`.

use std::borrow::Cow;
use std::collections::HashSet;

use crate::components::{ComponentType, Family};
use crate::node::{ChildKeyType, NodeId, NodeIdx_};
use crate::unified_tree_core::UnifiedTreeCore;

/// The cache-policy ABI version, exported to Python as
/// `mem_cache.CACHE_POLICY_ABI` and mirrored by `CACHE_POLICY_ABI` in the
/// Python tree core (`unified_tree_core.py`). The startup agreement check
/// puts it in the decision digest, so ranks that run different builds stop
/// the server instead of deciding differently. Bump it, here and in the
/// Python core together, whenever the policy behaviour of either core
/// changes (statistics, pin walks, eviction order, marks).
pub const CACHE_POLICY_ABI: u32 = 1;

/// `PolicyStats::class`: nothing known.
pub const CLASS_UNKNOWN: u8 = 0;
/// `PolicyStats::class`: two or more distinct continuations were seen here.
pub const CLASS_SHARED_BOUNDARY: u8 = 1;
/// `PolicyStats::class`: a release insert ended here (often past the prompt).
pub const CLASS_PROMPT_END: u8 = 2;

/// `PolicyStats::class`: an S2 boundary state was published here.
pub const CLASS_POLICY_BOUNDARY: u8 = 3;

/// `PolicyStats::pin_flags`: S1 pins this node's state (an eviction class,
/// never a lock).
pub const PIN_STATE: u8 = 1;
/// `PolicyStats::pin_flags`: S2 published this node's state at a structural
/// boundary.
pub const PIN_BOUNDARY: u8 = 2;

/// The node's S2/S4 state left both tiers: the mark said "this node's state
/// is an extra state", so it goes with it (a later state landing here, such
/// as a fork state, is an ordinary one: written to L3 and under the path
/// cap). The class the mark replaced is restored from the fan-out.
pub(crate) fn clear_boundary_mark(s: &mut PolicyStats) {
    s.pin_flags &= !PIN_BOUNDARY;
    if s.class == CLASS_POLICY_BOUNDARY {
        s.class = if s.fanout_seen >= 2 {
            CLASS_SHARED_BOUNDARY
        } else {
            CLASS_UNKNOWN
        };
    }
}

/// Distinct continuations remembered per node (`PolicyStats::fanout_hashes`).
/// Past this many, a continuation whose hash was overwritten counts again;
/// the rules read fan-out thresholds of 2 or 3, well inside the set.
pub const FANOUT_HASH_SLOTS: usize = 4;

/// FNV-1a over a continuation's first-page token ids; never 0, which marks
/// an empty `fanout_hashes` slot. The node fixes the namespace: every child
/// edge is keyed by (namespace, page), so all continuations seen at one node
/// share its namespace and the token ids alone tell them apart.
pub fn continuation_hash(token_ids: &[i64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in token_ids {
        for b in (t as u64).to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    if h == 0 { 1 } else { h }
}

/// Reuse statistics of one node. Times are cache-clock seconds; NaN = never.
#[derive(Clone, Copy, Debug)]
pub struct PolicyStats {
    /// Cache-clock time of the last admission whose matched KV path covered this node.
    pub reuse_last_ts: f64,
    /// Exponentially decayed admission count as of `reuse_last_ts`:
    /// `c <- c * 2^(-dt / half_life) + 1`.
    pub reuse_decayed: f64,
    /// EWMA of the gaps between admissions; NaN until the second admission.
    pub reuse_gap_ewma: f64,
    /// Exact number of admissions that covered this node.
    pub reuse_count: u32,
    /// Distinct continuations seen at this node's end (never decreases).
    pub fanout_seen: u16,
    /// First-page hashes of those continuations (0 = empty slot), filled
    /// round-robin by `fanout_seen`.
    pub fanout_hashes: [u64; FANOUT_HASH_SLOTS],
    /// Root-path length in tokens up to this node's end.
    pub depth: u32,
    /// `PIN_*` bits; written only by the stage-2 rules.
    pub pin_flags: u8,
    /// One of the `CLASS_*` constants.
    pub class: u8,
    /// Tail class of the last finished request whose release stamped here.
    pub end_tail: u8,
    /// Cache-clock time that request was released; NaN = never.
    pub end_ts: f64,
    /// Cache-clock time of the last match of any kind through this node.
    pub probe_ts: f64,
}

impl Default for PolicyStats {
    fn default() -> Self {
        PolicyStats {
            reuse_last_ts: f64::NAN,
            reuse_decayed: 0.0,
            reuse_gap_ewma: f64::NAN,
            reuse_count: 0,
            fanout_seen: 0,
            fanout_hashes: [0; FANOUT_HASH_SLOTS],
            depth: 0,
            pin_flags: 0,
            class: CLASS_UNKNOWN,
            end_tail: 0,
            end_ts: f64::NAN,
            probe_ts: f64::NAN,
        }
    }
}

/// One evicted (node, component) export row.
#[derive(Clone, Debug)]
pub struct EvictedNodeStat {
    pub node_id: NodeId,
    pub component_type: ComponentType,
    pub device_tokens: usize,
    pub host_tokens: usize,
    pub depth: u32,
    pub len: usize,
    pub reuse_count: u32,
    /// Decayed count brought forward to the cache clock at eviction.
    pub value_now: f64,
    pub reuse_gap_ewma: f64,
    /// now - reuse_last_ts; NaN when the node was never reused.
    pub idle_s: f64,
    pub fanout_seen: u16,
    pub class: u8,
}

/// The outcome of one admission credit.
#[derive(Clone, Debug, PartialEq)]
pub struct AdmissionRecord {
    /// The node whose root path was credited (the end of the KV walk).
    pub anchor: NodeId,
    pub depth: u32,
    /// Nodes credited (the anchor's root path, the root excluded).
    pub credited: u32,
    /// Whether the prompt continues past the anchor.
    pub continues: bool,
    /// Whether that continuation was new at the anchor (fan-out counted).
    /// False for a continuation seen before and for one that could not be
    /// identified (the anchor is not the match's KV-walk end).
    pub distinct: bool,
    pub fanout_seen: u16,
    pub reuse_count: u32,
    /// The anchor's decayed count right after this credit.
    pub decayed: f64,
    /// now - end_ts of the anchor when an earlier release stamped it.
    pub gap_since_end: Option<f64>,
    pub end_tail: u8,
    pub class: u8,
}

/// Statistics settings and the cache clock, held by the tree core.
#[derive(Clone, Debug)]
pub struct PolicyCore {
    pub enabled: bool,
    pub export_evictions: bool,
    pub half_life_s: f64,
    pub gap_alpha: f64,
    /// The cache clock: the largest `cache_ts` the scheduler has taken.
    pub now: f64,
    pub evicted: Vec<EvictedNodeStat>,
    pub evicted_cap: usize,
    pub evicted_dropped: u64,
    /// Stage-2 rule switches and thresholds.
    pub rules: PolicyRules,
    /// Stage-2 rule counters.
    pub counters: PolicyRuleCounters,
    /// The S1 pin set, best first (`(score desc, node id)`); handles may be
    /// stale after a node is deleted.
    pub pinned: Vec<NodeId>,
    /// Device Mamba walk: whether pass 1 skipped a pinned state, and the
    /// pass-2 cursor into `pinned` (counting down; None = pass 1).
    pub walk_skipped: bool,
    pub walk_pass2: Option<usize>,
}

/// S1/S2 rule settings (`set_policy_rules`); all off by default.
#[derive(Clone, Copy, Debug)]
pub struct PolicyRules {
    /// S1: pin hot states (eviction class).
    pub state_pin: bool,
    /// S2: boundary states are exempt from the per-path state cap.
    pub boundary_states: bool,
    /// S1 candidates were reused within this many seconds.
    pub x_s: f64,
    /// S1 hysteresis on the decayed count: pin at >= y_on, keep at >= y_off.
    pub y_on: f64,
    pub y_off: f64,
    /// S1 hysteresis on distinct continuations: pin at >= f_on, keep at >= f_off.
    pub f_on: u16,
    pub f_off: u16,
    /// S1 budget: at most this many pinned states.
    pub state_pin_slots: usize,
    /// state_cost walk: priority added to a pinned state.
    pub pin_cost_bonus: f64,
}

impl Default for PolicyRules {
    fn default() -> Self {
        PolicyRules {
            state_pin: false,
            boundary_states: false,
            x_s: 900.0,
            y_on: 4.0,
            y_off: 2.0,
            f_on: 2,
            f_off: 2,
            state_pin_slots: 256,
            pin_cost_bonus: 1e12,
        }
    }
}

/// Stage-2 rule counters (`policy_rule_counters`, field order of
/// `RULE_COUNTER_FIELDS`).
#[derive(Clone, Copy, Debug, Default)]
pub struct PolicyRuleCounters {
    /// Pinned states evicted because only pinned states were left (pass 2 of
    /// the Mamba walks, or a pinned state popped by the state_cost walk).
    pub pin_forced_evictions: u64,
    /// Every eviction of a pinned state from a tier, by any path (also Full
    /// leaf demotes and host leaf deletions).
    pub pin_evicted_device: u64,
    pub pin_evicted_host: u64,
    /// The path cap kept a state because of a pin, a fork or a boundary.
    pub cap_exempt_skips: u64,
    pub pin_recomputes: u64,
}

pub const RULE_COUNTER_FIELDS: [&str; 5] = [
    "pin_forced_evictions",
    "pin_evicted_device",
    "pin_evicted_host",
    "cap_exempt_skips",
    "pin_recomputes",
];

/// The result of one S1 pin recomputation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PinRecompute {
    /// Nodes holding a state that qualified (before the budget).
    pub candidates: u32,
    pub pinned: u32,
    /// Pinned now, not pinned before.
    pub newly: u32,
    /// Pinned before, not pinned now.
    pub unpinned: u32,
    /// Pinned states with a GPU copy only, best first: the cache backs
    /// them up to DRAM.
    pub need_host: Vec<NodeId>,
    /// Pinned states with no DRAM copy at this recomputation.
    pub without_host: u32,
    /// FNV-1a over (depth, length) of the pin set in order.
    pub digest: u64,
}

impl Default for PolicyCore {
    fn default() -> Self {
        PolicyCore {
            enabled: false,
            export_evictions: false,
            half_life_s: 600.0,
            gap_alpha: 0.25,
            now: 0.0,
            evicted: Vec::new(),
            evicted_cap: 65_536,
            evicted_dropped: 0,
            rules: PolicyRules::default(),
            counters: PolicyRuleCounters::default(),
            pinned: Vec::new(),
            walk_skipped: false,
            walk_pass2: None,
        }
    }
}

impl PolicyStats {
    /// Count the continuation `hash` at this node's end; false when it was
    /// already counted.
    pub fn add_continuation(&mut self, hash: u64) -> bool {
        if self.fanout_hashes.contains(&hash) {
            return false;
        }
        let slot = usize::from(self.fanout_seen) % FANOUT_HASH_SLOTS;
        self.fanout_hashes[slot] = hash;
        self.fanout_seen = self.fanout_seen.saturating_add(1);
        true
    }
}

impl PolicyCore {
    /// The node's decayed count brought forward to the clock; 0 when never reused.
    pub fn value_now(&self, stats: &PolicyStats) -> f64 {
        if stats.reuse_last_ts.is_nan() {
            return 0.0;
        }
        let dt = (self.now - stats.reuse_last_ts).max(0.0);
        stats.reuse_decayed * (-dt / self.half_life_s).exp2()
    }

    fn idle(&self, stats: &PolicyStats) -> f64 {
        if stats.reuse_last_ts.is_nan() {
            f64::NAN
        } else {
            (self.now - stats.reuse_last_ts).max(0.0)
        }
    }

    /// One reuse event at the clock.
    fn credit(&self, stats: &mut PolicyStats) {
        if stats.reuse_last_ts.is_nan() {
            stats.reuse_decayed = 1.0;
        } else {
            let dt = (self.now - stats.reuse_last_ts).max(0.0);
            stats.reuse_decayed = stats.reuse_decayed * (-dt / self.half_life_s).exp2() + 1.0;
            stats.reuse_gap_ewma = if stats.reuse_gap_ewma.is_nan() {
                dt
            } else {
                stats.reuse_gap_ewma + self.gap_alpha * (dt - stats.reuse_gap_ewma)
            };
        }
        stats.reuse_last_ts = self.now;
        stats.reuse_count = stats.reuse_count.saturating_add(1);
    }
}

/// Dry-run thresholds: what S1/K1 would pin and which S2 boundaries would be
/// created. Nothing is acted on.
#[derive(Clone, Copy, Debug)]
pub struct PolicyDryRunParams {
    /// Hot when the decayed count is at least this ...
    pub y_on: f64,
    /// ... or at least this many distinct continuations were seen.
    pub f_on: u16,
    /// S1: state pins at most this many states.
    pub state_pin_slots: usize,
    /// K1: root-path KV tokens pinned on GPU, then in DRAM.
    pub kv_pin_tokens_device: usize,
    pub kv_pin_tokens_host: usize,
    /// S2: a boundary with at least this fan-out and no state would get one.
    pub s2_min_fanout: u16,
}

/// Field order of `policy_dryrun`'s result vector.
pub const DRYRUN_FIELDS: [&str; 14] = [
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
];

/// One `policy_stats_snapshot` row.
pub type SnapshotRow = (NodeId, u32, usize, f64, u32, f64, u16, u8, u8, f64, u8);

/// `policy_stats_snapshot`: node count, nodes ever reused, fan-out histogram
/// (0, 1, 2, 3-4, 5-8, 9+), class histogram, log2 histogram of the decayed
/// count (reused nodes), and the top-k rows by (value desc, node id).
pub type Snapshot = (
    u64,
    u64,
    Vec<u64>,
    Vec<u64>,
    Vec<(i32, u64)>,
    Vec<SnapshotRow>,
);

/// FNV-1a over the little-endian bytes of each word; structure-based inputs
/// (depth, length) so both tree cores and every rank agree.
pub fn fnv1a_words(words: &[u64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for w in words {
        for b in w.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

fn fanout_bucket(f: u16) -> usize {
    match f {
        0 => 0,
        1 => 1,
        2 => 2,
        3..=4 => 3,
        5..=8 => 4,
        _ => 5,
    }
}

/// floor(log2(x)) for x > 0.
fn log2_bin(x: f64) -> i32 {
    x.log2().floor() as i32
}

impl<K: ChildKeyType> UnifiedTreeCore<K> {
    /// Turn the statistics on or off and set their constants. Off leaves every
    /// node field untouched.
    pub fn set_policy_params(
        &mut self,
        enabled: bool,
        export_evictions: bool,
        half_life_s: f64,
        gap_alpha: f64,
        evicted_cap: usize,
    ) {
        assert!(half_life_s > 0.0, "half_life_s must be positive");
        assert!(
            (0.0..=1.0).contains(&gap_alpha),
            "gap_alpha must be in [0, 1]"
        );
        self.policy.enabled = enabled;
        self.policy.export_evictions = enabled && export_evictions;
        self.policy.half_life_s = half_life_s;
        self.policy.gap_alpha = gap_alpha;
        self.policy.evicted_cap = evicted_cap;
    }

    pub fn policy_enabled(&self) -> bool {
        self.policy.enabled
    }

    /// Advance the cache clock to `now` (never backwards); returns the clock.
    pub fn set_policy_clock(&mut self, now: f64) -> f64 {
        if now.is_finite() && now > self.policy.now {
            self.policy.now = now;
        }
        self.policy.now
    }

    pub fn policy_clock(&self) -> f64 {
        self.policy.now
    }

    /// A new node's depth (its parent and key are already set).
    pub(crate) fn policy_on_new_node_(&mut self, node_id: NodeIdx_) {
        if !self.policy.enabled {
            return;
        }
        let node = self.arena.node(node_id);
        let parent_depth = node
            .try_parent()
            .map_or(0, |parent| self.arena.node(parent).policy.depth);
        let len = node.key.atom_len() as u32;
        self.arena.node_mut(node_id).policy.depth = parent_depth.saturating_add(len);
    }

    /// The continuation hash of a page that starts at the given raw token
    /// ids (one page of atoms; a bigram page spans one more token); None when
    /// they are shorter than a page.
    pub(crate) fn policy_page_hash_(&self, token_ids: &[i64]) -> Option<u64> {
        let key = K::key_from(Cow::Owned(token_ids.to_vec()));
        let atoms: &[K::Atom] = key.as_ref().as_ref();
        if atoms.len() < self.page_size {
            return None;
        }
        Some(continuation_hash(&K::raw_token_ids(
            &atoms[..self.page_size],
        )))
    }

    /// A split: the new prefix node inherits the suffix's reuse history (every
    /// reuse of the old node was a reuse of its prefix); its only continuation
    /// is the suffix. The suffix keeps everything.
    pub(crate) fn policy_on_split_(&mut self, new_node_id: NodeIdx_, child_id: NodeIdx_) {
        if !self.policy.enabled {
            return;
        }
        let child = self.arena.node(child_id);
        let suffix_page = K::raw_token_ids(&child.key.as_ref()[..self.page_size]);
        let suffix_hash = continuation_hash(&suffix_page);
        let src = child.policy;
        let prefix = &mut self.arena.node_mut(new_node_id).policy;
        prefix.reuse_last_ts = src.reuse_last_ts;
        prefix.reuse_decayed = src.reuse_decayed;
        prefix.reuse_gap_ewma = src.reuse_gap_ewma;
        prefix.reuse_count = src.reuse_count;
        prefix.probe_ts = src.probe_ts;
        prefix.fanout_seen = 1;
        prefix.fanout_hashes = [0; FANOUT_HASH_SLOTS];
        prefix.fanout_hashes[0] = suffix_hash;
        prefix.class = CLASS_UNKNOWN;
        prefix.end_tail = 0;
        prefix.end_ts = f64::NAN;
    }

    /// Any match: stamp `probe_ts` on the matched path. No reuse is counted.
    pub(crate) fn policy_on_match_(&mut self, end: NodeIdx_) {
        if !self.policy.enabled {
            return;
        }
        let now = self.policy.now;
        let mut cur = Some(end);
        while let Some(id) = cur {
            let node = self.arena.node_mut(id);
            let parent = node.try_parent();
            if parent.is_none() {
                break;
            }
            node.policy.probe_ts = now;
            cur = parent;
        }
    }

    /// Credit one admitted request: the root path of the node its KV walk
    /// ended on (`last_visited`, else `fallback`), and fan-out at that node
    /// when the prompt (`key_len` tokens, page-aligned) continues past it
    /// with a continuation not seen there before. `continuation` is the match's
    /// KV hit length and the prompt's raw token ids from there (a page, plus
    /// one token for a bigram key); it identifies the continuation only when
    /// the anchor is `last_visited` and ends at that length. An unidentified
    /// continuation counts no fan-out. Call once per request; `None` when
    /// stats are off or nothing matched.
    pub fn record_policy_admission(
        &mut self,
        last_visited: Option<NodeId>,
        fallback: NodeId,
        key_len: usize,
        continuation: Option<(usize, &[i64])>,
    ) -> Option<AdmissionRecord> {
        if !self.policy.enabled {
            return None;
        }
        let visited = last_visited.and_then(|id| self.arena.resolve(id).ok());
        let anchor = visited.or_else(|| self.arena.resolve(fallback).ok())?;
        if self.arena.node(anchor).is_root() {
            return None;
        }
        let aligned = key_len / self.page_size * self.page_size;
        let mut credited = 0u32;
        let mut cur = Some(anchor);
        while let Some(id) = cur {
            let node = self.arena.node_mut(id);
            let parent = node.try_parent();
            if parent.is_none() {
                break;
            }
            self.policy.credit(&mut node.policy);
            credited += 1;
            cur = parent;
        }
        let now = self.policy.now;
        let depth = self.arena.node(anchor).policy.depth as usize;
        let continues = aligned > depth;
        let hash = match continuation {
            Some((pos, token_ids)) if continues && visited == Some(anchor) && pos == depth => {
                self.policy_page_hash_(token_ids)
            }
            _ => None,
        };
        let node = self.arena.node_mut(anchor);
        let distinct = hash.is_some_and(|h| node.policy.add_continuation(h));
        if distinct && node.policy.fanout_seen >= 2 && node.policy.class == CLASS_UNKNOWN {
            node.policy.class = CLASS_SHARED_BOUNDARY;
        }
        let stats = node.policy;
        Some(AdmissionRecord {
            anchor: node.id,
            depth: stats.depth,
            credited,
            continues,
            distinct,
            fanout_seen: stats.fanout_seen,
            reuse_count: stats.reuse_count,
            decayed: stats.reuse_decayed,
            gap_since_end: (!stats.end_ts.is_nan()).then(|| (now - stats.end_ts).max(0.0)),
            end_tail: stats.end_tail,
            class: stats.class,
        })
    }

    /// A finished request whose release insert ended at `node_id` (often past
    /// the prompt end): stamp the end time and tail class, `CLASS_PROMPT_END`.
    pub fn record_policy_release(&mut self, node_id: NodeId, tail: u8) -> bool {
        if !self.policy.enabled {
            return false;
        }
        let Ok(idx) = self.arena.resolve(node_id) else {
            return false;
        };
        if self.arena.node(idx).is_root() {
            return false;
        }
        let now = self.policy.now;
        let stats = &mut self.arena.node_mut(idx).policy;
        stats.end_ts = now;
        stats.end_tail = tail;
        stats.class = CLASS_PROMPT_END;
        true
    }

    /// A node's raw statistics: (depth, len, reuse_last_ts, reuse_decayed,
    /// reuse_gap_ewma, reuse_count, fanout_seen, class, end_tail, end_ts, probe_ts).
    pub fn policy_stats_of(
        &self,
        node_id: NodeId,
    ) -> Option<(u32, usize, f64, f64, f64, u32, u16, u8, u8, f64, f64)> {
        let idx = self.arena.resolve(node_id).ok()?;
        let node = self.arena.node(idx);
        let s = node.policy;
        Some((
            s.depth,
            node.key.atom_len(),
            s.reuse_last_ts,
            s.reuse_decayed,
            s.reuse_gap_ewma,
            s.reuse_count,
            s.fanout_seen,
            s.class,
            s.end_tail,
            s.end_ts,
            s.probe_ts,
        ))
    }

    /// Bits: 1 state on GPU, 2 state in DRAM, 4 KV on GPU, 8 KV in DRAM,
    /// 16 state pinned (S1), 32 S2 boundary state.
    fn policy_presence_flags_(&self, idx: NodeIdx_) -> u8 {
        let node = self.arena.node(idx);
        let mut flags = (node.policy.pin_flags & (PIN_STATE | PIN_BOUNDARY)) << 4;
        if let Some(state) = self.slot_of_family(Family::State) {
            if node.has_device_value(state) {
                flags |= 1;
            }
            if node.has_host_value(state) {
                flags |= 2;
            }
        }
        if let Some(token) = self.slot_of_family(Family::Token) {
            if node.has_device_value(token) {
                flags |= 4;
            }
            if node.has_host_value(token) {
                flags |= 8;
            }
        }
        flags
    }

    /// Live non-root nodes in slot order with their value at the clock.
    fn policy_values_(&self) -> Vec<(NodeIdx_, f64)> {
        let root = self.arena.root();
        self.arena
            .live_ids()
            .filter(|&idx| idx != root)
            .map(|idx| (idx, self.policy.value_now(&self.arena.node(idx).policy)))
            .collect()
    }

    /// Sort by value descending, then node id ascending.
    fn policy_sort_(&self, rows: &mut [(NodeIdx_, f64)]) {
        rows.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.arena.node(a.0).id.cmp(&self.arena.node(b.0).id))
        });
    }

    /// Statistics summary for the observer; see `Snapshot`.
    pub fn policy_stats_snapshot(&self, top_k: usize) -> Snapshot {
        let mut rows = self.policy_values_();
        let mut fanout_hist = vec![0u64; 6];
        let mut class_hist = vec![0u64; 4];
        let mut decayed_bins: Vec<(i32, u64)> = Vec::new();
        let mut with_reuse = 0u64;
        for &(idx, value) in &rows {
            let s = &self.arena.node(idx).policy;
            fanout_hist[fanout_bucket(s.fanout_seen)] += 1;
            class_hist[usize::from(s.class).min(3)] += 1;
            if s.reuse_count > 0 {
                with_reuse += 1;
                if value > 0.0 {
                    let bin = log2_bin(value);
                    match decayed_bins.binary_search_by_key(&bin, |&(b, _)| b) {
                        Ok(i) => decayed_bins[i].1 += 1,
                        Err(i) => decayed_bins.insert(i, (bin, 1)),
                    }
                }
            }
        }
        let nodes = rows.len() as u64;
        self.policy_sort_(&mut rows);
        let top = rows
            .iter()
            .take(top_k)
            .map(|&(idx, value)| {
                let node = self.arena.node(idx);
                let s = node.policy;
                (
                    node.id,
                    s.depth,
                    node.key.atom_len(),
                    value,
                    s.reuse_count,
                    s.reuse_gap_ewma,
                    s.fanout_seen,
                    s.class,
                    s.end_tail,
                    self.policy.idle(&s),
                    self.policy_presence_flags_(idx),
                )
            })
            .collect();
        (
            nodes,
            with_reuse,
            fanout_hist,
            class_hist,
            decayed_bins,
            top,
        )
    }

    /// Evicted (node, component) rows since the last call, and how many were
    /// dropped because the buffer was full.
    pub fn take_policy_evicted_stats(&mut self) -> (Vec<EvictedNodeStat>, u64) {
        let dropped = std::mem::take(&mut self.policy.evicted_dropped);
        (std::mem::take(&mut self.policy.evicted), dropped)
    }

    /// Called from the single component-eviction funnel.
    pub(crate) fn policy_on_evict_(
        &mut self,
        node_id: NodeIdx_,
        component_type: ComponentType,
        device_tokens: usize,
        host_tokens: usize,
    ) {
        if device_tokens == 0 && host_tokens == 0 {
            return;
        }
        let is_state = Some(component_type) == self.slot_of_family(Family::State);
        if is_state && self.arena.node(node_id).policy.pin_flags & PIN_STATE != 0 {
            if device_tokens > 0 {
                self.policy.counters.pin_evicted_device += 1;
            }
            if host_tokens > 0 {
                self.policy.counters.pin_evicted_host += 1;
            }
        }
        if is_state {
            let node = self.arena.node(node_id);
            if node.policy.pin_flags & PIN_BOUNDARY != 0
                && !node.has_device_value(component_type)
                && !node.has_host_value(component_type)
            {
                clear_boundary_mark(&mut self.arena.node_mut(node_id).policy);
            }
        }
        if !self.policy.export_evictions {
            return;
        }
        if self.policy.evicted.len() >= self.policy.evicted_cap {
            self.policy.evicted_dropped += 1;
            return;
        }
        let node = self.arena.node(node_id);
        let s = node.policy;
        let row = EvictedNodeStat {
            node_id: node.id,
            component_type,
            device_tokens,
            host_tokens,
            depth: s.depth,
            len: node.key.atom_len(),
            reuse_count: s.reuse_count,
            value_now: self.policy.value_now(&s),
            reuse_gap_ewma: s.reuse_gap_ewma,
            idle_s: self.policy.idle(&s),
            fanout_seen: s.fanout_seen,
            class: s.class,
        };
        self.policy.evicted.push(row);
    }

    /// What the stage-2/3 rules would do now, without doing it; see
    /// `DRYRUN_FIELDS` for the result order.
    pub fn policy_dryrun(&self, params: &PolicyDryRunParams) -> Vec<u64> {
        let mut rows = self.policy_values_();
        self.policy_sort_(&mut rows);
        let hot = |idx: NodeIdx_, value: f64| {
            let s = &self.arena.node(idx).policy;
            s.reuse_count > 0 && (value >= params.y_on || s.fanout_seen >= params.f_on)
        };

        // S1: hot nodes holding a state anywhere, best first, within the budget.
        let (mut s1_candidates, mut s1_pinned, mut s1_dev, mut s1_host_only) = (0u64, 0, 0, 0);
        let mut s1_words: Vec<u64> = Vec::new();
        // K1: root paths of hot nodes, GPU budget first, then DRAM.
        let (mut k1_hot, mut k1_nodes, mut k1_dev, mut k1_host, mut k1_skipped) =
            (0u64, 0u64, 0usize, 0usize, 0u64);
        let mut k1_words: Vec<u64> = Vec::new();
        let mut covered: HashSet<NodeIdx_> = HashSet::new();
        // S2: boundaries with enough fan-out and no state on any tier.
        let (mut s2_boundaries, mut s2_tokens) = (0u64, 0u64);
        let mut s2_words: Vec<u64> = Vec::new();

        for &(idx, value) in &rows {
            let node = self.arena.node(idx);
            let s = node.policy;
            let flags = self.policy_presence_flags_(idx);
            if s.fanout_seen >= params.s2_min_fanout && s.reuse_count > 0 && flags & 3 == 0 {
                s2_boundaries += 1;
                s2_tokens += u64::from(s.depth);
                s2_words.extend([u64::from(s.depth), node.key.atom_len() as u64]);
            }
            if !hot(idx, value) {
                continue;
            }
            if flags & 3 != 0 {
                s1_candidates += 1;
                if (s1_pinned as usize) < params.state_pin_slots {
                    s1_pinned += 1;
                    if flags & 1 != 0 {
                        s1_dev += 1;
                    } else {
                        s1_host_only += 1;
                    }
                    s1_words.extend([u64::from(s.depth), node.key.atom_len() as u64]);
                }
            }
            k1_hot += 1;
            let mut path_tokens = 0usize;
            let mut path: Vec<NodeIdx_> = Vec::new();
            let mut cur = Some(idx);
            while let Some(id) = cur {
                let n = self.arena.node(id);
                let parent = n.try_parent();
                if parent.is_none() || covered.contains(&id) {
                    break;
                }
                path_tokens += n.key.atom_len();
                path.push(id);
                cur = parent;
            }
            let tier = if k1_dev + path_tokens <= params.kv_pin_tokens_device {
                k1_dev += path_tokens;
                1u64
            } else if k1_host + path_tokens <= params.kv_pin_tokens_host {
                k1_host += path_tokens;
                2u64
            } else {
                k1_skipped += 1;
                continue;
            };
            k1_nodes += path.len() as u64;
            covered.extend(path);
            k1_words.extend([u64::from(s.depth), node.key.atom_len() as u64, tier]);
        }
        vec![
            s1_candidates,
            s1_pinned,
            s1_dev,
            s1_host_only,
            fnv1a_words(&s1_words),
            k1_hot,
            k1_nodes,
            k1_dev as u64,
            k1_host as u64,
            k1_skipped,
            fnv1a_words(&k1_words),
            s2_boundaries,
            s2_tokens,
            fnv1a_words(&s2_words),
        ]
    }
}

/// Stage 2: S1 state pins as an eviction class. Never a lock: the
/// Mamba walks skip pinned states in a first pass and take them, lowest
/// value first, only when nothing else is left, so an allocation always
/// makes progress.
impl<K: ChildKeyType> UnifiedTreeCore<K> {
    /// Set the S1/S2 rules. Turning S1 off clears every pin.
    pub fn set_policy_rules(&mut self, rules: PolicyRules) {
        assert!(rules.x_s >= 0.0, "x_s must be >= 0");
        assert!(
            rules.y_off <= rules.y_on && rules.y_off >= 0.0,
            "need 0 <= y_off <= y_on"
        );
        assert!(
            rules.f_off >= 1 && rules.f_off <= rules.f_on,
            "need 1 <= f_off <= f_on"
        );
        assert!(rules.pin_cost_bonus >= 0.0, "pin_cost_bonus must be >= 0");
        if !rules.state_pin {
            for id in std::mem::take(&mut self.policy.pinned) {
                if let Ok(idx) = self.arena.resolve(id) {
                    self.arena.node_mut(idx).policy.pin_flags &= !PIN_STATE;
                }
            }
        }
        self.policy.rules = rules;
    }

    pub fn policy_rules(&self) -> PolicyRules {
        self.policy.rules
    }

    /// Counters in `RULE_COUNTER_FIELDS` order.
    pub fn policy_rule_counters(&self) -> Vec<u64> {
        let c = &self.policy.counters;
        vec![
            c.pin_forced_evictions,
            c.pin_evicted_device,
            c.pin_evicted_host,
            c.cap_exempt_skips,
            c.pin_recomputes,
        ]
    }

    /// A node's `pin_flags`, or None for a stale handle.
    pub fn policy_pin_flags(&self, node_id: NodeId) -> Option<u8> {
        let idx = self.arena.resolve(node_id).ok()?;
        Some(self.arena.node(idx).policy.pin_flags)
    }

    /// Whether S1 pins this node's state.
    pub(crate) fn policy_state_pinned_(&self, idx: NodeIdx_) -> bool {
        self.policy.rules.state_pin && self.arena.node(idx).policy.pin_flags & PIN_STATE != 0
    }

    /// Whether the per-path state cap must keep this node's state: S1 keeps
    /// pinned states and forks (at least `f_on` distinct continuations); S2
    /// keeps the boundary states it published. Best effort like the cap
    /// itself: the global walks still reach these states.
    pub(crate) fn policy_cap_exempt_(&mut self, idx: NodeIdx_) -> bool {
        let rules = self.policy.rules;
        let s = &self.arena.node(idx).policy;
        let exempt = (rules.state_pin
            && (s.pin_flags & PIN_STATE != 0 || s.fanout_seen >= rules.f_on))
            || (rules.boundary_states && s.pin_flags & PIN_BOUNDARY != 0);
        if exempt {
            self.policy.counters.cap_exempt_skips += 1;
        }
        exempt
    }

    /// Mark a node whose state S2 published at a structural boundary.
    pub fn policy_mark_boundary(&mut self, node_id: NodeId) -> bool {
        if !self.policy.enabled {
            return false;
        }
        let Ok(idx) = self.arena.resolve(node_id) else {
            return false;
        };
        if self.arena.node(idx).is_root() {
            return false;
        }
        let s = &mut self.arena.node_mut(idx).policy;
        s.pin_flags |= PIN_BOUNDARY;
        if s.class != CLASS_PROMPT_END {
            s.class = CLASS_POLICY_BOUNDARY;
        }
        true
    }

    /// Tokens a node's state saves: back to the nearest shallower node that
    /// holds a state on either tier, or to the root.
    fn policy_state_span_(&self, idx: NodeIdx_, state: ComponentType) -> u32 {
        let depth = self.arena.node(idx).policy.depth;
        let mut cur = self.arena.node(idx).try_parent();
        while let Some(p) = cur {
            let n = self.arena.node(p);
            if n.is_root() {
                break;
            }
            if n.has_device_value(state) || n.has_host_value(state) {
                return depth.saturating_sub(n.policy.depth);
            }
            cur = n.try_parent();
        }
        depth
    }

    /// The pass-2 victim of a Mamba walk: the next pinned state, lowest value
    /// first, that `usable` accepts; advances `pos` (counting down).
    pub(crate) fn policy_next_pinned_(
        &self,
        pos: &mut usize,
        usable: impl Fn(&Self, NodeIdx_) -> bool,
    ) -> Option<NodeIdx_> {
        *pos = (*pos).min(self.policy.pinned.len());
        while *pos > 0 {
            *pos -= 1;
            let Ok(idx) = self.arena.resolve(self.policy.pinned[*pos]) else {
                continue;
            };
            if self.arena.node(idx).policy.pin_flags & PIN_STATE != 0 && usable(self, idx) {
                return Some(idx);
            }
        }
        None
    }

    /// S1: recompute the pin set. Candidates hold a state on either tier,
    /// were reused within `x_s`, and have a decayed count of at least `y_on`
    /// or at least `f_on` distinct continuations (`y_off`/`f_off` for a state
    /// pinned now). The best `state_pin_slots` by (decayed count x span
    /// tokens, node id) are pinned. Rank-identical: tree, clock and params
    /// only, in slot order, sorted; no map iteration.
    pub fn policy_recompute_state_pins(&mut self) -> PinRecompute {
        let mut out = PinRecompute::default();
        if !self.policy.enabled || !self.policy.rules.state_pin {
            return out;
        }
        let Some(state) = self.slot_of_family(Family::State) else {
            return out;
        };
        self.policy.counters.pin_recomputes += 1;
        let rules = self.policy.rules;
        let root = self.arena.root();
        let ids: Vec<NodeIdx_> = self.arena.live_ids().filter(|&idx| idx != root).collect();
        let mut candidates: Vec<(NodeIdx_, f64, bool)> = Vec::new();
        let mut previously = 0u32;
        for idx in ids {
            let node = self.arena.node(idx);
            let was = node.policy.pin_flags & PIN_STATE != 0;
            if was {
                previously += 1;
            }
            if node.has_device_value(state) || node.has_host_value(state) {
                let s = node.policy;
                let idle = self.policy.idle(&s);
                // NaN idle (never reused) fails the comparison.
                if s.reuse_count > 0 && idle <= rules.x_s {
                    let value = self.policy.value_now(&s);
                    let (y, f) = if was {
                        (rules.y_off, rules.f_off)
                    } else {
                        (rules.y_on, rules.f_on)
                    };
                    if value >= y || s.fanout_seen >= f {
                        let span = f64::from(self.policy_state_span_(idx, state)).max(1.0);
                        candidates.push((idx, value * span, was));
                    }
                }
            }
            if was {
                self.arena.node_mut(idx).policy.pin_flags &= !PIN_STATE;
            }
        }
        out.candidates = candidates.len() as u32;
        candidates.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| self.arena.node(a.0).id.cmp(&self.arena.node(b.0).id))
        });
        candidates.truncate(rules.state_pin_slots);
        let mut words: Vec<u64> = Vec::with_capacity(2 * candidates.len());
        let mut pinned: Vec<NodeId> = Vec::with_capacity(candidates.len());
        let mut kept = 0u32;
        for &(idx, _, was) in &candidates {
            let node = self.arena.node_mut(idx);
            node.policy.pin_flags |= PIN_STATE;
            if was {
                kept += 1;
            } else {
                out.newly += 1;
            }
            let on_device = node.has_device_value(state);
            let on_host = node.has_host_value(state);
            if !on_host {
                out.without_host += 1;
                if on_device {
                    out.need_host.push(node.id);
                }
            }
            words.extend([u64::from(node.policy.depth), node.key.atom_len() as u64]);
            pinned.push(node.id);
        }
        out.pinned = pinned.len() as u32;
        out.unpinned = previously - kept;
        out.digest = fnv1a_words(&words);
        self.policy.pinned = pinned;
        out
    }
}

#[cfg(test)]
#[path = "tests/cache_policy.rs"]
mod tests;
