//! Per-node reuse statistics and the cache clock for the statistics-driven
//! cache placement policy (INF-1099 stage 1). Nothing here changes a cache
//! decision: the fields are written only while the statistics are enabled and
//! are read by the observer and the dry-run evaluator.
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

/// `PolicyStats::class`: nothing known.
pub const CLASS_UNKNOWN: u8 = 0;
/// `PolicyStats::class`: two or more distinct continuations were seen here.
pub const CLASS_SHARED_BOUNDARY: u8 = 1;
/// `PolicyStats::class`: a finished request's prompt ended here.
pub const CLASS_PROMPT_END: u8 = 2;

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
    /// One of the `CLASS_*` constants.
    pub class: u8,
    /// Tail class of the last finished request whose prompt ended here.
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
    /// now - end_ts of the anchor when an earlier prompt ended there.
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
pub type Snapshot = (u64, u64, Vec<u64>, Vec<u64>, Vec<(i32, u64)>, Vec<SnapshotRow>);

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
        assert!((0.0..=1.0).contains(&gap_alpha), "gap_alpha must be in [0, 1]");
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
        Some(continuation_hash(&K::raw_token_ids(&atoms[..self.page_size])))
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

    /// A finished request whose prompt ended at `node_id`: stamp the end time,
    /// its tail class, and mark the node a prompt end.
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

    /// Bits: 1 state on GPU, 2 state in DRAM, 4 KV on GPU, 8 KV in DRAM.
    fn policy_presence_flags_(&self, idx: NodeIdx_) -> u8 {
        let node = self.arena.node(idx);
        let mut flags = 0u8;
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
        (nodes, with_reuse, fanout_hist, class_hist, decayed_bins, top)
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
        if !self.policy.export_evictions || (device_tokens == 0 && host_tokens == 0) {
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

#[cfg(test)]
#[path = "tests/cache_policy.rs"]
mod tests;
