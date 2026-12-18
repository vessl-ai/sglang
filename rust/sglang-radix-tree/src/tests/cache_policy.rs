use tch::Tensor;

use super::*;
use crate::components::FULL;
use crate::unified_tree_core::{CacheInitParams, InsertParams, MatchPrefixParams};

fn core(enabled: bool) -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = UnifiedTreeCore::new(CacheInitParams::default(), vec![FULL]);
    tc.set_policy_params(enabled, enabled, 10.0, 0.5, 1024);
    tc
}

fn insert(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &[i64]) -> NodeId {
    let key = key.to_vec();
    let value: Vec<i64> = (0..key.len() as i64).map(|i| 1000 + i).collect();
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        key: &key,
        namespace: Default::default(),
        value: Tensor::from_slice(&value),
        mamba_value: None,
        mamba_host_value: None,
        allow_missing_mamba: false,
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    });
    result.last_device_node_id.expect("inserted")
}

/// (last_visited, best_match, full_kv_hit_length) of a match.
fn probe(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &[i64]) -> (Option<NodeId>, NodeId, usize) {
    let key = key.to_vec();
    let r = tc.match_prefix(&MatchPrefixParams {
        key: &key,
        namespace: Default::default(),
    });
    (
        r.last_visited_node_id,
        r.best_match_node_id,
        r.full_kv_hit_length,
    )
}

/// Match then credit, passing the continuation the way the scheduler does:
/// the KV hit length and a page (plus one token) of the prompt from there.
fn admit(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &[i64]) -> Option<AdmissionRecord> {
    let (visited, best, hit) = probe(tc, key);
    let end = key.len().min(hit + tc.page_size + 1);
    let tail = key[hit.min(key.len())..end].to_vec();
    tc.record_policy_admission(visited, best, key.len(), Some((hit, tail.as_slice())))
}

fn stats(tc: &UnifiedTreeCore<Vec<i64>>, id: NodeId) -> PolicyStats {
    tc.arena.node(tc.arena.resolve(id).unwrap()).policy
}

#[test]
fn decayed_count_and_gap_ewma_match_a_hand_computation() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4]);
    tc.set_policy_clock(100.0);
    admit(&mut tc, &[1, 2, 3, 4, 9]).unwrap();
    tc.set_policy_clock(110.0);
    admit(&mut tc, &[1, 2, 3, 4, 9]).unwrap();
    tc.set_policy_clock(130.0);
    let rec = admit(&mut tc, &[1, 2, 3, 4, 9]).unwrap();
    // half-life 10 s: c = 1 -> 1*2^-1 + 1 = 1.5 -> 1.5*2^-2 + 1 = 1.375
    let s = stats(&tc, leaf);
    assert_eq!(s.reuse_count, 3);
    assert!(
        (s.reuse_decayed - 1.375).abs() < 1e-12,
        "{}",
        s.reuse_decayed
    );
    // alpha 0.5: gaps 10 then 20 -> 10 + 0.5*(20-10) = 15
    assert!((s.reuse_gap_ewma - 15.0).abs() < 1e-12);
    assert_eq!(s.reuse_last_ts, 130.0);
    assert_eq!(rec.decayed, s.reuse_decayed);
    // Brought forward 10 s later: 1.375 * 0.5
    tc.set_policy_clock(140.0);
    assert!((tc.policy.value_now(&s) - 0.6875).abs() < 1e-12);
    // The clock never moves backwards.
    assert_eq!(tc.set_policy_clock(1.0), 140.0);
}

#[test]
fn a_split_gives_the_prefix_the_reuse_history_and_fan_out_one() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4, 5, 6]);
    tc.set_policy_clock(5.0);
    admit(&mut tc, &[1, 2, 3, 4, 5, 6, 7]).unwrap();
    let before = stats(&tc, leaf);
    assert_eq!(before.depth, 6);
    assert_eq!(before.fanout_seen, 1);
    // A diverging request splits the leaf at 3 and is a new continuation there.
    tc.set_policy_clock(8.0);
    let rec = admit(&mut tc, &[1, 2, 3, 9, 9]).unwrap();
    let prefix = rec.anchor;
    assert_ne!(prefix, leaf);
    let p = stats(&tc, prefix);
    assert_eq!(p.depth, 3);
    assert_eq!(p.fanout_seen, 2, "the suffix plus the new continuation");
    assert_eq!(p.class, CLASS_SHARED_BOUNDARY);
    assert_eq!(p.reuse_count, 2, "inherited one, credited one");
    let s = stats(&tc, leaf);
    assert_eq!(s.depth, 6, "the suffix keeps its depth");
    assert_eq!(
        s.reuse_count, 1,
        "the diverging request did not reuse the suffix"
    );
    assert_eq!(s.fanout_seen, 1);
}

#[test]
fn fan_out_counts_continuations_at_admission_not_probes() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4]);
    // A probe match changes no reuse field and no fan-out.
    tc.set_policy_clock(3.0);
    for _ in 0..5 {
        probe(&mut tc, &[1, 2, 3, 4, 8, 8]);
    }
    let s = stats(&tc, leaf);
    assert_eq!((s.reuse_count, s.fanout_seen), (0, 0));
    assert!(s.reuse_last_ts.is_nan());
    assert_eq!(s.probe_ts, 3.0);
    // A session extension of the leaf: fan-out 1.
    let rec = admit(&mut tc, &[1, 2, 3, 4, 8, 8]).unwrap();
    assert!(rec.continues);
    assert_eq!(stats(&tc, leaf).fanout_seen, 1);
    // A request that ends exactly at the leaf does not continue past it.
    let rec = admit(&mut tc, &[1, 2, 3, 4]).unwrap();
    assert!(!rec.continues);
    assert_eq!(stats(&tc, leaf).fanout_seen, 1);
    assert_eq!(stats(&tc, leaf).reuse_count, 2);
    // Nothing matched: no credit.
    assert!(admit(&mut tc, &[7, 7]).is_none());
}

#[test]
fn release_stamps_the_prompt_end_and_the_next_admission_sees_the_gap() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4]);
    tc.set_policy_clock(50.0);
    assert!(tc.record_policy_release(leaf, 6));
    let s = stats(&tc, leaf);
    assert_eq!((s.end_ts, s.end_tail, s.class), (50.0, 6, CLASS_PROMPT_END));
    tc.set_policy_clock(57.5);
    let rec = admit(&mut tc, &[1, 2, 3, 4, 5]).unwrap();
    assert_eq!(rec.gap_since_end, Some(7.5));
    assert_eq!(rec.end_tail, 6);
    // A stale handle is ignored.
    assert!(!tc.record_policy_release(usize::MAX, 1));
}

#[test]
fn off_touches_no_field() {
    let mut tc = core(false);
    let leaf = insert(&mut tc, &[1, 2, 3, 4]);
    tc.set_policy_clock(9.0);
    assert!(admit(&mut tc, &[1, 2, 3, 4, 5]).is_none());
    assert!(!tc.record_policy_release(leaf, 1));
    probe(&mut tc, &[1, 2, 9]);
    for id in tc.arena.live_ids().collect::<Vec<_>>() {
        let s = tc.arena.node(id).policy;
        assert_eq!(s.depth, 0);
        assert_eq!(s.reuse_count, 0);
        assert_eq!(s.fanout_seen, 0);
        assert!(s.probe_ts.is_nan() && s.end_ts.is_nan() && s.reuse_last_ts.is_nan());
    }
    assert!(tc.take_policy_evicted_stats().0.is_empty());
}

#[test]
fn snapshot_orders_by_value_then_node_id() {
    let mut tc = core(true);
    let a = insert(&mut tc, &[1, 1]);
    let b = insert(&mut tc, &[2, 2]);
    let c = insert(&mut tc, &[3, 3]);
    tc.set_policy_clock(1.0);
    admit(&mut tc, &[3, 3, 0]).unwrap();
    admit(&mut tc, &[3, 3, 0]).unwrap();
    admit(&mut tc, &[2, 2, 0]).unwrap();
    admit(&mut tc, &[1, 1, 0]).unwrap();
    let (nodes, with_reuse, fanout_hist, class_hist, decayed, top) = tc.policy_stats_snapshot(8);
    assert_eq!((nodes, with_reuse), (3, 3));
    // c's continuation was never inserted (as below checkpoint level 3); its
    // repeat is the same continuation, so every node has fan-out 1.
    assert_eq!(fanout_hist, vec![0, 3, 0, 0, 0, 0]);
    assert_eq!(class_hist, vec![3, 0, 0, 0]);
    assert_eq!(decayed, vec![(0, 2), (1, 1)]);
    let ids: Vec<NodeId> = top.iter().map(|r| r.0).collect();
    // c first (two admissions); a and b tie and order by node id.
    assert_eq!(ids, vec![c, a, b]);
    assert_eq!(tc.policy_stats_snapshot(1).5.len(), 1);
}

#[test]
fn eviction_export_carries_the_node_statistics() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4]);
    tc.set_policy_clock(2.0);
    admit(&mut tc, &[1, 2, 3, 4, 5]).unwrap();
    tc.set_policy_clock(12.0);
    tc.evict_device_leaf(leaf, false).unwrap();
    let (rows, dropped) = tc.take_policy_evicted_stats();
    assert_eq!(dropped, 0);
    assert_eq!(rows.len(), 1);
    let r = &rows[0];
    assert_eq!(
        (r.node_id, r.component_type, r.device_tokens, r.host_tokens),
        (leaf, FULL, 4, 0)
    );
    assert_eq!((r.depth, r.len, r.reuse_count, r.fanout_seen), (4, 4, 1, 1));
    assert!((r.value_now - 0.5).abs() < 1e-12);
    assert_eq!(r.idle_s, 10.0);
    assert!(tc.take_policy_evicted_stats().0.is_empty());
}

#[test]
fn dryrun_counts_hot_boundaries_without_acting() {
    let mut tc = core(true);
    insert(&mut tc, &[1, 2, 3, 4, 10, 11]);
    tc.set_policy_clock(1.0);
    // Three sessions fork at [1,2,3,4].
    admit(&mut tc, &[1, 2, 3, 4, 20, 21]).unwrap();
    insert(&mut tc, &[1, 2, 3, 4, 20, 21]);
    admit(&mut tc, &[1, 2, 3, 4, 30, 31]).unwrap();
    let params = PolicyDryRunParams {
        y_on: 100.0,
        f_on: 2,
        state_pin_slots: 4,
        kv_pin_tokens_device: 3,
        kv_pin_tokens_host: 100,
        s2_min_fanout: 2,
    };
    let before = format!("{:?}", tc.policy_stats_snapshot(16));
    let r = tc.policy_dryrun(&params);
    let field = |name: &str| r[DRYRUN_FIELDS.iter().position(|f| *f == name).unwrap()];
    // A FULL-only tree has no state: no S1 candidate, the fork is an S2 boundary.
    assert_eq!(field("s1_candidates"), 0);
    assert_eq!(field("s2_boundaries"), 1);
    assert_eq!(field("s2_tokens"), 4);
    assert_eq!(field("k1_hot"), 1);
    // 4 tokens exceed the 3-token GPU budget, so the path goes to DRAM.
    assert_eq!((field("k1_tokens_dev"), field("k1_tokens_host")), (0, 4));
    assert_eq!(field("k1_digest"), fnv1a_words(&[4, 4, 2]));
    // Nothing changed.
    assert_eq!(before, format!("{:?}", tc.policy_stats_snapshot(16)));
}

#[test]
fn fan_out_counts_only_distinct_continuations() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4]);
    tc.set_policy_clock(1.0);
    // The same continuation, never inserted, arrives three times: one.
    for _ in 0..3 {
        let rec = admit(&mut tc, &[1, 2, 3, 4, 8, 8]).unwrap();
        assert!(rec.continues);
    }
    let s = stats(&tc, leaf);
    assert_eq!(
        (s.fanout_seen, s.reuse_count, s.class),
        (1, 3, CLASS_UNKNOWN)
    );
    // A different first page is a second continuation.
    let rec = admit(&mut tc, &[1, 2, 3, 4, 9, 8]).unwrap();
    assert!(rec.distinct);
    assert_eq!(stats(&tc, leaf).fanout_seen, 2);
    assert_eq!(stats(&tc, leaf).class, CLASS_SHARED_BOUNDARY);
    // Same first page, different later tokens: the same continuation.
    let rec = admit(&mut tc, &[1, 2, 3, 4, 9, 7]).unwrap();
    assert!(rec.continues && !rec.distinct);
    assert_eq!(stats(&tc, leaf).fanout_seen, 2);
    // Without the continuation (or with an anchor other than the KV-walk
    // end) nothing is counted.
    let (visited, best, _) = probe(&mut tc, &[1, 2, 3, 4, 6]);
    let rec = tc.record_policy_admission(visited, best, 5, None).unwrap();
    assert!(rec.continues && !rec.distinct);
    let rec = tc
        .record_policy_admission(None, leaf, 5, Some((4, &[6][..])))
        .unwrap();
    assert!(!rec.distinct);
    // A continuation position that is not the anchor's end is not trusted.
    let rec = tc
        .record_policy_admission(Some(leaf), leaf, 5, Some((3, &[4, 6][..])))
        .unwrap();
    assert!(!rec.distinct);
    assert_eq!(stats(&tc, leaf).fanout_seen, 2);
}

#[test]
fn the_continuation_set_is_small_and_fixed() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2]);
    tc.set_policy_clock(1.0);
    for t in 10..16 {
        admit(&mut tc, &[1, 2, t]).unwrap();
    }
    let s = stats(&tc, leaf);
    assert_eq!(s.fanout_seen, 6);
    // Round-robin: 14 and 15 overwrote 10 and 11.
    let h = |t: i64| continuation_hash(&[t]);
    assert_eq!(s.fanout_hashes, [h(14), h(15), h(12), h(13)]);
    // 13 is still remembered; 10 was overwritten and counts again.
    assert!(!admit(&mut tc, &[1, 2, 13]).unwrap().distinct);
    assert!(admit(&mut tc, &[1, 2, 10]).unwrap().distinct);
    assert_eq!(stats(&tc, leaf).fanout_seen, 7);
}

#[test]
fn a_split_remembers_the_suffix_as_the_prefix_continuation() {
    let mut tc = core(true);
    let leaf = insert(&mut tc, &[1, 2, 3, 4, 5, 6]);
    tc.set_policy_clock(1.0);
    let rec = admit(&mut tc, &[1, 2, 3, 9]).unwrap();
    let prefix = rec.anchor;
    let p = stats(&tc, prefix);
    assert_eq!(p.fanout_seen, 2);
    assert_eq!(p.fanout_hashes[0], continuation_hash(&[4]));
    assert_eq!(p.fanout_hashes[1], continuation_hash(&[9]));
    // A request whose continuation is the suffix's first page (as when the
    // suffix is dead and the walk stops at the prefix) is not new there.
    let rec = tc
        .record_policy_admission(Some(prefix), prefix, 6, Some((3, &[4, 5][..])))
        .unwrap();
    assert!(rec.continues && !rec.distinct);
    assert_eq!(stats(&tc, prefix).fanout_seen, 2);
    let _ = leaf;
}

// ---- stage 2: S1 state pins ----

use crate::components::MAMBA;
use std::collections::HashMap;

fn mamba_policy_core(cap: Option<usize>) -> UnifiedTreeCore<Vec<i64>> {
    let mut tc = UnifiedTreeCore::new(
        CacheInitParams {
            page_size: 1,
            mamba_cache_chunk_size: Some(256),
            mamba_max_states_per_path: cap,
            ..CacheInitParams::default()
        },
        vec![FULL, MAMBA],
    );
    tc.set_policy_params(true, false, 10.0, 0.5, 1024);
    tc
}

/// Insert `key` with a state on its last node (`slot`), or none.
fn insert_state(tc: &mut UnifiedTreeCore<Vec<i64>>, key: &[i64], slot: Option<i64>) -> NodeId {
    let key = key.to_vec();
    let value: Vec<i64> = (0..key.len() as i64).map(|i| 1000 + i).collect();
    let result = tc.insert(&InsertParams {
        rotation_base: None,
        key: &key,
        namespace: Default::default(),
        value: Tensor::from_slice(&value),
        mamba_value: slot.map(|s| Tensor::from_slice(&[s])),
        mamba_host_value: None,
        allow_missing_mamba: slot.is_none(),
        prev_prefix_len: 0,
        swa_evicted_seqlen: 0,
        swa_branching_seqlen: None,
        inserted_len: 0,
        priority: 0,
        session_id: None,
        track_adopted_ranges: false,
    });
    result.last_device_node_id.expect("inserted")
}

fn pin_rules(slots: usize) -> PolicyRules {
    PolicyRules {
        state_pin: true,
        x_s: 100.0,
        y_on: 2.0,
        y_off: 1.0,
        f_on: 2,
        f_off: 2,
        state_pin_slots: slots,
        ..PolicyRules::default()
    }
}

fn pinned(tc: &UnifiedTreeCore<Vec<i64>>, id: NodeId) -> bool {
    tc.policy_pin_flags(id).unwrap() & PIN_STATE != 0
}

fn has_state(tc: &UnifiedTreeCore<Vec<i64>>, id: NodeId) -> bool {
    tc.arena
        .has_device_value(tc.arena.resolve(id).unwrap(), MAMBA)
}

#[test]
fn s1_pins_hot_states_by_value_within_the_budget_with_hysteresis() {
    let mut tc = mamba_policy_core(None);
    let a = insert_state(&mut tc, &[1, 2], Some(7));
    let b = insert_state(&mut tc, &[1, 2, 3, 4, 5, 6], Some(8));
    let c = insert_state(&mut tc, &[9, 9], Some(9));
    tc.set_policy_rules(pin_rules(1));
    tc.set_policy_clock(1.0);
    for _ in 0..3 {
        admit(&mut tc, &[1, 2, 3, 4, 5, 6, 0]).unwrap();
    }
    admit(&mut tc, &[9, 9, 0]).unwrap();
    let r = tc.policy_recompute_state_pins();
    // a (span 2) and b (span 4) are hot, c (one admission) is not; the
    // budget keeps the larger value x span: b.
    assert_eq!((r.candidates, r.pinned, r.newly, r.unpinned), (2, 1, 1, 0));
    assert_eq!(
        r.need_host,
        vec![b],
        "a GPU-only pinned state asks for a DRAM copy"
    );
    assert_eq!(r.without_host, 1);
    assert!(pinned(&tc, b) && !pinned(&tc, a) && !pinned(&tc, c));
    assert_eq!(r.digest, fnv1a_words(&[6, 4]));
    // 15 s later (half-life 10): 3 * 2^-1.5 = 1.06: b stays at y_off = 1,
    // a would need y_on = 2 to join.
    tc.set_policy_rules(pin_rules(2));
    tc.set_policy_clock(16.0);
    let r = tc.policy_recompute_state_pins();
    assert_eq!((r.candidates, r.pinned, r.newly, r.unpinned), (1, 1, 0, 0));
    assert!(pinned(&tc, b) && !pinned(&tc, a));
    // 30 s later: 0.375 < y_off: unpinned.
    tc.set_policy_clock(31.0);
    let r = tc.policy_recompute_state_pins();
    assert_eq!((r.pinned, r.unpinned), (0, 1));
    assert!(!pinned(&tc, b));
    // x_s: a fork (fan-out 2) qualifies at any value, but only while reused
    // within x_s.
    admit(&mut tc, &[1, 2, 8]).unwrap();
    admit(&mut tc, &[1, 2, 7]).unwrap();
    assert_eq!(stats(&tc, a).fanout_seen, 2);
    let r = tc.policy_recompute_state_pins();
    assert!(pinned(&tc, a), "a fork pins: {r:?}");
    let mut rules = pin_rules(2);
    rules.x_s = 5.0;
    tc.set_policy_rules(rules);
    tc.set_policy_clock(40.0);
    assert_eq!(tc.policy_recompute_state_pins().pinned, 0);
    assert_eq!(tc.policy_rule_counters()[4], 5, "pin_recomputes");
}

#[test]
fn s1_device_walk_skips_pinned_states_then_takes_them_lowest_value_first() {
    let mut tc = mamba_policy_core(None);
    let a = insert_state(&mut tc, &[1], Some(7));
    let b = insert_state(&mut tc, &[1, 2], Some(8));
    let c = insert_state(&mut tc, &[1, 2, 3], Some(9));
    let _leaf = insert_state(&mut tc, &[1, 2, 3, 4], None);
    tc.set_policy_rules(pin_rules(2));
    tc.set_policy_clock(1.0);
    for _ in 0..2 {
        admit(&mut tc, &[1, 2, 3, 4]).unwrap();
    }
    let r = tc.policy_recompute_state_pins();
    // All three are hot; c has the largest span... all spans are 1 and the
    // values tie, so node id decides: a, b pinned, c not.
    assert_eq!(r.pinned, 2);
    assert!(pinned(&tc, a) && pinned(&tc, b) && !pinned(&tc, c));
    // One state wanted: the LRU walk passes over a and b and takes c.
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    tc.evict_device_start(MAMBA, 1);
    let (leaf, step) = tc.evict_device_next_node(MAMBA, &tracker);
    assert_eq!(leaf, None);
    *tracker.get_mut(&MAMBA).unwrap() += step.tracker.get(&MAMBA).copied().unwrap_or(0);
    tc.evict_device_end(MAMBA);
    assert!(has_state(&tc, a) && has_state(&tc, b) && !has_state(&tc, c));
    assert_eq!(tc.policy_rule_counters()[0], 0);
    // Two more wanted with only pinned states left: pass 2 takes them, the
    // lowest value first (b, the last of the pin set), and counts it forced.
    let mut tracker = HashMap::from([(MAMBA, 0)]);
    tc.evict_device_start(MAMBA, 1);
    let (leaf, step) = tc.evict_device_next_node(MAMBA, &tracker);
    assert_eq!(leaf, None);
    *tracker.get_mut(&MAMBA).unwrap() += step.tracker.get(&MAMBA).copied().unwrap_or(0);
    tc.evict_device_end(MAMBA);
    assert!(has_state(&tc, a) && !has_state(&tc, b));
    let counters = tc.policy_rule_counters();
    assert_eq!(counters[0], 1, "pin_forced_evictions");
    assert_eq!(counters[1], 1, "pin_evicted_device");
}

#[test]
fn s1_off_walks_in_plain_lru_order() {
    let mut tc = mamba_policy_core(None);
    let a = insert_state(&mut tc, &[1], Some(7));
    let b = insert_state(&mut tc, &[1, 2], Some(8));
    let _leaf = insert_state(&mut tc, &[1, 2, 3], None);
    tc.set_policy_clock(1.0);
    admit(&mut tc, &[1, 2, 3]).unwrap();
    // Pins are never set with the rule off, so a is the LRU victim.
    tc.set_policy_rules(PolicyRules::default());
    assert_eq!(tc.policy_recompute_state_pins(), PinRecompute::default());
    tc.evict_device_start(MAMBA, 1);
    let (leaf, _) = tc.evict_device_next_node(MAMBA, &HashMap::from([(MAMBA, 0)]));
    tc.evict_device_end(MAMBA);
    assert_eq!(leaf, None);
    assert!(!has_state(&tc, a) && has_state(&tc, b));
    assert_eq!(tc.policy_pin_flags(a), Some(0));
}

#[test]
fn s1_path_cap_keeps_pinned_states_and_forks() {
    let mut tc = mamba_policy_core(Some(1));
    let a = insert_state(&mut tc, &[1], Some(7));
    let b = insert_state(&mut tc, &[1, 2], Some(8));
    let c = insert_state(&mut tc, &[1, 2, 3], Some(9));
    let d = insert_state(&mut tc, &[1, 2, 3, 4], Some(10));
    tc.set_policy_rules(pin_rules(1));
    tc.set_policy_clock(1.0);
    // c becomes a fork (two distinct continuations).
    admit(&mut tc, &[1, 2, 3, 5]).unwrap();
    admit(&mut tc, &[1, 2, 3, 6]).unwrap();
    // Pin a only.
    let ai = tc.arena.resolve(a).unwrap();
    tc.arena.node_mut(ai).policy.pin_flags |= PIN_STATE;
    let _ = tc.evict_excess_path_states(d).expect("live");
    assert!(has_state(&tc, a), "pinned");
    assert!(!has_state(&tc, b), "the cap still removes the rest");
    assert!(has_state(&tc, c), "fork: {:?}", stats(&tc, c));
    assert!(has_state(&tc, d), "tail");
    assert_eq!(tc.policy_rule_counters()[3], 2, "cap_exempt_skips");
    // S2 boundary bit, S1 off: only the boundary is kept.
    let mut tc = mamba_policy_core(Some(1));
    let a = insert_state(&mut tc, &[1], Some(7));
    let b = insert_state(&mut tc, &[1, 2], Some(8));
    let c = insert_state(&mut tc, &[1, 2, 3], Some(9));
    tc.set_policy_rules(PolicyRules {
        boundary_states: true,
        ..PolicyRules::default()
    });
    assert!(tc.policy_mark_boundary(a));
    assert_eq!(stats(&tc, a).class, CLASS_POLICY_BOUNDARY);
    let _ = tc.evict_excess_path_states(c).expect("live");
    assert!(has_state(&tc, a) && !has_state(&tc, b) && has_state(&tc, c));
}

#[test]
fn s2_boundary_mark_leaves_with_the_state() {
    // A marked state evicted from its only tier takes the mark with it, so a
    // later state on the node is an ordinary one (L3, path cap).
    let mut tc = mamba_policy_core(None);
    let a = insert_state(&mut tc, &[1], Some(7));
    let _leaf = insert_state(&mut tc, &[1, 2], None);
    tc.set_policy_clock(1.0);
    assert!(tc.policy_mark_boundary(a));
    assert_eq!(tc.policy_pin_flags(a), Some(PIN_BOUNDARY));
    assert_eq!(stats(&tc, a).class, CLASS_POLICY_BOUNDARY);
    tc.evict_device_start(MAMBA, 1);
    let (leaf, _) = tc.evict_device_next_node(MAMBA, &HashMap::from([(MAMBA, 0)]));
    tc.evict_device_end(MAMBA);
    assert_eq!(leaf, None);
    assert!(!has_state(&tc, a));
    assert_eq!(tc.policy_pin_flags(a), Some(0));
    assert_eq!(stats(&tc, a).class, CLASS_UNKNOWN);
    // A fork keeps its shared-boundary class once the mark is gone.
    let mut tc = mamba_policy_core(None);
    let a = insert_state(&mut tc, &[1], Some(7));
    let _leaf = insert_state(&mut tc, &[1, 2], None);
    tc.set_policy_clock(1.0);
    admit(&mut tc, &[1, 5]).unwrap();
    admit(&mut tc, &[1, 6]).unwrap();
    assert_eq!(stats(&tc, a).fanout_seen, 2);
    assert!(tc.policy_mark_boundary(a));
    tc.evict_device_start(MAMBA, 1);
    let _ = tc.evict_device_next_node(MAMBA, &HashMap::from([(MAMBA, 0)]));
    tc.evict_device_end(MAMBA);
    assert!(!has_state(&tc, a));
    assert_eq!(stats(&tc, a).class, CLASS_SHARED_BOUNDARY);
}
