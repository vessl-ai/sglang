"""L3 host probation and the prefetch staging cap through UnifiedRadixCache
with the file L3 backend and the real storage threads (CPU, Rust and Python
tree cores).

SGLANG_HICACHE_L3_HOST_PROBATION:

* Off: KV an L3 prefetch put in the host pool is the most recently used host
  leaf, so older host KV leaves first (as before).
* On: it leaves first (LRU among itself), until a request other than the one
  that read it loads it back to the GPU; the reader's own load-back does not
  promote it. Host locks, children and GPU residency still keep a node.
* A node split keeps the mark on both halves.

SGLANG_HICACHE_STAGING_MAX_FRAC: the cache-mode prefetch cap becomes the
fraction of the host pool and counts the new span, so the reserved staging
never exceeds the cap unless a single prefetch is larger than it.
"""

from array import array

from sglang.srt.environ import envs
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache import cache_observer as co
from sglang.srt.mem_cache import unified_radix_cache as urc
from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle, EvictParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_device_value,
    node_parent,
)
from sglang.test.kits.unified_radix_cache.storage import (
    UnifiedRadixCacheStorageFixtures,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

PAGES = 6


def tearDownModule():
    co._OBSERVER = None


class _Suite(UnifiedRadixCacheStorageFixtures):
    cfg = CacheConfig(page_size=4, kv_size=512)
    backend = "rust"

    def setUp(self):
        super().setUp()
        self.addCleanup(setattr, co, "_OBSERVER", None)
        co.reset_cache_observer_for_test(False)

    # ---- fixtures ----

    def _fixture(self):
        return build_fixture(self.cfg, tree_core_backend=self.backend)

    def _host_backup_path(self, cache, node):
        group = cache.cache_controller.mem_pool_host
        for n in self._path_chain(cache, node):
            if cache.tree_core.is_backuped(n):
                continue
            dev = node_device_value(cache, n, ComponentType.FULL)
            host = group.alloc(len(dev))
            self.assertIsNotNone(host)
            cache.tree_core.set_component_host_value_raw(n, ComponentType.FULL, host)
            cache.tree_core.update_duplicate_tracking(n)

    def _produce(self, storage_dir, starts):
        """Write one PAGES-page sequence per start to L3; return them."""
        prod, alloc, rtp = self._fixture()
        self._init_hicache(
            prod, storage_backend="file", storage_dir=storage_dir, prefetch_threshold=1
        )
        seqs = []
        for start in starts:
            seq = self._make_seq(start, PAGES)
            self._insert(prod, alloc, rtp, seq)
            leaf = match_prefix(prod, seq).last_device_node
            self._host_backup_path(prod, leaf)
            self._write_path_to_l3(prod, leaf)
            seqs.append(seq)
        self._flush_l3_backups(prod)
        return seqs

    def _consumer(self, storage_dir, *, probation, obs=False, staging_frac=0.0):
        co.reset_cache_observer_for_test(obs)
        with envs.SGLANG_HICACHE_L3_HOST_PROBATION.override(
            probation
        ), envs.SGLANG_HICACHE_STAGING_MAX_FRAC.override(staging_frac):
            cache, alloc, rtp = self._fixture()
            self._init_hicache(
                cache,
                storage_backend="file",
                storage_dir=storage_dir,
                prefetch_threshold=1,
            )
        self.assertEqual(cache.l3_host_probation, probation)
        return cache, alloc, rtp

    def _host_only(self, cache, start):
        """A host-only leaf under the root that did not come from L3."""
        seq = self._make_seq(start, PAGES)
        host = cache.cache_controller.mem_pool_host.alloc(len(seq))
        self.assertIsNotNone(host)
        hashes = [f"h{start}-{i}" for i in range(PAGES)]
        result = cache.tree_core.insert_host(
            cache.root_node_handle(), RadixKey(array("q", seq)), host, hashes
        )
        cache._apply_cache_actions(result.cache_actions)
        self.assertIsNotNone(result.inserted_host_node)
        return seq, result.inserted_host_node

    def _prefetch(self, cache, seq, rid):
        req = CacheRequestHandle(rid, 0)
        cache.prefetch_from_storage(
            req, cache.root_node_handle(), array("q", seq), None, None
        )
        self._run_prefetch_to_completion(cache, req)
        cache.drain_storage_control_queues()
        return req

    def _leaf_of(self, cache, seq):
        return match_prefix(cache, seq).last_host_node

    def _alive(self, cache, node_id):
        try:
            cache.tree_core.host_probation_of(node_id)
            return True
        except Exception:
            return False

    def _load_back(self, cache, rtp, node_id, rid):
        """Run the scheduler's H->D load-back of node_id for request rid. The
        controller only queues the copy; the test drops it and releases the
        receipt as the ack would."""
        req = self._make_req(rtp)
        req.rid = rid
        self.assertTrue(cache.load_back(node_id, req=req))
        cache.cache_controller.load_queue.clear()
        self._release_ongoing_load_back_locks(cache)
        cache.tree_core.finish_load_back(node_id)

    def _demote_all(self, cache, num_tokens):
        cache.evict(EvictParams(num_tokens=num_tokens))

    # ---- probation ----

    def test_probation_tag_is_stable_and_nonzero(self):
        self.assertEqual(urc._probation_tag("a"), urc._probation_tag("a"))
        self.assertNotEqual(urc._probation_tag("a"), urc._probation_tag("b"))
        for rid in ("", "x", 0, 12345, "r" * 100):
            tag = urc._probation_tag(rid)
            self.assertGreater(tag, 0)
            self.assertLess(tag, 1 << 63)

    def test_off_l3_read_is_most_recent_and_older_host_kv_leaves_first(self):
        storage_dir = self._make_storage_dir()
        (seq_a,) = self._produce(storage_dir, [1])
        cache, _, _ = self._consumer(storage_dir, probation=False)
        _, node_b = self._host_only(cache, 5000)
        _, node_c = self._host_only(cache, 9000)
        self._prefetch(cache, seq_a, "a")
        leaf_a = self._leaf_of(cache, seq_a)
        self.assertEqual(cache.tree_core.host_probation_of(leaf_a), 0)
        self.assertEqual(cache.evict_host(len(seq_a)), len(seq_a))
        self.assertFalse(self._alive(cache, node_b))
        self.assertTrue(self._alive(cache, node_c))
        self.assertTrue(self._alive(cache, leaf_a))
        self.assertEqual(cache.evict_host(len(seq_a)), len(seq_a))
        self.assertFalse(self._alive(cache, node_c))
        self.assertTrue(self._alive(cache, leaf_a))
        cache.sanity_check()

    def test_on_l3_read_leaves_first_lru_among_itself(self):
        storage_dir = self._make_storage_dir()
        seq_a1, seq_a2 = self._produce(storage_dir, [1, 2000])
        cache, _, _ = self._consumer(storage_dir, probation=True, obs=True)
        _, node_b = self._host_only(cache, 5000)
        _, node_c = self._host_only(cache, 9000)
        self._prefetch(cache, seq_a1, "a1")
        self._prefetch(cache, seq_a2, "a2")
        leaf_a1 = self._leaf_of(cache, seq_a1)
        leaf_a2 = self._leaf_of(cache, seq_a2)
        self.assertEqual(
            cache.tree_core.host_probation_of(leaf_a1), urc._probation_tag("a1")
        )
        self.assertEqual(
            cache.tree_core.host_probation_of(leaf_a2), urc._probation_tag("a2")
        )
        self.assertEqual(cache.tree_core.host_probation_of(node_b), 0)
        obs = co.get_cache_observer()
        self.assertEqual(obs.counters["probation_marked_tokens"], 2 * len(seq_a1))
        # The newest host KV, yet the L3 reads go first: the older one first.
        self.assertEqual(cache.evict_host(len(seq_a1)), len(seq_a1))
        self.assertFalse(self._alive(cache, leaf_a1))
        self.assertTrue(self._alive(cache, leaf_a2))
        self.assertTrue(self._alive(cache, node_b))
        self.assertEqual(cache.evict_host(len(seq_a1)), len(seq_a1))
        self.assertFalse(self._alive(cache, leaf_a2))
        self.assertTrue(self._alive(cache, node_b) and self._alive(cache, node_c))
        # Then strategy order (LRU) among the rest.
        self.assertEqual(cache.evict_host(len(seq_a1)), len(seq_a1))
        self.assertFalse(self._alive(cache, node_b))
        self.assertTrue(self._alive(cache, node_c))
        self.assertEqual(obs.counters["host_evict_probation_tokens"], 2 * len(seq_a1))
        self.assertEqual(obs.counters["host_evict_normal_tokens"], len(seq_a1))
        self.assertEqual(
            cache.tree_core.host_probation_evicted_tokens(), 2 * len(seq_a1)
        )
        cache.sanity_check()

    def test_on_own_load_back_keeps_probation_other_request_promotes(self):
        storage_dir = self._make_storage_dir()
        (seq_a,) = self._produce(storage_dir, [1])
        cache, _, rtp = self._consumer(storage_dir, probation=True, obs=True)
        _, node_b = self._host_only(cache, 5000)
        self._prefetch(cache, seq_a, "a")
        leaf_a = self._leaf_of(cache, seq_a)
        tag = urc._probation_tag("a")
        self.assertEqual(cache.tree_core.host_probation_of(leaf_a), tag)

        # The reading request's own load-back is not a reuse.
        self._load_back(cache, rtp, leaf_a, "a")
        self.assertIsNotNone(node_device_value(cache, leaf_a, ComponentType.FULL))
        self.assertEqual(cache.tree_core.host_probation_of(leaf_a), tag)
        obs = co.get_cache_observer()
        self.assertEqual(obs.counters["probation_promoted_tokens"], 0)
        # While on the GPU it is not a host leaf: host eviction cannot take it
        # even though it is on probation.
        self.assertEqual(cache.evict_host(10 * len(seq_a)), len(seq_a))
        self.assertFalse(self._alive(cache, node_b))
        self.assertTrue(self._alive(cache, leaf_a))
        cache.sanity_check()

        # Back to host-only; a later request's host hit promotes it.
        _, node_c = self._host_only(cache, 9000)
        self._demote_all(cache, len(seq_a))
        self.assertIsNone(node_device_value(cache, leaf_a, ComponentType.FULL))
        self.assertEqual(cache.tree_core.host_probation_of(leaf_a), tag)
        self._load_back(cache, rtp, leaf_a, "b")
        self.assertEqual(cache.tree_core.host_probation_of(leaf_a), 0)
        self.assertEqual(obs.counters["probation_promoted_tokens"], len(seq_a))
        self._demote_all(cache, len(seq_a))
        # Promoted: LRU again. A request's match touched A after C was made
        # (on probation it would still go first, see the test above).
        self.assertEqual(self._leaf_of(cache, seq_a), leaf_a)
        self.assertEqual(cache.evict_host(len(seq_a)), len(seq_a))
        self.assertFalse(self._alive(cache, node_c))
        self.assertTrue(self._alive(cache, leaf_a))
        cache.sanity_check()

    def test_on_tree_invariants_hold_while_probation_leaves_go_first(self):
        storage_dir = self._make_storage_dir()
        (seq_a,) = self._produce(storage_dir, [1])
        cache, _, _ = self._consumer(storage_dir, probation=True)
        _, node_b = self._host_only(cache, 5000)
        self._prefetch(cache, seq_a, "a")
        leaf_a = self._leaf_of(cache, seq_a)

        # A host lock keeps a probation leaf: the normal leaf goes instead.
        lock = cache.inc_host_lock_ref(leaf_a).to_dec_params()
        self.assertEqual(cache.evict_host(len(seq_a)), len(seq_a))
        self.assertFalse(self._alive(cache, node_b))
        self.assertTrue(self._alive(cache, leaf_a))
        self.assertEqual(cache.evict_host(len(seq_a)), 0)
        cache.dec_host_lock_ref(leaf_a, lock)
        cache.sanity_check()

        # A normal child below the probation node: the node is not a leaf
        # until the child leaves, then goes before an older normal leaf.
        _, node_d = self._host_only(cache, 7000)
        child_seq = seq_a + self._make_seq(30000, 2)
        host = cache.cache_controller.mem_pool_host.alloc(2 * self.cfg.page_size)
        result = cache.tree_core.insert_host(
            leaf_a,
            RadixKey(array("q", child_seq[len(seq_a) :])),
            host,
            ["c0", "c1"],
        )
        cache._apply_cache_actions(result.cache_actions)
        child = result.inserted_host_node
        self.assertEqual(node_parent(cache, child), leaf_a)
        self.assertEqual(cache.tree_core.host_probation_of(child), 0)
        # The newest leaf is the child; D is the older normal leaf and goes.
        self.assertEqual(cache.evict_host(1), len(seq_a))
        self.assertFalse(self._alive(cache, node_d))
        self.assertTrue(self._alive(cache, leaf_a) and self._alive(cache, child))
        _, node_e = self._host_only(cache, 8000)
        # Child (normal, older than E) goes; then the parent is a probation
        # leaf and goes before E.
        self.assertEqual(cache.evict_host(1), 2 * self.cfg.page_size)
        self.assertFalse(self._alive(cache, child))
        self.assertTrue(self._alive(cache, leaf_a))
        self.assertEqual(cache.evict_host(1), len(seq_a))
        self.assertFalse(self._alive(cache, leaf_a))
        self.assertTrue(self._alive(cache, node_e))
        cache.sanity_check()

    def test_on_split_keeps_probation_on_both_halves(self):
        storage_dir = self._make_storage_dir()
        (seq_a,) = self._produce(storage_dir, [1])
        cache, _, _ = self._consumer(storage_dir, probation=True)
        self._prefetch(cache, seq_a, "a")
        leaf_a = self._leaf_of(cache, seq_a)
        tag = cache.tree_core.host_probation_of(leaf_a)
        self.assertNotEqual(tag, 0)
        # A host insert diverging after 2 pages splits A's node.
        branch = seq_a[: 2 * self.cfg.page_size] + self._make_seq(40000, 1)
        host = cache.cache_controller.mem_pool_host.alloc(len(branch))
        result = cache.tree_core.insert_host(
            cache.root_node_handle(),
            RadixKey(array("q", branch)),
            host,
            [f"s{i}" for i in range(len(branch) // self.cfg.page_size)],
        )
        cache._apply_cache_actions(result.cache_actions)
        cache.cache_controller.mem_pool_host.free(host[: result.prefix_len])
        head = node_parent(cache, leaf_a)
        self.assertNotEqual(head, cache.root_node_handle())
        self.assertEqual(cache.tree_core.host_probation_of(head), tag)
        self.assertEqual(cache.tree_core.host_probation_of(leaf_a), tag)
        self.assertEqual(cache.tree_core.host_probation_of(result.inserted_host_node), 0)
        cache.sanity_check()

    def test_obs_summary_fields(self):
        storage_dir = self._make_storage_dir()
        (seq_a,) = self._produce(storage_dir, [1])
        cache, _, _ = self._consumer(storage_dir, probation=True, obs=True)
        obs = co.get_cache_observer()
        self._host_only(cache, 5000)
        self._prefetch(cache, seq_a, "a")
        leaf_a = self._leaf_of(cache, seq_a)
        lock = cache.inc_host_lock_ref(leaf_a).to_dec_params()
        rec = obs._host_summary()
        cache.dec_host_lock_ref(leaf_a, lock)
        self.assertIn("staging", rec)
        self.assertIsNotNone(rec["staging"]["all"]["max"])
        # The prefetch staged its span once.
        self.assertEqual(rec["staging"]["all"]["max"], len(seq_a))
        locks = rec["host_lock"]
        for reason in ("pf_anchor", "backup", "load_back"):
            self.assertEqual(set(locks[reason]), {"n", "tok", "host_only"})
        self.assertEqual(locks["staging"], 0)
        self.assertEqual(locks["pf_anchor"]["n"], 0)
        cache.evict_host(len(seq_a))
        self.assertEqual(obs.counters["host_evict_probation_tokens"], len(seq_a))
        self.assertEqual(obs.counters["host_evict_normal_tokens"], 0)
        self.assertEqual(obs.counters.get("obs_errors", 0), 0)

    def test_obs_host_lock_reasons_count_prefetch_anchor_and_backup(self):
        storage_dir = self._make_storage_dir()
        (seq_a,) = self._produce(storage_dir, [1])
        cache, alloc, rtp = self._consumer(storage_dir, probation=False, obs=True)
        seq_b, node_b = self._host_only(cache, 5000)
        # An L3 write in flight holds a host lock on its node.
        cache.ongoing_backup[987654] = (
            node_b,
            cache.inc_host_lock_ref(node_b).to_dec_params(),
        )
        locks = cache._obs_host_locks()
        self.assertEqual(locks["backup"], {"n": 1, "tok": len(seq_b), "host_only": len(seq_b)})
        _, lock_params = cache.ongoing_backup.pop(987654)
        cache.dec_host_lock_ref(node_b, lock_params)
        # A prefetch anchored below B holds B's path while it runs.
        req = CacheRequestHandle("anchored", 0)
        cache.prefetch_from_storage(req, node_b, array("q", seq_a), None, None)
        locks = cache._obs_host_locks()
        self.assertEqual(locks["pf_anchor"]["n"], 1)
        self.assertEqual(locks["pf_anchor"]["tok"], len(seq_b))
        self._run_prefetch_to_completion(cache, req)
        cache.drain_storage_control_queues()
        self.assertEqual(cache._obs_host_locks()["pf_anchor"]["n"], 0)
        cache.sanity_check()

    # ---- staging cap ----

    def test_staging_frac_sets_a_strict_cap(self):
        storage_dir = self._make_storage_dir()
        seen = {}
        orig = HiCacheController.attach_storage_backend

        def spy(cc, *args, **kwargs):
            out = orig(cc, *args, **kwargs)
            seen["limit"] = cc.prefetch_capacity_limit
            seen["size"] = cc.mem_pool_host.logical_size
            seen["strict"] = cc.staging_cap_strict
            return out

        HiCacheController.attach_storage_backend = spy
        self.addCleanup(setattr, HiCacheController, "attach_storage_backend", orig)
        self._consumer(storage_dir, probation=False, staging_frac=0.1)
        self.assertTrue(seen["strict"])
        self.assertEqual(seen["limit"], int(0.1 * seen["size"]))
        self._consumer(storage_dir, probation=False, staging_frac=0.9)
        self.assertEqual(seen["limit"], int(0.5 * seen["size"]))
        self._consumer(storage_dir, probation=False, staging_frac=0.0)
        self.assertFalse(seen["strict"])
        self.assertEqual(seen["limit"], int(0.5 * seen["size"]))

    def _start_three(self, cache, seqs, limit, name="s"):
        cc = cache.cache_controller
        cc.prefetch_capacity_limit = limit
        peak = 0
        reqs = []
        for i, seq in enumerate(seqs):
            req = CacheRequestHandle(f"{name}{i}", 0)
            cache.prefetch_from_storage(
                req, cache.root_node_handle(), array("q", seq), None, None
            )
            peak = max(peak, cc.prefetch_tokens_occupied)
            if req in cache.ongoing_prefetch:
                reqs.append(req)
        return reqs, peak

    def test_staging_cap_is_kept(self):
        storage_dir = self._make_storage_dir()
        seqs = self._produce(storage_dir, [1, 2000, 4000])
        span = len(seqs[0])
        limit = span + span // 2
        # Off: checked before the new span, so the reservation passes the cap.
        cache, _, _ = self._consumer(storage_dir, probation=False)
        reqs, peak = self._start_three(cache, seqs, limit)
        self.assertEqual(len(reqs), 2)
        self.assertGreater(peak, limit)
        for req in reqs:
            self._run_prefetch_to_completion(cache, req)
        # On: the new span counts; a lone prefetch larger than the cap starts.
        cache2, _, _ = self._consumer(storage_dir, probation=False, staging_frac=0.25)
        self.assertTrue(cache2.cache_controller.staging_cap_strict)
        reqs, peak = self._start_three(cache2, seqs, limit, name="t")
        self.assertEqual(len(reqs), 1)
        self.assertLessEqual(peak, limit)
        stats = cache2._prefetch_outcome_stats
        self.assertEqual(stats["declined_rate_limited"], 2, stats)
        for req in reqs:
            self._run_prefetch_to_completion(cache2, req)
        reqs, peak = self._start_three(cache2, seqs[:1], span // 2, name="u")
        self.assertEqual(len(reqs), 1)
        self.assertEqual(peak, span)
        for req in reqs:
            self._run_prefetch_to_completion(cache2, req)
        cache2.drain_storage_control_queues()
        self.assertEqual(cache2.cache_controller.prefetch_tokens_occupied, 0)
        cache2.sanity_check()


class TestProbationRust(_Suite, CustomTestCase):
    backend = "rust"


class TestProbationPython(_Suite, CustomTestCase):
    backend = "python"


if __name__ == "__main__":
    import unittest

    unittest.main()
