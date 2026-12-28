"""CPU-only tests for the Mamba state at a fork point (the fork-state backup,
SGLANG_MAMBA_KEEP_FORK_STATES) and the L3-loaded span guard
(SGLANG_HICACHE_GUARD_LOADED_SPAN).

The fork sequence follows a PD prefill worker at checkpoint level 2:

  D  (P + d)  first request through the shared prefix P: one state, at its end;
              the insert's write-through is still in flight.
  C  (P + c)  matches P's KV with no state on the path, so its extend tracks the
              branch depth |P| instead of its own end and publishes only key[:|P|]
              (`_select_finished_checkpoint`). Its match split D's leaf, so the
              fork node inherits D's pending write-through and the insert skips
              the incremental host backup of the new state.
  ack         D's write-through ack writes the fork node to L3 without a state.

HiCache is faked at the cache boundary: D->H copies return host indices at
once and acks are delivered by calling `_finish_write_through_ack`, as the
non-blocking `writing_check` loop does. The tree decisions run in the real
TreeCore (Python and, when the extension loads, Rust).
"""

import os
import sys
import types
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler, guard_loaded_span
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_observer import reset_cache_observer_for_test
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MAMBA = ComponentType.MAMBA
FULL = ComponentType.FULL
PAGE = 4
P = list(range(1, 9))  # shared prefix: 2 pages
D = P + list(range(100, 108))
C = P + list(range(200, 208))
C2 = P + list(range(300, 308))
D2 = D + list(range(400, 404))


_INSPECTOR_MODULE = (
    "sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector"
)


def _production_rust_module():
    """The fixture's Rust factory loads the inspection build of the extension,
    which the image does not ship; hand it the production adapter instead.
    These tests read the tree through production methods only."""
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.test.kits.unified_radix_cache.unified_tree_core_inspection_interface import (
        UnifiedTreeCoreInspectionInterface,
    )

    class ProductionRustCore(RustUnifiedTreeCore, UnifiedTreeCoreInspectionInterface):
        pass

    ProductionRustCore.__abstractmethods__ = frozenset()
    module = types.ModuleType(_INSPECTOR_MODULE)
    module.RustUnifiedTreeCoreInspector = ProductionRustCore
    return module


def _build(backend, cap=None):
    cfg = CacheConfig(
        page_size=PAGE,
        components=(FULL, MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=256,
        max_context_len=64,
        mamba_cache_size=16,
        max_num_reqs=16,
        hybrid_cache_checkpoints_level=2,
    )
    real_server_args = fixtures.ServerArgs

    def server_args(**kwargs):
        if cap is not None:
            kwargs["mamba_max_states_per_path"] = cap
        return real_server_args(**kwargs)

    with (
        patch.object(fixtures, "get_device", return_value="cpu"),
        patch.object(fixtures, "ServerArgs", server_args),
        patch.dict(sys.modules, {_INSPECTOR_MODULE: _production_rust_module()}),
    ):
        cache, allocator, pool = fixtures.build_fixture(
            cfg, mamba_cache_chunk_size=PAGE, tree_core_backend=backend
        )
    _fake_hicache(cache)
    return cache, allocator, pool


def _fake_hicache(cache):
    """Write-through HiCache with an L3 backend, faked at the controller."""
    cache.tree_core.set_hicache_enabled()
    cache.cache_controller = SimpleNamespace(
        write_policy="write_through", start_writing=lambda: None
    )
    cache.write_through_threshold = 1
    cache.enable_storage = True
    next_host = iter(range(10_000, 1_000_000))

    def execute_kv_backup(
        node_id, device_value, comp_xfers, sidecar_xfers, **batch_kwargs
    ):
        for transfers in comp_xfers.values():
            for transfer in transfers:
                n = transfer.device_indices.numel()
                transfer.host_indices = torch.tensor(
                    [next(next_host) for _ in range(n)], dtype=torch.int64
                )
        return torch.tensor(
            [next(next_host) for _ in range(len(device_value))], dtype=torch.int64
        )

    cache._execute_kv_backup = execute_kv_backup
    # (node, the L3 write carries a Mamba state) per storage write.
    cache.l3_writes = []

    def write_backup_storage(node_id):
        spec = cache.tree_core.build_storage_backup_spec(node_id, False)
        if spec is not None:
            cache.l3_writes.append((node_id, MAMBA in spec.comp_xfers))

    cache.write_backup_storage = write_backup_storage


def _ack_all(cache):
    """Deliver every pending write-through ack, as `writing_check` does."""
    while cache.ongoing_write_through:
        ack_id = next(iter(cache.ongoing_write_through))
        cache._finish_write_through_ack(ack_id, back_up_late_states=True)


_RID = iter(range(1_000_000))


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def _finish(cache, allocator, pool, prompt, tracked_len):
    """A PD prefill request whose extend tracked a state at `tracked_len`,
    cached at finish (`checkpoint_into_tree`)."""
    req = Req(
        rid=f"r{next(_RID)}",
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = len(prompt)
    req.kv.kv_allocated_len = len(prompt)
    req.kv.cache_protected_len = 0
    req.kv.mamba_last_track_seqlen = tracked_len
    pool.write(
        (req.kv.req_pool_idx, slice(0, len(prompt))), allocator.alloc(len(prompt))
    )
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = len(prompt)
    match = _match(cache, prompt)
    req.mamba_branching_seqlen = match.mamba_branching_seqlen
    if req.mamba_branching_seqlen == tracked_len:
        # The extend tracked the branch (`branch_checkpoint`).
        req.obs_branch_tracked = tracked_len
    req.finished_reason = FINISH_LENGTH(length=0)
    cache.checkpoint(req, up_to=len(prompt))
    cache.unlock(req.lock)
    cache.flush_pending_backups()  # the scheduler flushes after each batch
    req.lock = None
    return req


def _fork_node(cache, c_req):
    """The node C's insert put its branch state on; it ends at depth |P|."""
    match = _match(cache, P)
    assert match.full_kv_hit_length == len(P)
    assert match.last_visited_node_id == c_req.last_node
    return c_req.last_node


def _state(cache, node):
    """(GPU copy, DRAM copy) of the node's Mamba state, through production
    TreeCore methods only."""
    tree_core = cache.tree_core
    dev = tree_core.get_component_device_value(node, MAMBA) is not None
    if dev:
        # The backup spec carries a Mamba transfer only while there is no
        # host copy.
        host = MAMBA not in tree_core.build_backup_spec(node)[1]
    else:
        host = bool(tree_core.component_has_host_value_only(node, MAMBA))
    return dev, host


def _backends():
    """Python always; Rust when the extension resolves on this host (the
    fixture falls back to Python otherwise). With
    SGLANG_TEST_REQUIRE_RUST_TREE_CORE=1 (the CPU stage) a module that does
    not load fails the suite instead of dropping the Rust subtests."""
    cache, _, _ = _build("rust")
    if cache._tree_core_backend == "rust":
        return ["python", "rust"]
    if os.environ.get("SGLANG_TEST_REQUIRE_RUST_TREE_CORE") == "1":
        raise RuntimeError(
            "SGLANG_TEST_REQUIRE_RUST_TREE_CORE=1 but the Rust tree core module "
            "did not load; build it or unset the variable"
        )
    return ["python"]


BACKENDS = _backends()


class TestForkStateReproduction(CustomTestCase):
    """What happens today (the env is off)."""

    def test_first_request_leaves_no_state_at_the_shared_prefix(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                match = _match(cache, C)
                # KV for P is there, no state on the path: C recomputes P.
                self.assertEqual(match.full_kv_hit_length, len(P))
                self.assertEqual(match.device_prefix_len + match.host_hit_length, 0)
                self.assertEqual(match.mamba_branching_seqlen, len(P))

    def test_fork_state_taken_while_write_through_pending_has_no_host_copy(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                self.assertTrue(cache.ongoing_write_through)  # D's copy in flight
                c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                # C published only key[:|P|]: its last node is the fork node and
                # its own suffix is not in the tree.
                fork = _fork_node(cache, c)
                self.assertEqual(_match(cache, C).full_kv_hit_length, len(P))
                self.assertEqual(_state(cache, fork), (True, False))
                _ack_all(cache)
                # Still GPU-only, and its L3 write carries no state.
                self.assertEqual(_state(cache, fork), (True, False))
                self.assertIn((fork, False), cache.l3_writes)
                self.assertNotIn((fork, True), cache.l3_writes)

    def test_fork_state_taken_after_the_ack_is_backed_up(self):
        """Control: the same fork after D's ack gets the incremental backup."""
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                _ack_all(cache)
                c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                fork = _fork_node(cache, c)
                self.assertEqual(_state(cache, fork), (True, True))
                _ack_all(cache)
                self.assertIn((fork, True), cache.l3_writes)

    def test_path_cap_then_drops_the_only_copy(self):
        """cap 1: D's next turn evicts the single-child fork's GPU state; with
        no host copy the next fork C2 finds no state. cap -1 keeps the GPU copy,
        but it still never reaches DRAM or L3."""
        for backend in BACKENDS:
            for cap, kept in ((1, False), (-1, True)):
                with self.subTest(backend=backend, cap=cap):
                    cache, allocator, pool = _build(backend, cap=cap)
                    _finish(cache, allocator, pool, D, tracked_len=len(D))
                    c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                    _ack_all(cache)
                    _finish(cache, allocator, pool, D2, tracked_len=len(D2))
                    _ack_all(cache)
                    fork = _fork_node(cache, c)
                    self.assertEqual(_state(cache, fork), (kept, False))
                    match = _match(cache, C2)
                    reused = match.device_prefix_len + match.host_hit_length
                    self.assertEqual(reused, len(P) if kept else 0)
                    self.assertNotIn((fork, True), cache.l3_writes)


class TestKeepForkStates(CustomTestCase):
    """SGLANG_MAMBA_KEEP_FORK_STATES=1."""

    def test_ack_backs_up_the_late_fork_state_and_writes_it_to_l3(self):
        for backend in BACKENDS:
            with (
                self.subTest(backend=backend),
                envs.SGLANG_MAMBA_KEEP_FORK_STATES.override(True),
            ):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                fork = _fork_node(cache, c)
                self.assertEqual(_state(cache, fork), (True, False))
                ack_id = next(iter(cache.ongoing_write_through))
                cache._finish_write_through_ack(ack_id, back_up_late_states=True)
                # The ack issued the D->H copy of the state and held the
                # fork's L3 write for that copy's ack.
                self.assertEqual(_state(cache, fork), (True, True))
                self.assertIn(fork, cache.ongoing_write_through)
                self.assertNotIn(fork, [n for n, _ in cache.l3_writes])
                _ack_all(cache)
                self.assertIn((fork, True), cache.l3_writes)
                self.assertNotIn((fork, False), cache.l3_writes)
                cache.sanity_check()

    def test_kept_state_survives_the_path_cap(self):
        for backend in BACKENDS:
            with (
                self.subTest(backend=backend),
                envs.SGLANG_MAMBA_KEEP_FORK_STATES.override(True),
            ):
                cache, allocator, pool = _build(backend, cap=1)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                _ack_all(cache)
                _finish(cache, allocator, pool, D2, tracked_len=len(D2))
                _ack_all(cache)
                fork = _fork_node(cache, c)
                # The cap still drops the GPU copy; the host copy remains.
                self.assertEqual(_state(cache, fork), (False, True))
                match = _match(cache, C2)
                self.assertEqual(
                    match.device_prefix_len + match.host_hit_length, len(P)
                )

    def test_nothing_to_do_when_the_state_is_backed_up(self):
        for backend in BACKENDS:
            with (
                self.subTest(backend=backend),
                envs.SGLANG_MAMBA_KEEP_FORK_STATES.override(True),
            ):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                _ack_all(cache)
                writes = len(cache.l3_writes)
                c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                _ack_all(cache)
                fork = _fork_node(cache, c)
                # One L3 write for the fork, with its state (the ordinary path).
                self.assertEqual(cache.l3_writes[writes:], [(fork, True)])

    def test_blocking_ack_path_is_unchanged(self):
        """`writing_check(write_back=True)` finishes acks without the flag."""
        for backend in BACKENDS:
            with (
                self.subTest(backend=backend),
                envs.SGLANG_MAMBA_KEEP_FORK_STATES.override(True),
            ):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                c = _finish(cache, allocator, pool, C, tracked_len=len(P))
                while cache.ongoing_write_through:
                    cache._finish_write_through_ack(
                        next(iter(cache.ongoing_write_through))
                    )
                self.assertEqual(_state(cache, _fork_node(cache, c)), (True, False))


class TestForkObserver(CustomTestCase):
    def tearDown(self):
        reset_cache_observer_for_test(False)

    def test_fork_publish_records_a_state_without_host_copy(self):
        obs = reset_cache_observer_for_test(True)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                req = Req(
                    rid="c",
                    origin_input_text="",
                    origin_input_ids=array("q", C),
                    sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
                )
                match = _match(cache, C)
                obs.on_match(req, match, cache)
                self.assertEqual(
                    req.obs_fork, {"dev": False, "host": False, "at_branch": True}
                )
                obs.on_branch_track(req, len(P))
                # C's match split D's leaf at |P|: the anchor is the fork node.
                fork = match.last_visited_node_id
                obs.on_fork_publish(req, cache, fork, len(P))
                self.assertEqual(req.obs_fork_pub["depth"], len(P))
                self.assertEqual(
                    (req.obs_fork_pub["dev"], req.obs_fork_pub["host"]), (False, False)
                )
        self.assertGreaterEqual(obs.counters["fork_pub"], 1)

    def test_checkpoint_into_tree_calls_the_publish_hook(self):
        obs = reset_cache_observer_for_test(True)
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                before = obs.counters["fork_pub_without_host"]
                cache, allocator, pool = _build(backend)
                _finish(cache, allocator, pool, D, tracked_len=len(D))
                with patch.object(
                    obs, "on_fork_publish", wraps=obs.on_fork_publish
                ) as hook:
                    req = _finish(cache, allocator, pool, C, tracked_len=len(P))
                self.assertEqual(hook.call_count, 1)
                self.assertEqual(req.obs_fork_pub["dev"], True)
                self.assertEqual(req.obs_fork_pub["host"], False)
                self.assertEqual(obs.counters["fork_pub_without_host"], before + 1)

    def test_observer_off_records_nothing(self):
        obs = reset_cache_observer_for_test(False)
        req = SimpleNamespace()
        obs.on_branch_track(req, 8)
        obs.count("late_state_backup")
        self.assertFalse(hasattr(req, "obs_branch_tracked"))
        self.assertEqual(dict(obs.counters), {})


class TestGuardLoadedSpan(CustomTestCase):
    def tearDown(self):
        reset_cache_observer_for_test(False)

    def _req(self, last_match):
        return SimpleNamespace(
            storage_prefetch_last_match_len=last_match,
            storage_prefetch_guarded_end=None,
            storage_prefetch_retry_attempts=0,
            prefix_len=0,
            host_hit_length=0,
            cache_request_handle=None,
            rid="r",
        )

    def _scheduler(self):
        retried = []
        sched = SimpleNamespace(
            tree_cache=SimpleNamespace(buffer_pipeline=None),
            _retry_storage_prefetch=lambda req: retried.append(req),
        )
        return sched, retried

    def test_off_keeps_the_pre_l3_baseline_and_recomputes(self):
        req = self._req(last_match=100)
        guard_loaded_span(req, loaded_tokens=400, loaded_start=100)
        self.assertEqual(req.storage_prefetch_last_match_len, 100)
        # The loaded span [100, 500) was evicted: the live match is 100 again.
        req.prefix_len = 100
        sched, retried = self._scheduler()
        self.assertFalse(Scheduler._prefetch_after_device_hit_loss(sched, req))
        self.assertEqual(retried, [])

    def test_on_requeries_a_lost_loaded_span(self):
        obs = reset_cache_observer_for_test(True)
        with envs.SGLANG_HICACHE_GUARD_LOADED_SPAN.override(True):
            req = self._req(last_match=100)
            guard_loaded_span(req, loaded_tokens=400, loaded_start=100)
            self.assertEqual(req.storage_prefetch_last_match_len, 500)
            req.prefix_len = 100
            sched, retried = self._scheduler()
            self.assertTrue(Scheduler._prefetch_after_device_hit_loss(sched, req))
            self.assertEqual(retried, [req])
        self.assertEqual(obs.counters["loaded_span_requery"], 1)

    def test_on_admits_an_intact_loaded_span(self):
        with envs.SGLANG_HICACHE_GUARD_LOADED_SPAN.override(True):
            req = self._req(last_match=100)
            guard_loaded_span(req, loaded_tokens=400, loaded_start=100)
            req.prefix_len, req.host_hit_length = 100, 400
            sched, retried = self._scheduler()
            self.assertFalse(Scheduler._prefetch_after_device_hit_loss(sched, req))
            self.assertEqual(retried, [])

    def test_on_counts_a_loss_past_the_reissue_cap(self):
        obs = reset_cache_observer_for_test(True)
        with envs.SGLANG_HICACHE_GUARD_LOADED_SPAN.override(True):
            req = self._req(last_match=100)
            req.storage_prefetch_retry_attempts = 1 << 20
            guard_loaded_span(req, loaded_tokens=400, loaded_start=100)
            req.prefix_len = 100
            sched, retried = self._scheduler()
            self.assertFalse(Scheduler._prefetch_after_device_hit_loss(sched, req))
            self.assertEqual(req.storage_prefetch_last_match_len, 100)
        self.assertEqual(obs.counters["loaded_span_lost"], 1)

    def test_on_ignores_requests_without_a_load(self):
        with envs.SGLANG_HICACHE_GUARD_LOADED_SPAN.override(True):
            req = self._req(last_match=100)
            guard_loaded_span(req, loaded_tokens=0, loaded_start=0)
            self.assertEqual(req.storage_prefetch_last_match_len, 100)
            self.assertIsNone(req.storage_prefetch_guarded_end)


if __name__ == "__main__":
    unittest.main()
