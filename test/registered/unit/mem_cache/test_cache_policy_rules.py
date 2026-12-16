"""CPU-only tests for the cache placement policy's stage 2 (INF-1099): the
rules that change cache decisions.

- 2-0b: the decision config is identical on every rank or the server stops;
  the compact parameter form.
- S1 (state pins): pinned states survive the Mamba walks that free unpinned
  ones; an all-pinned pool still frees (lowest value first, counted); the
  path cap keeps pinned states and forks; a pinned GPU-only state gets a DRAM
  copy (pending while its node's write-through is in flight); hysteresis and
  budget; off (or nothing qualifying) gives identical tree dumps and
  eviction order.

HiCache is faked at the cache boundary as in test_mamba_fork_state_backup.py.
Both tree cores run every tree test: the Python mirror, and the production
Rust module when it loads.
"""

import json
import multiprocessing as mp
import os
import sys
import tempfile
import types
import unittest
from array import array
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.schedule_policy import PrefillAdder, _PrefillAdmission
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_observer import reset_cache_observer_for_test
from sglang.srt.mem_cache.cache_policy import (
    CachePolicyParams,
    agree_across_ranks,
    load_cache_policy_params,
    reset_cache_policy_for_test,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.cache_policy_stats import (
    PIN_STATE,
    RULE_COUNTER_FIELDS,
)
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

MAMBA = ComponentType.MAMBA
FULL = ComponentType.FULL
PAGE = 4
P = list(range(1, 9))  # shared prefix: 2 pages
A = P + list(range(100, 108))
D = P + list(range(100, 108))
C = P + list(range(200, 208))
D2 = D + list(range(400, 404))
PROBE = P + [77, 77, 77, 77]

_INSPECTOR_MODULE = "sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector"


def _production_rust_module():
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


def _build(backend, cap=None, hicache=True):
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

    saved = sys.modules.get(_INSPECTOR_MODULE)
    sys.modules[_INSPECTOR_MODULE] = _production_rust_module()
    try:
        with (
            patch.object(fixtures, "get_device", return_value="cpu"),
            patch.object(fixtures, "ServerArgs", server_args),
        ):
            cache, allocator, pool = fixtures.build_fixture(
                cfg, mamba_cache_chunk_size=PAGE, tree_core_backend=backend
            )
    finally:
        if saved is None:
            sys.modules.pop(_INSPECTOR_MODULE, None)
        else:
            sys.modules[_INSPECTOR_MODULE] = saved
    if hicache:
        _fake_hicache(cache)
    return cache, allocator, pool


def _fake_hicache(cache):
    """Write-through HiCache with an L3 backend, faked at the controller."""
    cache.tree_core.set_hicache_enabled()
    cache.cache_controller = SimpleNamespace(write_policy="write_through")
    cache.write_through_threshold = 1
    cache.enable_storage = True
    next_host = iter(range(10_000, 1_000_000))

    def execute_kv_backup(node_id, device_value, comp_xfers, sidecar_xfers):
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
    cache.write_backup_storage = lambda node_id: None


def _ack_all(cache):
    while cache.ongoing_write_through:
        ack_id = next(iter(cache.ongoing_write_through))
        cache._finish_write_through_ack(ack_id, back_up_late_states=True)


def _backends():
    cache, _, _ = _build("rust")
    return ["python", "rust"] if cache._tree_core_backend == "rust" else ["python"]


BACKENDS = _backends()
_RID = iter(range(1_000_000))


def _match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def _intake(rt, ts):
    rt.on_intake(SimpleNamespace(cache_ts=ts))


def _new_req(prompt):
    return Req(
        rid=f"r{next(_RID)}",
        origin_input_text="",
        origin_input_ids=array("q", prompt),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )


def _admit(cache, rt, prompt):
    """Match (a probe), then commit the admission through the real adder."""
    req = _new_req(prompt)
    match = _match(cache, prompt)
    rt.on_match(req, match)
    req.last_node = match.last_device_node
    req.prefix_len = 0
    adder = MagicMock()
    adder.tree_cache = cache
    adder.can_run_list = []
    PrefillAdder._commit_prefill_admission(
        adder,
        req,
        _PrefillAdmission(
            prefix_len=0, extend_len=len(prompt), max_new_tokens=1,
            is_chunked=False, replay_len=0,
        ),
        0,
    )
    cache.unlock(req.lock)
    req.lock = None
    return req


def _finish(cache, allocator, pool, prompt, tracked_len=None):
    """A PD prefill request whose extend tracked a state at `tracked_len`
    (default: its end), cached at finish (`checkpoint_into_tree`)."""
    tracked_len = len(prompt) if tracked_len is None else tracked_len
    req = _new_req(prompt)
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = len(prompt)
    req.kv.kv_allocated_len = len(prompt)
    req.kv.cache_protected_len = 0
    req.kv.mamba_last_track_seqlen = tracked_len
    pool.write((req.kv.req_pool_idx, slice(0, len(prompt))), allocator.alloc(len(prompt)))
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = len(prompt)
    req.mamba_branching_seqlen = _match(cache, prompt).mamba_branching_seqlen
    req.finished_reason = FINISH_LENGTH(length=0)
    cache.checkpoint(req, up_to=len(prompt))
    cache.unlock(req.lock)
    req.lock = None
    return req


def _state(cache, node):
    """(GPU copy, DRAM copy) of the node's Mamba state."""
    tree_core = cache.tree_core
    dev = tree_core.get_component_device_value(node, MAMBA) is not None
    if dev:
        host = MAMBA not in tree_core.build_backup_spec(node)[1]
    else:
        host = bool(tree_core.component_has_host_value_only(node, MAMBA))
    return dev, host


def _pinned(cache, node):
    return bool(cache.tree_core.policy_pin_flags(node) & PIN_STATE)


def _counters(cache):
    return dict(zip(RULE_COUNTER_FIELDS, cache.tree_core.policy_rule_counters()))


def _rt(state_pin=True, **params):
    base = {"half_life_s": 600.0, "y_on": 2.0, "y_off": 1.0, "x_s": 900.0}
    base.update(params)
    return reset_cache_policy_for_test(
        True, raw_params=json.dumps(base), state_pin=state_pin
    )


def _agree_worker(rank, rendezvous, raw_by_rank, out):
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    try:
        rt = reset_cache_policy_for_test(True, raw_params=raw_by_rank[rank])
        try:
            agree_across_ranks(rt.decision_digest(), torch.distributed.group.WORLD)
            out.put((rank, "ok"))
        except RuntimeError as e:
            out.put((rank, "mismatch" if "differs across ranks" in str(e) else repr(e)))
    finally:
        torch.distributed.destroy_process_group()


def _run_two_ranks(raw_by_rank):
    ctx = mp.get_context("spawn")
    out = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        procs = [
            ctx.Process(
                target=_agree_worker,
                args=(rank, os.path.join(tmp, "rdv"), raw_by_rank, out),
            )
            for rank in range(2)
        ]
        for p in procs:
            p.start()
        results = dict(out.get(timeout=120) for _ in procs)
        for p in procs:
            p.join(timeout=60)
    return results


class TestParamsAgreement(CustomTestCase):
    def test_same_config_passes_and_different_config_stops_every_rank(self):
        self.assertEqual(
            _run_two_ranks(["y_on:3", "y_on:3"]), {0: "ok", 1: "ok"}
        )
        self.assertEqual(
            _run_two_ranks(["y_on:3", "y_on:4"]), {0: "mismatch", 1: "mismatch"}
        )

    def test_no_group_or_one_rank_skips_the_check(self):
        agree_across_ranks("0" * 64, None)

    def test_compact_form_matches_json(self):
        compact = load_cache_policy_params("y_on:3.5,f_on:3,state_pin_slots:64")
        as_json = load_cache_policy_params(
            '{"y_on": 3.5, "f_on": 3, "state_pin_slots": 64}'
        )
        self.assertEqual(compact, as_json)
        self.assertEqual(compact.digest(), as_json.digest())
        # The compact form fits a launcher's env value pattern.
        self.assertRegex("y_on:3.5,f_on:3,state_pin_slots:64", r"^[A-Za-z0-9._,:-]{0,64}$")
        with self.assertRaises(ValueError):
            load_cache_policy_params("y_on")
        with self.assertRaises(ValueError):
            load_cache_policy_params("nope:1")
        self.assertEqual(load_cache_policy_params(" "), CachePolicyParams())

    def test_digest_covers_the_params(self):
        a = reset_cache_policy_for_test(True, raw_params="y_on:3").decision_digest()
        b = reset_cache_policy_for_test(True, raw_params="y_on:3").decision_digest()
        c = reset_cache_policy_for_test(True, raw_params="y_on:5").decision_digest()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class TestStatePins(CustomTestCase):
    """S1 on both tree cores."""

    def _two_states(self, backend, slots):
        """States at P (internal) and A (leaf); P is the hotter one; the
        Mamba LRU head is P."""
        rt = _rt(state_pin_slots=slots)
        cache, allocator, pool = _build(backend)
        self.assertTrue(rt.attach(cache))
        _intake(rt, 10.0)
        p = _finish(cache, allocator, pool, P).last_node
        a = _finish(cache, allocator, pool, A).last_node
        _ack_all(cache)
        for _ in range(3):
            _admit(cache, rt, PROBE)
        for _ in range(2):
            _admit(cache, rt, A + [5, 5, 5, 5])
        rt.tick(cache)
        return rt, cache, p, a

    def test_a_pinned_state_survives_the_walk_that_frees_an_unpinned_one(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                # Control: S1 off, the LRU head (P's internal state) goes.
                rt, cache, p, a = self._two_states(backend, slots=1)
                cache.tree_core.set_policy_rules(
                    False, False, 900.0, 2.0, 1.0, 2, 2, 1, 1e12
                )
                cache.evict(EvictParams(mamba_num=1))
                self.assertEqual((_state(cache, p)[0], _state(cache, a)[0]), (False, True))
                # S1 on: P (value 5 x span 8) is pinned, A (2 x 8) is not.
                rt, cache, p, a = self._two_states(backend, slots=1)
                self.assertTrue(_pinned(cache, p))
                self.assertFalse(_pinned(cache, a))
                self.assertEqual(rt.last_pins[:4], (2, 1, 1, 0))
                cache.evict(EvictParams(mamba_num=1))
                self.assertEqual((_state(cache, p)[0], _state(cache, a)[0]), (True, False))
                c = _counters(cache)
                self.assertEqual(c["pin_forced_evictions"], 0)
                self.assertEqual(c["pin_evicted_device"], 0)
                out[backend] = c

    def test_an_all_pinned_pool_still_frees_lowest_value_first(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, p, a = self._two_states(backend, slots=2)
                self.assertTrue(_pinned(cache, p) and _pinned(cache, a))
                cache.evict(EvictParams(mamba_num=1))
                # No assert, no deadlock: A (the lower value) went.
                self.assertEqual((_state(cache, p)[0], _state(cache, a)[0]), (True, False))
                c = _counters(cache)
                self.assertEqual(c["pin_forced_evictions"], 1)
                self.assertEqual(c["pin_evicted_device"], 1)
                # Again: now P goes too.
                cache.evict(EvictParams(mamba_num=1))
                self.assertFalse(_state(cache, p)[0])
                out[backend] = _counters(cache)
        if len(out) == 2:
            self.assertEqual(out["python"], out["rust"])

    def test_a_pinned_gpu_only_state_gets_a_dram_copy(self):
        """The N1 sequence: C's fork state lands on a node whose write-through
        is in flight, so it has no DRAM copy. Pinned, it is pending until the
        ack, then the next recompute backs it up (without the N1 env)."""
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = _rt(f_on=2, f_off=2, y_on=1e9, y_off=1e9)
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 10.0)
                _finish(cache, allocator, pool, D)
                self.assertTrue(cache.ongoing_write_through)
                fork = _finish(cache, allocator, pool, C, tracked_len=len(P)).last_node
                self.assertEqual(_state(cache, fork), (True, False))
                # Two distinct continuations at the fork: pinned by fan-out.
                _admit(cache, rt, P + [7, 7, 7, 7])
                _admit(cache, rt, P + [8, 8, 8, 8])
                rt.tick(cache)
                self.assertTrue(_pinned(cache, fork))
                self.assertEqual(rt.counters["pin_host_pending"], 1)
                self.assertEqual(rt.counters["pin_host_backups"], 0)
                self.assertEqual(_state(cache, fork), (True, False))
                _ack_all(cache)
                self.assertEqual(_state(cache, fork), (True, False))
                _intake(rt, 20.0)  # past pin_period_s
                rt.tick(cache)
                self.assertEqual(rt.counters["pin_host_backups"], 1)
                self.assertEqual(_state(cache, fork), (True, True))
                self.assertEqual(rt.counters["pin_without_host"], 0)
                # Within the period nothing runs again.
                rt.tick(cache)
                self.assertEqual(_counters(cache)["pin_recomputes"], 2)

    def test_without_a_host_pool_the_failure_is_counted(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = _rt(f_on=2, f_off=2, y_on=1e9, y_off=1e9)
                cache, allocator, pool = _build(backend, hicache=False)
                rt.attach(cache)
                _intake(rt, 10.0)
                _finish(cache, allocator, pool, D)
                fork = _finish(cache, allocator, pool, C, tracked_len=len(P)).last_node
                _admit(cache, rt, P + [7, 7, 7, 7])
                _admit(cache, rt, P + [8, 8, 8, 8])
                rt.tick(cache)
                self.assertTrue(_pinned(cache, fork))
                self.assertEqual(rt.counters["pin_without_host"], 1)
                self.assertEqual(rt.rules_block()["pins"]["without_host_now"], 1)

    def test_the_path_cap_keeps_a_pinned_fork_state(self):
        """N1's cap test: cap 1 drops the single-child fork's GPU state when
        D's next turn inserts. S1 keeps it (a fork, and pinned)."""
        for backend in BACKENDS:
            for state_pin, kept in ((False, False), (True, True)):
                with self.subTest(backend=backend, state_pin=state_pin):
                    rt = _rt(state_pin=state_pin, f_on=2, f_off=2, y_on=1e9, y_off=1e9)
                    cache, allocator, pool = _build(backend, cap=1)
                    rt.attach(cache)
                    _intake(rt, 10.0)
                    _finish(cache, allocator, pool, D)
                    fork = _finish(cache, allocator, pool, C, tracked_len=len(P)).last_node
                    _ack_all(cache)
                    _admit(cache, rt, P + [7, 7, 7, 7])
                    _admit(cache, rt, P + [8, 8, 8, 8])
                    rt.tick(cache)
                    # The pinned state's DRAM copy holds a write-through lock
                    # until its ack, which alone would keep it from the cap.
                    _ack_all(cache)
                    _finish(cache, allocator, pool, D2)
                    _ack_all(cache)
                    self.assertEqual(_state(cache, fork)[0], kept)
                    if state_pin:
                        self.assertGreaterEqual(_counters(cache)["cap_exempt_skips"], 1)

    def test_hysteresis_and_budget_match_across_cores(self):
        out = {}
        for backend in BACKENDS:
            rt = _rt(state_pin_slots=1, half_life_s=10.0)
            cache, allocator, pool = _build(backend)
            rt.attach(cache)
            _intake(rt, 1.0)
            p = _finish(cache, allocator, pool, P).last_node
            a = _finish(cache, allocator, pool, A).last_node
            trace = []
            for _ in range(3):
                _admit(cache, rt, A + [5, 5, 5, 5])
            rt.tick(cache)  # P and A tie at 3 x 8: node id picks P
            trace.append((_pinned(cache, p), _pinned(cache, a), rt.last_pins))
            _intake(rt, 16.0)  # 1.06: P stays at y_off 1, A cannot join
            rt.tick(cache)
            trace.append((_pinned(cache, p), _pinned(cache, a), rt.last_pins))
            _intake(rt, 31.0)  # 0.375: unpinned
            rt.tick(cache)
            trace.append((_pinned(cache, p), _pinned(cache, a), rt.last_pins))
            out[backend] = trace
            self.assertEqual(
                trace,
                [
                    (True, False, (2, 1, 1, 0, 0)),
                    (True, False, (1, 1, 0, 0, 0)),
                    (False, False, (0, 0, 0, 1, 0)),
                ],
            )
        if len(out) == 2:
            self.assertEqual(out["python"], out["rust"])


def _pin_script(backend, mode):
    """A fixed sequence with states, forks, admissions, recomputations and
    eviction pressure; returns a dump of every cache decision."""
    reset_cache_observer_for_test(False)
    if mode == "off":
        rt = reset_cache_policy_for_test(False)
    elif mode == "stats":
        rt = reset_cache_policy_for_test(True)
    else:  # S1 on, but nothing can qualify
        rt = _rt(y_on=1e9, y_off=1e9, f_on=65535, f_off=65535)
    cache, allocator, pool = _build(backend, cap=1)
    rt.attach(cache)
    _intake(rt, 10.0)
    _finish(cache, allocator, pool, D)
    _finish(cache, allocator, pool, C, tracked_len=len(P))
    _ack_all(cache)
    for prompt in (P + [7, 7, 7, 7], P + [8, 8, 8, 8], D + [1, 1, 1, 1]):
        _admit(cache, rt, prompt)
    rt.tick(cache)
    _finish(cache, allocator, pool, D2)
    _ack_all(cache)
    probes = [D, C, D2, P, PROBE]
    dump = []

    def matches():
        return [
            (m.device_prefix_len, m.host_hit_length, m.full_kv_hit_length, m.mamba_branching_seqlen)
            for m in (_match(cache, k) for k in probes)
        ]

    dump.append(matches())
    for _ in range(3):
        cache.evict(EvictParams(mamba_num=1))
        dump.append(matches())
    while cache.full_evictable_size() > 0:
        cache.evict(EvictParams(num_tokens=PAGE))
        dump.append((cache.full_evictable_size(), matches()))
    return dump


class TestOffIsIdentical(CustomTestCase):
    def test_off_stats_only_and_unqualified_pins_give_one_dump(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                off = _pin_script(backend, "off")
                self.assertEqual(off, _pin_script(backend, "stats"))
                self.assertEqual(off, _pin_script(backend, "pin-nothing"))


if __name__ == "__main__":
    unittest.main()
