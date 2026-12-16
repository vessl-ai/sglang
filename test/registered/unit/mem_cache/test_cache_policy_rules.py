"""CPU-only tests for the cache placement policy's stage 2 (INF-1099): the
rules that change cache decisions.

- 2-0b: the decision config is identical on every rank or the server stops;
  the compact parameter form.
- S2 (kinds c, m, h) and S4: positions from role tokens and the interval;
  a non-final checkpoint at a position is published (and leases its slot)
  while the final insert still publishes the prompt end; the adder cuts a
  final extend at a branch point (c) or a position once per pass and refuses
  a second chunked request; the S4 budget; extra states stay out of L3
  unless asked.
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
from sglang.srt.managers.schedule_policy import (
    AddReqResult,
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_observer import reset_cache_observer_for_test
from sglang.srt.mem_cache.cache_policy import (
    CachePolicyParams,
    agree_across_ranks,
    load_cache_policy_params,
    reset_cache_policy_for_test,
    structural_boundaries,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.cache_policy_stats import (
    CLASS_POLICY_BOUNDARY,
    PIN_BOUNDARY,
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


SYS, USER, ASSIST, OBS = 9001, 9002, 9003, 9004
ROLES = (USER, OBS)


class TestBoundaryPositions(CustomTestCase):
    def test_role_token_and_mid_positions_on_a_glm_shaped_prompt(self):
        # [gMASK] <sop> <|system|> tools... <|user|> msg <|assistant|> ... <|observation|> ...
        prompt = [1, 2, SYS] + [5] * 40 + [USER] + [6] * 20 + [ASSIST] + [7] * 9 + [OBS] + [8] * 30 + [ASSIST]
        first_user = prompt.index(USER)  # 43 -> 32
        last_obs = len(prompt) - 32  # the <|observation|> -> 64
        self.assertEqual(prompt[last_obs], OBS)
        self.assertEqual(structural_boundaries(prompt, ROLES, 16, {"h"}), ((32, "h"),))
        self.assertEqual(first_user // 16 * 16, 32)
        self.assertEqual(
            structural_boundaries(prompt, ROLES, 16, {"h", "m"}),
            ((32, "h"), (last_obs // 16 * 16, "m")),
        )
        # S4: every multiple of the interval (floored onto the grid); a
        # position named twice keeps h, then m.
        self.assertEqual(
            structural_boundaries(prompt, ROLES, 16, {"h", "m"}, mid_interval=32),
            ((32, "h"), (64, "m"), (96, "s")),
        )
        self.assertEqual(
            structural_boundaries(prompt, (), 16, (), mid_interval=40),
            ((32, "s"), (64, "s"), (96, "s")),
        )
        # array('q') prompts (the scheduler's) give the same.
        self.assertEqual(
            structural_boundaries(array("q", prompt), ROLES, 16, {"h", "m"}),
            structural_boundaries(prompt, ROLES, 16, {"h", "m"}),
        )
        # No user token, or one inside the first grid unit: nothing.
        self.assertEqual(structural_boundaries([1, 2, SYS] + [5] * 40, ROLES, 16, {"h", "m"}), ())
        self.assertEqual(structural_boundaries([1, USER] + [5] * 40, ROLES, 16, {"h"}), ())
        self.assertEqual(structural_boundaries([], ROLES, 16, {"h"}), ())

    def test_kinds_parse_strictly(self):
        from sglang.srt.mem_cache.cache_policy import parse_boundary_kinds

        self.assertEqual(parse_boundary_kinds("c,m,h"), frozenset("cmh"))
        self.assertEqual(parse_boundary_kinds(""), frozenset())
        self.assertRegex("c,m,h,p", r"^[A-Za-z0-9._,:-]{0,64}$")
        with self.assertRaises(ValueError):
            parse_boundary_kinds("c,x")

    def _rt(self, kinds="h", **kw):
        rt = reset_cache_policy_for_test(True, boundary_kinds=frozenset(kinds), role_tokens=ROLES, **kw)
        rt.enabled = True
        rt.s2_grid = 16
        return rt

    def test_a_non_final_extend_tracks_its_deepest_position_on_the_chunk_grid(self):
        rt = self._rt("hm")
        req = SimpleNamespace(rid="x", policy_bounds=((32, "h"), (96, "m")))
        self.assertEqual(rt.boundary_in_extend(req, 0, 200, 16), 96)
        self.assertEqual(rt.boundary_in_extend(req, 0, 90, 16), 32)
        self.assertIsNone(rt.boundary_in_extend(req, 32, 96, 16))  # not inside
        self.assertIsNone(rt.boundary_in_extend(req, 41, 90, 16))  # off the chunk grid
        self.assertTrue(rt.is_boundary(req, 96))
        self.assertFalse(rt.is_boundary(req, 64))
        self.assertEqual(rt.counters["s2_tracked_m"], 1)
        rt.boundary_states = False
        self.assertIsNone(rt.boundary_in_extend(SimpleNamespace(rid="y", policy_bounds=((32, "h"),)), 0, 200, 16))
        self.assertFalse(rt.is_boundary(SimpleNamespace(rid="z", policy_bounds=((32, "h"),)), 32))

    def test_kind_c_cuts_at_the_branch_point_first(self):
        rt = self._rt("ch")
        req = SimpleNamespace(rid="x", policy_bounds=((64, "h"),), mamba_branching_seqlen=48)
        self.assertEqual(rt.truncate_extend(req, 16, 200, (None,), False), 32)
        self.assertEqual(req.policy_cut_kind, "c")
        rt.on_truncated(req)
        self.assertEqual(rt.counters["s2_truncations_c"], 1)
        # The next extend starts at the branch point: h is next.
        self.assertEqual(rt.truncate_extend(req, 48, 200, (None,), False), 16)
        self.assertEqual(req.policy_cut_kind, "h")
        # Without kind c the branch point is not a cut.
        rt2 = self._rt("h")
        req2 = SimpleNamespace(rid="y", policy_bounds=(), mamba_branching_seqlen=48)
        self.assertIsNone(rt2.truncate_extend(req2, 16, 200, (None,), False))

    def test_s4_positions_follow_the_state_budget(self):
        rt = self._rt("", mid_states=True,
                      raw_params=json.dumps({"s4_interval": 32, "s4_states_per_s": 0.5, "s4_burst": 1}))
        rt.clock = 10.0  # white box: no tree core behind this runtime
        req = SimpleNamespace(rid="x", policy_bounds=((32, "s"), (64, "s")))
        self.assertEqual(rt.boundary_in_extend(req, 0, 100, 16), 64)
        # Publishing spends the one token of the bucket ...
        rt._mark_boundary = lambda node_id: True
        rt.on_checkpoint_insert(req, None, 7, 64, existed=False)
        self.assertEqual(rt.counters["s2_published_s"], 1)
        other = SimpleNamespace(rid="y", policy_bounds=((32, "s"),))
        self.assertIsNone(rt.boundary_in_extend(other, 0, 100, 16))
        self.assertFalse(rt.is_boundary(other, 32))
        self.assertGreaterEqual(rt.counters["s4_skipped_budget"], 1)
        # ... a position already picked stays a boundary; 2 s refill one.
        self.assertTrue(rt.is_boundary(req, 64))
        rt.clock = 12.0
        self.assertEqual(rt.boundary_in_extend(other, 0, 100, 16), 32)


def _unfinished_checkpoint(
    cache, allocator, pool, prompt, computed, tracked, branch=None, before=None
):
    """A running PD prefill request whose extend covered prompt[:computed] and
    tracked a state at `tracked`, checkpointed into the tree (a non-final
    chunk); returns it for the final insert."""
    req = _new_req(prompt)
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = computed
    req.kv.kv_allocated_len = computed
    req.kv.cache_protected_len = 0
    req.kv.mamba_last_track_seqlen = tracked
    pool.write((req.kv.req_pool_idx, slice(0, computed)), allocator.alloc(computed))
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = computed
    req.mamba_branching_seqlen = branch
    if before is not None:
        before(req)
    # What the adder leases for this checkpoint, priced before it runs.
    req.test_lease = cache.components[MAMBA].checkpoint_takes_state_slot(req)
    cache.checkpoint(req, up_to=computed)
    return req


def _finish_running(cache, allocator, pool, req):
    prompt = list(req.origin_input_ids)
    n = len(prompt)
    start = req.kv.kv_allocated_len
    pool.write((req.kv.req_pool_idx, slice(start, n)), allocator.alloc(n - start))
    req.kv.kv_committed_len = n
    req.kv.kv_allocated_len = n
    req.kv.mamba_last_track_seqlen = n
    req.extend_end = n
    req.finished_reason = FINISH_LENGTH(length=0)
    cache.checkpoint(req, up_to=n)
    cache.unlock(req.lock)
    req.lock = None
    return req


# A 32-token prompt whose user token sits at index 13: boundary 12 on the
# 4-token grid of the fixture.
S2_PROMPT = [1, 2, SYS] + list(range(500, 510)) + [USER] + list(range(600, 618))
S2_OTHER = S2_PROMPT[:13] + [USER] + list(range(700, 718))


class TestBoundaryStates(CustomTestCase):
    def _run(self, backend, kinds, mid=False, tracked=12, extra_l3=False):
        rt = reset_cache_policy_for_test(
            True,
            boundary_kinds=frozenset(kinds),
            role_tokens=ROLES,
            mid_states=mid,
            extra_states_l3=extra_l3,
            raw_params=json.dumps({"s4_interval": 8}),
        )
        cache, allocator, pool = _build(backend)
        self.assertTrue(rt.attach(cache))
        _intake(rt, 1.0)
        req = _unfinished_checkpoint(cache, allocator, pool, S2_PROMPT, computed=24, tracked=tracked)
        lease = req.test_lease
        mid_node = req.last_node
        _finish_running(cache, allocator, pool, req)
        other = _match(cache, S2_OTHER)
        full = _match(cache, S2_PROMPT)
        return rt, cache, mid_node, lease, other, full

    def test_a_non_final_checkpoint_at_a_boundary_is_published(self):
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, lease, other, full = self._run(backend, "h")
                self.assertTrue(lease, "the boundary checkpoint leases its slot")
                self.assertEqual(rt.counters["s2_published_h"], 1)
                flags = cache.tree_core.policy_pin_flags(mid)
                self.assertTrue(flags & PIN_BOUNDARY)
                self.assertEqual(cache.tree_core.policy_stats_of(mid)[7], CLASS_POLICY_BOUNDARY)
                # A second session with the same system part restores the
                # boundary state instead of recomputing it.
                self.assertEqual(other.device_prefix_len + other.host_hit_length, 12)
                # The final insert still published the prompt end.
                self.assertEqual(full.device_prefix_len + full.host_hit_length, 32)
                # The extra state stays out of L3 by default (KV still goes).
                self.assertTrue(rt.skip_l3_state(cache.tree_core, mid))
                self.assertFalse(rt.skip_l3_state(cache.tree_core, full.last_device_node))
                out[backend] = (other.full_kv_hit_length, full.full_kv_hit_length, rt.counters["s2_published_h"])
        if len(out) == 2:
            self.assertEqual(out["python"], out["rust"])

    def _l3_pools(self, cache, node_id):
        """The pools `write_backup_storage` sends for ``node_id`` to a fake
        storage controller."""
        sent = []

        class _Controller:
            def write_storage(self, host, token_ids, hashes, prefix_keys, extra_pools=None):
                sent.append(sorted(str(getattr(x.name, "value", x.name)) for x in (extra_pools or [])))
                return len(sent)

        _ack_all(cache)
        cache.enable_storage = True
        cache.cache_controller = _Controller()
        cache.hicache_storage_pass_prefix_keys = False
        # The fixture stubs the instance's L3 write; call the real one.
        type(cache).write_backup_storage(cache, node_id)
        for op in list(cache.ongoing_backup):
            nid, lock = cache.ongoing_backup.pop(op)
            cache.dec_host_lock_ref(nid, lock)
        self.assertEqual(len(sent), 1)
        return sent[0]

    def test_extra_states_stay_out_of_l3_unless_asked(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, _, _, full = self._run(backend, "h")
                self.assertNotIn("mamba", self._l3_pools(cache, mid))
                self.assertEqual(rt.counters["l3_state_skipped"], 1)
                rt, cache, mid, _, _, _ = self._run(backend, "h", extra_l3=True)
                self.assertFalse(rt.skip_l3_state(cache.tree_core, mid))
                self.assertIn("mamba", self._l3_pools(cache, mid))

    def test_an_s4_chunk_end_is_published(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                # S4 every 8 tokens: the chunk tracked 16 (a mid position).
                rt, cache, mid, lease, _, full = self._run(backend, "", mid=True, tracked=16)
                self.assertTrue(lease)
                self.assertEqual(rt.counters["s2_published_s"], 1)
                self.assertTrue(cache.tree_core.policy_pin_flags(mid) & PIN_BOUNDARY)
                m = _match(cache, S2_PROMPT[:16] + [1, 1, 1, 1])
                self.assertEqual(m.device_prefix_len + m.host_hit_length, 16)

    def test_a_cut_at_the_branch_point_inserts_the_whole_prompt(self):
        """S2 c: C forks from D at P. Today its single extend tracks the
        branch and the insert stops there, so C's own KV is lost. Cut at the
        branch point, the first extend publishes the branch state and the
        second publishes C's prompt end with the whole prompt inserted."""
        out = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True, boundary_kinds=frozenset("c"))
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 1.0)
                _finish(cache, allocator, pool, D)
                _ack_all(cache)
                # Today's single extend: the insert is cut at the branch.
                today = _finish(cache, allocator, pool, C, tracked_len=len(P))
                self.assertEqual(_match(cache, C).full_kv_hit_length, len(P))
                # The cut: [0, |P|) then [|P|, |C|) for another fork C3.
                c3 = P + list(range(300, 308))
                # The adder's cut picked the branch point (`truncate_extend`).
                req = _unfinished_checkpoint(
                    cache, allocator, pool, c3, computed=len(P), tracked=len(P),
                    branch=len(P), before=lambda r: rt._pick(r, len(P), "c"),
                )
                self.assertTrue(req.test_lease)
                _finish_running(cache, allocator, pool, req)
                m = _match(cache, c3)
                self.assertEqual(m.full_kv_hit_length, len(c3))
                self.assertEqual(m.device_prefix_len + m.host_hit_length, len(c3))
                self.assertEqual(rt.counters["s2_skipped_exists_c"] + rt.counters["s2_published_c"], 1)
                out[backend] = (m.full_kv_hit_length, m.device_prefix_len, today.last_node is not None)
        if len(out) == 2:
            self.assertEqual(out["python"], out["rust"])

    def test_off_defers_the_checkpoint_as_before(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt, cache, mid, lease, other, full = self._run(backend, "")
                self.assertFalse(lease)
                self.assertEqual(other.device_prefix_len + other.host_hit_length, 0)
                self.assertEqual(other.full_kv_hit_length, 12)
                self.assertEqual(full.device_prefix_len + full.host_hit_length, 32)
                # The same KV either way: only the state at 12 differs.
                _, _, _, _, other_on, full_on = self._run(backend, "h")
                self.assertEqual(
                    (other.full_kv_hit_length, full.full_kv_hit_length),
                    (other_on.full_kv_hit_length, full_on.full_kv_hit_length),
                )


class TestBoundaryTruncation(CustomTestCase):
    """The adder's voluntary cut, on the mock cache of test_prefill_adder."""

    def setUp(self):
        from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.rt = reset_cache_policy_for_test(
            True, boundary_kinds=frozenset("cmh"), boundary_truncate=True, role_tokens=ROLES
        )
        # White box: the runtime as attach leaves it on a grid-4 cache.
        self.rt.enabled = True
        self.rt.s2_grid = 4

    def _adder(self, rem_chunk_tokens=1000):
        from sglang.srt.mem_cache.base_prefix_cache import (
            DecLockRefResult,
            IncLockRefResult,
            TreeLock,
        )
        from sglang.srt.mem_cache.prefill_budget import PrefillBudget

        tree_cache = MagicMock()
        tree_cache.full_evictable_size.return_value = 0
        tree_cache.window_evictable_size.return_value = 0
        tree_cache.evictable_size.return_value = 0
        tree_cache.disable = False
        tree_cache.inc_lock_ref.return_value = IncLockRefResult()
        tree_cache.dec_lock_ref.return_value = DecLockRefResult()
        tree_cache.lock.side_effect = lambda node: TreeLock(
            node, tree_cache.inc_lock_ref(node).to_dec_params()
        )
        tree_cache.unlock.side_effect = lambda lock: (
            lock is not None and tree_cache.dec_lock_ref(lock.node, lock.receipt)
        )
        tree_cache.buffer_pipeline = None
        tree_cache.window_checkpoint_interval.return_value = 0
        tree_cache.logical_page_size = 1
        tree_cache.supports_mamba.return_value = False
        tree_cache.supports_prefix_sharing.return_value = False
        tree_cache.transfers_in_flight.return_value = False
        allocator = MagicMock()
        allocator.pools_share_memory = False
        allocator.has_window_pool = False
        allocator.full_available_size.return_value = 0
        allocator.swa_available_size.return_value = 0
        allocator.available_size.return_value = 32768
        allocator.size_swa = 1_000_000
        allocator.swa_req_ring = False
        allocator.request_slot_reserve.return_value = 0
        allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
            PrefillBudget(allocator, tree_cache, **kwargs)
        )
        allocator.page_size = 4
        batch = MagicMock()
        batch.reqs = []
        return PrefillAdder(
            page_size=4,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=batch,
            new_token_ratio=1.0,
            rem_input_tokens=10000,
            rem_chunk_tokens=rem_chunk_tokens,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )

    def _req(self, rid, n, bounds):
        from sglang.srt.managers.schedule_batch import ReqKvInfo
        from sglang.srt.mem_cache.base_prefix_cache import CacheRequestHandle

        req = MagicMock(spec=Req)
        req.kv = ReqKvInfo()
        req.rid = str(rid)
        req.cache_request_handle = CacheRequestHandle(req.rid, 0)
        req.priority = 0
        req.prefix_len = 0
        type(req).extend_len = Req.extend_len
        req.extend_end = None
        req.full_untruncated_fill_ids = list(range(n))
        req.output_ids = []
        req.sampling_params = SimpleNamespace(max_new_tokens=4, ignore_eos=False)
        req.time_stats = SimpleNamespace(wait_queue_entry_time=0)
        req.arrival_processed_tokens = 0
        req.retracted_stain = False
        req.host_hit_length = 0
        req.window_host_hit_lengths = {}
        req.mamba_host_hit_length = 0
        req.storage_hit_length = 0
        req.storage_hit_start = None
        req.host_hit_is_storage = False
        req.host_loaded_length = 0
        req.materialized_host_hit_len.return_value = 0
        req.fulfilled_storage_hit_len.return_value = 0
        req.finished.return_value = False
        req.needs_host_load_back.return_value = False
        req.beam_group = None
        req.last_node = MagicMock()
        req.policy_bounds = bounds
        req.policy_admitted = True  # skip the statistics hook
        return req

    def test_the_final_extend_is_cut_once_per_pass(self):
        adder = self._adder()
        first = self._req("first", 300, ((128, "h"),))
        adder.add_one_req(first, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(first.extend_len, 128)
        self.assertIs(adder.new_chunked_req, first)
        self.assertTrue(adder.s2_truncated_this_pass)
        self.assertEqual(self.rt.counters["s2_truncations_h"], 1)
        # A later request that fits whole is still admitted whole ...
        small = self._req("small", 100, ())
        adder.add_one_req(small, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(small.extend_len, 100)
        # ... one that needs a chunk is refused (one chunked request only),
        big = self._req("big", 2000, ())
        self.assertEqual(
            adder.add_one_req(big, has_chunked_req=False, truncation_align_size=None),
            AddReqResult.OTHER,
        )
        self.assertIs(adder.new_chunked_req, first)
        # ... and a second boundary is not cut in this pass.
        second = self._req("second", 200, ((64, "h"),))
        adder.add_one_req(second, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(second.extend_len, 200)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 1)

    def test_no_cut_beside_a_chunked_request_off_grid_or_when_off(self):
        adder = self._adder()
        req = self._req("busy", 300, ((128, "h"),))
        adder.add_one_req(req, has_chunked_req=True, truncation_align_size=None)
        self.assertEqual(req.extend_len, 300)
        self.assertEqual(self.rt.counters["s2_skipped_chunk_busy_h"], 1)
        adder = self._adder()
        req = self._req("align", 300, ((128, "h"),))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=96)
        self.assertEqual(req.extend_len, 300)
        self.assertEqual(self.rt.counters["s2_skipped_unaligned_h"], 1)
        self.rt.boundary_truncate = False
        adder = self._adder()
        req = self._req("off", 300, ((128, "h"),))
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(req.extend_len, 300)
        self.assertIsNone(adder.new_chunked_req)

    def test_a_continuing_request_is_cut_at_a_boundary_in_its_last_chunk(self):
        adder = self._adder()
        req = self._req("cont", 300, ((256, "s"),))
        req.prefix_len = 200
        self.assertIs(adder.add_chunked_req(req), req)
        self.assertEqual((req.prefix_len, req.extend_end), (200, 256))
        self.assertEqual(self.rt.counters["s2_truncations_s"], 1)

    def test_a_branch_point_cut_keeps_the_prompt_end(self):
        """S2 c: a single extend with a branch point inside is cut there."""
        adder = self._adder()
        req = self._req("branch", 300, ())
        req.mamba_branching_seqlen = 96
        adder.add_one_req(req, has_chunked_req=False, truncation_align_size=None)
        self.assertEqual(req.extend_len, 96)
        self.assertIs(adder.new_chunked_req, req)
        self.assertEqual(self.rt.counters["s2_truncations_c"], 1)


if __name__ == "__main__":
    unittest.main()
