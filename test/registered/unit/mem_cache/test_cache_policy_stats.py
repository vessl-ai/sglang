"""CPU-only tests for the cache placement policy's stage 1: per-node
reuse statistics in both tree cores, the rank-identical cache clock, the
observer blocks and the dry-run evaluator. Nothing here may change a cache
decision; the "off" tests compare whole runs.

The request flow follows a PD prefill worker: a request is matched (a probe),
admitted once through the real `PrefillAdder._commit_prefill_admission`, then
cached at finish (`checkpoint`) and released. Both tree cores run every test:
the Python mirror, and the production Rust module when it loads (the
fixture's inspection build is not in the image, so the production adapter
stands in; the tests read the tree through production methods only).
Without the Rust module a cross-core comparison is reported skipped, not
passed; with SGLANG_TEST_REQUIRE_RUST_TREE_CORE=1 a missing module fails the
suite.
"""

import json
import math
import os
import sys
import tempfile
import time
import types
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.io_struct import (
    TokenizedGenerateReqInput,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.managers.scheduler_components.prefill_admission import (
    PrefillAdder,
    _PrefillAdmission,
)
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_observer import reset_cache_observer_for_test
from sglang.srt.mem_cache.cache_policy import (
    CachePolicyParams,
    load_cache_policy_params,
    reset_cache_policy_for_test,
    stamp_cache_ts,
    tail_code,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.cache_policy_stats import (
    CLASS_PROMPT_END,
    CLASS_SHARED_BOUNDARY,
    DRYRUN_FIELDS,
    fnv1a_words,
)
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
A = P + list(range(100, 108))
B = P + list(range(200, 208))
C = P + list(range(300, 308))
A2 = A + list(range(400, 408))
PROBE = P + [77, 77, 77, 77]

_INSPECTOR_MODULE = (
    "sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector"
)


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


def _build(backend):
    cfg = CacheConfig(
        page_size=PAGE,
        components=(FULL, MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=512,
        max_context_len=64,
        mamba_cache_size=24,
        max_num_reqs=24,
        hybrid_cache_checkpoints_level=2,
    )
    # Swap only the inspector entry: patch.dict(sys.modules) would also drop
    # every module first imported inside the block, and re-importing those
    # re-registers their invariants.
    saved = sys.modules.get(_INSPECTOR_MODULE)
    sys.modules[_INSPECTOR_MODULE] = _production_rust_module()
    try:
        with patch.object(fixtures, "get_device", return_value="cpu"):
            cache, allocator, pool = fixtures.build_fixture(
                cfg, mamba_cache_chunk_size=PAGE, tree_core_backend=backend
            )
    finally:
        if saved is None:
            sys.modules.pop(_INSPECTOR_MODULE, None)
        else:
            sys.modules[_INSPECTOR_MODULE] = saved
    return cache, allocator, pool


def _backends():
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
RUST_MISSING = "Rust tree core module not built: the cross-core parity is unchecked"


def _assert_parity(test, out):
    """Both cores gave the same result. Without the Rust module there is
    nothing to compare, so the test reports a skip instead of a pass (as in
    test_cache_policy_rules.py)."""
    if "rust" not in BACKENDS:
        test.skipTest(RUST_MISSING)
    test.assertEqual(sorted(out), ["python", "rust"], "a core gave no result")
    test.assertEqual(out["python"], out["rust"])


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


def _admit(cache, rt, prompt, req=None):
    """Match as the scheduler does (a probe), then commit the admission
    through the real adder method; returns the request (unlocked again)."""
    req = req or _new_req(prompt)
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
            prefix_len=0,
            extend_len=len(prompt),
            max_new_tokens=1,
            is_chunked=False,
            replay_len=0,
        ),
        0,
    )
    cache.unlock(req.lock)
    req.lock = None
    return req


def _finish(cache, allocator, pool, prompt, rt=None):
    """Cache a finished request at its prompt end (`checkpoint_into_tree`),
    then the release hook; returns the request (req.last_node = prompt end)."""
    req = _new_req(prompt)
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    req.kv.kv_committed_len = len(prompt)
    req.kv.kv_allocated_len = len(prompt)
    req.kv.cache_protected_len = 0
    req.kv.mamba_last_track_seqlen = len(prompt)
    pool.write(
        (req.kv.req_pool_idx, slice(0, len(prompt))), allocator.alloc(len(prompt))
    )
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.extend_end = len(prompt)
    req.mamba_branching_seqlen = _match(cache, prompt).mamba_branching_seqlen
    req.finished_reason = FINISH_LENGTH(length=0)
    cache.checkpoint(req, up_to=len(prompt))
    cache.unlock(req.lock)
    req.lock = None
    if rt is not None:
        req.obs_tail = {"last": "observation", "prev_tool_call": True}
        rt.on_release(req)
    return req


def _stats(cache, node_id):
    """(depth, len, last_ts, decayed, gap, count, fanout, class, end_tail,
    end_ts, probe_ts)."""
    return cache.tree_core.policy_stats_of(node_id)


def _anchor(cache, tokens):
    return _match(cache, tokens).last_visited_node_id


def _script(backend, stats_on, dryrun=False, obs=False):
    """One fixed sequence of tree operations: three sessions forking at P,
    probes, a session extension, then eviction pressure. Returns the cache,
    the runtime and the requests."""
    if obs:
        reset_cache_observer_for_test(True)
    else:
        reset_cache_observer_for_test(False)
    rt = reset_cache_policy_for_test(stats_on, dryrun)
    cache, allocator, pool = _build(backend)
    attached = rt.attach(cache)
    assert attached == stats_on
    reqs = {}
    _intake(rt, 100.0)
    reqs["a_adm"] = _admit(cache, rt, A)
    reqs["a"] = _finish(cache, allocator, pool, A, rt)
    _intake(rt, 110.0)
    reqs["b_adm"] = _admit(cache, rt, B)
    reqs["b"] = _finish(cache, allocator, pool, B, rt)
    _intake(rt, 130.0)
    reqs["c_adm"] = _admit(cache, rt, C)
    _intake(rt, 131.0)
    for _ in range(5):
        _match(cache, PROBE)
    _intake(rt, 140.0)
    reqs["a2_adm"] = _admit(cache, rt, A2)
    reqs["a2"] = _finish(cache, allocator, pool, A2, rt)
    _intake(rt, 150.0)
    return cache, rt, reqs, allocator, pool


def _tree_dump(cache):
    """Everything a cache decision is made of, without node ids or policy
    fields: sizes, every match result for a fixed probe set, and the order in
    which eviction empties the tree."""
    probes = [A, B, C, A2, P, PROBE, A[:4], A2[:12]]

    def matches():
        out = []
        for key in probes:
            m = _match(cache, key)
            out.append(
                (m.device_prefix_len, m.full_kv_hit_length, m.mamba_branching_seqlen)
            )
        return out

    dump = [
        (cache.full_evictable_size(), cache.full_protected_size()),
        sorted(cache.tree_core.all_values_flatten().tolist()),
        matches(),
    ]
    while cache.full_evictable_size() > 0:
        cache.evict(EvictParams(num_tokens=PAGE))
        dump.append((cache.full_evictable_size(), matches()))
    return dump


def _close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            return a is b
        if math.isnan(a) and math.isnan(b):
            return True
        return math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y) for x, y in zip(a, b))
    return a == b


class TestNodeStatistics(CustomTestCase):
    def test_decayed_count_and_gap_ewma_match_a_hand_computation(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(
                    True, raw_params=json.dumps({"half_life_s": 10.0, "gap_alpha": 0.5})
                )
                cache, allocator, pool = _build(backend)
                self.assertTrue(rt.attach(cache))
                _finish(cache, allocator, pool, A)
                for ts in (100.0, 110.0, 130.0):
                    _intake(rt, ts)
                    _admit(cache, rt, A + [1, 1, 1, 1])
                s = _stats(cache, _anchor(cache, A))
                depth, _, last_ts, decayed, gap, count = s[:6]
                self.assertEqual((depth, count, last_ts), (len(A), 3, 130.0))
                # c: 1 -> 1*2^-1 + 1 = 1.5 -> 1.5*2^-2 + 1 = 1.375
                self.assertAlmostEqual(decayed, 1.375, places=12)
                # gaps 10 then 20, alpha 0.5 -> 15
                self.assertAlmostEqual(gap, 15.0, places=12)

    def test_split_gives_the_prefix_the_history_and_fan_out_one(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True)
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 5.0)
                a = _finish(cache, allocator, pool, A, rt)
                _admit(cache, rt, A + [1, 1, 1, 1])
                # A probe that diverges inside A's node splits it at |P|.
                _intake(rt, 6.0)
                fork = _anchor(cache, B)
                p = _stats(cache, fork)
                self.assertEqual(p[0], len(P))  # depth
                self.assertEqual(p[1], len(P))  # own length
                self.assertEqual(p[5], 1)  # inherited the one admission
                self.assertEqual(p[6], 1)  # its one continuation is the suffix
                self.assertEqual(p[7], 0)  # the class stays on the suffix
                self.assertTrue(math.isnan(p[9]))
                self.assertEqual(p[10], 6.0)  # probe stamp
                s = _stats(cache, a.last_node)
                self.assertEqual(
                    (s[0], s[1], s[5], s[7]),
                    (len(A), len(A) - len(P), 1, CLASS_PROMPT_END),
                )

    def test_fan_out_counts_continuations_at_admission(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, rt, reqs, _, _ = _script(backend, True)
                fork = _anchor(cache, PROBE)
                self.assertEqual(fork, reqs["b_adm"].policy_admission[0])
                s = _stats(cache, fork)
                # B and C continued past P; the split gave the first one (A).
                self.assertEqual(s[6], 3)
                self.assertEqual(s[7], CLASS_SHARED_BOUNDARY)
                # A2 extended A's prompt-end leaf: fan-out 1 there.
                a_end = reqs["a"].last_node
                self.assertEqual(_stats(cache, a_end)[6], 1)
                self.assertTrue(reqs["a2_adm"].policy_admission[3])
                # The first request matched nothing: no credit.
                self.assertIsNone(reqs["a_adm"].policy_admission)

    def test_probe_matches_change_no_reuse_field(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True)
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 1.0)
                a = _finish(cache, allocator, pool, A)
                before = _stats(cache, a.last_node)
                _intake(rt, 9.0)
                for _ in range(10):
                    _match(cache, A + [5, 5, 5, 5])
                after = _stats(cache, a.last_node)
                self.assertTrue(_close(before[:10], after[:10]), (before, after))
                self.assertEqual(after[5], 0)
                self.assertEqual(after[6], 0)
                self.assertEqual(after[10], 9.0)

    def test_admission_counted_once_across_retraction(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True)
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 1.0)
                _finish(cache, allocator, pool, A)
                req = _admit(cache, rt, A + [1, 1, 1, 1])
                # Retracted and admitted again: the same Req keeps its mark.
                req.policy_admission = None
                _admit(cache, rt, A + [1, 1, 1, 1], req=req)
                s = _stats(cache, _anchor(cache, A))
                self.assertEqual((s[5], s[6]), (1, 1))
                self.assertEqual(rt.counters["admissions"], 1)

    def test_release_stamps_the_prompt_end(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True)
                cache, allocator, pool = _build(backend)
                rt.attach(cache)
                _intake(rt, 42.0)
                a = _finish(cache, allocator, pool, A, rt)
                s = _stats(cache, a.last_node)
                code = tail_code({"last": "observation", "prev_tool_call": True})
                self.assertEqual((s[7], s[8], s[9]), (CLASS_PROMPT_END, code, 42.0))
                # The next turn sees the gap since that release.
                _intake(rt, 50.5)
                nxt = _admit(cache, rt, A2)
                self.assertEqual(nxt.policy_admission[7], 8.5)
                self.assertEqual(nxt.policy_admission[8], code)
                self.assertEqual(rt.counters["returns_to_prompt_end"], 1)

    def test_snapshot_order_is_stable(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                cache, rt, _, _, _ = _script(backend, True)
                first = cache.tree_core.policy_stats_snapshot(50)
                again = cache.tree_core.policy_stats_snapshot(50)
                self.assertTrue(_close(first, again))
                rows = first[5]
                keys = [(-r[3], r[0]) for r in rows]
                self.assertEqual(keys, sorted(keys))
                self.assertEqual(first[0], len(rows))

    def test_eviction_export_contents(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                reset_cache_observer_for_test(True)
                rt = reset_cache_policy_for_test(True)
                cache, allocator, pool = _build(backend)
                self.assertTrue(rt.attach(cache))
                self.assertTrue(rt.export_evictions)
                _intake(rt, 10.0)
                a = _finish(cache, allocator, pool, A)
                _admit(cache, rt, A + [1, 1, 1, 1])
                _intake(rt, 20.0)
                cache.evict(EvictParams(num_tokens=len(A)))
                rows, dropped = cache.tree_core.take_policy_evicted_stats()
                self.assertEqual(dropped, 0)
                full = [r for r in rows if r[1] == FULL]
                self.assertEqual(len(full), 1)
                (
                    node,
                    ct,
                    dev,
                    host,
                    depth,
                    length,
                    count,
                    value,
                    gap,
                    idle,
                    fanout,
                    klass,
                ) = full[0]
                self.assertEqual(
                    (node, dev, host, depth, length, count, fanout),
                    (a.last_node, len(A), 0, len(A), len(A), 1, 1),
                )
                self.assertAlmostEqual(value, 2 ** (-10 / 600.0), places=12)
                self.assertEqual(idle, 10.0)
                self.assertTrue(math.isnan(gap))
                # Its state left with it.
                self.assertTrue(
                    any(r[1] == MAMBA and r[0] == a.last_node for r in rows)
                )
                self.assertEqual(cache.tree_core.take_policy_evicted_stats(), ([], 0))


class TestDistinctContinuations(CustomTestCase):
    """Stage 2-0: fan-out counts distinct continuations, not admissions."""

    def _run(self, backend):
        rt = reset_cache_policy_for_test(True)
        cache, allocator, pool = _build(backend)
        rt.attach(cache)
        _intake(rt, 1.0)
        a = _finish(cache, allocator, pool, A)
        out = []
        # The same continuation (never inserted) three times, then a new
        # first page, then the same first page with other later tokens.
        for tail in (
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [2, 2, 2, 2],
            [2, 2, 2, 2, 5, 5, 5, 5],
        ):
            req = _admit(cache, rt, A + tail)
            out.append((req.policy_admission[3], req.policy_admission[10]))
        s = _stats(cache, a.last_node)
        # A diverging probe splits A's node at P: the prefix remembers the
        # suffix, so a request continuing with A's next page is not new there.
        _intake(rt, 2.0)
        fork = _anchor(cache, PROBE)
        prefix_fanout = _stats(cache, fork)[6]
        req = _admit(cache, rt, PROBE + [3, 3, 3, 3])
        # As when the suffix is dead and the walk stops at the prefix: a
        # continuation that is the suffix's first page is not new there.
        again = cache.tree_core.record_policy_admission(
            fork, fork, len(A) + 4, (len(P), list(A[len(P) : len(P) + PAGE + 1]))
        )
        return (
            out,
            (s[5], s[6], s[7]),
            prefix_fanout,
            (req.policy_admission[10], again[3], again[10], again[4]),
            dict(rt.counters),
        )

    def test_repeats_do_not_count_and_both_cores_agree(self):
        results = {}
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                out, stats, prefix_fanout, probe_new, counters = self._run(backend)
                self.assertEqual(
                    out,
                    [
                        (True, True),
                        (True, False),
                        (True, False),
                        (True, True),
                        (True, False),
                    ],
                )
                # 5 admissions, fan-out 2, class "shared boundary".
                self.assertEqual(stats, (5, 2, CLASS_SHARED_BOUNDARY))
                self.assertEqual(prefix_fanout, 1)
                # The probe's continuation was new (fan-out 2); the suffix's
                # first page was not.
                self.assertEqual(probe_new, (True, True, False, 2))
                self.assertEqual(counters["admissions_continue"], 6)
                self.assertEqual(counters["admissions_new_continuation"], 3)
                results[backend] = (out, stats, prefix_fanout, probe_new)
        _assert_parity(self, results)


class TestParityAndOff(CustomTestCase):
    def _summary(self, cache):
        snap = cache.tree_core.policy_stats_snapshot(1000)
        # Node ids differ between the cores; compare by structure.
        rows = sorted(tuple(r[1:]) for r in snap[5])
        return snap[:5], rows

    @unittest.skipUnless(len(BACKENDS) == 2, RUST_MISSING)
    def test_both_cores_give_identical_statistics(self):
        out = {}
        for backend in BACKENDS:
            reset_cache_observer_for_test(True)
            cache, rt, reqs, _, _ = _script(backend, True, dryrun=True, obs=True)
            admissions = [
                None
                if reqs[k].policy_admission is None
                else reqs[k].policy_admission[1:]
                for k in ("a_adm", "b_adm", "c_adm", "a2_adm")
            ]
            summary = self._summary(cache)
            dry = cache.tree_core.policy_dryrun(1.5, 2, 4, 6, 100, 2)
            cache.evict(EvictParams(num_tokens=PAGE * 6))
            rows, _ = cache.tree_core.take_policy_evicted_stats()
            evicted = sorted((int(r[1]), *r[2:]) for r in rows)
            out[backend] = (admissions, summary, dry, evicted, self._summary(cache))
        py, rs = out["python"], out["rust"]
        for name, a, b in zip(
            ("admissions", "snapshot", "dryrun", "evicted", "after"), py, rs
        ):
            with self.subTest(part=name):
                self.assertTrue(_close(a, b), f"{name}:\npython {a}\nrust   {b}")
        # The dry run saw the hot fork at P without a state there (S2).
        dry = dict(zip(DRYRUN_FIELDS, py[2]))
        self.assertEqual(dry["s2_boundaries"], 1)
        self.assertEqual(dry["s2_tokens"], len(P))
        self.assertEqual(dry["s2_digest"], fnv1a_words([len(P), len(P)]))

    def test_off_gives_identical_tree_dumps(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                off_cache, off_rt, _, _, _ = _script(backend, False)
                self.assertFalse(off_rt.enabled)
                # Off: every node keeps the default statistics.
                for row in off_cache.tree_core.policy_stats_snapshot(1000)[5]:
                    self.assertEqual(row[1], 0)  # depth never set
                    self.assertEqual(row[4], 0)
                    self.assertEqual(row[6], 0)
                on_cache, on_rt, _, _, _ = _script(backend, True, dryrun=True, obs=True)
                self.assertTrue(on_rt.enabled)
                on_rt.summary_blocks()  # snapshot + dry run + drain read only
                self.assertEqual(_tree_dump(off_cache), _tree_dump(on_cache))


class TestClockAndRuntime(CustomTestCase):
    def _tokenized(self, cache_ts=None):
        return TokenizedGenerateReqInput(
            rid="x",
            input_text="",
            input_ids=array("q", [1, 2, 3]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            cache_ts=cache_ts,
        )

    def test_rank0_stamp_rides_the_wire_and_is_kept(self):
        reset_cache_policy_for_test(False)
        req = self._tokenized()
        stamp_cache_ts([req])
        self.assertIsNone(req.cache_ts)  # off: untouched
        reset_cache_policy_for_test(True)
        before = time.monotonic()
        stamp_cache_ts([req, SimpleNamespace(), self._tokenized(cache_ts=1.5)])
        self.assertGreaterEqual(req.cache_ts, before)
        kept = self._tokenized(cache_ts=1.5)
        stamp_cache_ts([kept])
        self.assertEqual(kept.cache_ts, 1.5)
        # The stamp survives the IPC encoding the broadcast uses.
        decoded = msgpack_decode(msgpack_encode(req))
        self.assertEqual(decoded.cache_ts, req.cache_ts)
        self.assertIsNone(msgpack_decode(msgpack_encode(self._tokenized())).cache_ts)

    def test_clock_is_the_max_stamp_taken(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                rt = reset_cache_policy_for_test(True)
                cache, _, _ = _build(backend)
                rt.attach(cache)
                for ts in (5.0, 3.0, None, 7.0, 6.0):
                    rt.on_intake(SimpleNamespace(cache_ts=ts))
                self.assertEqual(rt.clock, 7.0)
                self.assertEqual(cache.tree_core.set_policy_clock(0.0), 7.0)
                self.assertEqual(rt.counters["intake_unstamped"], 1)

    def test_params_loader(self):
        self.assertEqual(load_cache_policy_params(""), CachePolicyParams())
        p = load_cache_policy_params('{"half_life_s": 30, "y_on": 2.5}')
        self.assertEqual((p.half_life_s, p.y_on), (30, 2.5))
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"f_on": 3}, f)
        try:
            self.assertEqual(load_cache_policy_params("@" + f.name).f_on, 3)
        finally:
            os.unlink(f.name)
        with self.assertRaises(ValueError):
            load_cache_policy_params('{"no_such_key": 1}')
        with self.assertRaises(ValueError):
            load_cache_policy_params('{"half_life_s": 0}')
        self.assertEqual(
            p.digest(), load_cache_policy_params(p.canonical_json()).digest()
        )

    def test_observer_lines_carry_the_policy_blocks(self):
        for backend in BACKENDS:
            with self.subTest(backend=backend):
                obs = reset_cache_observer_for_test(True)
                emitted = []
                obs.emit = emitted.append
                cache, rt, reqs, _, _ = _script(backend, True, dryrun=True, obs=True)
                # _script reset the observer; hook the one in use.
                from sglang.srt.mem_cache.cache_observer import get_cache_observer

                obs = get_cache_observer()
                obs.emit = emitted.append
                cache.evict(EvictParams(num_tokens=PAGE * 2))
                obs._maybe_summary(force=True)
                summary = [r for r in emitted if r.get("kind") == "summary"][-1]
                self.assertIn("nodestats", summary)
                self.assertIn("policy", summary)
                ns, pol = summary["nodestats"], summary["policy"]
                self.assertEqual(ns["clock"], 150.0)
                self.assertGreater(ns["nodes"], 0)
                self.assertEqual(pol["counters"]["admissions"], 4)
                self.assertGreater(pol["counters"]["evicted_rows"], 0)
                self.assertIn("dryrun", pol)
                self.assertEqual(set(pol["dryrun"]), set(DRYRUN_FIELDS))
                self.assertIn("observation+tc", pol["gap_by_tail_s"])
                self.assertEqual(obs.counters["obs_errors"], 0)
                # The request line's reuse block.
                req = reqs["a2_adm"]
                req.finished_reason = FINISH_LENGTH(length=0)
                req.obs_admit = None
                obs.on_release(req)
                line = [r for r in emitted if r.get("kind") == "req"][-1]
                self.assertEqual(line["reuse"]["depth"], len(A))
                self.assertTrue(line["reuse"]["continues"])
                self.assertEqual(line["reuse"]["prev_tail"], "observation+tc")


if __name__ == "__main__":
    unittest.main()
