"""CPU micro-benchmark of the cache-policy stage-2 rules.

Measures what the rules add to the admission and eviction paths, on the
production Rust TreeCore (and the Python mirror for reference):

- 2-0: one admission credit with the continuation (first-page hash) versus
  without it, and the runtime on_admit hook;
- S1: one pin recomputation over trees of 10k and 50k nodes holding 2,000
  states; one Mamba eviction step with 0 or 256 pinned states at the head
  of the LRU (pass 1 steps over them);
- S2/S4: the position scan of a 100k-token prompt (h; h and m; h, m and
  S4 every 32k), and the adder's cut and the extend's tracking decisions.

Prints one JSON line per measurement.

    SGLANG_RUST_BUILD_MODE=never python3 test/manual/bench_cache_policy_rules.py
"""

import json
import sys
import time
import types
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_policy import (
    reset_cache_policy_for_test,
    structural_boundaries,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig

PAGE = 4
FULL = ComponentType.FULL
MAMBA = ComponentType.MAMBA
_INSPECTOR = "sglang.test.kits.unified_radix_cache.rust_unified_tree_core_inspector"


def _production_rust_module():
    from sglang.srt.mem_cache.rust_tree_core.adapter import RustUnifiedTreeCore
    from sglang.test.kits.unified_radix_cache.unified_tree_core_inspection_interface import (
        UnifiedTreeCoreInspectionInterface,
    )

    class ProductionRustCore(RustUnifiedTreeCore, UnifiedTreeCoreInspectionInterface):
        pass

    ProductionRustCore.__abstractmethods__ = frozenset()
    module = types.ModuleType(_INSPECTOR)
    module.RustUnifiedTreeCoreInspector = ProductionRustCore
    return module


def build(backend, kv_size, states=0):
    components = (FULL, MAMBA) if states else (FULL,)
    cfg = CacheConfig(
        page_size=PAGE,
        components=components,
        num_layers=1,
        full_attention_layer_ids=(0,),
        head_num=1,
        head_dim=8,
        kv_size=kv_size,
        max_num_reqs=8,
        max_context_len=4096,
        **(
            dict(
                enable_mamba_extra_buffer=True,
                mamba_cache_size=states + 16,
                hybrid_cache_checkpoints_level=2,
            )
            if states
            else {}
        ),
    )
    sys.modules[_INSPECTOR] = _production_rust_module()
    kwargs = {"mamba_cache_chunk_size": PAGE} if states else {}
    with patch.object(fixtures, "get_device", return_value="cpu"):
        cache, allocator, _ = fixtures.build_fixture(
            cfg, tree_core_backend=backend, **kwargs
        )
    return cache, allocator


def insert(cache, tokens, with_state=None):
    """Insert ``tokens``; ``with_state`` True gives the leaf a state slot
    taken from the pool, False none, None a tree without Mamba."""
    key = RadixKey(array("q", tokens))
    value = torch.arange(len(tokens), dtype=torch.int64)
    params = InsertParams(key=key, value=value)
    if with_state:
        params.mamba_value = cache.components[MAMBA]._alloc_mamba_slot()
    elif with_state is not None:
        params.allow_missing_mamba = True
    return cache.insert(params)


def match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def timed(fn, n):
    fn()
    t0 = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - t0) / n / 1000.0


def emit(**row):
    print(json.dumps(row))


def bench_admission(backend):
    rt = reset_cache_policy_for_test(True)
    cache, _ = build(backend, kv_size=1 << 20)
    if cache._tree_core_backend != backend:
        emit(backend=backend, skipped="not available")
        return False
    assert rt.attach(cache)
    tc = cache.tree_core
    rt.on_intake(SimpleNamespace(cache_ts=1.0))
    chain = list(range(1, 32 * PAGE + 1))
    for n in range(1, 33):
        insert(cache, chain[: n * PAGE])
    key = chain + list(range(5000, 5000 + 64))
    m = match(cache, key)
    anchor, hit = m.last_visited_node_id, m.full_kv_hit_length
    cont = (hit, list(key[hit : hit + PAGE + 1]))
    emit(
        backend=backend,
        op="record_admission_no_continuation",
        path_nodes=32,
        us=round(
            timed(lambda: tc.record_policy_admission(anchor, anchor, len(key)), 2000), 3
        ),
    )
    emit(
        backend=backend,
        op="record_admission_with_continuation",
        path_nodes=32,
        us=round(
            timed(
                lambda: tc.record_policy_admission(anchor, anchor, len(key), cont), 2000
            ),
            3,
        ),
    )
    # The runtime hook with a 100k-token prompt (the slice is one page).
    long_ids = array("q", key + list(range(100_000)))

    def admit():
        req = SimpleNamespace(
            policy_admitted=False,
            policy_match=anchor,
            policy_match_len=hit,
            last_node=anchor,
            origin_input_ids=long_ids,
        )
        rt.on_admit(req)

    emit(
        backend=backend,
        op="on_admit_with_continuation",
        path_nodes=32,
        us=round(timed(admit, 2000), 3),
    )
    return True


def bench_pins(backend):
    for leaves in (10_000, 50_000):
        states = 2000
        rt = reset_cache_policy_for_test(
            True,
            raw_params='{"y_on": 1.0, "y_off": 0.5, "state_pin_slots": 256}',
            state_pin=True,
        )
        cache, _ = build(
            backend, kv_size=(leaves + 16) * PAGE * 2 + 1024, states=states
        )
        assert rt.attach(cache)
        tc = cache.tree_core
        rt.on_intake(SimpleNamespace(cache_ts=1.0))
        step = leaves // states
        for i in range(leaves):
            insert(cache, [i + 10, 1, 2, 3, 7, 7, 7, 7], with_state=i % step == 0)
        for i in range(0, leaves, 3):
            m = match(cache, [i + 10, 1, 2, 3, 7, 7, 7, 7, 9])
            tc.record_policy_admission(
                m.last_visited_node_id, m.last_visited_node_id, 12
            )
        us = timed(lambda: tc.policy_recompute_state_pins(), 5)
        r = tc.policy_recompute_state_pins()
        emit(
            backend=backend,
            op="recompute_state_pins",
            nodes=leaves,
            states=states,
            candidates=r[0],
            pinned=r[1],
            us=round(us, 1),
        )
        if backend == "python":
            break


def bench_walk(backend):
    for pinned in (0, 256):
        states = 2000
        # The S1 thresholds only with S1, which alone reads them.
        rt = reset_cache_policy_for_test(
            True,
            raw_params=(
                '{"y_on": 1.0, "y_off": 0.5, "state_pin_slots": 256}'
                if pinned
                else None
            ),
            state_pin=pinned > 0,
        )
        cache, _ = build(backend, kv_size=(states + 16) * PAGE * 4, states=states)
        assert rt.attach(cache)
        tc = cache.tree_core
        rt.on_intake(SimpleNamespace(cache_ts=1.0))
        # Internal states (each with a stateless leaf below), so a Mamba
        # eviction step tombstones one state and frees only that slot.
        keys = [[i + 10, 1, 2, 3] for i in range(states)]
        for k in keys:
            insert(cache, k, with_state=True)
            insert(cache, k + [7, 7, 7, 7], with_state=False)
        # Make the oldest `pinned` states hot and pin them, then touch every
        # other state so the pinned ones sit at the LRU head.
        for k in keys[:pinned]:
            m = match(cache, k + [9, 9, 9, 9])
            tc.record_policy_admission(
                m.last_visited_node_id, m.last_visited_node_id, 8
            )
        if pinned:
            rt.tick(cache)
        for k in keys[pinned:]:
            match(cache, k)
        n = 200
        t0 = time.perf_counter_ns()
        for _ in range(n):
            cache.evict(EvictParams(mamba_num=1))
        us = (time.perf_counter_ns() - t0) / n / 1000.0
        emit(
            backend=backend,
            op="mamba_evict_one",
            pinned_at_lru_head=pinned,
            states=states,
            us=round(us, 2),
        )


def bench_s2():
    user = 9002
    prompt = array("q", [1] * 20_000 + [user] + [5] * 80_000)
    for label, kinds, mid in (
        ("h", {"h"}, 0),
        ("h_m", {"h", "m"}, 0),
        ("h_m_s4_32k", {"h", "m"}, 32768),
    ):
        us = timed(
            lambda: structural_boundaries(prompt, (user, 9004), 64, kinds, mid), 200
        )
        emit(op="boundary_scan_100k", kinds=label, us=round(us, 2))
    rt = reset_cache_policy_for_test(
        True, boundary_kinds=frozenset("cmh"), role_tokens=(user, 9004), mid_states=True
    )
    rt.enabled = True
    rt.s2_grid = 64
    req = SimpleNamespace(
        rid="x",
        policy_bounds=((19_968, "h"), (32_768, "s"), (65_536, "s")),
        mamba_branching_seqlen=12_800,
    )
    emit(
        op="truncate_extend_decision",
        us=round(
            timed(
                lambda: rt.truncate_extend(req, 0, 30_000, (None, 64, 64), False), 20000
            ),
            3,
        ),
    )
    emit(
        op="boundary_in_extend",
        us=round(timed(lambda: rt.boundary_in_extend(req, 0, 70_000, 64), 20000), 3),
    )
    emit(
        op="is_boundary", us=round(timed(lambda: rt.is_boundary(req, 19_968), 20000), 3)
    )


if __name__ == "__main__":
    for backend in sys.argv[1:] or ("rust", "python"):
        if bench_admission(backend):
            bench_pins(backend)
            bench_walk(backend)
    bench_s2()
