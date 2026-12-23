"""CPU micro-benchmark of the cache-policy statistics hooks (stage 1).

Measures, on the production Rust TreeCore (and the Python mirror for
reference): one admission credit for root paths of 1 to 256 nodes, the
scheduler-side on_admit/on_release/on_intake hooks, and the observer-side
snapshot and dry run over trees of 10k and 50k nodes. Prints one JSON line
per measurement.

    SGLANG_RUST_BUILD_MODE=never python3 test/manual/bench_cache_policy_stats.py
"""

import json
import sys
import time
import types
from array import array
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_policy import reset_cache_policy_for_test
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig

PAGE = 4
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


def build(backend, kv_size):
    cfg = CacheConfig(
        page_size=PAGE,
        components=(ComponentType.FULL,),
        num_layers=1,
        full_attention_layer_ids=(0,),
        head_num=1,
        head_dim=8,
        kv_size=kv_size,
        max_num_reqs=8,
        max_context_len=4096,
    )
    sys.modules[_INSPECTOR] = _production_rust_module()
    with patch.object(fixtures, "get_device", return_value="cpu"):
        cache, allocator, _ = fixtures.build_fixture(cfg, tree_core_backend=backend)
    return cache, allocator


def insert(cache, allocator, tokens):
    import torch

    key = RadixKey(array("q", tokens))
    value = torch.arange(len(tokens), dtype=torch.int64)
    return cache.insert(InsertParams(key=key, value=value))


def match(cache, tokens):
    return cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))


def timed(fn, n):
    fn()
    t0 = time.perf_counter_ns()
    for _ in range(n):
        fn()
    return (time.perf_counter_ns() - t0) / n / 1000.0


def bench_backend(backend):
    rt = reset_cache_policy_for_test(True, dryrun_on=True)
    cache, allocator = build(backend, kv_size=1 << 20)
    if cache._tree_core_backend != backend:
        print(json.dumps({"backend": backend, "skipped": "not available"}))
        return
    assert rt.attach(cache)
    tc = cache.tree_core
    rt.on_intake(SimpleNamespace(cache_ts=1.0))
    # A chain: every page its own node (insert the prefixes shortest first).
    chain = list(range(1, 256 * PAGE + 1))
    for n in range(1, 257):
        insert(cache, allocator, chain[: n * PAGE])
    for nodes in (1, 8, 32, 128, 256):
        key = chain[: nodes * PAGE]
        m = match(cache, key + [999999])
        anchor = m.last_visited_node_id
        us = timed(
            lambda: tc.record_policy_admission(anchor, anchor, len(key) + 4), 2000
        )
        print(
            json.dumps(
                {
                    "backend": backend,
                    "op": "record_policy_admission",
                    "path_nodes": nodes,
                    "us": round(us, 3),
                }
            )
        )
    # The runtime hooks as the scheduler calls them (32-node path).
    key = chain[: 32 * PAGE]
    m = match(cache, key + [999999])

    def admit():
        req = SimpleNamespace(
            policy_admitted=False,
            policy_match=m.last_visited_node_id,
            policy_match_len=m.full_kv_hit_length,
            last_node=m.last_visited_node_id,
            origin_input_ids=key + [1, 2, 3, 4],
        )
        rt.on_admit(req)

    print(
        json.dumps(
            {
                "backend": backend,
                "op": "on_admit",
                "path_nodes": 32,
                "us": round(timed(admit, 2000), 3),
            }
        )
    )
    req = SimpleNamespace(
        finished=lambda: True,
        last_node=m.last_visited_node_id,
        obs_tail={"last": "user", "prev_tool_call": False},
        origin_input_ids=key,
    )
    print(
        json.dumps(
            {
                "backend": backend,
                "op": "on_release",
                "us": round(timed(lambda: rt.on_release(req), 2000), 3),
            }
        )
    )
    ts = [2.0]

    def intake():
        ts[0] += 0.001
        rt.on_intake(SimpleNamespace(cache_ts=ts[0]))

    print(
        json.dumps(
            {
                "backend": backend,
                "op": "on_intake_advance",
                "us": round(timed(intake, 2000), 3),
            }
        )
    )
    print(
        json.dumps(
            {
                "backend": backend,
                "op": "match_probe_32",
                "us": round(timed(lambda: match(cache, key + [999999]), 500), 3),
            }
        )
    )
    # Observer side over wide trees.
    for leaves in (10_000, 50_000):
        cache, allocator = build(backend, kv_size=(leaves + 10) * PAGE * 2)
        rt = reset_cache_policy_for_test(True, dryrun_on=True)
        assert rt.attach(cache)
        tc = cache.tree_core
        rt.on_intake(SimpleNamespace(cache_ts=1.0))
        for i in range(leaves):
            insert(cache, allocator, [i + 10, 1, 2, 3, 7, 7, 7, 7])
        for i in range(0, leaves, 7):
            m = match(cache, [i + 10, 1, 2, 3, 7, 7, 7, 7, 9])
            tc.record_policy_admission(
                m.last_visited_node_id, m.last_visited_node_id, 12
            )
        snap_us = timed(lambda: tc.policy_stats_snapshot(16), 5)
        dry_us = timed(
            lambda: tc.policy_dryrun(4.0, 2, 256, 2_000_000, 8_000_000, 2), 5
        )
        print(
            json.dumps(
                {
                    "backend": backend,
                    "op": "snapshot_top16",
                    "nodes": leaves,
                    "us": round(snap_us, 1),
                }
            )
        )
        print(
            json.dumps(
                {
                    "backend": backend,
                    "op": "dryrun",
                    "nodes": leaves,
                    "us": round(dry_us, 1),
                }
            )
        )
        if backend == "python":
            break


if __name__ == "__main__":
    for backend in sys.argv[1:] or ("rust", "python"):
        bench_backend(backend)
