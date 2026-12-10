"""Unit tests for hybrid HiCache pool assembly."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.hicache_storage import PoolName, SidecarPoolSpec
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _evict_mamba_for_device_alloc,
    _evict_swa_for_device_alloc,
    _MambaStrategy,
    _split_hicache_size,
    build_full_draft_pools,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.pool_host import dsa as pool_host_dsa
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class _Pool:
    def __init__(self, kv_bytes):
        self._kv_bytes = kv_bytes

    def get_kv_size_bytes(self):
        return self._kv_bytes


class TestDeviceAllocEviction(CustomTestCase):
    def test_swa_evicts_only_allocation_shortfall(self):
        cache = MagicMock()
        cache.token_to_kv_pool_allocator.swa_available_size.return_value = 8

        _evict_swa_for_device_alloc(cache, required_size=10)

        cache.evict_for_alloc.assert_called_once_with(EvictParams(swa_num_tokens=2))
        cache.evict.assert_not_called()

    def test_mamba_evicts_only_allocation_shortfall(self):
        cache = MagicMock()
        allocator = cache.req_to_token_pool.mamba_allocator
        allocator.schedulable_available_size.return_value = 8

        _evict_mamba_for_device_alloc(cache, required_size=10)

        cache.evict_for_alloc.assert_called_once_with(EvictParams(mamba_num=2))
        cache.evict.assert_not_called()

    def test_sufficient_capacity_skips_eviction(self):
        cache = MagicMock()
        cache.token_to_kv_pool_allocator.swa_available_size.return_value = 10
        cache.req_to_token_pool.mamba_allocator.schedulable_available_size.return_value = 10

        _evict_swa_for_device_alloc(cache, required_size=10)
        _evict_mamba_for_device_alloc(cache, required_size=10)

        cache.evict_for_alloc.assert_not_called()
        cache.evict.assert_not_called()


class TestSplitHicacheSize(CustomTestCase):
    def test_splits_total_budget_by_device_bytes(self):
        # scalar and (k, v) tuple return shapes both supported
        shares = _split_hicache_size(
            100, (_Pool(75 * 10**9), _Pool((15 * 10**9, 10 * 10**9)))
        )
        self.assertEqual(shares, (75.0, 25.0))  # proportional to device KV bytes
        self.assertEqual(sum(shares), 100)  # total budget preserved, not doubled

    def test_splits_total_budget_by_device_bytes_three_pools(self):
        # scalar and (k, v) tuple return shapes both supported
        shares = _split_hicache_size(
            100, (_Pool(55 * 10**9), _Pool((15 * 10**9, 10 * 10**9)), _Pool(20 * 10**9))
        )
        self.assertEqual(shares, (55.0, 25.0, 20.0))  # proportional to device KV bytes
        self.assertEqual(sum(shares), 100)  # total budget preserved, not doubled


class TestDraftSidecarPoolDispatch(CustomTestCase):
    def test_full_builder_unwraps_empty_hybrid_linear_pool(self):
        draft_kv_pool = object.__new__(HybridLinearKVPool)
        draft_kv_pool.full_kv_pool = SimpleNamespace(layer_num=0)

        specs, entries = build_full_draft_pools(
            draft_kv_pool=draft_kv_pool,
            tree_cache=None,
        )

        self.assertEqual(specs, [])
        self.assertEqual(entries, [])

    def test_full_builder_sizes_sidecar_for_anchor_logical_space(self):
        draft_kv_pool = SimpleNamespace(layer_num=1, size=800)
        draft_host_pool = SimpleNamespace(layer_num=1)
        tree_cache = SimpleNamespace(
            cache_controller=SimpleNamespace(
                mem_pool_host=SimpleNamespace(size=100, logical_size=800),
                page_size=512,
            )
        )
        # The layout comes from the published configuration.
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        server_args = ServerArgs(model_path="dummy", hicache_mem_layout="page_first")
        publish(server_args, role="scheduler")
        self.addCleanup(reset_context)

        with (
            patch(
                "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler."
                "_build_mha_mla_host_pool",
                return_value=draft_host_pool,
            ) as build_host_pool,
            patch(
                "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler."
                "_get_allocator_type",
                return_value="default",
            ),
        ):
            specs, entries = build_full_draft_pools(
                draft_kv_pool=draft_kv_pool,
                tree_cache=tree_cache,
            )

        self.assertEqual(build_host_pool.call_args.kwargs["host_to_device_ratio"], 1.0)
        self.assertEqual(len(specs), 1)
        self.assertIs(entries[0].host_pool, draft_host_pool)


# Bytes of one index-K page row: page 64 x (index_head_dim 128 + 128 / 128 x 4).
_INDEX_PAGE_BYTES = 64 * 132


def _dsa_pool(*, layer_num, size=256, skip_topk_layers=None, kv_lora_rank=16):
    """CPU stand-in for a DSATokenToKVPool with page 64 and DSA's index-K row."""
    pool = object.__new__(DSATokenToKVPool)
    pool.size = size
    pool.page_size = 64
    pool.layer_num = layer_num
    pool.start_layer = 0
    pool.end_layer = layer_num
    pool.device = "cpu"
    pool.store_dtype = torch.uint8
    pool.kv_lora_rank = kv_lora_rank
    pool.qk_rope_head_dim = 0
    pool.index_head_dim = 128
    pool.skip_topk_layers = list(skip_topk_layers or [False] * layer_num)
    num_pages = (size + 64 + 1) // 64
    # index_k_with_scale_buffer is a property over this facade.
    pool.index_key_cache = SimpleNamespace(
        buffer=[
            torch.zeros(
                (0 if skip else num_pages, _INDEX_PAGE_BYTES), dtype=torch.uint8
            )
            for skip in pool.skip_topk_layers
        ]
    )
    pool.kv_buffer = [
        torch.zeros((size + 64, 1, kv_lora_rank), dtype=torch.uint8)
        for _ in range(layer_num)
    ]
    pool.data_ptrs = torch.tensor(
        [buf.data_ptr() for buf in pool.kv_buffer], dtype=torch.uint64
    )
    return pool


def _hybrid_draft(full_kv_pool):
    draft = object.__new__(HybridLinearKVPool)
    draft.full_kv_pool = full_kv_pool
    return draft


def _memory_config():
    return SimpleNamespace(
        hicache_size=0,
        hicache_ratio=2,
        hicache_mem_layout="page_first",
        hicache_write_policy="write_through",
        hicache_io_backend="kernel",
        hicache_host_memory_mode="cache",
    )


def _unpinned_kv_host(**kwargs):
    return MLATokenToKVPoolHost(
        kwargs["kv_pool"],
        host_to_device_ratio=2,
        host_size=0,
        page_size=kwargs["page_size"],
        layout="page_first",
        pin_memory=False,
        mtp_draft_device_pools=kwargs["mtp_draft_device_pools"],
    )


_real_indexer_host_cls = pool_host_dsa.DSAIndexerPoolHost


def _unpinned_indexer_host(device_pool, anchor_host, layout, allocator_type):
    return _real_indexer_host_cls(
        device_pool,
        anchor_host,
        layout,
        pin_memory=False,
        allocator_type=allocator_type,
    )


class TestHybridMambaDsaIndexerStack(CustomTestCase):
    """The hybrid Mamba stack of a DSA model (GLM-5.3-Flash) carries index-K
    next to KV only when asked, and then packs the MTP draft's index-K the
    same way the KV host pool packs the draft's KV."""

    # Transfer layers 0, 2, 4 are DSA (dense 0, 1, 2); 1 and 3 are Mamba.
    FULL_MAPPING = {0: 0, 2: 1, 4: 2}
    MAMBA_MAPPING = {1: 0, 3: 1}

    def _build(self, *, kv_pool, draft_pool, dsa_indexer):
        params = SimpleNamespace(
            page_size=64,
            mtp_draft_device_pools=(_hybrid_draft(draft_pool),),
            token_to_kv_pool_allocator=None,
            tp_cache_group=None,
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            pp_cache_group=None,
            req_to_token_pool=SimpleNamespace(
                mamba_allocator=SimpleNamespace(
                    alloc=lambda n: None, free=lambda x: None
                )
            ),
        )
        with (
            patch.object(
                hybrid_pool_assembler, "build_kv_host_pool", _unpinned_kv_host
            ),
            patch.object(
                hybrid_pool_assembler, "DSAIndexerPoolHost", _unpinned_indexer_host
            ),
            patch.object(
                hybrid_pool_assembler,
                "MambaPoolHost",
                return_value=SimpleNamespace(layer_num=2, can_use_write_back_jit=False),
            ),
            patch.object(hybrid_pool_assembler, "HybridCacheController", MagicMock()),
            patch.object(
                hybrid_pool_assembler, "_get_allocator_type", return_value="default"
            ),
            patch.object(
                hybrid_pool_assembler, "get_memory", return_value=_memory_config()
            ),
        ):
            group, _ = hybrid_pool_assembler.build_hybrid_mamba_stack(
                params=params,
                kv_pool=kv_pool,
                mamba_pool=SimpleNamespace(layer_num=2, size=8),
                full_layer_mapping=dict(self.FULL_MAPPING),
                mamba_layer_mapping=dict(self.MAMBA_MAPPING),
                load_cache_event=None,
                storage_backend=None,
                use_mla=True,
                dsa_indexer=dsa_indexer,
            )
        return group

    def test_default_stack_is_kv_and_mamba(self):
        group = self._build(
            kv_pool=_dsa_pool(layer_num=3),
            draft_pool=_dsa_pool(layer_num=1),
            dsa_indexer=False,
        )
        self.assertEqual([e.name for e in group.entries], [PoolName.KV, PoolName.MAMBA])

    def test_indexer_entry_follows_kv_with_packed_draft(self):
        kv_pool = _dsa_pool(layer_num=3)
        draft_pool = _dsa_pool(layer_num=1)
        group = self._build(kv_pool=kv_pool, draft_pool=draft_pool, dsa_indexer=True)

        self.assertEqual(
            [e.name for e in group.entries],
            [PoolName.KV, PoolName.INDEXER, PoolName.MAMBA],
        )
        kv = group.entry_map[PoolName.KV]
        indexer = group.entry_map[PoolName.INDEXER]
        self.assertTrue(kv.is_primary_index_anchor)
        self.assertFalse(indexer.is_primary_index_anchor)
        self.assertIs(indexer.device_pool, kv_pool)
        # Transfer layer 5 is the packed MTP draft layer (dense layer 3).
        expected = [0, None, 1, None, 2, 3]
        self.assertEqual([kv.layer_mapper(t) for t in range(6)], expected)
        self.assertEqual([indexer.layer_mapper(t) for t in range(6)], expected)
        self.assertEqual(indexer.packed_draft_device_pools, (draft_pool,))
        self.assertEqual(kv.packed_draft_device_pools, (draft_pool,))

        host = indexer.host_pool
        kv_host = kv.host_pool
        self.assertIsInstance(host, _real_indexer_host_cls)
        self.assertEqual(host.target_layer_num, 3)
        self.assertEqual(host.layer_num, 4)
        self.assertEqual(kv_host.layer_num, 4)
        # Slots follow the KV host pool one to one.
        self.assertEqual((host.size, host.page_num), (kv_host.size, kv_host.page_num))
        # DSAIndexerPoolHost keeps one spare page past the KV host pool's.
        self.assertEqual(
            tuple(host.index_k_with_scale_buffer.shape),
            ((kv_host.size + 64 + 1) // 64, 4, 1, _INDEX_PAGE_BYTES),
        )
        self.assertEqual(host.get_size_per_token(), 4 * 132)
        # Target layers first, then the draft layer, as in the KV page.
        self.assertEqual(
            [b.data_ptr() for b in host.packed_device_index_buffers],
            [b.data_ptr() for b in kv_pool.index_k_with_scale_buffer]
            + [draft_pool.index_k_with_scale_buffer[0].data_ptr()],
        )

    def test_indexer_page_round_trip_keeps_layer_order(self):
        group = self._build(
            kv_pool=_dsa_pool(layer_num=3),
            draft_pool=_dsa_pool(layer_num=1),
            dsa_indexer=True,
        )
        host = group.entry_map[PoolName.INDEXER].host_pool
        page = torch.arange(4 * _INDEX_PAGE_BYTES, dtype=torch.int64) % 251
        page = page.to(torch.uint8)
        neighbour = host.get_data_page(64).clone()
        # The storage backends move a page as this flat view (layer-major).
        host.set_from_flat_data_page(2 * 64, page)
        self.assertTrue(torch.equal(host.get_data_page(2 * 64, flat=True), page))
        # The last 64 x 132 bytes of the page are the packed draft layer.
        self.assertTrue(
            torch.equal(
                host.index_k_with_scale_buffer[2, 3, 0],
                page[3 * _INDEX_PAGE_BYTES :],
            )
        )
        self.assertTrue(torch.equal(host.get_data_page(64), neighbour))

    def test_rejects_layers_that_share_top_k(self):
        with self.assertRaisesRegex(ValueError, "top-k"):
            self._build(
                kv_pool=_dsa_pool(layer_num=3, skip_topk_layers=[False, True, False]),
                draft_pool=_dsa_pool(layer_num=1),
                dsa_indexer=True,
            )

    def test_rejects_packed_draft_without_index_buffer(self):
        with self.assertRaisesRegex(ValueError, "MTP draft"):
            hybrid_pool_assembler._build_hybrid_dsa_indexer_host_pool(
                kv_pool=_dsa_pool(layer_num=3),
                kv_host_pool=SimpleNamespace(mtp_draft_device_pools=(object(),)),
            )


class TestHybridMambaDsaIndexerGlmHostSize(CustomTestCase):
    """Host bytes the index-K pool adds per TP rank on the GLM-5.3-Flash
    prefill server: --hicache-ratio 3 over a 14,478,976-token device pool,
    whose KV host pool logs 43,436,992 tokens (678,703 pages of 64). The
    index-K pool sizes itself (size + page + 1) // page = 678,704 pages."""

    KV_HOST_TOKENS = 43_436_992
    KV_HOST_PAGES = 678_703

    def _host(self, *, draft_layers):
        anchor = SimpleNamespace(
            page_size=64,
            size=self.KV_HOST_TOKENS,
            page_num=self.KV_HOST_PAGES,
            mtp_draft_device_pools=tuple(
                _dsa_pool(layer_num=1) for _ in range(draft_layers)
            ),
        )

        def meta_alloc(dims, dtype, device, pin_memory, allocator, **kwargs):
            return torch.empty(dims, dtype=dtype, device="meta")

        with (
            patch.dict(pool_host_dsa.ALLOC_MEMORY_FUNCS, {"cpu": meta_alloc}),
            patch.object(
                pool_host_dsa, "host_memory_budget_bytes", return_value=1 << 50
            ),
            patch.object(_real_indexer_host_cls, "clear", lambda self: None),
        ):
            return _real_indexer_host_cls(
                _dsa_pool(layer_num=11), anchor, "page_first", pin_memory=False
            )

    def test_glm_target_and_packed_draft(self):
        host = self._host(draft_layers=1)
        self.assertEqual(host.layer_num, 12)
        self.assertEqual(host.get_size_per_token(), 12 * 132)
        self.assertEqual(
            tuple(host.index_k_with_scale_buffer.shape),
            (self.KV_HOST_PAGES + 1, 12, 1, _INDEX_PAGE_BYTES),
        )
        # 68.80 GB per rank, next to 266.88 GB of KV and 107.08 GB of Mamba.
        self.assertEqual(host.index_k_with_scale_buffer.nbytes, 68_804_296_704)

    def test_glm_target_only(self):
        host = self._host(draft_layers=0)
        self.assertEqual(host.layer_num, 11)
        self.assertEqual(host.index_k_with_scale_buffer.nbytes, 63_070_605_312)


class TestMambaStrategyDsaIndexer(CustomTestCase):
    def _build(self, full_kv_pool):
        kvcache = MagicMock(spec=HybridLinearKVPool)
        kvcache.full_kv_pool = full_kv_pool
        kvcache.full_attention_layer_id_mapping = {0: 0, 2: 1}
        kvcache.use_mla = True
        params = MagicMock()
        params.req_to_token_pool.mamba_map = {1: 0}
        group = MagicMock()
        with patch.object(
            hybrid_pool_assembler,
            "build_hybrid_mamba_stack",
            return_value=(group, MagicMock()),
        ) as build_stack:
            result = _MambaStrategy().build(
                cache=MagicMock(),
                kvcache=kvcache,
                params=params,
                server_args=MagicMock(),
                load_cache_event=object(),
            )
        return build_stack.call_args.kwargs["dsa_indexer"], result

    def test_flag_off_keeps_kv_and_mamba_and_warns(self):
        with (
            envs.SGLANG_HICACHE_MAMBA_DSA_INDEXER.override(False),
            self.assertLogs(hybrid_pool_assembler.logger, level="WARNING") as logs,
        ):
            dsa_indexer, result = self._build(MagicMock(spec=DSATokenToKVPool))
        self.assertFalse(dsa_indexer)
        self.assertEqual(result.sidecars, [])
        self.assertEqual(result.pools_desc, "KV + MAMBA")
        self.assertIn("SGLANG_HICACHE_MAMBA_DSA_INDEXER", logs.output[0])

    def test_flag_on_registers_indexer_sidecar(self):
        with envs.SGLANG_HICACHE_MAMBA_DSA_INDEXER.override(True):
            dsa_indexer, result = self._build(MagicMock(spec=DSATokenToKVPool))
        self.assertTrue(dsa_indexer)
        self.assertEqual(
            result.sidecars,
            [
                SidecarPoolSpec(
                    pool_name=PoolName.INDEXER, indices_from_pool=PoolName.KV
                )
            ],
        )
        self.assertEqual(result.pools_desc, "KV + INDEXER + MAMBA")
        self.assertEqual(result.transfer_layer_num, 3)

    def test_flag_on_without_dsa_pool_is_unchanged(self):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        with envs.SGLANG_HICACHE_MAMBA_DSA_INDEXER.override(True):
            dsa_indexer, result = self._build(MagicMock(spec=MLATokenToKVPool))
        self.assertFalse(dsa_indexer)
        self.assertEqual(result.sidecars, [])
        self.assertEqual(result.pools_desc, "KV + MAMBA")


if __name__ == "__main__":
    unittest.main()
