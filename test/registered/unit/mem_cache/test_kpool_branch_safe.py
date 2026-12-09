"""SGLANG_KPOOL_BRANCH_SAFE: radix branches never share a kpool packed page.

GLM-5.3-Flash pools DSA index keys over 4 tokens and keeps the 64 pooled keys
of each 256-token group (page 64 x kpool 4) in the group's first page, the
packed page. A radix tree that shares prefixes page by page lets two requests
that diverge inside a group share that page: the later one's KV transfer sends
the other branch's pooled keys, and a request that extends from a mid-group
prefix overwrites the tree's copy that another branch reads.

These tests drive the real UnifiedRadixCache (Full + Mamba, page 64, Mamba
extra buffer, Mamba states per path 1) and the real prefill Mamba tracker
through a P/D prefill's steps: match with Mamba copy-on-write, extend, track,
cache_unfinished_req (after which the KV transfer reads the row), release.
A pooled-key model records which tokens' keys each packed page slot holds, so
a check reads a row the way the indexer does.

- flag on: in the sequential, concurrent and resend orders no row reads a
  pooled key of another branch, and the two branches' packed pages of the
  divergence group differ;
- flag off: the same orders reproduce the shared packed page and the wrong
  reads that the fix removes;
- a divergence on a group boundary is clean with the flag on or off.
"""

import os
import shutil
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.disaggregation.prefill import kpool_branch_safe_send_end
from sglang.srt.environ import envs
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import match_prefix_for_req
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import release_kv_cache
from sglang.srt.mem_cache.hicache_storage import (
    HiCacheFile,
    HiCacheStorageConfig,
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.hybrid_cache import hybrid_cache_controller
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.unified_cache import unified_tree_core
from sglang.srt.mem_cache.unified_cache.components.tree_component import (
    ComponentType,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.utils import (
    compute_node_hash_values,
    get_hash_str,
    kpool_storage_keys,
)
from sglang.srt.runtime_context import (
    get_exec,
    kpool_branch_safe_status,
    kpool_branch_unit,
    mamba_checkpoint_grid,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PAGE = 64
KPOOL = 4
GROUP = PAGE * KPOOL
NUM_LAYERS = 8
FULL_LAYERS = (3, 7)


def _model_config(kpool: int = KPOOL):
    """Patch the model config kpool_branch_safe_status reads (the dummy model
    has none) with GLM-5.3-Flash's DSA index pooling; kpool 1 is no pooling."""
    hf = SimpleNamespace(index_kpool=kpool, index_kpool_compress=True)
    return patch(
        "sglang.srt.arg_groups.model_override_base.model_config_of",
        return_value=SimpleNamespace(hf_config=hf, hf_text_config=hf),
    )


def _pool_sig(tokens, j: int) -> int:
    """The pooled key of pool j (tokens [4j, 4j + 4)) is a function of the
    tokens up to its end (causal attention)."""
    return hash(tuple(tokens[: KPOOL * j + KPOOL]))


class _PrefillCell:
    """One P/D prefill's radix cache and pools, plus the pooled-key model."""

    def __init__(self, branch_safe: bool, storage_hashes: bool = False):
        self._env = patch.dict(
            os.environ, {"SGLANG_KPOOL_BRANCH_SAFE": "1" if branch_safe else "0"}
        )
        self._env.start()
        # The GLM group, read off the model config; unread while the flag is off.
        self._model_config = _model_config()
        self._model_config.start()
        # One Mamba state per root-to-tail path, as a GLM-5.3-Flash prefill keeps.
        server_args = ServerArgs(
            model_path="dummy", page_size=PAGE, mamba_max_states_per_path=1
        )
        server_args._mamba_cache_chunk_size = PAGE
        set_global_server_args_for_scheduler(server_args)

        non_full = [i for i in range(NUM_LAYERS) if i not in FULL_LAYERS]
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            shape = Mamba2StateShape.create(
                tp_world_size=1,
                intermediate_size=64,
                n_groups=1,
                num_heads=2,
                head_dim=16,
                state_size=16,
                conv_kernel=4,
            )
            cache_params = Mamba2CacheParams(shape=shape, layers=non_full)
        self.pool = HybridReqToTokenPool(
            size=16,
            mamba_size=64,
            mamba_spec_state_size=16,
            max_context_len=4096,
            device="cpu",
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=non_full,
            enable_mamba_extra_buffer=True,
            # The draft-verify scratch is allocated on CUDA only.
            speculative_num_draft_tokens=None,
        )
        kv_size = 128 * PAGE
        kv_pool = HybridLinearKVPool(
            size=kv_size,
            dtype=torch.bfloat16,
            page_size=PAGE,
            head_num=1,
            head_dim=8,
            full_attention_layer_ids=list(FULL_LAYERS),
            device="cpu",
            enable_memory_saver=False,
            mamba_pool=self.pool.mamba_pool,
        )
        with envs.SGLANG_DEBUG_MEMORY_POOL.override(True):
            self.allocator = PagedTokenToKVPoolAllocator(
                size=kv_size,
                page_size=PAGE,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=kv_pool,
                need_sort=False,
            )
        self.cache = UnifiedRadixCache(
            CacheInitParams(
                req_to_token_pool=self.pool,
                token_to_kv_pool_allocator=self.allocator,
                page_size=PAGE,
                disable=False,
                tree_components=(ComponentType.FULL, ComponentType.MAMBA),
                enable_mamba_extra_buffer=True,
            )
        )
        self.kv_free0 = self.allocator.available_size()
        self.mamba_free0 = self.pool.mamba_allocator.available_size()
        # (packed page, slot) -> signature of the pooled key it holds.
        self.packed: dict[tuple[int, int], int] = {}
        # Pages each request allocated itself (the ones it computes into).
        self.fresh_pages: dict[str, set[int]] = {}
        self._rid = 0
        if storage_hashes:
            # Nodes carry their storage page keys, as with a storage backend
            # attached (the file store itself is driven by the test).
            self.cache.tree_core.enable_storage = True

    def close(self):
        self._model_config.stop()
        self._env.stop()

    # ---- the pooled-key model (kpool_fp8_index.compute_pooled_write_locs) ----

    @staticmethod
    def _packed_page(row: torch.Tensor, j: int) -> int:
        # Pool j's key lives in page 4 x floor(j / 64) of the row, slot j % 64.
        return int(row[(j // PAGE) * GROUP]) // PAGE

    def _write_pools(self, row, tokens, start: int, end: int):
        for j in range(start // KPOOL, end // KPOOL):
            self.packed[(self._packed_page(row, j), j % PAGE)] = _pool_sig(tokens, j)

    def wrong_reads(self, row, tokens) -> list[int]:
        """Pools whose key, read through this row, is not this request's."""
        return [
            j
            for j in range(len(tokens) // KPOOL)
            if self.packed.get((self._packed_page(row, j), j % PAGE))
            != _pool_sig(tokens, j)
        ]

    # ---- one request's P/D prefill steps ----

    def admit(self, tokens: list[int]) -> Req:
        sp = SamplingParams(temperature=0, max_new_tokens=1)
        req = Req(
            rid=f"r{self._rid}",
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=sp,
        )
        self._rid += 1
        req.mamba_branching_seqlen = None
        # As init_next_round_input: at least the last token is computed.
        match_prefix_for_req(
            self.cache,
            req,
            token_ids=array("q", tokens[:-1]),
            cow_mamba=True,
            include_req=True,
        )
        assert self.pool.alloc([req]) is not None
        self.cache.inc_lock_ref(req.last_node)
        req.skip_lock_node_ids = {}
        req.swa_uuid_for_lock = None

        prefix_len = len(req.prefix_indices)
        n = len(tokens)
        need = -(-n // PAGE) * PAGE - prefix_len
        fresh = self.allocator.alloc(need)
        assert fresh is not None
        self.fresh_pages[req.rid] = set((fresh[::PAGE] // PAGE).tolist())
        row_idx = req.kv.req_pool_idx
        self.pool.write((row_idx, slice(0, prefix_len)), req.prefix_indices)
        self.pool.write((row_idx, slice(prefix_len, n)), fresh[: n - prefix_len])
        req.set_extend_range(prefix_len, n)
        req._refresh_fill_ids()
        req.kv.kv_committed_len = n
        req.kv.kv_allocated_len = n
        req.kv.cache_protected_len = prefix_len
        return req

    def forward(self, req: Req) -> list[int]:
        """The extend: track the Mamba state with the real prefill tracker and
        write the pooled keys from the prefix end. Returns the pools the
        prefill's own read got wrong."""
        batch = ScheduleBatch(reqs=[req])
        batch.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(mamba_chunk_size=PAGE)
        )
        batch.tree_cache = self.cache
        batch.req_to_token_pool = self.pool
        batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
        tokens = list(req.origin_input_ids)
        row = self.pool.req_to_token[req.kv.req_pool_idx, : len(tokens)].clone()
        self._write_pools(row, tokens, req.extend_range.start, len(tokens))
        return self.wrong_reads(row, tokens)

    def cache_after_forward(self, req: Req) -> tuple[torch.Tensor, list[int]]:
        """process_batch_result_disagg_prefill: cache_unfinished_req, then the
        KV transfer reads the row. Returns the row and the pools a decode that
        receives it reads wrong."""
        self.cache.cache_unfinished_req(req)
        tokens = list(req.origin_input_ids)
        row = self.pool.req_to_token[req.kv.req_pool_idx, : len(tokens)].clone()
        return row, self.wrong_reads(row, tokens)

    def release(self, req: Req):
        release_kv_cache(req, self.cache)

    def run(self, tokens) -> "_Sent":
        req = self.admit(tokens)
        prefix_len = len(req.prefix_indices)
        prefill_wrong = self.forward(req)
        row, sent_wrong = self.cache_after_forward(req)
        own = self.fresh_pages[req.rid]
        self.release(req)
        return _Sent(tokens, prefix_len, row, prefill_wrong, sent_wrong, own)

    def run_together(self, tokens_a, tokens_b) -> tuple["_Sent", "_Sent"]:
        """Both requests matched before either inserts (one prefill batch)."""
        req_a = self.admit(tokens_a)
        req_b = self.admit(tokens_b)
        out = []
        pre = []
        for req in (req_a, req_b):
            pre.append(len(req.prefix_indices))
            out.append(self.forward(req))
        sent = []
        for req, tokens, prefill_wrong, prefix_len in zip(
            (req_a, req_b), (tokens_a, tokens_b), out, pre
        ):
            row, sent_wrong = self.cache_after_forward(req)
            own = self.fresh_pages[req.rid]
            sent.append(_Sent(tokens, prefix_len, row, prefill_wrong, sent_wrong, own))
        for req in (req_a, req_b):
            self.release(req)
        return sent[0], sent[1]

    def drain_and_check(self, test: unittest.TestCase):
        """Every page and Mamba slot comes back once the tree is evicted."""
        self.cache.evict(EvictParams(num_tokens=10**9, mamba_num=10**9))
        self.cache.sanity_check()
        test.assertEqual(self.cache.evictable_size(), 0)
        test.assertEqual(self.allocator.available_size(), self.kv_free0)
        test.assertEqual(self.pool.mamba_allocator.available_size(), self.mamba_free0)


class _Sent(SimpleNamespace):
    """What one request's KV transfer sent: its row after cache_unfinished_req."""

    def __init__(self, tokens, prefix_len, row, prefill_wrong, sent_wrong, own):
        super().__init__(
            tokens=tokens,
            prefix_len=prefix_len,
            row=row,
            prefill_wrong=prefill_wrong,
            sent_wrong=sent_wrong,
            own_pages=own,
        )

    def packed_page(self, pos: int) -> int:
        return int(self.row[pos // GROUP * GROUP]) // PAGE

    def sends_own_packed_page(self, pos: int) -> bool:
        """Whether the packed page of pos's group is one this request
        allocated and computed (not a page the tree or another request holds).
        Pages released earlier may come back with the same number, so page
        identity across requests that did not overlap in time says nothing."""
        return self.packed_page(pos) in self.own_pages

    @property
    def wrong(self) -> bool:
        return bool(self.prefill_wrong or self.sent_wrong)


def _pair(shared: int, tail: int = 150, seed: int = 0):
    """Two prompts sharing exactly ``shared`` tokens. Different seeds give
    pairs with no common first page."""
    base = [10_000 * (seed + 1) + i for i in range(shared)]
    a = base + [1_000_000 + i for i in range(tail)]
    b = base + [2_000_000 + i for i in range(tail)]
    return a, b


# Divergence points: M diverges in a group's second, third or fourth page,
# at a page boundary (d 0) or inside a page (d 20); C diverges on the group
# boundary (the divergence page is the group's packed page).
MID_GROUP = [GROUP * 3 + PAGE * k + d for k in (1, 2, 3) for d in (0, 20)]
ON_BOUNDARY = [GROUP * 3 + d for d in (0, 20)]


class _Scenarios:
    """The request orders checked for one pair; returns every _Sent."""

    @staticmethod
    def sequential(cell, a, b):
        # A, then B, then each again, then A once more.
        sa = cell.run(a)
        sb = cell.run(b)
        sa2 = cell.run(a)
        sb2 = cell.run(b)
        sa3 = cell.run(a)
        return {"A": sa, "B": sb, "A2": sa2, "B2": sb2, "A3": sa3}

    @staticmethod
    def concurrent(cell, a, b):
        sa, sb = cell.run_together(a, b)
        sa2, sb2 = cell.run_together(a, b)
        sa3 = cell.run(a)
        sb3 = cell.run(b)
        return {"A": sa, "B": sb, "A2": sa2, "B2": sb2, "A3": sa3, "B3": sb3}


class TestKpoolBranchSafe(unittest.TestCase):
    def _cell(self, on: bool) -> _PrefillCell:
        cell = _PrefillCell(branch_safe=on)
        self.addCleanup(cell.close)
        return cell

    def _run(self, on: bool, order: str, shared: int):
        cell = self._cell(on)
        a, b = _pair(shared)
        sent = getattr(_Scenarios, order)(cell, a, b)
        cell.drain_and_check(self)
        return sent

    # Flag on: no branch reads the other's pooled keys, in any order.
    def test_on_mid_group_divergence_never_reads_the_other_branch(self):
        for order in ("sequential", "concurrent"):
            for shared in MID_GROUP:
                with self.subTest(order=order, shared=shared):
                    sent = self._run(True, order, shared)
                    for name, s in sent.items():
                        self.assertEqual(s.prefill_wrong, [], name)
                        self.assertEqual(s.sent_wrong, [], name)
                        # Every prefix the tree hands out is a whole group,
                        # so no extend rewrites a page the tree shares.
                        self.assertEqual(s.prefix_len % GROUP, 0, name)
                    group0 = shared // GROUP * GROUP
                    for name, s in sent.items():
                        # A request whose prefix stops at or before the
                        # divergence group computes that group into its own
                        # packed page and sends it (beyond it, the tree's page
                        # is its own branch's, which the read check covers).
                        if s.prefix_len <= group0:
                            self.assertTrue(s.sends_own_packed_page(group0), name)
                    if order == "concurrent":
                        # Live at the same time: two different pages.
                        for x, y in (("A", "B"), ("A2", "B2")):
                            self.assertNotEqual(
                                sent[x].packed_page(group0),
                                sent[y].packed_page(group0),
                                (x, y),
                            )
                    # The whole groups before the divergence are still shared.
                    self.assertEqual(sent["B2"].prefix_len >= group0, True)

    # Flag off: the same orders reproduce the shared packed page.
    def test_off_mid_group_divergence_shares_the_packed_page(self):
        for shared in MID_GROUP:
            group0 = shared // GROUP * GROUP
            with self.subTest(order="sequential", shared=shared):
                sent = self._run(False, "sequential", shared)
                # B's first answer: B computed the group into its own page, but
                # its row now holds the tree's (A's) packed page instead.
                self.assertEqual(sent["B"].prefix_len, 0)
                self.assertFalse(sent["B"].sends_own_packed_page(group0))
                self.assertEqual(sent["B"].prefill_wrong, [])
                self.assertNotEqual(sent["B"].sent_wrong, [])
                # B2 extends from B's mid-group state and rewrites A's page,
                # which A3 then reads.
                self.assertNotEqual(sent["B2"].prefix_len % GROUP, 0)
                self.assertNotEqual(sent["A3"].sent_wrong, [])
            with self.subTest(order="concurrent", shared=shared):
                sent = self._run(False, "concurrent", shared)
                # The later insert (B) keeps the tree's copy, A's.
                self.assertFalse(sent["B"].sends_own_packed_page(group0))
                self.assertEqual(
                    sent["B"].packed_page(group0), sent["A"].packed_page(group0)
                )
                self.assertNotEqual(sent["B"].sent_wrong, [])
                self.assertTrue(any(s.wrong for s in sent.values()))

    # A divergence on a group boundary is clean either way.
    def test_group_boundary_divergence_is_clean_on_and_off(self):
        for on in (False, True):
            for order in ("sequential", "concurrent"):
                for shared in ON_BOUNDARY:
                    with self.subTest(on=on, order=order, shared=shared):
                        sent = self._run(on, order, shared)
                        for name, s in sent.items():
                            self.assertFalse(s.wrong, name)
                        group0 = shared // GROUP * GROUP
                        for name, s in sent.items():
                            if s.prefix_len <= group0:
                                self.assertTrue(s.sends_own_packed_page(group0), name)
                        if order == "concurrent":
                            self.assertNotEqual(
                                sent["A"].packed_page(group0),
                                sent["B"].packed_page(group0),
                            )

    def _chunked(self, cell, tokens, first_chunk_pages: int = 5):
        """Prefill ``tokens`` in two chunks, the first ending inside a group
        (chunks end on pages); returns the two tracked state positions."""
        req = cell.admit(tokens)
        prefix_len = len(req.prefix_indices)
        chunk_end = prefix_len + first_chunk_pages * PAGE
        self.assertNotEqual(chunk_end % GROUP, 0)
        batch = ScheduleBatch(reqs=[req])
        batch.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(mamba_chunk_size=PAGE)
        )
        batch.tree_cache = cell.cache
        batch.req_to_token_pool = cell.pool
        tracked = []
        req.set_extend_range(prefix_len, chunk_end)
        req._refresh_fill_ids()
        req.kv.kv_committed_len = chunk_end
        batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
        tracked.append(req.kv.mamba_last_track_seqlen)
        cell.cache.cache_unfinished_req(req, chunked=True)
        self.assertEqual(req.kv.cache_protected_len % GROUP, 0)
        # Second chunk from the page-aligned, mid-group chunk end
        # (cache_unfinished_req left the whole first chunk as the prefix).
        self.assertEqual(len(req.prefix_indices), chunk_end)
        req.set_extend_range(chunk_end, len(tokens))
        req._refresh_fill_ids()
        req.kv.kv_committed_len = len(tokens)
        batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
        tracked.append(req.kv.mamba_last_track_seqlen)
        cell.cache.cache_unfinished_req(req)
        cell.release(req)
        return tracked

    def test_on_chunked_prefill_keeps_states_on_groups(self):
        """A chunk ending inside a group still caches a whole-group prefix and
        puts its states on group boundaries, with or without a branching
        state in the second chunk."""
        cell = self._cell(True)
        fresh = [5_000_000 + i for i in range(GROUP * 4 + 42)]
        # No branching: the second chunk's state is the prompt's group floor
        # (counted from the prefix it would be 320 + 2 x 256 = 832).
        self.assertEqual(self._chunked(cell, fresh), [GROUP, GROUP * 4])
        a, b = _pair(GROUP * 3 + PAGE * 2 + 20)
        cell.run(a)
        # B branches from A at the divergence group's floor (768).
        self.assertEqual(self._chunked(cell, b), [GROUP, GROUP * 3])
        cell.drain_and_check(self)

    def test_on_full_only_cache_frees_the_unkept_tail(self):
        """Without Mamba the insert length is the request's own; the cache
        must cut it to whole groups itself and free the rest, not leave the
        pages between the group floor and the page floor to nobody."""
        with patch.dict(os.environ, {"SGLANG_KPOOL_BRANCH_SAFE": "1"}), _model_config():
            server_args = ServerArgs(model_path="dummy", page_size=PAGE)
            set_global_server_args_for_scheduler(server_args)
            pool = ReqToTokenPool(
                size=4, max_context_len=2048, device="cpu", enable_memory_saver=False
            )
            kv_size = 32 * PAGE
            kv_pool = MHATokenToKVPool(
                size=kv_size,
                page_size=PAGE,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=8,
                layer_num=2,
                device="cpu",
                enable_memory_saver=False,
            )
            allocator = PagedTokenToKVPoolAllocator(
                size=kv_size,
                page_size=PAGE,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=kv_pool,
                need_sort=False,
            )
            cache = UnifiedRadixCache(
                CacheInitParams(
                    req_to_token_pool=pool,
                    token_to_kv_pool_allocator=allocator,
                    page_size=PAGE,
                    disable=False,
                    tree_components=(ComponentType.FULL,),
                )
            )
            free0 = allocator.available_size()
            n = GROUP + PAGE + 10  # group floor 256, page floor 320
            req = Req(
                rid="full-only",
                origin_input_text="",
                origin_input_ids=array("q", range(1, n + 1)),
                sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
            )
            pool.alloc([req])
            kv = allocator.alloc(-(-n // PAGE) * PAGE)
            pool.write((req.kv.req_pool_idx, slice(0, n)), kv[:n])
            req.kv.kv_committed_len = n
            req.kv.kv_allocated_len = n
            req.kv.cache_protected_len = 0
            req.last_node = cache.root_node_handle()
            req.swa_uuid_for_lock = None
            req.skip_lock_node_ids = {}
            cache.inc_lock_ref(req.last_node)
            release_kv_cache(req, cache)
            self.assertEqual(cache.evictable_size(), GROUP)
            cache.evict(EvictParams(num_tokens=10**9))
            self.assertEqual(allocator.available_size(), free0)


class TestChunkedSendKeepsSentPages(unittest.TestCase):
    """A chunked P/D prefill sends a non-final chunk before its next insert.
    Under the flag the tree keeps only whole groups, so the chunk's last pages
    up to its page floor can be the request's own; if another request with the
    same prefix inserts those tokens first, the next insert frees them as
    duplicates while the transfer may still read them. The send must stop at
    what the tree holds under the request's lock."""

    def _run(self, on: bool):
        cell = _PrefillCell(branch_safe=on)
        self.addCleanup(cell.close)
        self.assertEqual(get_exec().mamba.mamba_max_states_per_path, 1)
        tokens = [7_000_000 + i for i in range(GROUP * 4 + 42)]
        # B: first chunk of 5 pages (ends inside group 1), then the send.
        b = cell.admit(tokens)
        chunk_end = 5 * PAGE
        batch = ScheduleBatch(reqs=[b])
        batch.model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(mamba_chunk_size=PAGE)
        )
        batch.tree_cache = cell.cache
        batch.req_to_token_pool = cell.pool
        b.set_extend_range(0, chunk_end)
        b._refresh_fill_ids()
        b.kv.kv_committed_len = chunk_end
        batch._mamba_radix_cache_v2_req_prepare_for_extend(b)
        cell.cache.cache_unfinished_req(b, chunked=True)
        page_floor = chunk_end - chunk_end % PAGE  # send_kv_chunk's page rule
        end = kpool_branch_safe_send_end(cell.cache, b, page_floor)
        row = cell.pool.req_to_token[b.kv.req_pool_idx]
        in_flight = set((row[0:end:PAGE] // PAGE).tolist())
        unclamped = set((row[0:page_floor:PAGE] // PAGE).tolist())
        # A: the same prompt, matched on B's first chunk, inserted first.
        cell.run(tokens)
        # B's second (last) chunk and its insert.
        b.set_extend_range(chunk_end, len(tokens))
        b._refresh_fill_ids()
        b.kv.kv_committed_len = len(tokens)
        batch._mamba_radix_cache_v2_req_prepare_for_extend(b)
        cell.cache.cache_unfinished_req(b)
        free = set(cell.allocator.get_all_free_pages().tolist())
        cell.release(b)
        cell.drain_and_check(self)
        return end, in_flight & free, unclamped & free

    def test_on_send_stops_at_the_locked_tree_prefix(self):
        end, freed_in_flight, freed_if_unclamped = self._run(True)
        self.assertEqual(end, GROUP)
        self.assertEqual(freed_in_flight, set())
        # Without the clamp the page [256, 320) would have been sent and then
        # freed by B's second insert (the reviewed defect).
        self.assertNotEqual(freed_if_unclamped, set())

    def test_off_send_end_is_unchanged(self):
        end, freed_in_flight, _ = self._run(False)
        self.assertEqual(end, 5 * PAGE)
        self.assertEqual(freed_in_flight, set())


_SIG_MASK = (1 << 63) - 1


class _FileStore:
    """A real file L3 store (HiCacheFile) plus the real storage hit query
    (HybridCacheController._storage_hit_query) on a bare controller."""

    def __init__(self, test: unittest.TestCase, group_pages: int):
        d = tempfile.mkdtemp(prefix="kpool-l3-")
        test.addCleanup(shutil.rmtree, d, True)
        cfg = HiCacheStorageConfig(
            tp_rank=0,
            tp_size=1,
            pp_rank=0,
            pp_size=1,
            attn_cp_rank=0,
            attn_cp_size=1,
            is_mla_model=True,
            enable_storage_metrics=False,
            is_page_first_layout=True,
            model_name="glm",
            extra_config=None,
        )
        self.backend = HiCacheFile(cfg, file_path=d)
        ctl = HybridCacheController.__new__(HybridCacheController)
        ctl.page_size = PAGE
        ctl.storage_backend = self.backend
        ctl.get_hash_str = get_hash_str
        ctl.kpool_group_pages = group_pages
        self.ctl = ctl

    # ---- write: every tree node, its pages under node.hash_value ----

    @staticmethod
    def _page_bytes(cell, page_id: int) -> torch.Tensor:
        """A page as the pooled-key model holds it: slot -> pooled key."""
        return torch.tensor(
            [cell.packed.get((page_id, slot), 0) & _SIG_MASK for slot in range(PAGE)],
            dtype=torch.int64,
        )

    def write_tree(self, cell):
        """Back up every node in insertion order (parents first), the way
        write-through then storage backup does: one key per page, the Mamba
        state under the node's last page key. The file backend does not
        overwrite a key it already has."""
        tree = cell.cache.tree_core
        stack = [tree.root_node]
        while stack:
            node = stack.pop(0)
            stack.extend(node.children.values())
            if node is tree.root_node:
                continue
            keys = node.hash_value
            assert keys is not None and len(keys) * PAGE == len(node.key)
            value = node.component_data[ComponentType.FULL].value
            for k, key in enumerate(keys):
                page_id = int(value[k * PAGE]) // PAGE
                self.backend.set(key, self._page_bytes(cell, page_id))
            if node.component_data[ComponentType.MAMBA].value is not None:
                self.backend.set(
                    f"{keys[-1]}.{PoolName.MAMBA.value}",
                    torch.zeros(8, dtype=torch.int64),
                )

    # ---- read: the storage hit query, then each group's packed page ----

    def query(self, tokens, with_mamba: bool = True):
        # Page-aligned only: the query itself must read whole groups (the
        # cache also aligns its prefetch span to the tree's unit).
        op = SimpleNamespace(
            token_ids=RadixKey(array("q", tokens)).page_aligned(PAGE),
            last_hash=None,
            prefix_keys=None,
            pool_transfers=(
                [
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        keys=["__placeholder__"],
                        hit_policy=PoolHitPolicy.TRAILING_PAGES,
                    )
                ]
                if with_mamba
                else None
            ),
            pool_storage_result=PoolTransferResult.empty(),
        )
        return self.ctl._storage_hit_query(op)

    def wrong_groups(self, tokens, keys, hit_tokens) -> list[int]:
        """Groups whose restored packed page holds pooled keys that are not
        this request's."""
        wrong = []
        for g in range(hit_tokens // GROUP):
            got = self.backend.get(
                keys[g * KPOOL], torch.empty(PAGE, dtype=torch.int64)
            )
            want = torch.tensor(
                [
                    _pool_sig(tokens, g * PAGE + slot) & _SIG_MASK
                    for slot in range(PAGE)
                ],
                dtype=torch.int64,
            )
            if got is None or not torch.equal(got, want):
                wrong.append(g)
        return wrong


class TestKpoolBranchSafeFileStore(unittest.TestCase):
    """SSD stage (file L3) under SGLANG_KPOOL_BRANCH_SAFE: two branches that
    diverge inside a group, backed up to the file store and restored."""

    def _branches(self, on: bool, order: str, shared: int):
        cell = _PrefillCell(branch_safe=on, storage_hashes=True)
        self.addCleanup(cell.close)
        # A tail long enough that each branch's node runs past the group
        # after the divergence group.
        a, b = _pair(shared, tail=300)
        getattr(_Scenarios, order)(cell, a, b)
        return cell, a, b

    def test_each_branch_restores_its_own_packed_page(self):
        for order in ("sequential", "concurrent"):
            for shared in MID_GROUP + ON_BOUNDARY:
                with self.subTest(order=order, shared=shared):
                    cell, a, b = self._branches(True, order, shared)
                    store = _FileStore(self, GROUP // PAGE)
                    store.write_tree(cell)
                    for tokens in (a, b):
                        keys, hit = store.query(tokens)
                        # Restored up to the node end of the branch, a group
                        # boundary past the divergence group.
                        self.assertEqual(hit % GROUP, 0)
                        self.assertGreater(hit, shared // GROUP * GROUP)
                        self.assertEqual(store.wrong_groups(tokens, keys, hit), [])
                    cell.drain_and_check(self)

    def test_page_keys_alone_restore_the_other_branch(self):
        """Before the fix: the same tree, keyed by the plain page chain, hands
        the later branch the earlier branch's packed page."""
        identity = lambda chain, group_pages: chain  # noqa: E731
        with (
            patch.object(unified_tree_core, "kpool_storage_keys", identity),
            patch.object(hybrid_cache_controller, "kpool_storage_keys", identity),
        ):
            cell, a, b = self._branches(True, "sequential", MID_GROUP[0])
            store = _FileStore(self, GROUP // PAGE)
            store.write_tree(cell)
            keys, hit = store.query(a)
            self.assertEqual(store.wrong_groups(a, keys, hit), [])
            keys, hit = store.query(b)
            self.assertEqual(store.wrong_groups(b, keys, hit), [MID_GROUP[0] // GROUP])
        cell.drain_and_check(self)

    def test_partial_group_in_store_restores_to_the_group_floor(self):
        cell, a, _ = self._branches(True, "sequential", MID_GROUP[0])
        store = _FileStore(self, GROUP // PAGE)
        store.write_tree(cell)
        keys, hit = store.query(a, with_mamba=False)
        self.assertEqual(hit, len(a) // GROUP * GROUP)
        # Drop the last two pages of the last stored group: the KV pages run
        # into the middle of that group, the restored prefix stops before it.
        last = hit // PAGE
        for key in keys[last - 2 : last]:
            os.remove(
                os.path.join(
                    store.backend.file_path,
                    f"{store.backend._get_component_key(key)}.bin",
                )
            )
        _, hit2 = store.query(a, with_mamba=False)
        self.assertEqual(hit2, hit - GROUP)
        cell.drain_and_check(self)

    def test_off_keys_and_query_are_the_page_chain(self):
        """Flag off: node keys and the query's keys are the plain page chain,
        and the restored length is not cut to groups."""
        cell, a, b = self._branches(False, "sequential", MID_GROUP[0])
        tree = cell.cache.tree_core
        stack = list(tree.root_node.children.values())
        while stack:
            node = stack.pop()
            stack.extend(node.children.values())
            self.assertEqual(node.hash_value, compute_node_hash_values(node, PAGE))
        store = _FileStore(self, 0)
        store.write_tree(cell)
        for tokens in (a, b):
            keys, hit = store.query(tokens, with_mamba=False)
            n = len(tokens) // PAGE * PAGE
            chain = get_hash_str(RadixKey(array("q", tokens[:n])), None, page_size=PAGE)
            self.assertGreater(hit, 0)
            self.assertEqual(keys, chain[: hit // PAGE])
        # A's node ends on its last page (no group cut): 64-token granularity.
        self.assertEqual(store.query(a, with_mamba=False)[1], len(a) // PAGE * PAGE)
        cell.drain_and_check(self)

    def test_storage_guard(self):
        """Storage under the flag: the file backend with the Mamba component
        and without KV events; anything else is refused."""
        server_args = ServerArgs(model_path="dummy", page_size=PAGE)
        set_global_server_args_for_scheduler(server_args)
        file_backend = HiCacheFile.__new__(HiCacheFile)
        cases = [
            ("file+mamba", file_backend, True, False, None),
            ("other backend", object(), True, False, ValueError),
            ("no mamba", file_backend, False, False, ValueError),
            ("kv events", file_backend, True, True, ValueError),
        ]
        for name, backend, mamba, events, err in cases:
            with self.subTest(name):
                cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                cache.tree_core = SimpleNamespace(
                    branch_unit=GROUP,
                    page_size=PAGE,
                    enable_storage=False,
                    kv_events=SimpleNamespace(enabled=events),
                )
                cache.cache_controller = SimpleNamespace(storage_backend=backend)
                cache.is_mamba_enabled = mamba
                if err is None:
                    cache.enable_storage = True
                    self.assertTrue(cache.tree_core.enable_storage)
                else:
                    with self.assertRaises(err):
                        cache.enable_storage = True
                    self.assertFalse(cache.tree_core.enable_storage)
        cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
        cache.tree_core = SimpleNamespace(branch_unit=GROUP, page_size=PAGE)
        with self.assertRaises(ValueError):
            cache.init_cache_linker(object())


class TestKpoolStorageKeys(unittest.TestCase):
    def test_only_packed_pages_change_and_off_is_identity(self):
        a = [5_000_000 + i for i in range(2 * GROUP)]
        b = a[: GROUP + 2 * PAGE] + [9_000_000 + i for i in range(GROUP - 2 * PAGE)]
        ca, cb = (get_hash_str(t, None, page_size=PAGE) for t in (a, b))
        ka, kb = kpool_storage_keys(ca, KPOOL), kpool_storage_keys(cb, KPOOL)
        self.assertEqual(kpool_storage_keys(ca, 0), ca)
        for i in range(len(ca)):
            if i % KPOOL:
                self.assertEqual(ka[i], ca[i])
            else:
                self.assertNotIn(ka[i], ca)
        # Same group tokens: same keys. Group 1 diverges in its third page:
        # its first page shares the chain hash but not the packed key.
        self.assertEqual(ka[0], kb[0])
        self.assertEqual(ca[KPOOL], cb[KPOOL])
        self.assertNotEqual(ka[KPOOL], kb[KPOOL])


class TestBranchUnitFromModelConfig(unittest.TestCase):
    """The unit read off the HF config (no pre-seeded value)."""

    def _status(self, hf, text=None, **fields):
        server_args = ServerArgs(model_path="dummy", page_size=PAGE, **fields)
        set_global_server_args_for_scheduler(server_args)
        model_config = SimpleNamespace(hf_config=hf, hf_text_config=text or hf)
        with (
            patch.dict(os.environ, {"SGLANG_KPOOL_BRANCH_SAFE": "1"}),
            patch(
                "sglang.srt.arg_groups.model_override_base.model_config_of",
                return_value=model_config,
            ),
        ):
            return kpool_branch_safe_status(PAGE)

    def test_glm_config_gives_the_group(self):
        glm = SimpleNamespace(index_kpool=4, index_kpool_compress=True)
        self.assertEqual(self._status(glm), (GROUP, ""))
        # The DSA fields on the text config of a wrapper config.
        self.assertEqual(self._status(SimpleNamespace(), glm), (GROUP, ""))

    def test_no_compression_or_no_pooling_is_inactive(self):
        for hf in (
            SimpleNamespace(index_kpool=4, index_kpool_compress=False),
            SimpleNamespace(index_kpool=1, index_kpool_compress=True),
            SimpleNamespace(),
        ):
            with self.subTest(hf=hf):
                unit, reason = self._status(hf)
                self.assertEqual(unit, 0)
                self.assertIn("kpool", reason)

    def test_decode_without_radix_cache_is_inactive(self):
        glm = SimpleNamespace(index_kpool=4, index_kpool_compress=True)
        unit, reason = self._status(glm, disaggregation_mode="decode")
        self.assertEqual(unit, 0)
        self.assertIn("decode", reason)


class TestBranchUnitResolution(unittest.TestCase):
    def _unit(self, env: str, kpool: int):
        server_args = ServerArgs(model_path="dummy", page_size=PAGE)
        server_args._mamba_cache_chunk_size = PAGE
        set_global_server_args_for_scheduler(server_args)
        with (
            patch.dict(os.environ, {"SGLANG_KPOOL_BRANCH_SAFE": env}),
            _model_config(kpool),
        ):
            return kpool_branch_unit(PAGE), mamba_checkpoint_grid(PAGE)

    def test_off_keeps_the_page(self):
        self.assertEqual(self._unit("0", KPOOL), (0, PAGE))

    def test_on_widens_to_the_group(self):
        self.assertEqual(self._unit("1", KPOOL), (GROUP, GROUP))

    def test_on_without_kpool_keeps_the_page(self):
        self.assertEqual(self._unit("1", 1), (0, PAGE))

    def test_off_tree_is_unchanged(self):
        cell = _PrefillCell(branch_safe=False)
        self.addCleanup(cell.close)
        self.assertEqual(cell.cache.tree_core.branch_unit, PAGE)
        self.assertEqual(cell.cache.branch_unit, PAGE)

    def test_on_refuses_what_splits_on_pages(self):
        """The active check refuses an SWA component and a tree core without
        the group unit (both would split nodes on pages)."""
        server_args = ServerArgs(model_path="dummy", page_size=PAGE)
        set_global_server_args_for_scheduler(server_args)
        params = SimpleNamespace(page_size=PAGE)
        cases = {
            "swa": dict(kpool_branch_unit=GROUP, swa=True),
            "core": dict(kpool_branch_unit=0, swa=False),
        }
        with patch.dict(os.environ, {"SGLANG_KPOOL_BRANCH_SAFE": "1"}), _model_config():
            for name, c in cases.items():
                with self.subTest(name):
                    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
                    cache.tree_core = SimpleNamespace(
                        kpool_branch_unit=c["kpool_branch_unit"]
                    )
                    cache._tree_core_backend = "test"
                    cache.is_mamba_enabled = False
                    cache.enable_mamba_extra_buffer = False
                    cache.is_swa_enabled = c["swa"]
                    with self.assertRaises(ValueError):
                        cache._check_kpool_branch_safe(params)

    def test_on_refuses_storage(self):
        cell = _PrefillCell(branch_safe=True)
        self.addCleanup(cell.close)
        self.assertEqual(cell.cache.branch_unit, GROUP)
        with self.assertRaises(ValueError):
            cell.cache.enable_storage = True
        cell.cache.enable_storage = False


if __name__ == "__main__":
    unittest.main()
