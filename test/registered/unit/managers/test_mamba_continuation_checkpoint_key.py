"""A cached Mamba state must cover exactly the tokens of its radix key.

Without DCP the extra-buffer tracker takes a prefill's state checkpoint relative
to the chunk's prefix (`prefill_checkpoint_boundary`), while the radix insert
floors the key to a page. When a continuing chunk is cut off the page grid (a
memory budget that is not a page multiple), every later checkpoint lands off
the grid too, and the tree files a state that ran up to page_size - 1 tokens
past its key: a request that shares only the key's tokens is then served a
state that already read another request's tokens, with no error.

This walks one prompt through the real scheduler cut (`PrefillAdder`), the real
tracker, the backend's track plan and the real radix insert and match, and tags
each state slot with the token position its state covers.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.layers.attention.mamba.prefill_track_metadata import (
    build_prefill_track_plan,
)
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import PrefillAdder
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestHandle,
    DecLockRefResult,
    IncLockRefResult,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.kv.alloc.demand import WindowRetirement
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_disagg
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import build_fixture
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

PAGE = 256
STATE_CHUNK = 64
FIRST_CHUNK = 8192
# A memory budget one token short of a page multiple, as a running decode
# leaves it.
CONTINUATION_BUDGET = FIRST_CHUNK - 1
# Request A is P + a tail of TAIL tokens; request B shares exactly P (K tokens).
TAIL = 255
SHARED = (24576, 24832, 25344, 25600, 25856, 32768, 41216, 49408, 57856, 63744)


def setUpModule():
    for target in (
        "sglang.srt.mem_cache.prefill_budget.window_retirement",
        "sglang.srt.managers.scheduler.window_retirement",
    ):
        patcher = patch(target, return_value=WindowRetirement(0, 0, 1))
        patcher.start()
        unittest.addModuleCleanup(patcher.stop)


def _mock_tree_cache() -> MagicMock:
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
    # A hybrid model whose radix tree shares Mamba prefixes.
    tree_cache.supports_mamba.return_value = True
    tree_cache.supports_prefix_sharing.return_value = True
    return tree_cache


def _mock_allocator() -> MagicMock:
    allocator = MagicMock()
    allocator.pools_share_memory = False
    allocator.has_window_pool = False
    allocator.full_available_size.return_value = 0
    allocator.swa_available_size.return_value = 0
    allocator.available_size.return_value = 1_000_000
    allocator.size_swa = 1_000_000
    allocator.swa_req_ring = False
    allocator.request_slot_reserve.return_value = 0
    allocator.create_prefill_budget.side_effect = lambda tree_cache, **kwargs: (
        PrefillBudget(allocator, tree_cache, **kwargs)
    )
    return allocator


def _mock_chunked_req(prompt_len: int) -> MagicMock:
    req = MagicMock(spec=Req)
    req.kv = ReqKvInfo()
    req.rid = "chunked"
    req.cache_request_handle = CacheRequestHandle(req.rid, 0)
    req.priority = 0
    req.prefix_len = 0
    type(req).extend_len = Req.extend_len
    req.extend_end = None
    req.full_untruncated_fill_ids = list(range(prompt_len))
    req.output_ids = []
    req.sampling_params = SimpleNamespace(max_new_tokens=1, ignore_eos=False)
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
    return req


def _scheduler_chunk_ends(prompt_len: int, budgets=()) -> list:
    """Chunk ends `PrefillAdder.add_chunked_req` picks for one prompt prefilled
    alone: a page-aligned first chunk, then continuations whose chunk budgets
    are ``budgets`` in turn and CONTINUATION_BUDGET after them (one token
    short of a page multiple)."""
    budgets = list(budgets)
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
    tree_cache, allocator = _mock_tree_cache(), _mock_allocator()
    allocator.page_size = PAGE
    req = _mock_chunked_req(prompt_len)
    req.prefix_len = FIRST_CHUNK
    ends = [FIRST_CHUNK]
    while req.prefix_len < prompt_len:
        running = MagicMock()
        running.reqs = []
        adder = PrefillAdder(
            page_size=PAGE,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=running,
            new_token_ratio=1.0,
            rem_input_tokens=1_000_000,
            rem_chunk_tokens=budgets.pop(0) if budgets else CONTINUATION_BUDGET,
            num_mixed_decode_tokens=0,
            priority_scheduling_preemption_threshold=0,
        )
        adder.add_chunked_req(req)
        assert req.extend_end is not None and req.extend_end > req.prefix_len
        ends.append(req.extend_end)
        req.prefix_len = req.extend_end
    return ends


def _build(kv_size: int):
    cfg = CacheConfig(
        page_size=PAGE,
        components=(ComponentType.FULL, ComponentType.MAMBA),
        enable_mamba_extra_buffer=True,
        kv_size=kv_size,
        max_context_len=kv_size,
        max_num_reqs=4,
        mamba_cache_size=8,
        hybrid_cache_checkpoints_level=2,
        num_layers=4,
        full_attention_layer_ids=(3,),
        head_dim=8,
    )
    with patch(
        "sglang.test.kits.unified_radix_cache.fixtures.get_device",
        return_value="cpu",
    ):
        # The cache chunk defaults to max(FLA chunk, page) = 256 here, as on a
        # page-256 server; STATE_CHUNK (64) stays the kernel's state chunk.
        return build_fixture(cfg)


def _req(rid: str, tokens: list) -> Req:
    sampling_params = SamplingParams(temperature=0, max_new_tokens=1)
    sampling_params.normalize(None)
    return Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=sampling_params,
    )


def _prefill_into_tree(cache, allocator, pool, tokens, ends):
    """Prefill ``tokens`` in chunks ending at ``ends`` on a PD prefill worker
    (checkpoint level 2 publishes the complete prompt) and return {state slot:
    token position its state covers}, the position the backend's track plan
    snapshots for each chunk's tracked boundary, and the request."""
    req = _req("A", tokens)
    acquire_rows(pool, pool.state, [req])
    req.output_ids = array("q")
    req.refresh_fill_ids()
    pool.write(
        (req.kv.req_pool_idx, slice(0, len(tokens))), allocator.alloc(len(tokens))
    )
    req.kv.kv_committed_len = len(tokens)
    req.kv.kv_allocated_len = len(tokens)
    req.kv.cache_protected_len = 0
    req.last_node = cache.root_node_handle()
    req.lock = None
    req.mamba_branching_seqlen = None

    batch = ScheduleBatch(reqs=[req])
    batch.req_to_token_pool = pool
    batch.token_to_kv_pool_allocator = allocator
    batch.tree_cache = cache
    batch.model_config = SimpleNamespace(
        hf_text_config=SimpleNamespace(mamba_chunk_size=STATE_CHUNK)
    )
    written = {}
    start = 0
    with patch(
        "sglang.srt.managers.schedule_batch.get_parallel",
        return_value=SimpleNamespace(dcp_enabled=False),
    ), get_disagg().override(disaggregation_mode="prefill"):
        for end in ends:
            req.prefix_len, req.extend_end = start, end
            entry = batch._mamba_radix_cache_v2_req_prepare_for_extend(req)
            if entry.track_mask:
                plan = build_prefill_track_plan(
                    [True],
                    [entry.track_seqlen],
                    [end - start],
                    [start],
                    STATE_CHUNK,
                    mamba2=False,
                )
                if plan.final_rows:
                    position = end
                else:
                    position = start + plan.chunk_indices[0] * STATE_CHUNK
                assert position == req.kv.mamba_last_track_seqlen
                slot = int(req.kv.mamba_ping_pong_track_buffer[entry.track_position])
                written[slot] = position
            if end < len(tokens):
                cache.checkpoint(req, up_to=end)
            start = end
        req.output_ids.append(999_999)
        req.refresh_fill_ids()
        cache.checkpoint(req, up_to=len(tokens))
    return written, req


def _served(shared: int, budgets=()):
    """(chunk ends, key B reuses, token position of the state B is served or
    None) for A = P + tail and B = P + 32 other tokens, P = ``shared`` tokens."""
    a = list(range(1, shared + 1)) + list(range(10_000_000, 10_000_000 + TAIL))
    b = a[:shared] + list(range(20_000_000, 20_000_032))
    ends = _scheduler_chunk_ends(len(a), budgets)
    cache, allocator, pool = _build(kv_size=len(a) + PAGE)
    written, req_a = _prefill_into_tree(cache, allocator, pool, a, ends)
    match = cache.match_prefix(
        MatchPrefixParams(
            # B is keyed the way A was inserted (extra key, salt).
            key=RadixKey(
                array("q", b),
                req_a.extra_key,
                is_bigram=cache.tree_core.is_eagle,
                cache_salt=req_a.cache_salt,
            )
        )
    )
    if match.device_prefix_len == 0:
        return ends, 0, None
    slot = cache.tree_core.get_component_device_value(
        match.best_match_node, ComponentType.MAMBA
    )
    return ends, match.device_prefix_len, written[int(slot.reshape(-1)[0])]


class TestContinuationCheckpointMatchesKey(CustomTestCase):
    def test_shared_prefix_is_served_the_state_of_its_key(self):
        for shared in SHARED:
            with self.subTest(shared=shared):
                ends, key, served = _served(shared)
                self.assertEqual(key, shared)
                # Past the key, the state would have read A's own tail, which
                # B does not share.
                self.assertEqual(
                    served,
                    shared,
                    f"chunk ends {ends}: B reuses {shared} tokens but is served "
                    f"a state that covers {served}",
                )

    def test_chunk_shorter_than_a_page_never_files_a_state_past_its_key(self):
        """A chunk budget shorter than the way to the next page boundary (a
        mixed batch's decode tokens, or a chunked prefill size below the page)
        is taken unaligned rather than waited on, so the next extend starts off
        the page. No checkpoint of it may reach the tree: the state B is served
        must cover exactly B's reused key."""
        for shared in (16384, 24576, 32768):
            with self.subTest(shared=shared):
                ends, key, served = _served(shared, budgets=(200,))
                self.assertNotEqual(ends[1] % PAGE, 0, ends)
                self.assertGreater(key, 0)
                self.assertEqual(
                    served,
                    key,
                    f"chunk ends {ends}: B reuses {key} tokens but is served "
                    f"a state that covers {served}",
                )


if __name__ == "__main__":
    unittest.main()
