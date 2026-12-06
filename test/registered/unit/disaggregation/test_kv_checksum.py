"""Tests for KV checksum integration in PD disaggregation."""

import ctypes
import logging
import random
import re
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    KvChunkDiag,
    KvMatchedLog,
    adler32_combine,
    is_health_check_req,
    per_state_indices_for_request,
)
from sglang.srt.disaggregation.decode import (
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    build_dsa_tail_transfer_blocks,
    get_dsa_tail_state_indices,
    kv_layout_signature,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.common import suffix_page_indices
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _ref_strided_adler32(tensors, indices, strides) -> int:
    parts = []
    for tensor, idx, stride in zip(tensors, indices, strides):
        raw = tensor.cpu().contiguous().flatten().view(torch.uint8)
        for i in idx.cpu().tolist():
            parts.append(raw[i * stride : (i + 1) * stride].numpy().tobytes())
    return zlib.adler32(b"".join(parts))


def _make_buf(size=4, *, kv_checksum_enabled=True, output_dsa_topk_indices_dim=0):
    return MetadataBuffers(
        size=size,
        hidden_size=16,
        hidden_states_dtype=torch.float32,
        max_sampling_mask_tokens=128,
        output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
        kv_checksum_enabled=kv_checksum_enabled,
    )


class TestMetadataBuffers(unittest.TestCase):
    def test_extends_aux_with_kv_checksum(self):
        for sampling_mask in (False, True):
            for seed_dim in (0, 32):
                with (
                    self.subTest(sampling_mask=sampling_mask, seed_dim=seed_dim),
                    envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(sampling_mask),
                ):
                    buf = _make_buf(size=8, output_dsa_topk_indices_dim=seed_dim)
                    disabled = _make_buf(
                        size=8,
                        kv_checksum_enabled=False,
                        output_dsa_topk_indices_dim=seed_dim,
                    )
                    ptrs, data_lens, item_lens = buf.get_buf_infos()
                    base_ptrs, base_data_lens, base_item_lens = disabled.get_buf_infos()
                    self.assertEqual(len(ptrs), len(base_ptrs) + 1)
                    self.assertEqual(data_lens[:-1], base_data_lens)
                    self.assertEqual(item_lens[:-1], base_item_lens)
                    self.assertEqual(ptrs[-1], buf.kv_checksum.data_ptr())
                    self.assertEqual(data_lens[-1], buf.kv_checksum.nbytes)
                    self.assertEqual(item_lens[-1], buf.kv_checksum[0].nbytes)
                    self.assertEqual(item_lens[-1], item_lens[-2])
                    self.assertEqual(len(buf.get_buf(2)), len(disabled.get_buf(2)))

    def test_set_get_kv_checksum_roundtrip(self):
        buf = _make_buf()
        buf.set_kv_checksum(SimpleNamespace(metadata_buffer_index=1), 0xDEADBEEF, 0xAB)
        self.assertEqual(buf.get_kv_checksum(1), (0xDEADBEEF, 0xAB))
        # An untouched row reads as "no digest".
        self.assertEqual(buf.get_kv_checksum(0), (0, 0))

    def test_clear_slot_resets_what_the_next_owner_reads(self):
        buf = _make_buf()
        buf.set_kv_checksum(SimpleNamespace(metadata_buffer_index=1), 0xDEADBEEF, 0xAB)
        buf.bootstrap_room[1, 0] = 42
        buf.clear_slot(1)
        self.assertEqual(buf.get_kv_checksum(1), (0, 0))
        self.assertEqual(int(buf.bootstrap_room[1, 0]), 0)
        _make_buf(kv_checksum_enabled=False).clear_slot(1)


class TestKvLayoutSignature(unittest.TestCase):
    def test_tracks_layout_and_is_never_zero(self):
        def make(**kw):
            base = dict(
                page_size=1,
                kv_cache_dtype_str="bf16",
                kv_layout=None,
                swa_kv_cache_layout=None,
                state_types=[StateType.SWA],
                kv_item_lens=[64, 64],
                state_item_lens=[[32]],
            )
            base.update(kw)
            return kv_layout_signature(SimpleNamespace(**base))

        same = make()
        self.assertNotEqual(same, 0)
        self.assertEqual(same, make())
        # A different TP width shows up as different per-page item lengths.
        self.assertNotEqual(same, make(kv_item_lens=[32, 32]))
        # A layer-sharded or PP prefill owns fewer buffers.
        self.assertNotEqual(same, make(kv_item_lens=[64]))
        self.assertNotEqual(same, make(page_size=16))
        self.assertNotEqual(same, make(state_item_lens=[[16]]))
        # Same byte sizes, other bytes: another dtype of the same width, or
        # another page layout of the same pool.
        self.assertNotEqual(same, make(kv_cache_dtype_str="fp16"))
        self.assertNotEqual(same, make(kv_layout="bucketed"))
        self.assertNotEqual(same, make(state_types=[StateType.DSA]))
        # A prefill keeping a longer window tail than its decode, a pairing
        # the PD bootstrap accepts, digests more pages of that window.
        tails = make(state_window_tails=[128])
        self.assertEqual(tails, make(state_window_tails=[128]))
        self.assertNotEqual(tails, make(state_window_tails=[192]))


class TestKvChecksumComputerConfig(unittest.TestCase):
    def test_flattens_nested_state_descriptor_components(self):
        computer = KvChecksumComputer(
            torch.device("cpu"),
            kv_data_ptrs=[11, 22],
            kv_item_lens=[33, 44],
            state_data_ptrs=[[55, 66], [77]],
            state_item_lens=[[88, 99], [111]],
        )

        self.assertEqual(computer._state_data_ptrs, [55, 66, 77])
        self.assertEqual(computer._state_item_lens, [88, 99, 111])

    def test_leaves_out_the_dflash_draft_kv_ring(self):
        kv_args = SimpleNamespace(
            kv_data_ptrs=[11],
            kv_item_lens=[33],
            state_types=[StateType.MAMBA, StateType.DRAFT_RING, StateType.REQUEST_ROW],
            state_data_ptrs=[[55, 66], [77, 78], [79]],
            state_item_lens=[[88, 99], [111, 112], [4]],
        )
        computer = KvChecksumComputer.for_kv_args(kv_args, torch.device("cpu"))
        self.assertEqual(computer._state_data_ptrs, [55, 66])
        self.assertEqual(computer._state_item_lens, [88, 99])
        self.assertEqual(computer._state_entry_sizes, [2])

        kv_args.state_types = [StateType.MAMBA, StateType.REQUEST_ROW]
        kv_args.state_data_ptrs = [[55, 66], [79]]
        kv_args.state_item_lens = [[88, 99], [4]]
        computer = KvChecksumComputer.for_kv_args(kv_args, torch.device("cpu"))
        self.assertEqual(computer._state_data_ptrs, [55, 66, 79])


class TestKvChecksumHealthCheck(unittest.TestCase):
    def test_detects_health_check_request(self):
        self.assertTrue(is_health_check_req(SimpleNamespace(rid="HEALTH_CHECK_1")))
        self.assertFalse(is_health_check_req(SimpleNamespace(rid="user_req")))
        self.assertFalse(is_health_check_req(SimpleNamespace(rid=None)))


def _make_kv(num_layers, num_pages, page_elems, dtype=torch.float16):
    return [
        torch.randn(num_pages, page_elems, dtype=dtype, device="cuda:0")
        for _ in range(2 * num_layers)
    ]


def _make_computer(kv, item_len, state=None, state_item_lens=None):
    return KvChecksumComputer(
        torch.device("cuda:0"),
        kv_data_ptrs=[t.data_ptr() for t in kv],
        kv_item_lens=[item_len] * len(kv),
        state_data_ptrs=[t.data_ptr() for t in (state or [])],
        state_item_lens=state_item_lens or [],
    )


class TestKvChecksumComputer(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")

    def test_kv_only_matches_reference(self):
        kv = _make_kv(num_layers=4, num_pages=32, page_elems=128, dtype=torch.bfloat16)
        idx = torch.tensor([3, 7, 8, 15, 31], dtype=torch.int64, device=self.device)
        item_len = 128 * 2
        value = _make_computer(kv, item_len).compute(idx)
        expected = _ref_strided_adler32(kv, [idx] * len(kv), [item_len] * len(kv))
        self.assertEqual(value, expected)

    def test_kv_corruption_detected(self):
        kv = _make_kv(num_layers=2, num_pages=16, page_elems=64)
        idx = torch.tensor([5], dtype=torch.int64, device=self.device)
        computer = _make_computer(kv, 64 * 2)
        v1 = computer.compute(idx)
        kv[0][5, 0] += 1
        self.assertNotEqual(v1, computer.compute(idx))

    def test_state_only_matches_reference(self):
        state = _make_kv(num_layers=1, num_pages=4, page_elems=16)
        idx = torch.tensor([1, 3], dtype=torch.int64, device=self.device)
        value = _make_computer([], 0, state, [32, 32]).compute(idx, idx)
        self.assertEqual(value, _ref_strided_adler32(state, [idx, idx], [32, 32]))

    def test_kv_plus_state_matches_reference(self):
        kv = _make_kv(num_layers=2, num_pages=8, page_elems=32)
        state = [
            torch.randn(4, 16, dtype=torch.float16, device=self.device)
            for _ in range(2)
        ]
        kv_idx = torch.tensor([0, 1, 2], dtype=torch.int64, device=self.device)
        state_idx = torch.tensor([1], dtype=torch.int64, device=self.device)
        kv_len, state_lens = 32 * 2, [16 * 2, 16 * 2]
        computer = _make_computer(kv, kv_len, state, state_lens)
        value = computer.compute(kv_idx, state_idx)
        expected = _ref_strided_adler32(
            kv + state,
            [kv_idx] * len(kv) + [state_idx] * len(state),
            [kv_len] * len(kv) + state_lens,
        )
        self.assertEqual(value, expected)
        state[0][1, 0] += 1
        self.assertNotEqual(value, computer.compute(kv_idx, state_idx))

    def test_nested_state_components_match_reference(self):
        kv = _make_kv(num_layers=1, num_pages=8, page_elems=32)
        state_components = [
            [torch.randn(4, 16, dtype=torch.float16, device=self.device)],
            [
                torch.randn(4, 8, dtype=torch.float16, device=self.device),
                torch.randn(4, 12, dtype=torch.float16, device=self.device),
            ],
        ]
        kv_idx = torch.tensor([0, 3, 7], dtype=torch.int64, device=self.device)
        state_idx = torch.tensor([1, 2], dtype=torch.int64, device=self.device)
        state_tensors = [tensor for comp in state_components for tensor in comp]
        kv_len = 32 * 2
        state_lens = [[16 * 2], [8 * 2, 12 * 2]]
        computer = KvChecksumComputer(
            self.device,
            kv_data_ptrs=[t.data_ptr() for t in kv],
            kv_item_lens=[kv_len] * len(kv),
            state_data_ptrs=[
                [tensor.data_ptr() for tensor in comp] for comp in state_components
            ],
            state_item_lens=state_lens,
        )

        value = computer.compute(kv_idx, state_idx)
        expected = _ref_strided_adler32(
            kv + state_tensors,
            [kv_idx] * len(kv) + [state_idx] * len(state_tensors),
            [kv_len] * len(kv) + [item for comp in state_lens for item in comp],
        )
        self.assertEqual(value, expected)


def _plain_kv_pool():
    """A one-sub-pool KV pool: no window sub-pool, no wrapped view."""
    pool = SimpleNamespace(start_layer=0, layer_num=1)
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


class _FakeScheduler(SchedulerDisaggregationDecodeMixin):
    def __init__(self, computer, req_to_token):
        self.kv_checksum_computer = computer
        self.enable_overlap = False
        self.waiting_queue = []
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        # A static pool: no unified storage.
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=1, get_kvcache=_plain_kv_pool, storage=None
        )
        self.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        self.tree_cache = None
        self.request_retirer = Mock()
        self.enable_hisparse = False
        self.output_streamer = SimpleNamespace(stream_output=self.stream_output)
        self.metrics_reporter = SimpleNamespace(enable_metrics=True)
        self.metrics_collector = Mock()
        self.streamed_aborts = []
        self.ngram_embedding_manager = Mock()
        self.chunked_req = None
        self.future_map = None
        self.attn_tp_cpu_group = None
        self.disagg_decode_prealloc_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(
                should_verify_kv_checksum=lambda bootstrap_addr: True
            ),
            kv_checksum_mismatch_injector=random.Random(0),
        )

    def stream_output(self, reqs, return_logprob):
        self.streamed_aborts.extend(reqs)


class _FakePrefillScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, computer=None):
        self.kv_checksum_computer = computer or object()
        self.disagg_metadata_buffers = SimpleNamespace(set_kv_checksum=Mock())
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_checksum_signature=0x1234
        )


def _make_req(
    expected_chksum,
    num_input_tokens,
    rid="r0",
    bootstrap_host="127.0.0.1",
    start_idx=0,
):
    return FakeReq(
        rid=rid,
        bootstrap_host=bootstrap_host,
        bootstrap_port=8998,
        bootstrap_room=12345,
        # start_idx: the decode-cached prefix, as each role records it.
        kv=SimpleNamespace(req_pool_idx=0, cache_protected_len=start_idx),
        origin_input_ids=list(range(num_input_tokens)),
        fill_ids=list(range(num_input_tokens)),
        extend_end=num_input_tokens,
        expected_kv_checksum=expected_chksum,
        disagg_decode_prefix_len=start_idx,
        return_logprob=False,
    )


def _fake_prefill_computer():
    return SimpleNamespace(
        compute=lambda *args: 0x55,
        state_indices_for_request=lambda *args, **kwargs: None,
        per_state_indices=False,
        chunk_diag=None,
        chunk_expected=False,
    )


class TestPrefillChecksum(unittest.TestCase):
    def _send_last_chunk(self, sched, req):
        page_indices = Mock(return_value=None)
        with (
            patch.object(
                SchedulerDisaggregationPrefillMixin,
                "_send_kv_chunk",
                lambda *args, **kwargs: None,
            ),
            patch(
                "sglang.srt.disaggregation.prefill.page_indices_for_request",
                page_indices,
            ),
        ):
            sched.send_kv_chunk(req, last_chunk=True)
        return page_indices

    def test_health_check_clears_metadata_checksum(self):
        sched = _FakePrefillScheduler()
        req = _make_req(0xDEADBEEF, 1, rid="HEALTH_CHECK_1")
        self._send_last_chunk(sched, req)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_called_once_with(req, 0, 0)

    def test_last_chunk_ships_digest_with_layout_signature(self):
        sched = _FakePrefillScheduler(_fake_prefill_computer())
        req = _make_req(0, 7)
        self._send_last_chunk(sched, req)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_called_once_with(
            req, 0x55, 0x1234
        )

    def test_digest_starts_where_the_decode_cached_prefix_ends(self):
        """A decode-side radix hit makes prefill send only the suffix; the
        digest must cover that suffix, not the whole prompt."""
        sched = _FakePrefillScheduler(_fake_prefill_computer())
        req = _make_req(0, 7, start_idx=4)
        page_indices = self._send_last_chunk(sched, req)
        page_indices.assert_called_once_with(sched, req, 7, start_idx=4)


class TestKvChecksumComparable(unittest.TestCase):
    def _queue(self, signature=0x77):
        return SimpleNamespace(
            scheduler=SimpleNamespace(
                disagg_decode_prealloc_queue=SimpleNamespace(
                    kv_checksum_signature=signature
                )
            ),
            _skipped_checksum_signatures=set(),
        )

    def test_same_layout_compares(self):
        self.assertTrue(
            DecodeTransferQueue._kv_checksum_comparable(self._queue(), 0x77)
        )

    def test_no_digest_skips_quietly(self):
        queue = self._queue()
        self.assertFalse(DecodeTransferQueue._kv_checksum_comparable(queue, 0))
        self.assertEqual(queue._skipped_checksum_signatures, set())

    def test_other_layout_skips_and_logs_once(self):
        queue = self._queue()
        with self.assertLogs(
            "sglang.srt.disaggregation.decode", level="WARNING"
        ) as logs:
            self.assertFalse(DecodeTransferQueue._kv_checksum_comparable(queue, 0x99))
        self.assertEqual(len(logs.output), 1)
        with patch("sglang.srt.disaggregation.decode.logger.warning") as warning:
            self.assertFalse(DecodeTransferQueue._kv_checksum_comparable(queue, 0x99))
        warning.assert_not_called()


class TestGetNewPrebuiltBatchChecksum(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        self.num_pages = 8
        self.kv = _make_kv(num_layers=2, num_pages=self.num_pages, page_elems=32)
        self.item_len = 32 * 2
        self.req_to_token = torch.arange(
            self.num_pages, dtype=torch.int64, device=self.device
        ).view(1, self.num_pages)
        self.true_chksum = _ref_strided_adler32(
            self.kv,
            [torch.arange(self.num_pages, dtype=torch.int64, device=self.device)]
            * len(self.kv),
            [self.item_len] * len(self.kv),
        )

    def _make_sched(self, computer=None):
        if computer is _SENTINEL:
            computer = _make_computer(self.kv, self.item_len)
        return _FakeScheduler(computer, self.req_to_token)

    def _run_once(self, sched, batch_ret=None, reduce=None):
        batch = Mock(reqs=sched.waiting_queue) if batch_ret is None else batch_ret
        batch.is_empty.side_effect = lambda: not batch.reqs

        def filter_batch(*, keep_indices):
            batch.reqs = [batch.reqs[i] for i in keep_indices]

        batch.filter_batch.side_effect = filter_batch
        sched.waiting_queue = []
        running_batch = SimpleNamespace()
        with (
            patch.object(
                SchedulerDisaggregationDecodeMixin,
                "_get_new_prebuilt_batch",
                lambda s, rb: batch,
            ),
            # Single rank unless a test stands in for the peers.
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                reduce or (lambda flags, group, op: flags),
            ),
        ):
            return sched.get_new_prebuilt_batch(running_batch)

    def test_match_keeps_req(self):
        sched = self._make_sched(_SENTINEL)
        sched.waiting_queue = [_make_req(self.true_chksum, self.num_pages)]
        batch = self._run_once(sched)
        self.assertEqual(len(batch.reqs), 1)
        self.assertEqual(sched.streamed_aborts, [])

    def test_mismatch_aborts(self):
        sched = self._make_sched(_SENTINEL)
        req = _make_req(0xDEADBEEF, self.num_pages)
        valid = _make_req(self.true_chksum, self.num_pages, rid="valid")
        sched.waiting_queue = [req, valid]
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
        ):
            batch = self._run_once(sched)
            self.assertIsNone(self._run_once(sched))
        self.assertEqual(batch.reqs, [valid])
        batch.process_prebuilt.assert_called_once_with(sched.future_map)
        self.assertEqual(sched.waiting_queue, [])
        self.assertEqual(sched.streamed_aborts, [req])
        mock_abort.assert_called_once()
        sched.request_retirer.release.assert_called_once_with(req, checkpoint=False)
        sched.metrics_collector.increment_transfer_failed_reqs.assert_called_once_with()

    def test_mismatch_raises_in_ci(self):
        sched = self._make_sched(_SENTINEL)
        sched.waiting_queue = [_make_req(0xDEADBEEF, self.num_pages)]
        with (
            envs.SGLANG_IS_IN_CI.override(True),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
            self.assertRaisesRegex(RuntimeError, "KV checksum mismatch"),
        ):
            self._run_once(sched)
        mock_abort.assert_not_called()
        sched.metrics_collector.increment_transfer_failed_reqs.assert_not_called()

    def test_health_check_skips_checksum(self):
        sched = self._make_sched(_SENTINEL)
        req = _make_req(0xDEADBEEF, self.num_pages, rid="HEALTH_CHECK_1")
        sched.waiting_queue = [req]
        with patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort:
            batch = self._run_once(sched)
        self.assertEqual(batch.reqs, [req])
        self.assertEqual(sched.streamed_aborts, [])
        mock_abort.assert_not_called()
        sched.request_retirer.release.assert_not_called()

    def test_injected_mismatch_aborts_without_raising_in_ci(self):
        """The injector must not trip the in-CI raise it exists to exercise."""
        sched = self._make_sched(_SENTINEL)
        req = _make_req(self.true_chksum, self.num_pages)
        sched.waiting_queue = [req]
        with (
            envs.SGLANG_IS_IN_CI.override(True),
            envs.SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB.override(1.0),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
        ):
            self.assertIsNone(self._run_once(sched))
        self.assertEqual(sched.streamed_aborts, [req])
        mock_abort.assert_called_once()

    def test_mismatch_decision_is_all_reduced(self):
        """Every rank drops the same requests, even if only a peer saw the fault."""
        sched = self._make_sched(_SENTINEL)
        clean = _make_req(self.true_chksum, self.num_pages, rid="clean")
        sched.waiting_queue = [clean]
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort"),
        ):
            batch = self._run_once(
                sched, reduce=lambda flags, group, op: [1] * len(flags)
            )
        self.assertIsNone(batch)
        self.assertEqual(sched.streamed_aborts, [clean])

    def test_verified_once(self):
        """A request is digested when it first enters a batch, not again after
        a retraction, by which time decode has written into its last page."""
        sched = self._make_sched(_SENTINEL)
        req = _make_req(self.true_chksum, self.num_pages)
        sched.waiting_queue = [req]
        batch = self._run_once(sched)
        self.assertEqual(req.expected_kv_checksum, 0)
        self.kv[0][0, 0] += 1
        sched.waiting_queue = batch.reqs
        self.assertEqual(self._run_once(sched).reqs, [req])
        self.assertEqual(sched.streamed_aborts, [])

    def test_suffix_digest_skips_decode_cached_prefix(self):
        """After a decode-side radix hit the digest covers only the pages
        prefill sent; the prefix decode cached itself is not corruption."""
        start = self.num_pages // 2
        suffix = torch.arange(
            start, self.num_pages, dtype=torch.int64, device=self.device
        )
        expected = _ref_strided_adler32(
            self.kv, [suffix] * len(self.kv), [self.item_len] * len(self.kv)
        )
        sched = self._make_sched(_SENTINEL)
        req = _make_req(expected, self.num_pages, start_idx=start)
        sched.waiting_queue = [req]
        self.kv[0][0, 0] += 1
        self.assertEqual(self._run_once(sched).reqs, [req])
        self.assertEqual(sched.streamed_aborts, [])

    def test_disabled_delegates_to_batch_builder(self):
        sched = self._make_sched(computer=None)
        sched.waiting_queue = [_make_req(0xABCD, 4)]
        sentinel = Mock(reqs=sched.waiting_queue)
        self.assertIs(self._run_once(sched, batch_ret=sentinel), sentinel)

    def test_zero_expected_skips_checksum(self):
        sched = self._make_sched(_SENTINEL)
        sched.waiting_queue = [_make_req(0, self.num_pages)]
        self.assertEqual(len(self._run_once(sched).reqs), 1)

    def test_backend_can_skip_incomparable_checksum(self):
        """A request whose sender the backend declares incomparable is admitted
        without a digest, decided per bootstrap address, and skipping it must not
        disturb the index-based filtering of a mismatching sibling."""
        sched = self._make_sched(_SENTINEL)
        sched.disagg_decode_prealloc_queue.kv_manager.should_verify_kv_checksum = (
            lambda bootstrap_addr: not bootstrap_addr.startswith("10.0.0.1:")
        )
        aborted = _make_req(0xDEADBEEF, self.num_pages, rid="aborted")
        skipped = _make_req(
            0xDEADBEEF, self.num_pages, rid="skipped", bootstrap_host="10.0.0.1"
        )
        sched.waiting_queue = [aborted, skipped]
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
        ):
            batch = self._run_once(sched)
        self.assertEqual(batch.reqs, [skipped])
        self.assertEqual(sched.streamed_aborts, [aborted])
        mock_abort.assert_called_once()


class TestKvChecksumMismatchHiSparse(unittest.TestCase):
    def test_mismatch_releases_hisparse_before_kv(self):
        # Transfer already admitted the request into HiSparse; the abort must
        # free its host pages before the KV itself.
        sched = _FakeScheduler(None, None)
        calls = []
        hisparse_coordinator = Mock()
        hisparse_coordinator.release_request.side_effect = lambda req: calls.append(
            ("hisparse", req)
        )
        sched.request_retirer = release_only_retirer(Mock(), hisparse_coordinator)
        req = _make_req(0xDEADBEEF, 4)
        req.kv = SimpleNamespace(
            holds_kv=True, holds_mamba=False, retraction_backup=None
        )
        # What the patched `prepare_abort` would set.
        req.finished_reason = FINISH_ABORT("KV checksum mismatch")
        req.cache_request_handle = None
        req.session = None
        req.get_mm_token_counts = Mock()
        req.release_mm_inputs_on_abort = Mock()
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort"),
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                side_effect=lambda req, *a, **kw: calls.append(("kv", req)),
            ),
        ):
            sched._handle_kv_checksum_mismatch(req, "KV checksum mismatch")
        self.assertEqual(calls, [("hisparse", req), ("kv", req)])


def _ref_items_adler32(ptrs, strides, indices) -> int:
    """CPU stand-in for adler32_strided_checksum: bytes at base + i * stride."""
    parts = []
    for base, stride, idx in zip(ptrs, strides, indices):
        for i in idx.tolist():
            parts.append(ctypes.string_at(base + i * stride, stride))
    return zlib.adler32(b"".join(parts))


_STATE_TYPES = [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]


def _plain_state_ids(sub_pool):
    """A state sub-pool whose request table holds its slots as they are."""
    return IdSpace(key=(sub_pool, None))


class _HybridDsaCell:
    """A GLM-like hybrid pool on CPU: mamba slots, DSA index pages and a
    kpool-compress tail ring, with request row 1 on shuffled pages."""

    page_size = 256
    num_pages = 4
    tail_rows = 3
    slot_bytes = 8

    def __init__(self, tail_extra_slots=0):
        gen = torch.Generator().manual_seed(0)

        def rand(*shape):
            return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)

        self.ring = 4 + tail_extra_slots
        self.kv = rand(self.num_pages, 64)
        self.mamba = rand(3, 32)
        self.dsa = rand(self.num_pages, 48)
        self.tail = [rand(self.tail_rows, self.ring, self.slot_bytes) for _ in range(2)]
        page_order = torch.tensor([2, 0, 3, 1])
        tokens = torch.arange(self.num_pages * self.page_size)
        row = page_order[tokens // self.page_size] * self.page_size + (
            tokens % self.page_size
        )
        req_to_token = torch.stack([torch.zeros_like(row), row])
        pool = Mock(spec=HybridLinearKVPool)
        pool.page_size = self.page_size
        pool.use_dsa = True
        # The hybrid pool wraps the DSA token KV view beside recurrent state.
        pool.layer_router = SimpleNamespace(wrapped_view=lambda: object())
        pool.full_kv_pool = SimpleNamespace(
            kpool_use_compress=True, index_kpool=4, tail_extra_slots=tail_extra_slots
        )
        self.pool = pool
        self.scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=self.page_size,
                get_kvcache=lambda: pool,
                state_ids=_plain_state_ids,
                # A static pool's storage: its entries are no sub-pools.
                storage=SimpleNamespace(entry_sub_pools=lambda: ()),
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=req_to_token,
                req_index_to_mamba_index_mapping=torch.tensor([0, 2]),
                state_sub_pool="mamba",
            ),
        )
        self.req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1))

    def computer(self):
        row_bytes = self.ring * self.slot_bytes
        return KvChecksumComputer(
            torch.device("cpu"),
            kv_data_ptrs=[self.kv.data_ptr()],
            kv_item_lens=[64],
            # The zero-length DSA entry stands for an indexShare layer.
            state_data_ptrs=[
                [self.mamba.data_ptr()],
                [self.dsa.data_ptr(), self.dsa.data_ptr()],
                [t.data_ptr() for t in self.tail],
            ],
            state_item_lens=[[32], [48, 0], [row_bytes, row_bytes]],
            state_types=_STATE_TYPES,
        )

    def states(self, seq_len, start_idx=0):
        return per_state_indices_for_request(
            self.scheduler,
            self.req,
            seq_len,
            start_idx,
            _STATE_TYPES,
            torch.device("cpu"),
        )


class TestPerStateIndices(unittest.TestCase):
    def _tail_ranges_of_transfer(self, cell, seq_len):
        descriptor = get_dsa_tail_state_indices(cell.pool, 1, seq_len)
        row_bytes = cell.ring * cell.slot_bytes
        ptr = cell.tail[0].data_ptr()
        blocks = build_dsa_tail_transfer_blocks(
            [ptr], [row_bytes], [0], descriptor, descriptor, [row_bytes]
        )
        return [
            (src + k, cell.slot_bytes)
            for src, _, nbytes in blocks
            for k in range(0, nbytes, cell.slot_bytes)
        ]

    def test_addresses_match_what_the_transfer_sends(self):
        # (seq_len, start_idx, ring extra slots, DSA pages, live tail slots)
        cases = [
            (256, 0, 0, 1, 0),
            (257, 0, 0, 2, 1),
            (515, 256, 0, 2, 3),
            (19, 0, 2, 1, 3),  # live tail wraps the 6-slot ring
        ]
        for seq_len, start_idx, extra, pages, live in cases:
            with self.subTest(seq_len=seq_len, start_idx=start_idx, extra=extra):
                cell = _HybridDsaCell(tail_extra_slots=extra)
                mamba, dsa, tail = cell.states(seq_len, start_idx)
                self.assertEqual(
                    [s.kind for s in (mamba, dsa, tail)],
                    ["mamba", "dsa_page", "dsa_tail"],
                )
                self.assertEqual(mamba.indices.tolist(), [2])
                self.assertEqual(
                    dsa.indices.tolist(),
                    suffix_page_indices(
                        cell.scheduler.req_to_token_pool.req_to_token,
                        1,
                        start_idx,
                        seq_len,
                        cell.page_size,
                    ).tolist(),
                )
                self.assertEqual(dsa.indices.numel(), pages)
                self.assertEqual(tail.indices.numel(), live)
                slot_bytes = cell.ring * cell.slot_bytes // tail.slots_per_item
                ptr = cell.tail[0].data_ptr()
                self.assertEqual(
                    [(ptr + i * slot_bytes, slot_bytes) for i in tail.indices.tolist()],
                    self._tail_ranges_of_transfer(cell, seq_len),
                )

    def test_digest_covers_exactly_the_transferred_state_bytes(self):
        cell = _HybridDsaCell()
        with envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(True):
            computer = cell.computer()
        kv_idx = torch.tensor([2, 0])
        states = cell.states(257)  # live tail: row 1, slot 0
        with patch(
            "sglang.srt.disaggregation.checksum.adler32_strided_checksum",
            _ref_items_adler32,
        ):
            before = computer.describe(kv_idx, states)
            self.assertRegex(
                before,
                r"^kv:bytes=128,digest=\S+ mamba:bytes=32,digest=\S+ "
                r"dsa_page:bytes=96,digest=\S+ dsa_tail:bytes=16,digest=\S+$",
            )
            touched = {
                "mamba slot of the request": (cell.mamba, (2, 0), True),
                "another mamba slot": (cell.mamba, (0, 0), False),
                "sent DSA page": (cell.dsa, (0, 5), True),
                "unsent DSA page": (cell.dsa, (1, 5), False),
                "live tail slot": (cell.tail[1], (1, 0, 3), True),
                "dead tail slot of the row": (cell.tail[1], (1, 1, 3), False),
                "tail of another row": (cell.tail[0], (0, 0, 0), False),
            }
            for name, (buf, where, changes) in touched.items():
                with self.subTest(name):
                    buf[where] ^= 0xFF
                    after = computer.describe(kv_idx, states)
                    buf[where] ^= 0xFF
                    if changes:
                        self.assertNotEqual(after, before)
                    else:
                        self.assertEqual(after, before)

    def test_mamba_slot_is_read_as_its_state_sub_pool_names_it(self):
        # The transfer's _mamba_payload sends the request's slot through the
        # state sub-pool's ids; the checksum reads the same slot.
        cell = _HybridDsaCell()
        cell.scheduler.token_to_kv_pool_allocator.state_ids = lambda sub_pool: IdSpace(
            key=(sub_pool, None), write=lambda ids: ids - 1
        )
        mamba = cell.states(257)[0]
        self.assertEqual(mamba.kind, "mamba")
        self.assertEqual(mamba.indices.tolist(), [1])

    def test_switch_gates_the_new_addresses_and_startup_line(self):
        cell = _HybridDsaCell()
        logger = "sglang.srt.disaggregation.checksum"
        with self.assertNoLogs(logger, level="INFO"):
            off = cell.computer()
        self.assertFalse(off.per_state_indices)
        # Off: the single mamba slot shared by every state buffer, as before.
        self.assertEqual(
            off.state_indices_for_request(cell.scheduler, cell.req, 257).tolist(), [2]
        )
        with (
            envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(True),
            self.assertLogs(logger, level="INFO") as logs,
        ):
            on = cell.computer()
        self.assertEqual(logs.output, [f"INFO:{logger}:kv checksum: per-state indices"])
        states = on.state_indices_for_request(cell.scheduler, cell.req, 257)
        self.assertEqual([s.kind for s in states], ["mamba", "dsa_page", "dsa_tail"])


_DIAG_LOGGER = "sglang.srt.disaggregation.checksum"
_DIAG_PS = 4  # tokens per page


class _DiagPool:
    """CPU KV buffers: two main-model layers (one with rows not a multiple of
    4 bytes) and one draft layer, `_DIAG_PS` token rows per page."""

    ROW_BYTES = (8, 6, 8)

    def __init__(self, num_pages: int, seed: int):
        gen = torch.Generator().manual_seed(seed)
        self.buffers = [
            torch.randint(0, 256, (num_pages, _DIAG_PS * rb), generator=gen).to(
                torch.uint8
            )
            for rb in self.ROW_BYTES
        ]

    def diag(self, rank: int = 0) -> KvChunkDiag:
        return KvChunkDiag(
            torch.device("cpu"),
            rank=rank,
            page_size=_DIAG_PS,
            kv_data_ptrs=[b.data_ptr() for b in self.buffers],
            kv_data_lens=[b.nbytes for b in self.buffers],
            kv_item_lens=[b.shape[1] for b in self.buffers],
            num_draft_entries=1,
        )

    def row(self, layer: int, page: int, row: int) -> torch.Tensor:
        rb = self.ROW_BYTES[layer]
        return self.buffers[layer][page, row * rb : (row + 1) * rb]

    def copy_page_to(self, other: "_DiagPool", src: int, dst: int) -> None:
        for mine, theirs in zip(self.buffers, other.buffers):
            theirs[dst] = mine[src]


def _diag_lines(logs) -> list[dict]:
    lines = []
    for record in logs.records:
        message = record.getMessage()
        if not message.startswith("KV diag "):
            continue
        words = message.split()
        line = {"point": words[2]}
        line.update(word.split("=", 1) for word in words[3:])
        lines.append(line)
    return lines


def _cells(field: str) -> dict[int, int]:
    if field == "-":
        return {}
    return {
        int(cell): int(value, 16)
        for cell, value in (item.split(":") for item in field.split(","))
    }


def _summed(lines: list[dict], field: str) -> dict[int, int]:
    total: dict[int, int] = {}
    for line in lines:
        for cell, value in _cells(line[field]).items():
            total[cell] = (total.get(cell, 0) + value) & 0xFFFFFFFF
    return total


class _DiagSender:
    """Stands in for the Mooncake sender and its worker: counts pages like
    CommonKVSender and logs what the worker reads at once."""

    def __init__(self, diag: KvChunkDiag, room: int, total_pages: int):
        self.diag, self.room, self.total_pages = diag, room, total_pages
        self.curr_idx = 0
        self.supports_host_tensor_indices = False
        self.kv_mgr = None  # no transfer worker for the page-move ledger

    def get_max_transfer_tokens(self):
        return None

    def should_send_kv_chunk(self, num_pages, is_last):
        return True

    def send(self, page_indices, state_indices, num_kv_tokens=None):
        start = self.curr_idx
        self.curr_idx += len(page_indices)
        self.diag.log_worker(
            self.room,
            slice(start, self.curr_idx),
            np.asarray(page_indices, dtype=np.int32),
            num_kv_tokens,
            self.curr_idx == self.total_pages,
        )


# What _send_kv_chunk reaches besides the sender: a tree cache that shares no
# prefix (no clamp of non-last sends) and a storage that keeps no page ledger.
_NO_PREFIX_SHARING = SimpleNamespace(supports_prefix_sharing=lambda: False)
_NO_LEDGER_STORAGE = SimpleNamespace(
    record_network_transfer=lambda *a, **kw: None, entry_sub_pools=lambda: ()
)


class _DiagPrefillScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, diag: KvChunkDiag, req_to_token: torch.Tensor):
        self.kv_checksum_computer = SimpleNamespace(
            compute=lambda *args: 0x55,
            state_indices_for_request=lambda *args, **kwargs: None,
            per_state_indices=False,
            chunk_diag=diag,
            chunk_expected=False,
        )
        self.disagg_metadata_buffers = SimpleNamespace(
            set_kv_checksum=Mock(), set_buf=Mock()
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_checksum_signature=0x1234,
            kv_manager=SimpleNamespace(
                kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
            ),
        )
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=_DIAG_PS,
            translate_kv_indices_for_transfer=lambda x: x,
            storage=_NO_LEDGER_STORAGE,
        )
        self.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        self.enable_staging = False
        self.disagg_prefill_pending_chunk_rids = set()
        self.tree_cache = _NO_PREFIX_SHARING


class TestKvChunkDiag(unittest.TestCase):
    """One request of 21 tokens: logical pages 0..5, the last holding 1 token
    and 3 unused rows, sent in three chunks [0, 8), [8, 16), [16, 21)."""

    ROOM = 777
    TOKENS = 21
    PREFILL_PAGES = [7, 3, 9, 1, 12, 5]
    DECODE_PAGES = [2, 4, 6, 8, 10, 11]

    def setUp(self):
        # Cells of 4 pages (0-3, 4-5), read 2 pages at a time.
        for name, tokens in (("CELL_TOKENS", 4 * _DIAG_PS), ("BATCH_TOKENS", 8)):
            patcher = patch.object(KvChunkDiag, name, tokens)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.prefill = _DiagPool(num_pages=16, seed=1)
        self.decode = _DiagPool(num_pages=16, seed=2)
        for src, dst in zip(self.PREFILL_PAGES, self.DECODE_PAGES):
            self.prefill.copy_page_to(self.decode, src, dst)
        self.req_to_token = self._row(self.PREFILL_PAGES)
        self.req = _make_req(0, self.TOKENS)
        self.req.bootstrap_room = self.ROOM
        self.req.start_send_idx = 0

    @staticmethod
    def _row(pages) -> torch.Tensor:
        tokens = [p * _DIAG_PS + r for p in pages for r in range(_DIAG_PS)]
        return torch.tensor([tokens], dtype=torch.int64)

    def _send(self, before_last=None) -> list[dict]:
        diag = self.prefill.diag()
        sched = _DiagPrefillScheduler(diag, self.req_to_token)
        self.req.disagg_kv_sender = _DiagSender(
            diag, self.ROOM, len(self.PREFILL_PAGES)
        )
        with self.assertLogs(_DIAG_LOGGER, level="INFO") as logs:
            sched.send_kv_chunk(self.req, last_chunk=False, end_idx=8)
            sched.send_kv_chunk(self.req, last_chunk=False, end_idx=16)
            if before_last is not None:
                before_last()
            sched.send_kv_chunk(self.req, last_chunk=True)
        return _diag_lines(logs)

    def _decode(self) -> dict:
        diag = self.decode.diag()
        pages = torch.tensor(self.DECODE_PAGES, dtype=torch.int64)
        with self.assertLogs(_DIAG_LOGGER, level="INFO") as logs:
            diag.log_decode(self.req, pages, self.TOKENS)
        (line,) = _diag_lines(logs)
        return line

    def test_three_points_line_up_by_room_rank_chunk_and_cell(self):
        lines = self._send()
        worker = [l for l in lines if l["point"] == "worker"]
        final = [l for l in lines if l["point"] == "final"]
        decode = self._decode()
        key = lambda l: (l["room"], l["rank"], l["chunk"], l["pages"])
        self.assertEqual(
            [key(l) for l in worker],
            [
                ("777", "0", "0", "0:2"),
                ("777", "0", "1", "2:4"),
                ("777", "0", "2", "4:6"),
            ],
        )
        self.assertEqual([key(l) for l in final], [key(l) for l in worker])
        self.assertEqual([l["rows"] for l in worker], ["8/0", "8/0", "5/3"])
        self.assertEqual([l["rows"] for l in final], ["8/0", "8/0", "5/3"])
        self.assertEqual((decode["room"], decode["rank"]), ("777", "0"))
        self.assertEqual((decode["pages"], decode["rows"]), ("0:6", "21/3"))
        for w, f in zip(worker, final):
            self.assertEqual(f["pages_same"], "1")
            self.assertEqual(f["changed_pages"], "0")
            self.assertEqual(w["pages_hash"], f["sent_pages_hash"])
            self.assertEqual(f["pages_hash"], f["sent_pages_hash"])
        fields = ("main", "main_unused", "draft", "draft_unused")
        for field in fields:
            with self.subTest(field):
                self.assertEqual(_summed(worker, field), _cells(decode[field]))
                self.assertEqual(_summed(final, field), _cells(decode[field]))
        self.assertEqual(set(_cells(decode["main"])), {0, 1})
        self.assertEqual(set(_cells(decode["main_unused"])), {1})

    def test_only_the_digest_of_the_changed_rows_moves(self):
        clean = self._decode()
        cases = {
            # (pool layer, logical page, row) -> fields expected to change
            "held row, main layer": ((0, 4, 0), {"main"}),
            "held row, odd-width main layer": ((1, 1, 2), {"main"}),
            "held row, draft layer": ((2, 3, 3), {"draft"}),
            "unused row of the last page": ((0, 5, 3), {"main_unused"}),
            "unused row, draft layer": ((2, 5, 1), {"draft_unused"}),
        }
        for name, ((layer, logical, row), changed) in cases.items():
            with self.subTest(name):
                cell = self.decode.row(layer, self.DECODE_PAGES[logical], row)
                cell[0] ^= 0xFF
                touched = self._decode()
                cell[0] ^= 0xFF
                for field in ("main", "main_unused", "draft", "draft_unused"):
                    if field in changed:
                        self.assertNotEqual(touched[field], clean[field])
                        moved = {
                            c
                            for c, v in _cells(touched[field]).items()
                            if _cells(clean[field]).get(c) != v
                        }
                        self.assertEqual(moved, {logical // 4})
                    else:
                        self.assertEqual(touched[field], clean[field])

    def test_swapping_two_pages_changes_the_digest(self):
        clean = self._decode()
        self.DECODE_PAGES = [4, 2] + self.DECODE_PAGES[2:]
        self.assertNotEqual(self._decode()["main"], clean["main"])

    def test_page_replaced_between_send_and_last_chunk_is_reported(self):
        def replace_page():
            # Logical page 1 (chunk 0) now points at page 14, same contents.
            self.prefill.copy_page_to(self.prefill, 3, 14)
            self.req_to_token[0, 4:8] = self._row([14])[0]

        lines = self._send(before_last=replace_page)
        worker = {l["chunk"]: l for l in lines if l["point"] == "worker"}
        final = {l["chunk"]: l for l in lines if l["point"] == "final"}
        self.assertEqual(
            (final["0"]["pages_same"], final["0"]["changed_pages"]), ("0", "1")
        )
        self.assertNotEqual(final["0"]["pages_hash"], final["0"]["sent_pages_hash"])
        self.assertEqual(worker["0"]["pages_hash"], final["0"]["sent_pages_hash"])
        # Same contents at the new page: the digest still agrees.
        self.assertEqual(final["0"]["main"], worker["0"]["main"])
        for chunk in ("1", "2"):
            self.assertEqual(final[chunk]["pages_same"], "1")

    def test_a_failing_diagnostic_only_warns(self):
        diag = self.prefill.diag()
        with (
            patch.object(KvChunkDiag, "digest", side_effect=RuntimeError("oom")),
            self.assertLogs(_DIAG_LOGGER, level="WARNING") as logs,
        ):
            diag.log_worker(self.ROOM, slice(0, 2), np.array([7, 3]), 8, False)
            diag.log_decode(self.req, torch.tensor([2, 4]), 8)
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            [
                "KV diag worker failed: RuntimeError('oom')",
                "KV diag decode failed: RuntimeError('oom')",
            ],
        )

    def test_worker_takes_the_first_page_of_a_sharded_index_array(self):
        diag = self.prefill.diag()
        with self.assertLogs(_DIAG_LOGGER, level="INFO") as logs:
            diag.log_worker(self.ROOM, np.array([2, 3]), np.array([9, 1]), 8, False)
        (line,) = _diag_lines(logs)
        self.assertEqual(line["pages"], "2:4")

    def test_switch_off_adds_no_reads_or_lines(self):
        kv_args = SimpleNamespace(
            engine_rank=0,
            kv_data_ptrs=[b.data_ptr() for b in self.prefill.buffers],
            kv_data_lens=[b.nbytes for b in self.prefill.buffers],
            kv_item_lens=[b.shape[1] for b in self.prefill.buffers],
            num_draft_entries=1,
        )
        with patch(
            "sglang.srt.disaggregation.checksum._byte_rows",
            side_effect=AssertionError("read"),
        ):
            self.assertIsNone(
                KvChunkDiag.from_kv_args(kv_args, torch.device("cpu"), _DIAG_PS)
            )
        sched = _DiagPrefillScheduler(None, self.req_to_token)
        self.req.disagg_kv_sender = _DiagSender(Mock(), self.ROOM, 6)
        with self.assertNoLogs(_DIAG_LOGGER, level="INFO"):
            sched.send_kv_chunk(self.req, last_chunk=False, end_idx=8)
            sched.send_kv_chunk(self.req, last_chunk=True)
        self.assertFalse(hasattr(self.req, "kv_diag_sent"))
        with (
            envs.SGLANG_KV_CHECKSUM_CHUNK_DIAG.override(True),
            self.assertLogs(_DIAG_LOGGER, level="INFO") as logs,
        ):
            diag = KvChunkDiag.from_kv_args(kv_args, torch.device("cpu"), _DIAG_PS)
        self.assertIsNotNone(diag)
        self.assertEqual(
            logs.output,
            [
                f"INFO:{_DIAG_LOGGER}:kv checksum: chunk diag cell_pages=4 rank=0 "
                "buffers=3 draft=1"
            ],
        )


_SENTINEL = object()


class TestAdler32Combine(unittest.TestCase):
    def test_matches_adler32_of_the_concatenation(self):
        rng = random.Random(0)
        for left_len, right_len in ((0, 0), (0, 5), (5, 0), (1, 1), (70000, 3)):
            left = bytes(rng.randrange(256) for _ in range(left_len))
            right = bytes(rng.randrange(256) for _ in range(right_len))
            with self.subTest(left_len=left_len, right_len=right_len):
                self.assertEqual(
                    adler32_combine(zlib.adler32(left), zlib.adler32(right), right_len),
                    zlib.adler32(left + right),
                )


class _ChunkSender:
    """Counts pages like CommonKVSender; `skip` names chunks it never sends."""

    supports_host_tensor_indices = False
    kv_mgr = None  # no transfer worker for the page-move ledger

    def __init__(self, skip=()):
        self.calls, self.skip = 0, set(skip)

    def get_max_transfer_tokens(self):
        return None

    def should_send_kv_chunk(self, num_pages, is_last):
        self.calls += 1
        return self.calls - 1 not in self.skip

    def send(self, page_indices, state_indices, num_kv_tokens=None):
        pass


class _ChunkPrefillScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, computer, req_to_token, pool, mamba_slots):
        # A hybrid pool wrapping a token KV view: one state slot per request.
        pool.layer_router = SimpleNamespace(wrapped_view=lambda: object())
        self.kv_checksum_computer = computer
        self.disagg_metadata_buffers = SimpleNamespace(
            set_kv_checksum=Mock(), set_buf=Mock()
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_checksum_signature=0x1234,
            kv_manager=SimpleNamespace(
                kv_args=SimpleNamespace(state_types=[], state_sub_pools=[])
            ),
        )
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=_DIAG_PS,
            translate_kv_indices_for_transfer=lambda x: x,
            get_kvcache=lambda: pool,
            state_ids=_plain_state_ids,
            storage=_NO_LEDGER_STORAGE,
        )
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=req_to_token,
            req_index_to_mamba_index_mapping=mamba_slots,
            state_sub_pool="mamba",
        )
        self.enable_staging = False
        self.disagg_prefill_pending_chunk_rids = set()
        self.tree_cache = _NO_PREFIX_SHARING


class TestChunkExpected(unittest.TestCase):
    """SGLANG_KV_CHECKSUM_CHUNK_EXPECTED. One request of 21 tokens: logical
    pages 0..5, the last holding 1 token and 3 unused rows, sent in chunks
    [0, 8), [8, 16), [16, 21), plus one mamba-like state slot. Decode holds
    the same contents at other pages and another slot; its digest is the
    general KV of each buffer over its pages, then the state bytes."""

    TOKENS = 21
    PREFILL_PAGES = [7, 3, 9, 1, 12, 5]
    DECODE_PAGES = [2, 4, 6, 8, 10, 11]
    PREFILL_SLOT, DECODE_SLOT = 1, 2

    def setUp(self):
        self.prefill = _DiagPool(num_pages=16, seed=1)
        self.decode = _DiagPool(num_pages=16, seed=2)
        gen = torch.Generator().manual_seed(3)
        self.prefill_state = torch.randint(0, 256, (4, 24), generator=gen).to(
            torch.uint8
        )
        self.decode_state = torch.randint(0, 256, (4, 24), generator=gen).to(
            torch.uint8
        )
        for src, dst in zip(self.PREFILL_PAGES, self.DECODE_PAGES):
            self.prefill.copy_page_to(self.decode, src, dst)
        self.decode_state[self.DECODE_SLOT] = self.prefill_state[self.PREFILL_SLOT]
        self.req_to_token = TestKvChunkDiag._row(self.PREFILL_PAGES)
        self.req = _make_req(0, self.TOKENS)
        self.req.start_send_idx = 0
        patcher = patch(
            "sglang.srt.disaggregation.checksum.adler32_strided_checksum",
            Mock(side_effect=_ref_items_adler32),
        )
        self.adler = patcher.start()
        self.addCleanup(patcher.stop)

    def _computer(self, chunk_expected=True):
        with envs.SGLANG_KV_CHECKSUM_CHUNK_EXPECTED.override(chunk_expected):
            computer = KvChecksumComputer(
                torch.device("cpu"),
                kv_data_ptrs=[b.data_ptr() for b in self.prefill.buffers],
                kv_item_lens=[b.shape[1] for b in self.prefill.buffers],
                state_data_ptrs=[self.prefill_state.data_ptr()],
                state_item_lens=[self.prefill_state.shape[1]],
            )
        if not chunk_expected:
            # compute() on CPU tensors: the same bytes, without the CUDA asserts.
            def compute(kv_pages, state):
                n = len(self.prefill.buffers)
                return _ref_items_adler32(
                    computer._kv_data_ptrs + computer._state_data_ptrs,
                    computer._kv_item_lens + computer._state_item_lens,
                    [kv_pages] * n + [state],
                )

            computer.compute = compute
        return computer

    def _send(self, computer, before_last=None, skip=()) -> int:
        pool = Mock(spec=HybridLinearKVPool)
        sched = _ChunkPrefillScheduler(
            computer,
            self.req_to_token,
            pool,
            torch.tensor([self.PREFILL_SLOT]),
        )
        self.req.disagg_kv_sender = _ChunkSender(skip)
        sched.send_kv_chunk(self.req, last_chunk=False, end_idx=8)
        sched.send_kv_chunk(self.req, last_chunk=False, end_idx=16)
        if before_last is not None:
            before_last()
        sched.send_kv_chunk(self.req, last_chunk=True)
        ((_, digest, signature), _) = (
            sched.disagg_metadata_buffers.set_kv_checksum.call_args
        )
        self.assertEqual(signature, 0x1234)
        return digest

    def _decode_digest(self) -> int:
        bufs = self.decode.buffers
        pages = torch.tensor(self.DECODE_PAGES)
        return _ref_items_adler32(
            [b.data_ptr() for b in bufs] + [self.decode_state.data_ptr()],
            [b.shape[1] for b in bufs] + [self.decode_state.shape[1]],
            [pages] * len(bufs) + [torch.tensor([self.DECODE_SLOT])],
        )

    def _replace_page(self):
        # Logical page 1 (in chunk 0) now points at page 14, other contents.
        self.req_to_token[0, 4:8] = TestKvChunkDiag._row([14])[0]

    def test_received_as_sent_passes_and_changed_bytes_fail(self):
        for name, before_last in (
            ("pages unchanged", None),
            ("page replaced between send and last chunk", self._replace_page),
        ):
            with self.subTest(name):
                self.setUp()
                expected = self._send(self._computer(), before_last)
                self.assertEqual(expected, self._decode_digest())
                corruptions = {
                    "held row": self.decode.row(0, self.DECODE_PAGES[1], 2),
                    "held row, last page": self.decode.row(2, self.DECODE_PAGES[5], 0),
                    "state byte": self.decode_state[self.DECODE_SLOT, 5:6],
                }
                for what, cell in corruptions.items():
                    with self.subTest(what):
                        cell[0] ^= 0xFF
                        self.assertNotEqual(expected, self._decode_digest())
                        cell[0] ^= 0xFF

    def test_page_replacement_alarmed_before_and_passes_now(self):
        old = self._send(self._computer(chunk_expected=False), self._replace_page)
        self.assertNotEqual(old, self._decode_digest())
        self.setUp()
        new = self._send(self._computer(), self._replace_page)
        self.assertEqual(new, self._decode_digest())

    def test_a_missing_chunk_never_passes(self):
        for name, before_last in (
            ("pages unchanged", None),
            ("page replaced between send and last chunk", self._replace_page),
        ):
            with self.subTest(name):
                self.setUp()
                # Decode never received chunk 1: its pages keep their contents.
                self.decode = _DiagPool(num_pages=16, seed=2)
                for i in (0, 1, 4, 5):
                    self.prefill.copy_page_to(
                        self.decode, self.PREFILL_PAGES[i], self.DECODE_PAGES[i]
                    )
                self.assertNotEqual(
                    self._send(self._computer(), before_last), self._decode_digest()
                )

    def test_with_per_state_indices_equals_compute_over_the_same_pages(self):
        cell = _HybridDsaCell()
        with (
            envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(True),
            envs.SGLANG_KV_CHECKSUM_CHUNK_EXPECTED.override(True),
        ):
            computer = cell.computer()
        row = cell.scheduler.req_to_token_pool.req_to_token[1]
        states = cell.states(515)
        req = SimpleNamespace()
        computer.record_chunk(req, 0, 256, row[0:256], cell.page_size)
        computer.record_chunk(req, 256, 515, row[256:515], cell.page_size)
        kv_sum = computer.kv_sum_of_chunks(req.kv_checksum_chunks, 0, 515)
        items = computer._per_state_items(torch.tensor([2, 0, 3]), states)
        self.assertEqual(
            computer.compute_with_kv_sum(kv_sum, states),
            _ref_items_adler32(*zip(*[item[1:] for item in items])),
        )
        self.assertEqual(kv_sum[1], 3 * 64)

    def test_a_chunk_never_handed_to_the_sender_is_logged_and_fails(self):
        with self.assertLogs(_DIAG_LOGGER, level="WARNING") as logs:
            expected = self._send(self._computer(), skip={1})
        self.assertEqual(
            [r.getMessage() for r in logs.records],
            ["KV checksum chunks 0:8,16:21 do not tile 0:21"],
        )
        self.assertNotEqual(expected, self._decode_digest())

    def test_suffix_after_decode_cached_prefix(self):
        self.req = _make_req(0, self.TOKENS, start_idx=8)
        self.req.start_send_idx = 8
        computer = self._computer()
        pool = Mock(spec=HybridLinearKVPool)
        sched = _ChunkPrefillScheduler(
            computer, self.req_to_token, pool, torch.tensor([self.PREFILL_SLOT])
        )
        self.req.disagg_kv_sender = _ChunkSender()
        sched.send_kv_chunk(self.req, last_chunk=False, end_idx=16)
        sched.send_kv_chunk(self.req, last_chunk=True)
        ((_, expected, _), _) = sched.disagg_metadata_buffers.set_kv_checksum.call_args
        self.DECODE_PAGES = self.DECODE_PAGES[2:]
        self.assertEqual(expected, self._decode_digest())

    def test_switch_off_adds_no_reads_or_lines(self):
        logger = "sglang.srt.disaggregation.checksum"
        computer = self._computer(chunk_expected=False)
        pool = Mock(spec=HybridLinearKVPool)
        sched = _ChunkPrefillScheduler(
            computer, self.req_to_token, pool, torch.tensor([self.PREFILL_SLOT])
        )
        self.req.disagg_kv_sender = _ChunkSender()
        with self.assertNoLogs(logger, level="INFO"):
            sched.send_kv_chunk(self.req, last_chunk=False, end_idx=8)
            sched.send_kv_chunk(self.req, last_chunk=False, end_idx=16)
        self.adler.assert_not_called()
        self.assertFalse(hasattr(self.req, "kv_checksum_chunks"))
        with self.assertLogs(logger, level="INFO") as logs:
            self._computer()
        self.assertEqual(
            logs.output, [f"INFO:{logger}:kv checksum: per-chunk expected"]
        )


class TestSentNoDescribe(unittest.TestCase):
    """SGLANG_KV_CHECKSUM_SENT_NO_DESCRIBE: prefill's `KV checksum sent`
    line without the per-buffer digests that re-read the buffers."""

    SEQ_LEN = 257

    def setUp(self):
        self.cell = _HybridDsaCell()
        self.kv_idx = torch.tensor([2, 0])
        self.states = self.cell.states(self.SEQ_LEN)
        patcher = patch(
            "sglang.srt.disaggregation.checksum.adler32_strided_checksum",
            Mock(side_effect=_ref_items_adler32),
        )
        self.adler = patcher.start()
        self.addCleanup(patcher.stop)

    def _computer(self, chunk_expected, no_describe):
        with (
            envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(True),
            envs.SGLANG_KV_CHECKSUM_CHUNK_EXPECTED.override(chunk_expected),
            envs.SGLANG_KV_CHECKSUM_SENT_NO_DESCRIBE.override(no_describe),
        ):
            computer = self.cell.computer()
        # compute() on CPU tensors: the same bytes, without the CUDA asserts.
        computer.compute = lambda kv_pages, states: _ref_items_adler32(
            *zip(*[item[1:] for item in computer._per_state_items(kv_pages, states)])
        )
        computer.state_indices_for_request = lambda *args, **kwargs: self.states
        computer.describe = Mock(wraps=computer.describe)
        return computer

    def _send(self, computer):
        """(digest, `KV checksum sent` line, buffer reads) of the last chunk."""
        req = _make_req(0, self.SEQ_LEN)
        if computer.chunk_expected:
            row = self.cell.scheduler.req_to_token_pool.req_to_token[1]
            computer.record_chunk(req, 0, 256, row[0:256], self.cell.page_size)
            computer.record_chunk(
                req, 256, self.SEQ_LEN, row[256 : self.SEQ_LEN], self.cell.page_size
            )
            req.start_send_idx = self.SEQ_LEN  # nothing left for the last chunk
        sched = _FakePrefillScheduler(computer)
        self.adler.reset_mock()
        with (
            patch.object(
                SchedulerDisaggregationPrefillMixin,
                "_send_kv_chunk",
                lambda *args, **kwargs: None,
            ),
            patch(
                "sglang.srt.disaggregation.prefill.page_indices_for_request",
                lambda *args, **kwargs: self.kv_idx,
            ),
            self.assertLogs("sglang.srt.disaggregation.prefill", level="INFO") as logs,
        ):
            sched.send_kv_chunk(req, last_chunk=True)
        ((_, digest, _), _) = sched.disagg_metadata_buffers.set_kv_checksum.call_args
        (line,) = [m for m in logs.output if "KV checksum sent" in m]
        return digest, line.split(":", 2)[2], self.adler.call_count

    def test_same_digest_without_the_describe_reads(self):
        for chunk_expected in (False, True):
            with self.subTest(chunk_expected=chunk_expected):
                described = self._computer(chunk_expected, no_describe=False)
                d_digest, d_line, d_reads = self._send(described)
                described.describe.assert_called_once()
                plain = self._computer(chunk_expected, no_describe=True)
                p_digest, p_line, p_reads = self._send(plain)
                plain.describe.assert_not_called()
                self.assertEqual(p_digest, d_digest)
                head = f"KV checksum sent req=r0 bootstrap_room=12345 digest={d_digest:#x} "
                self.assertTrue(d_line.startswith(head), d_line)
                self.assertRegex(
                    d_line[len(head) :],
                    r"^kv:\S+ mamba:\S+ dsa_page:\S+ dsa_tail:\S+$",
                )
                if chunk_expected:
                    # The general KV's sum came from the chunks: kept, no read.
                    kv_part = d_line[len(head) :].split(" ")[0]
                    self.assertEqual(p_line, head + kv_part)
                    self.assertEqual(p_reads, 1)  # the state part of the digest
                    self.assertEqual(d_reads, 1 + 3)  # + mamba, dsa_page, dsa_tail
                else:
                    self.assertEqual(p_line, head.rstrip())  # no trailing space
                    self.assertEqual(p_reads, 0)  # compute() is the stand-in
                    self.assertEqual(d_reads, 4)  # kv, mamba, dsa_page, dsa_tail

    def test_switch_is_off_by_default_and_logs_once_when_on(self):
        logger = "sglang.srt.disaggregation.checksum"
        with envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(True):
            with self.assertLogs(logger, level="INFO") as off:
                self.assertTrue(self.cell.computer().sent_describe)
            with (
                envs.SGLANG_KV_CHECKSUM_SENT_NO_DESCRIBE.override(True),
                self.assertLogs(logger, level="INFO") as on,
            ):
                self.assertFalse(self.cell.computer().sent_describe)
        self.assertEqual(off.output, [f"INFO:{logger}:kv checksum: per-state indices"])
        self.assertEqual(
            on.output,
            [
                f"INFO:{logger}:kv checksum: per-state indices",
                f"INFO:{logger}:kv checksum: sent line without describe",
            ],
        )


_MATCHED_RE = re.compile(
    r"KV checksum matched req=(\S+) bootstrap_room=(\S+) check=(\d+) rank=(\d+)$"
)


def _matched_transfers(lines, tp_size):
    """What a log reader counts: (req, room, check) with a line from every
    TP rank is one transfer that matched on all of them."""
    ranks = {}
    for line in lines:
        m = _MATCHED_RE.search(line)
        if m:
            ranks.setdefault(m.groups()[:3], set()).add(int(m.group(4)))
    return sorted(k for k, v in ranks.items() if v == set(range(tp_size)))


class TestMatchedLog(unittest.TestCase):
    """SGLANG_KV_CHECKSUM_MATCHED_LOG on CPU: decode's verification with a
    stand-in computer, the drop-set collective standing in for TP peers."""

    TP = 4
    LOGGER = "sglang.srt.disaggregation.checksum"

    def _computer(self, rank, got, matched_log=True):
        """got: rid -> the digest this rank computes for it."""
        log = None
        if matched_log:
            with envs.SGLANG_KV_CHECKSUM_MATCHED_LOG.override(True):
                log = KvMatchedLog.from_kv_args(SimpleNamespace(engine_rank=rank))
        return SimpleNamespace(
            compute=Mock(side_effect=lambda pages, states: got[pages]),
            describe=Mock(return_value="kv:bytes=0,digest=0x1"),
            state_indices_for_request=Mock(return_value=None),
            per_state_indices=True,
            chunk_diag=None,
            matched_log=log,
        )

    def _verify(self, scheds, reqs_per_rank, reduce=None):
        """One verification call on every rank; returns the drop flags each
        rank saw and the number of collective calls."""
        local = [None] * len(scheds)
        collectives = []

        def all_reduce(flags, group, op):
            collectives.append(list(flags))
            return reduce(flags) if reduce else flags

        for r, (sched, reqs) in enumerate(zip(scheds, reqs_per_rank)):
            batch = SimpleNamespace(reqs=list(reqs))
            batch.filter_batch = lambda *, keep_indices, b=batch: setattr(
                b, "reqs", [b.reqs[i] for i in keep_indices]
            )
            with (
                patch("sglang.srt.disaggregation.decode.all_reduce_flags", all_reduce),
                patch(
                    "sglang.srt.disaggregation.decode.page_indices_for_request",
                    lambda s, req, seq_len, start_idx=0: req.rid,
                ),
                patch("sglang.srt.disaggregation.decode.prepare_abort"),
                envs.SGLANG_IS_IN_CI.override(False),
            ):
                sched._verify_kv_checksums(batch)
            local[r] = [req.rid for req in batch.reqs]
        return local, len(collectives)

    def _ranks(self, got_per_rank, matched_log=True):
        return [
            _FakeScheduler(
                self._computer(r, got, matched_log),
                torch.zeros(1, 1, dtype=torch.int64),
            )
            for r, got in enumerate(got_per_rank)
        ]

    def _lines(self, fn):
        with self.assertLogs(self.LOGGER, level="INFO") as logs:
            logging.getLogger(self.LOGGER).info("-")  # assertLogs needs one line
            fn()
        return [m for m in logs.output if "KV checksum matched" in m]

    @staticmethod
    def _reqs(*rids, expected=0x55):
        return [
            _make_req(expected, 4, rid=rid, bootstrap_host=f"h-{rid}") for rid in rids
        ]

    def test_four_ranks_matching_in_one_check_count_once(self):
        scheds = self._ranks([{"a": 0x55}] * self.TP)
        lines = self._lines(
            lambda: (
                self._verify(scheds, [[]] * self.TP),  # a call with nothing in it
                self._verify(scheds, [self._reqs("a") for _ in range(self.TP)]),
            )
        )
        self.assertEqual(len(lines), self.TP)
        self.assertEqual(
            lines[0].split(":", 2)[2],
            "KV checksum matched req=a bootstrap_room=12345 check=2 rank=0",
        )
        self.assertEqual(_matched_transfers(lines, self.TP), [("a", "12345", "2")])

    def test_skipped_and_mismatched_transfers_leave_no_line(self):
        # "ok" matches everywhere; "bad" differs on rank 2 only; "peer"
        # matches on these ranks but the collective reports it dropped (a
        # rank outside the test differed); "skip" has no digest, "nosig"
        # comes from a prefill of another layout, then a health check.
        got = [{"ok": 0x55, "bad": 0x55, "peer": 0x55} for _ in range(self.TP)]
        got[2]["bad"] = 0x66
        scheds = self._ranks(got)
        for s in scheds:
            s.disagg_decode_prealloc_queue.kv_manager.should_verify_kv_checksum = (
                lambda addr: addr != "h-nosig:8998"
            )
        reqs = lambda: (
            self._reqs("ok", "bad", "peer", "nosig")
            + self._reqs("skip", expected=0)
            + self._reqs("HEALTH_CHECK_1")
        )
        # The MAX over ranks: rank 2 flags "bad", the outside rank "peer".
        drops = [0, 1, 1, 0, 0, 0]
        lines = self._lines(
            lambda: self._verify(
                scheds,
                [reqs() for _ in range(self.TP)],
                reduce=lambda f: [max(x, y) for x, y in zip(f, drops)],
            )
        )
        self.assertEqual(len(lines), self.TP)
        self.assertEqual(_matched_transfers(lines, self.TP), [("ok", "12345", "1")])

    def test_lines_of_different_checks_or_missing_ranks_do_not_count(self):
        scheds = self._ranks([{"a": 0x55, "b": 0x55}] * self.TP)
        # Check 1: "a" verified on ranks 0 and 1 only (the others had no
        # digest for it); check 2: on ranks 2 and 3. "b": ranks 0..2 only.
        first = [self._reqs("a", "b") for _ in range(2)] + [
            self._reqs("a", expected=0) + self._reqs("b"),
            self._reqs("a", "b", expected=0),
        ]
        second = [self._reqs("a", expected=0) for _ in range(2)] + [
            self._reqs("a") for _ in range(2)
        ]
        lines = self._lines(
            lambda: (self._verify(scheds, first), self._verify(scheds, second))
        )
        self.assertEqual(
            sorted(_MATCHED_RE.search(line).group(1, 3, 4) for line in lines),
            [
                ("a", "1", "0"),
                ("a", "1", "1"),
                ("a", "2", "2"),
                ("a", "2", "3"),
                ("b", "1", "0"),
                ("b", "1", "1"),
                ("b", "1", "2"),
            ],
        )
        self.assertEqual(_matched_transfers(lines, self.TP), [])

    def test_same_reads_collectives_and_drops_with_the_log_on_or_off(self):
        got = [{"ok": 0x55, "bad": 0x66}] * self.TP
        counts = {}
        for on in (False, True):
            scheds = self._ranks(got, matched_log=on)
            dropped, collectives = self._verify(
                scheds, [self._reqs("ok", "bad") for _ in range(self.TP)]
            )
            c = scheds[0].kv_checksum_computer
            counts[on] = (
                c.compute.call_count,
                c.describe.call_count,
                c.state_indices_for_request.call_count,
                collectives,
                dropped,
            )
        self.assertEqual(counts[True], counts[False])
        self.assertEqual(counts[True][:4], (2, 1, 2, self.TP))

    def test_switch_is_off_by_default_and_logs_once_when_on(self):
        kv_args = SimpleNamespace(engine_rank=3)
        with self.assertNoLogs(self.LOGGER, level="INFO"):
            self.assertIsNone(KvMatchedLog.from_kv_args(kv_args))
        with (
            envs.SGLANG_KV_CHECKSUM_MATCHED_LOG.override(True),
            self.assertLogs(self.LOGGER, level="INFO") as logs,
        ):
            KvMatchedLog.from_kv_args(kv_args)
        self.assertEqual(
            logs.output, [f"INFO:{self.LOGGER}:kv checksum: matched log rank=3"]
        )


if __name__ == "__main__":
    unittest.main()
