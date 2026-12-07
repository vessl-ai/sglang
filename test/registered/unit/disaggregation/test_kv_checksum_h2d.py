"""SGLANG_KV_CHECKSUM_ASYNC_TAIL_H2D copies the live DSA tail slot ids to the
GPU with async_h2d. The checksum's inputs and digest must not change."""

import ctypes
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    per_state_indices_for_request,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_LOGGER = "sglang.srt.disaggregation.checksum"
_STATE_TYPES = [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]


def _ref_items_adler32(ptrs, strides, indices) -> int:
    parts = []
    for base, stride, idx in zip(ptrs, strides, indices):
        for i in idx.tolist():
            parts.append(ctypes.string_at(base + i * stride, stride))
    return zlib.adler32(b"".join(parts))


class _Cell:
    """A GLM-like hybrid pool on CPU: mamba slots, DSA index pages and a
    compressed-tail ring; request row 1 sits on shuffled pages."""

    page_size = 256
    num_pages = 4
    slot_bytes = 8

    def __init__(self, tail_extra_slots=0):
        gen = torch.Generator().manual_seed(0)

        def rand(*shape):
            return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen)

        self.ring = 4 + tail_extra_slots
        self.kv = rand(self.num_pages, 64)
        self.mamba = rand(3, 32)
        self.dsa = rand(self.num_pages, 48)
        self.tail = [rand(3, self.ring, self.slot_bytes) for _ in range(2)]
        order = torch.tensor([2, 0, 3, 1])
        tokens = torch.arange(self.num_pages * self.page_size)
        row = order[tokens // self.page_size] * self.page_size + (
            tokens % self.page_size
        )
        pool = Mock(spec=HybridLinearKVPool)
        pool.page_size = self.page_size
        pool.use_dsa = True
        pool.layer_router = SimpleNamespace(wrapped_view=lambda: object())
        pool.full_kv_pool = SimpleNamespace(
            kpool_use_compress=True, index_kpool=4, tail_extra_slots=tail_extra_slots
        )
        self.scheduler = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(
                page_size=self.page_size,
                get_kvcache=lambda: pool,
                state_ids=lambda sub_pool: IdSpace(key=(sub_pool, None)),
                storage=SimpleNamespace(entry_sub_pools=lambda: ()),
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.stack([torch.zeros_like(row), row]),
                req_index_to_mamba_index_mapping=torch.tensor([0, 2]),
                state_sub_pool="mamba",
            ),
        )
        self.req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=1))

    def computer(self, *, per_state=True, async_tail=False):
        row_bytes = self.ring * self.slot_bytes
        with (
            envs.SGLANG_KV_CHECKSUM_PER_STATE_INDICES.override(per_state),
            envs.SGLANG_KV_CHECKSUM_ASYNC_TAIL_H2D.override(async_tail),
        ):
            return KvChecksumComputer(
                torch.device("cpu"),
                kv_data_ptrs=[self.kv.data_ptr()],
                kv_item_lens=[64],
                state_data_ptrs=[
                    [self.mamba.data_ptr()],
                    [self.dsa.data_ptr(), self.dsa.data_ptr()],
                    [t.data_ptr() for t in self.tail],
                ],
                state_item_lens=[[32], [48, 0], [row_bytes, row_bytes]],
                state_types=_STATE_TYPES,
            )

    def states(self, seq_len, start_idx=0, *, async_tail):
        return per_state_indices_for_request(
            self.scheduler,
            self.req,
            seq_len,
            start_idx,
            _STATE_TYPES,
            torch.device("cpu"),
            async_tail,
        )

    def describe(self, computer, states):
        with patch(
            "sglang.srt.disaggregation.checksum.adler32_strided_checksum",
            _ref_items_adler32,
        ):
            return computer.describe(torch.tensor([2, 0]), states)


# (name, seq_len, start_idx, ring extra slots)
_CASES = [
    ("empty tail", 256, 0, 0),
    ("partial tail", 257, 0, 0),
    ("last partial page after a cached prefix", 515, 256, 0),
    ("tail wraps the ring", 19, 0, 2),
]


class TestAsyncTailH2d(unittest.TestCase):
    def _assert_same_states(self, a, b):
        self.assertEqual([s.kind for s in a], [s.kind for s in b])
        for x, y in zip(a, b):
            self.assertEqual(x.indices.dtype, y.indices.dtype)
            self.assertEqual(x.indices.tolist(), y.indices.tolist())
            self.assertEqual(x.slots_per_item, y.slots_per_item)

    def test_same_ids_order_dtype_and_digest(self):
        for name, seq_len, start_idx, extra in _CASES:
            with self.subTest(name):
                cell = _Cell(extra)
                computer = cell.computer()
                eager = cell.states(seq_len, start_idx, async_tail=False)
                asynch = cell.states(seq_len, start_idx, async_tail=True)
                self._assert_same_states(eager, asynch)
                self.assertEqual(asynch[2].indices.dtype, torch.int64)
                self.assertEqual(
                    cell.describe(computer, eager), cell.describe(computer, asynch)
                )

    def test_pageable_host_memory_gives_the_same_result(self):
        for name, seq_len, start_idx, extra in _CASES:
            with self.subTest(name):
                cell = _Cell(extra)
                eager = cell.states(seq_len, start_idx, async_tail=False)
                with patch(
                    "sglang.srt.utils.device.is_pin_memory_available",
                    return_value=False,
                ):
                    asynch = cell.states(seq_len, start_idx, async_tail=True)
                self._assert_same_states(eager, asynch)

    def test_reused_row_reads_the_current_request(self):
        # The row is re-used by a shorter request after a re-wait; each call
        # builds its ids from the request it is given, nothing is kept.
        cell = _Cell(2)
        for seq_len in (515, 19, 257, 256):
            with self.subTest(seq_len=seq_len):
                self._assert_same_states(
                    cell.states(seq_len, async_tail=False),
                    cell.states(seq_len, async_tail=True),
                )

    def test_one_changed_valid_byte_changes_the_digest_on_both_paths(self):
        cell = _Cell()
        computer = cell.computer()
        for async_tail in (False, True):
            with self.subTest(async_tail=async_tail):
                states = cell.states(257, async_tail=async_tail)  # live: slot 0
                before = cell.describe(computer, states)
                cell.tail[1][1, 0, 3] ^= 0xFF  # a live tail byte
                changed = cell.describe(computer, states)
                cell.tail[1][1, 0, 3] ^= 0xFF
                cell.tail[1][1, 1, 3] ^= 0xFF  # a dead slot of the row
                dead = cell.describe(computer, states)
                cell.tail[1][1, 1, 3] ^= 0xFF
                self.assertNotEqual(changed, before)
                self.assertEqual(dead, before)

    def test_off_reads_and_logs_nothing_new(self):
        cell = _Cell()
        with self.assertNoLogs(_LOGGER, level="INFO"):
            computer = cell.computer(per_state=False)
        self.assertFalse(computer.async_tail_h2d)
        with patch("sglang.srt.disaggregation.checksum.async_h2d") as h2d:
            with self.assertLogs(_LOGGER, level="INFO") as logs:
                computer = cell.computer(per_state=True, async_tail=False)
            self.assertEqual(
                logs.output, [f"INFO:{_LOGGER}:kv checksum: per-state indices"]
            )
            computer.state_indices_for_request(cell.scheduler, cell.req, 257)
            h2d.assert_not_called()

    def test_on_logs_one_line_and_uses_async_h2d_for_the_tail_only(self):
        cell = _Cell()
        with self.assertLogs(_LOGGER, level="INFO") as logs:
            computer = cell.computer(per_state=True, async_tail=True)
        self.assertEqual(
            logs.output,
            [
                f"INFO:{_LOGGER}:kv checksum: per-state indices",
                f"INFO:{_LOGGER}:kv checksum: async tail h2d",
            ],
        )
        with patch(
            "sglang.srt.disaggregation.checksum.async_h2d",
            return_value=torch.tensor([7], dtype=torch.int64),
        ) as h2d:
            states = computer.state_indices_for_request(cell.scheduler, cell.req, 257)
        h2d.assert_called_once()
        self.assertEqual(h2d.call_args.args[0], [1 * 4 + 0])  # row 1, slot 0
        self.assertEqual(h2d.call_args.kwargs["dtype"], torch.int64)
        self.assertEqual(states[2].indices.tolist(), [7])

    def test_without_per_state_indices_the_switch_does_nothing(self):
        cell = _Cell()
        with self.assertNoLogs(_LOGGER, level="INFO"):
            computer = cell.computer(per_state=False, async_tail=True)
        self.assertFalse(computer.async_tail_h2d)


if __name__ == "__main__":
    unittest.main()
