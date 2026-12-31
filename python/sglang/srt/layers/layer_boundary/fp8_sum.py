# SPDX-License-Identifier: Apache-2.0
"""Prototype: a layer output's TP sum sent as fp8 e4m3, one scale per token row.

Every rank scales a row by the same factor (the row's largest magnitude across
ranks times the world size), so NCCL can sum the fp8 values directly and no
partial sum can leave the e4m3 range.
"""

import os
from typing import Optional

import torch
import triton
import triton.language as tl
from torch.distributed import ReduceOp

from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
    buffer_type,
    cudaStream_t,
    ncclRedOpTypeEnum,
)

_ENABLED = os.environ.get("HC_FP8_ALLREDUCE") == "1"
# Arbitrary; keeps small extends on the exact bf16 sum.
_MIN_ROWS = int(os.environ.get("HC_FP8_ALLREDUCE_MIN_ROWS", "1024"))
# ncclFloat8e4m3 in nccl.h since NCCL 2.24; the pynccl enum stops at bf16.
_NCCL_FLOAT8_E4M3 = 10
_E4M3_MAX = 448.0
_BLOCK = 2048


@triton.jit
def _row_amax_kernel(x_ptr, amax_ptr, hidden, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for start in range(0, hidden, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * hidden + offs, mask=offs < hidden, other=0.0)
        acc = tl.maximum(acc, tl.abs(x.to(tl.float32)))
    tl.store(amax_ptr + row, tl.max(acc, axis=0))


@triton.jit
def _quantize_kernel(x_ptr, amax_ptr, q_ptr, hidden, headroom, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    scale = tl.maximum(tl.load(amax_ptr + row) * headroom, 1e-30)
    for start in range(0, hidden, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row * hidden + offs, mask=offs < hidden, other=0.0)
        q = (x.to(tl.float32) / scale).to(q_ptr.dtype.element_ty)
        tl.store(q_ptr + row * hidden + offs, q, mask=offs < hidden)


@triton.jit
def _dequantize_kernel(q_ptr, amax_ptr, out_ptr, hidden, headroom, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    scale = tl.maximum(tl.load(amax_ptr + row) * headroom, 1e-30)
    for start in range(0, hidden, BLOCK):
        offs = start + tl.arange(0, BLOCK)
        q = tl.load(q_ptr + row * hidden + offs, mask=offs < hidden, other=0.0)
        out = (q.to(tl.float32) * scale).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * hidden + offs, out, mask=offs < hidden)


def maybe_fp8_all_reduce(group, partial: torch.Tensor) -> Optional[torch.Tensor]:
    """Sum ``partial`` over ``group`` in place through fp8, or None to use bf16."""
    if not (
        _ENABLED
        and partial.dtype == torch.bfloat16
        and partial.dim() == 2
        and partial.shape[0] >= _MIN_ROWS
        and partial.is_contiguous()
        and group.world_size > 1
    ):
        return None
    comm = group.get_available_pynccl_comm()
    if comm is None:
        return None
    rows, hidden = partial.shape
    headroom = group.world_size / _E4M3_MAX
    amax = torch.empty(rows, dtype=torch.float32, device=partial.device)
    quantized = torch.empty(
        rows, hidden, dtype=torch.float8_e4m3fn, device=partial.device
    )
    _row_amax_kernel[(rows,)](partial, amax, hidden, BLOCK=_BLOCK)
    with comm.change_state(enable=True):
        comm.all_reduce(amax, op=ReduceOp.MAX)
        _quantize_kernel[(rows,)](
            partial, amax, quantized, hidden, headroom, BLOCK=_BLOCK
        )
        stream = torch.cuda.current_stream()
        comm.nccl.ncclAllReduce(
            buffer_type(quantized.data_ptr()),
            buffer_type(quantized.data_ptr()),
            quantized.numel(),
            _NCCL_FLOAT8_E4M3,
            ncclRedOpTypeEnum.from_torch(ReduceOp.SUM),
            comm.comm,
            cudaStream_t(stream.cuda_stream),
        )
    _dequantize_kernel[(rows,)](
        quantized, amax, partial, hidden, headroom, BLOCK=_BLOCK
    )
    return partial
