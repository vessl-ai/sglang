"""Residual add + RMSNorm + MXFP8 quantization in one pass (draft, not yet run on a GPU).

Replaces, after MegaMoE in a prefill graph, the three kernels
    hidden = output + shared                       (elementwise add)
    hidden, residual = next_norm(hidden, residual) (fused_add_rmsnorm)
    q, sf = mxfp8_quantize(hidden, swizzled)       (flashinfer quantize)
with one kernel that writes the new residual in place and the quantized
activation in FlashInfer's 128x4 scale layout (the layout `Mxfp8SwizzledInput`
carries). The quantization epilogue is `mxfp8_epilogue` of the fork.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.quantization.mxfp8_epilogue import mxfp8_epilogue

# Variant the model path uses (chosen by the micro-benchmark, set per cell):
# the next norm reads the bf16-rounded residual sum (1) or the fp32 sum (0).
_ROUND_SUM = os.environ.get("SGLANG_ADD_RMSNORM_MXFP8_ROUND_SUM", "0") == "1"
_NUM_WARPS = int(os.environ.get("SGLANG_ADD_RMSNORM_MXFP8_WARPS", "8"))


@triton.jit
def _add_rmsnorm_mxfp8_kernel(
    X,
    X2,
    R,
    W,
    Y,
    Q,
    S,
    SX,
    M,
    K: tl.constexpr,
    EPS: tl.constexpr,
    WOFF: tl.constexpr,
    BLOCK: tl.constexpr,
    GROUPS: tl.constexpr,
    HAS_X2: tl.constexpr,
    EMIT_Y: tl.constexpr,
    ROUND_SUM: tl.constexpr,
):
    row = tl.program_id(0)
    if row < M:
        h = tl.arange(0, BLOCK)
        msk = h < K
        v = tl.load(X + row * SX + h, msk, 0).to(tl.float32)
        if HAS_X2:
            # `output + shared` is a bf16 tensor add today: round the sum to bf16.
            v = (
                (v + tl.load(X2 + row * SX + h, msk, 0).to(tl.float32))
                .to(tl.bfloat16)
                .to(tl.float32)
            )
        r = tl.load(R + row * K + h, msk, 0).to(tl.float32)
        s = v + r
        sb = s.to(tl.bfloat16)
        tl.store(R + row * K + h, sb, msk)
        if ROUND_SUM:
            s = sb.to(tl.float32)
        ss = tl.sum(s * s, 0)
        inv = tl.rsqrt(ss / K + EPS)
        w = tl.load(W + h, msk, 0).to(tl.float32) + WOFF
        y = (s * inv * w).to(tl.bfloat16)
        if EMIT_Y:
            tl.store(Y + row * K + h, y, msk)
        mxfp8_epilogue(y, row, Q, S, K, BLOCK, GROUPS, 0, GROUPS)
    else:
        # Padding scale entries are disjoint from the live rows above.
        last = (tl.cdiv(M, 128) - 1) * 128
        local = (row - M) * 512 + tl.arange(0, 512)
        pad_row = last + ((local // 4) % 4) * 32 + ((local // 16) % 32)
        tl.store(S + last * GROUPS + local, 0, (local < GROUPS * 128) & (pad_row >= M))


def add_rmsnorm_mxfp8(
    x: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    x2: torch.Tensor | None = None,
    weight_offset: float = 0.0,
    emit_bf16: bool = False,
    round_sum: bool | None = None,
    num_warps: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """residual <- residual + x (+ x2) in place; returns (y_bf16 or None, q, sf).

    `x`, `x2`, `residual` are contiguous bf16 [m, k]; `sf` is the flat uint8
    128x4-swizzled scale buffer (what `Mxfp8SwizzledInput.scales` holds).
    """
    m, k = x.shape
    assert m > 0 and k % 128 == 0
    round_sum = _ROUND_SUM if round_sum is None else round_sum
    num_warps = _NUM_WARPS if num_warps is None else num_warps
    assert x.dtype == residual.dtype == weight.dtype == torch.bfloat16
    assert x.stride(1) == 1 and residual.is_contiguous() and residual.shape == x.shape
    assert x2 is None or (x2.shape == x.shape and x2.stride() == x.stride())
    y = torch.empty_like(x, memory_format=torch.contiguous_format) if emit_bf16 else x
    q = torch.empty((m, k), dtype=torch.float8_e4m3fn, device=x.device)
    sf = torch.empty(
        (k // 32) * triton.cdiv(m, 128) * 128, dtype=torch.uint8, device=x.device
    )
    block = triton.next_power_of_2(k)
    _add_rmsnorm_mxfp8_kernel[(m + triton.cdiv((k // 32) * 128, 512),)](
        x,
        x if x2 is None else x2,
        residual,
        weight,
        y,
        q,
        sf,
        SX=x.stride(0),
        M=m,
        K=k,
        EPS=eps,
        WOFF=weight_offset,
        BLOCK=block,
        GROUPS=k // 32,
        HAS_X2=x2 is not None,
        EMIT_Y=emit_bf16,
        ROUND_SUM=round_sum,
        num_warps=num_warps,
        enable_fp_fusion=False,
    )
    return (y if emit_bf16 else None), q, sf
