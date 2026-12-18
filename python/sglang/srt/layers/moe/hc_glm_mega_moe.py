"""Run block-FP8 MoE experts through DeepGEMM MegaMoE (experiment).

SGLANG_HC_GLM_MEGA_MOE=1 with --moe-a2a-backend megamoe on an SM100-class GPU.
MegaMoE's fp8xfp8 kernel reads one UE8M0 weight scale per row and per 32 K
elements; a 128x128 block-FP8 checkpoint has one scale per 128 rows and 128 K
elements. Once Fp8MoEMethod has requantized the block scales to UE8M0 for
DeepGEMM (as the deep_gemm runner does), each block scale is repeated over its
128 rows and its four 32-wide K groups and handed to
build_mega_moe_experts_weights. The FP8 weight bytes stay as requantized, so a
weight dequantizes to the same value as on the deep_gemm runner.

Under prefill CP each rank hands MegaMoE its own CP shard (the FFN boundary
does not gather rows for an all-to-all MoE) and gets the combined output for
those rows back, so the CP FP8 gather (SGLANG_HC_CP_MOE_FP8) and its fused
reduce-scatter stay off. The non-mega MoE path is not a valid fallback here
(the experts are expert-parallel and the rows are not reduced afterwards), so a
layer whose experts were not built, or a forward with more rows per rank than
SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK, raises instead.
"""

from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_HC_GLM_MEGA_MOE", "") == "1"

_BLOCK = 128
_GROUP_K = 32

_built_layers = 0


def active() -> bool:
    if not ENABLED:
        return False
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return get_moe_a2a_backend().is_megamoe()


def unpack_ue8m0(sf_packed: torch.Tensor, k_blocks: int) -> torch.Tensor:
    """DeepGEMM's packed UE8M0 scales, (..., rows, ceil(k_blocks / 4)) int32 in
    any strides with four exponent bytes per word (lowest byte first), as fp32
    powers of two of shape (..., rows, k_blocks)."""
    if sf_packed.dtype != torch.int32:
        raise RuntimeError(f"packed UE8M0 scales must be int32, got {sf_packed.dtype}")
    # A fresh copy: .contiguous() keeps the TMA stride of a one-word last dim.
    words = torch.empty(sf_packed.shape, dtype=torch.int32, device=sf_packed.device)
    exponents = words.copy_(sf_packed).view(torch.uint8)[..., :k_blocks]
    return (exponents.to(torch.int32) << 23).view(torch.float32)


def block_scales_per_row(sf: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """The 128x128 block scales of (E, n, k) weights as (E, n, k / 128) fp32,
    one row per weight row. Takes DeepGEMM's packed UE8M0 form (rows already
    expanded) or the (E, n / 128, k / 128) fp32 form."""
    k_blocks = k // _BLOCK
    if sf.dtype == torch.int32:
        rows = unpack_ue8m0(sf, k_blocks)
    elif sf.dtype == torch.float32 and sf.shape[-2:] == (
        (n + _BLOCK - 1) // _BLOCK,
        k_blocks,
    ):
        rows = sf.repeat_interleave(_BLOCK, dim=-2)[..., :n, :]
    else:
        raise RuntimeError(
            f"unexpected block scales {sf.dtype} {tuple(sf.shape)} for weights "
            f"(..., {n}, {k})"
        )
    if rows.shape[-2:] != (n, k_blocks):
        raise RuntimeError(f"block scales give {tuple(rows.shape)}, not (..., {n}, {k_blocks})")
    bits = rows.view(torch.int32)
    if bool(((bits & 0x7FFFFF) != 0).any()) or bool((rows <= 0).any()):
        raise RuntimeError("block scales are not positive powers of two (UE8M0)")
    return rows


def block_scales_per_32(sf: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """(E, n, k / 32) fp32 scales for MegaMoE's (1, 32) recipe: each 128x128
    block scale repeated over its rows and its four 32-wide K groups."""
    return block_scales_per_row(sf, n, k).repeat_interleave(_BLOCK // _GROUP_K, dim=-1)


def build_block_fp8_experts(layer, weight_block_size, w2_weight_block_size) -> None:
    """Turn a block-FP8 expert layer, after its UE8M0 requant, into MegaMoE's
    fp8xfp8 weights."""
    global _built_layers
    from sglang.srt.layers.moe.mega_moe import build_mega_moe_experts_weights

    for name, block in (("w13", weight_block_size), ("w2", w2_weight_block_size)):
        if list(block or []) != [_BLOCK, _BLOCK]:
            raise RuntimeError(f"{name} block size {block}: needs 128x128 blocks")
    for weight, scale in (
        (layer.w13_weight, layer.w13_weight_scale_inv),
        (layer.w2_weight, layer.w2_weight_scale_inv),
    ):
        if weight.dtype != torch.float8_e4m3fn:
            raise RuntimeError(f"expert weights are {weight.dtype}, not float8_e4m3fn")
        if not getattr(scale, "format_ue8m0", False):
            raise RuntimeError(
                "expert block scales were not requantized to UE8M0 "
                "(needs the deep_gemm MoE runner and DeepGEMM UE8M0 scales)"
            )
        n, k = weight.shape[-2:]
        scale.data = block_scales_per_32(scale.data, n, k)
        scale.format_ue8m0 = False
    build_mega_moe_experts_weights(layer)
    _built_layers += 1


def check_ready(model: torch.nn.Module) -> None:
    """Fail at startup unless every MoE layer of the model runs MegaMoE, and log
    the one line that shows the patch is on."""
    from sglang.srt.layers.moe.mega_moe import is_mega_moe_experts_ready
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    names = [n for n, m in model.named_modules() if isinstance(m, DeepseekV2MoE)]
    missing = [
        n
        for n, m in model.named_modules()
        if isinstance(m, DeepseekV2MoE) and not is_mega_moe_experts_ready(m.experts)
    ]
    if missing:
        raise RuntimeError(
            f"SGLANG_HC_GLM_MEGA_MOE: {len(missing)} of {len(names)} MoE layers have "
            f"no MegaMoE weights, e.g. {missing[:3]}"
        )
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel

    if get_parallel().tp_rank != 0:
        return
    logger.info(
        "SGLANG_HC_GLM_MEGA_MOE applied: %d MoE layers run block-FP8 experts "
        "through DeepGEMM MegaMoE fp8xfp8 (%d built in this process), "
        "SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=%d",
        len(names),
        _built_layers,
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
    )


def no_fallback(reason: str) -> RuntimeError:
    return RuntimeError(
        f"SGLANG_HC_GLM_MEGA_MOE: {reason}; the non-mega MoE path is not valid "
        "with these expert-parallel weights"
    )
