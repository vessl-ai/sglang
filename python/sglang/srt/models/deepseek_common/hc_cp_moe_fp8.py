"""Gather CP prefill MoE inputs as one packed FP8 payload (experiment).

SGLANG_HC_CP_MOE_FP8=1. Under interleaved prefill CP each sparse MoE layer
all-gathers its BF16 input rows over the attention-CP group, then routes them
and quantizes them for DeepGEMM on every rank. Routing and per-token-group
quantization are row-local, so each rank does both on its own rows and gathers
the result instead: FP8 values, DeepGEMM's packed UE8M0 scales, and the top-k
weights and ids, in one payload (4,200 bytes per token instead of 8,192). The
MoE then sees the same FP8 rows and routing as before.

Upstream #46813 does this for SM90 DeepGEMM (float32 scales) on a newer layer
boundary; this is the SM100 form on this fork's code: the gathered scales stay
packed UE8M0, and DeepGEMM's scatter reads them, like the FP8 rows, in place
from the payload through their strides.

The flow has three steps, each checked so that a broken handoff raises instead
of reading wrong rows:
  1. local_ffn_rows(): the FFN boundary's CP gather returns this rank's rows.
  2. gather(): route, quantize, pack, all-gather and unpack; stash the result
     against a placeholder for the gathered BF16 rows.
  3. take(): the MoE forward claims the stash by the placeholder's identity.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import NamedTuple, Optional, Tuple

import torch

ENABLED = os.environ.get("SGLANG_HC_CP_MOE_FP8", "") == "1"

_BLOCK = 128


class CpUe8m0PreQuant(NamedTuple):
    """Gathered FP8 rows and DeepGEMM packed UE8M0 scales (int32, four groups
    each), both strided views into the gathered payload."""

    q: torch.Tensor
    scale: torch.Tensor


_skip_cp_gather = False
_skipped_cp_gather = False
_pending: Optional[Tuple[torch.Tensor, CpUe8m0PreQuant, object]] = None


def _static_eligible(mlp) -> bool:
    cached = getattr(mlp, "_hc_cp_moe_fp8_eligible", None)
    if cached is not None:
        return cached
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.moe import get_moe_runner_backend, hc_glm_mega_moe
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
    from sglang.srt.runtime_context import get_exec

    experts = getattr(mlp, "experts", None)
    ok = bool(
        experts is not None
        and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        and get_moe_runner_backend().is_deep_gemm()
        and isinstance(experts.quant_method, Fp8MoEMethod)
        and getattr(mlp, "num_fused_shared_experts", 0) > 0
        and not getattr(mlp, "_enable_a2a_moe", False)
        # MegaMoE takes each CP rank's own rows: nothing to gather.
        and not hc_glm_mega_moe.active()
        and not getattr(mlp, "is_hash", False)
        and getattr(mlp.gate, "e_score_correction_bias_vl", None) is None
        and not get_exec().moe.enable_eplb
    )
    mlp._hc_cp_moe_fp8_eligible = ok
    return ok


def eligible(mlp, forward_batch) -> bool:
    """Whether this layer and batch take the FP8 gather. Every input is the
    same on all CP ranks, so they all take the same path."""
    if not ENABLED or not _static_eligible(mlp):
        return False
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.runtime_context import get_parallel

    mode = forward_batch.forward_mode
    return bool(
        get_parallel().attn_cp_size > 1
        and mode.is_extend()
        and not mode.is_idle()
        and getattr(forward_batch, "attn_cp_metadata", None) is not None
        and not is_in_tc_piecewise_cuda_graph()
    )


@contextmanager
def local_ffn_rows():
    """Make the FFN boundary's CP gather hand back this rank's rows."""
    global _skip_cp_gather, _skipped_cp_gather
    if _skip_cp_gather or _pending is not None:
        raise RuntimeError("CP MoE FP8 gather re-entered")
    _skip_cp_gather, _skipped_cp_gather = True, False
    try:
        yield
        if not _skipped_cp_gather:
            raise RuntimeError("the FFN boundary did not run its CP gather")
    finally:
        _skip_cp_gather = False


def skips_cp_gather() -> bool:
    """Called by the CP gather step: True when it must return local rows."""
    global _skipped_cp_gather
    if not _skip_cp_gather:
        return False
    if _skipped_cp_gather:
        raise RuntimeError("more than one CP gather inside local_ffn_rows()")
    _skipped_cp_gather = True
    return True


def gather(mlp, hidden_states: torch.Tensor) -> torch.Tensor:
    """Route and quantize this rank's rows, gather them packed, and return a
    placeholder for the gathered BF16 rows that the MoE forward claims."""
    global _pending
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )
    from sglang.srt.layers.cp.interleave import attn_cp_interleave_gather
    from sglang.srt.layers.moe.topk import TopKOutputChecker

    rows, hidden = hidden_states.shape
    if hidden_states.dtype != torch.bfloat16 or hidden % (_BLOCK * 4):
        raise RuntimeError(f"CP MoE FP8 gather got {hidden_states.dtype} {hidden}")
    # Same routing as DeepseekV2MoE.forward_normal, on the BF16 rows.
    router_logits = mlp.gate(hidden_states, None)
    topk = mlp.topk(hidden_states, router_logits)
    if not TopKOutputChecker.format_is_standard(topk):
        raise RuntimeError(f"CP MoE FP8 gather needs standard top-k, got {topk.format}")
    weights, ids = topk.topk_weights, topk.topk_ids
    if weights.dtype != torch.float32 or ids.dtype != torch.int32:
        raise RuntimeError(f"top-k dtypes {weights.dtype} {ids.dtype}")
    # The quantization DeepGEMM's runner applies to the gathered rows.
    q, scale = sglang_per_token_group_quant_fp8(
        hidden_states,
        _BLOCK,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    payload = pack(q, scale, weights, ids)
    pre_quant, topk_output = unpack(
        attn_cp_interleave_gather(payload), hidden, ids.shape[1]
    )
    placeholder = hidden_states.new_empty((pre_quant.q.shape[0], hidden))
    _pending = (placeholder, pre_quant, topk_output)
    return placeholder


def pack(q, scale, weights, ids) -> torch.Tensor:
    """One int32 row per token: FP8 values, packed UE8M0 scales, top-k weights
    and ids. Word-sized columns keep the concatenation a fast copy."""
    return torch.cat(
        [
            q.view(torch.int32),
            scale.contiguous(),
            weights.contiguous().view(torch.int32),
            ids.contiguous(),
        ],
        dim=1,
    )


def unpack(gathered: torch.Tensor, hidden: int, k: int):
    """(pre_quant, topk_output) from gathered payload rows. The FP8 values and
    scales stay strided views of the payload; DeepGEMM's scatter reads them
    through their strides."""
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    s0 = hidden // 4
    s1 = s0 + hidden // _BLOCK // 4
    s2 = s1 + k
    if gathered.dtype != torch.int32 or gathered.shape[1] != s2 + k:
        raise RuntimeError(
            f"CP MoE FP8 payload {gathered.dtype} {tuple(gathered.shape)}"
        )
    pre_quant = CpUe8m0PreQuant(
        gathered[:, :s0].view(torch.float8_e4m3fn), gathered[:, s0:s1]
    )
    topk_output = StandardTopKOutput(
        gathered[:, s1:s2].view(torch.float32).contiguous(),
        gathered[:, s2:].contiguous(),
        None,
    )
    return pre_quant, topk_output


def take(hidden_states: torch.Tensor):
    """(pre_quant, topk_output) stashed for this placeholder, else None."""
    global _pending
    if _pending is None:
        return None
    placeholder, pre_quant, topk_output = _pending
    if hidden_states is not placeholder:
        raise RuntimeError("CP MoE FP8 payload reached a different tensor")
    _pending = None
    return pre_quant, topk_output


def check_consumed() -> None:
    if _pending is not None:
        raise RuntimeError("CP MoE FP8 payload was never consumed")
