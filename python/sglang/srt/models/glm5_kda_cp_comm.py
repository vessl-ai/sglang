"""Move less over the attention-CP group around GLM-5 KDA layers (experiment).

SGLANG_GLM5_KDA_CP_COMM=1, with SGLANG_GLM5_KDA_FP8_PROJ=1. Under interleaved
prefill CP each KDA layer all-gathers its BF16 input rows (8 KiB a token) and
reduce-scatters BF16 o_proj partial sums of every row (8 KiB a token), because
the layer runs head-parallel over all tokens.

Input: per-token-group FP8 quantization is row-local, so each rank quantizes
its own rows for q/k/v and runs the small BF16 b / f_a / g_a projections on
them (b for every head), then all-gathers FP8 values, DeepGEMM's packed UE8M0
scales and those projections: 4,736 bytes a token. q/k/v see the same FP8 rows
as before.

Output: each rank quantizes its head slice of every row and all-to-alls it, so
that each rank holds every head of its own rows and runs o_proj with the full
weight. Each rank sends 3/4 of 2,064 bytes a row instead of a ring
reduce-scatter of 8 KiB rows. o_proj then accumulates every head in one FP32
GEMM instead of BF16 partial sums added over the group.

The output reaches the boundary's reduce-scatter as a placeholder for the
partial sums; the group's reduce_scatter_tensor, wrapped at load, copies the
stashed local rows out instead of reducing, and check_consumed() raises if
nothing claimed them.
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_GLM5_KDA_CP_COMM", "") == "1"
_BLOCK = 128

_pending_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
_checked = False


def eligible(forward_batch) -> bool:
    """Every input is the same on all CP ranks, so they all take one path."""
    if not ENABLED:
        return False
    from sglang.srt.layers.cp.interleave import is_interleave_extend
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.runtime_context import get_parallel

    mode = forward_batch.forward_mode
    return bool(
        get_parallel().attn_cp_size > 1
        and mode.is_extend()
        and not mode.is_idle()
        and is_interleave_extend(forward_batch)
        and not is_in_tc_piecewise_cuda_graph()
    )


# ---------------------------------------------------------------- load time


def prepare_weights(attn) -> None:
    """Before FP8 quantization: b for every head beside f_a / g_a, and the full
    o_proj weight in o_proj_full. Collectives over the KDA head group, whose
    rank order must be the attention-CP rank order the transport assumes."""
    from sglang.srt.runtime_context import get_parallel, linear_attn_parallel_group

    parallel = get_parallel()
    head_group = getattr(parallel, f"{linear_attn_parallel_group()}_group")
    if (
        head_group.world_size != parallel.attn_cp_size
        or head_group.rank_in_group != parallel.attn_cp_rank
    ):
        raise RuntimeError(
            "KDA CP transport needs the KDA head group to be the attention-CP "
            f"group: head {head_group.rank_in_group}/{head_group.world_size}, "
            f"cp {parallel.attn_cp_rank}/{parallel.attn_cp_size}"
        )
    if not attn.fuse_bfg or not hasattr(attn, "qkv_proj"):
        raise RuntimeError(
            "KDA CP transport needs FP8 qkv_proj apart from the fused b/f_a/g_a "
            "projection (SGLANG_GLM5_KDA_FP8_PROJ=1)"
        )
    lh = attn.local_num_heads
    w = attn.fused_bfg_a_proj.weight.data
    full_b = head_group.all_gather(w[:lh].contiguous(), dim=0)
    attn.register_buffer(
        "_cp_bfg_weight",
        torch.cat([full_b, w[lh:]], dim=0).contiguous(),
        persistent=False,
    )
    o = attn.o_proj.weight.data
    attn.o_proj_full.weight.data.copy_(head_group.all_gather(o.contiguous(), dim=1))
    _install_reduce_scatter_hook()


def _install_reduce_scatter_hook() -> None:
    """Whichever boundary step completes the KDA output's sum calls a group's
    reduce_scatter_tensor on it; for the placeholder, copy the stash instead."""
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    original = GroupCoordinator.reduce_scatter_tensor
    if getattr(original, "_kda_cp_hook", False):
        return

    def reduce_scatter_tensor(self, output, input):
        if _pending_out is not None and input is _pending_out[0]:
            local = take_output(input)
            if local.shape != output.shape:
                raise RuntimeError(
                    f"KDA CP output {tuple(local.shape)} for {tuple(output.shape)}"
                )
            output.copy_(local)
            return None
        return original(self, output, input)

    reduce_scatter_tensor._kda_cp_hook = True
    GroupCoordinator.reduce_scatter_tensor = reduce_scatter_tensor


# ---------------------------------------------------------------- forward


@triton.jit(do_not_specialize=["num_tokens", "rank_rows", "scale_stride"])
def _unpack_input_kernel(
    X,  # int32 [cp * rank_rows, WIDTH], rank-major gathered payload
    Q,  # int32 [num_tokens, Q_W], sequence order
    S,  # int32 column-major scales: element (t, g) at S + g * scale_stride + t
    B,  # int32 [num_tokens, WIDTH - Q_W - S_W], sequence order
    num_tokens,
    rank_rows,
    scale_stride,
    WIDTH: tl.constexpr,
    Q_W: tl.constexpr,
    S_W: tl.constexpr,
    CP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One pass from the gathered rank-major payload to sequence-order FP8
    rows, column-major packed scales and the b/f_a/g_a rows."""
    t = tl.program_id(0).to(tl.int64)
    source = t % CP * rank_rows + t // CP
    col = tl.arange(0, BLOCK)
    v = tl.load(X + source * WIDTH + col, col < WIDTH)
    tl.store(Q + t * Q_W + col, v, col < Q_W)
    is_s = (col >= Q_W) & (col < Q_W + S_W)
    tl.store(S + (col - Q_W) * scale_stride + t, v, is_s)
    B_W: tl.constexpr = WIDTH - Q_W - S_W
    tl.store(B + t * B_W + (col - Q_W - S_W), v, (col >= Q_W + S_W) & (col < WIDTH))


@triton.jit(do_not_specialize=["rank_rows", "scale_stride"])
def _unpack_output_kernel(
    X,  # int32 [CP, rank_rows, Q_W + S_W]: block j = this rank's rows, rank j's heads
    Q,  # int32 [rank_rows, CP * Q_W]
    S,  # int32 column-major scales: element (l, g) at S + g * scale_stride + l
    rank_rows,
    scale_stride,
    Q_W: tl.constexpr,
    S_W: tl.constexpr,
    CP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One pass from all-to-all blocks to this rank's rows over every head."""
    row = tl.program_id(0).to(tl.int64)
    j = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    W: tl.constexpr = Q_W + S_W
    v = tl.load(X + (j * rank_rows + row) * W + col, col < W)
    tl.store(Q + row * (CP * Q_W) + j * Q_W + col, v, col < Q_W)
    tl.store(
        S + (j * S_W + col - Q_W) * scale_stride + row, v, (col >= Q_W) & (col < W)
    )


def _scale_buffer(m: int, groups: int, device) -> torch.Tensor:
    """Storage for DeepGEMM's TMA-aligned, column-major packed UE8M0 scales:
    shape (m, groups), strides (1, m rounded up to 4)."""
    padded = (m + 3) // 4 * 4
    return torch.empty((groups, padded), dtype=torch.int32, device=device).t()[:m]


def unpack_input(gathered: torch.Tensor, num_tokens: int, cp: int, q_w: int, s_w: int):
    rows, width = gathered.shape
    q = gathered.new_empty((num_tokens, q_w))
    scale = _scale_buffer(num_tokens, s_w, gathered.device)
    b = gathered.new_empty((num_tokens, width - q_w - s_w))
    if num_tokens:
        _unpack_input_kernel[(num_tokens,)](
            gathered,
            q,
            scale,
            b,
            num_tokens,
            rows // cp,
            scale.stride(1),
            width,
            q_w,
            s_w,
            cp,
            triton.next_power_of_2(width),
            num_warps=8,
        )
    return q, scale, b


def unpack_output(recv: torch.Tensor, cp: int, q_w: int, s_w: int):
    rows = recv.shape[0] // cp
    q = recv.new_empty((rows, cp * q_w))
    scale = _scale_buffer(rows, cp * s_w, recv.device)
    if rows:
        _unpack_output_kernel[(rows, cp)](
            recv,
            q,
            scale,
            rows,
            scale.stride(1),
            q_w,
            s_w,
            cp,
            triton.next_power_of_2(q_w + s_w),
            num_warps=4,
        )
    return q, scale


def _column_major_scales(rows_major: torch.Tensor) -> torch.Tensor:
    """DeepGEMM's TMA-aligned, column-major layout for packed UE8M0 scales."""
    m, g = rows_major.shape
    padded = (m + 3) // 4 * 4
    out = torch.empty((g, padded), dtype=torch.int32, device=rows_major.device).t()[:m]
    out.copy_(rows_major)
    return out


def _quant(x: torch.Tensor):
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_group_quant_fp8,
    )

    return sglang_per_token_group_quant_fp8(
        x, _BLOCK, column_major_scales=True, scale_tma_aligned=True, scale_ue8m0=True
    )


def gather_input(attn, local: torch.Tensor, forward_batch):
    """(mixed_qkv, beta, forget_gate, g_proj_states, gathered_rows) for the
    layer's sequence-order rows, from this rank's BF16 rows."""
    from sglang.srt.layers.cp.interleave import (
        attn_cp_interleave_gather,
        cp_interleave_to_sequence_order,
    )
    from sglang.srt.runtime_context import get_parallel

    rows, hidden = local.shape
    if local.dtype != torch.bfloat16 or hidden % (_BLOCK * 4):
        raise RuntimeError(f"KDA CP input {local.dtype} {hidden}")
    q, scale = _quant(local)
    bfg = torch.nn.functional.linear(local, attn._cp_bfg_weight)
    payload = torch.cat(
        [q.view(torch.int32), scale.contiguous(), bfg.view(torch.int32)], dim=1
    )
    gathered = attn_cp_interleave_gather(payload)
    s0, s_w = hidden // 4, hidden // _BLOCK // 4
    if forward_batch.attn_cp_metadata.gather_index is None:
        q_seq, scale_seq, bfg_seq = unpack_input(
            gathered,
            _num_tokens(forward_batch, gathered.shape[0]),
            get_parallel().attn_cp_size,
            s0,
            s_w,
        )
    else:
        seq = cp_interleave_to_sequence_order(gathered, forward_batch)
        q_seq = seq[:, :s0].contiguous()
        scale_seq = _column_major_scales(seq[:, s0 : s0 + s_w])
        bfg_seq = seq[:, s0 + s_w :]
    mixed_qkv = attn.qkv_proj.quant_method.apply(
        attn.qkv_proj, (q_seq.view(torch.float8_e4m3fn), scale_seq)
    )
    bfg_seq = bfg_seq.view(torch.bfloat16)
    lh, nh = attn.local_num_heads, attn.num_heads
    r = get_parallel().attn_cp_rank
    beta = bfg_seq[:, r * lh : (r + 1) * lh]
    fg_a = bfg_seq[:, nh:]
    forget_gate, g_proj_states = attn.fused_fg_b_proj(
        fg_a.view(-1, 2, attn.head_dim).transpose(0, 1)
    )
    return mixed_qkv, beta, forget_gate, g_proj_states, gathered.shape[0]


def _num_tokens(forward_batch, gathered_rows: int) -> int:
    """The sequence-order row count cp_interleave_to_sequence_order yields."""
    metadata = forward_batch.attn_cp_metadata
    n = (
        metadata.graph_num_tokens
        if metadata.graph_num_tokens is not None
        else metadata.total_seq_lens
    )
    if n > gathered_rows:
        raise RuntimeError(f"KDA CP transport {n} tokens over {gathered_rows} rows")
    return n


def output(attn, rank_major: torch.Tensor) -> torch.Tensor:
    """o_proj of rank-major rows of this rank's head slice; returns a
    placeholder for the partial sums, whose reduce-scatter takes the stash."""
    global _pending_out
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    cp = parallel.attn_cp_size
    rows, width = rank_major.shape
    if rows % cp or width % (_BLOCK * 4) or _pending_out is not None:
        raise RuntimeError(f"KDA CP output {tuple(rank_major.shape)}")
    local = rows // cp
    q, scale = _quant(rank_major.contiguous())
    payload = torch.cat([q.view(torch.int32), scale.contiguous()], dim=1)
    recv = torch.empty_like(payload)
    torch.distributed.all_to_all_single(
        recv, payload, group=parallel.attn_cp_group.device_group
    )
    q_full, scale_full = unpack_output(recv, cp, width // 4, width // _BLOCK // 4)
    out = attn.o_proj_full.quant_method.apply(
        attn.o_proj_full, (q_full.view(torch.float8_e4m3fn), scale_full)
    )
    placeholder = rank_major.new_empty((rows, out.shape[1]))
    _pending_out = (placeholder, out)
    return placeholder


def take_output(hidden_states: torch.Tensor) -> Optional[torch.Tensor]:
    """The stashed local rows if this is the placeholder, else None."""
    global _pending_out
    if _pending_out is None or hidden_states is not _pending_out[0]:
        return None
    out = _pending_out[1]
    _pending_out = None
    return out


def check_consumed() -> None:
    if _pending_out is not None:
        raise RuntimeError("KDA CP o_proj output was never consumed")


# ---------------------------------------------------------------- one-time check


def check_once(attn, local: torch.Tensor, forward_batch, new_input) -> bool:
    """First eligible call: run the original gather + projections and compare;
    True when it ran, so the caller checks the output too. Every rank takes the
    same calls, so the extra collectives line up."""
    global _checked
    if _checked:
        return False
    _checked = True
    from sglang.srt.layers.cp.interleave import (
        attn_cp_interleave_gather,
        cp_interleave_to_sequence_order,
    )

    seq = cp_interleave_to_sequence_order(
        attn_cp_interleave_gather(local), forward_batch
    )
    ref_qkv = attn.qkv_proj(seq)[0]
    fused = attn.fused_bfg_a_proj(seq)
    ref_beta, ref_fg = torch.split(fused, attn.bfg_split_sizes, dim=-1)
    ref_f, ref_g = attn.fused_fg_b_proj(
        ref_fg.view(-1, 2, attn.head_dim).transpose(0, 1)
    )
    qkv, beta, f, g, _ = new_input

    def cmp(a, b):
        d = (a.float() - b.float()).abs()
        return f"equal={torch.equal(a, b)} max={d.max().item():.3g} rel={(d.norm() / b.float().norm().clamp_min(1e-30)).item():.3g}"

    msg = (
        f"KDA CP transport check layer {attn.layer_idx} rows {seq.shape[0]}: "
        f"qkv {cmp(qkv, ref_qkv)}; beta {cmp(beta, ref_beta)}; "
        f"f {cmp(f, ref_f)}; g {cmp(g, ref_g)}"
    )
    logger.warning(msg)
    return True


def check_output(attn, rank_major: torch.Tensor) -> None:
    """Compare the stashed o_proj rows with the original partial sums
    reduce-scattered; runs with check_once's first call."""
    from sglang.srt.layers.layer_boundary.ops import attn_cp_interleave_reduce_scatter

    got = _pending_out[1]
    ref = attn_cp_interleave_reduce_scatter(attn.o_proj(rank_major)[0])
    d = (got.float() - ref.float()).abs()
    logger.warning(
        f"KDA CP transport check layer {attn.layer_idx} o_proj: "
        f"equal={torch.equal(got, ref)} max={d.max().item():.3g} "
        f"rel={(d.norm() / ref.float().norm().clamp_min(1e-30)).item():.3g}"
    )
