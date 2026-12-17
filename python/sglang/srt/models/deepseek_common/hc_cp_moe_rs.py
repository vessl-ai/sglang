"""Fuse the CP MoE combine with the reduce-scatter that follows it (experiment).

SGLANG_HC_CP_MOE_FUSED_RS=1, on top of SGLANG_HC_CP_MOE_FP8=1 with a CP group of
two. Each rank's MoE computes partial outputs for the gathered rows, which are
the CP ranks' row blocks in rank order; the FFN boundary then reduce-scatters
them so each rank keeps the sum for its own block. Here the combine writes its
own block's rows to a local buffer and the peer block's rows straight into the
peer's receive buffer (symmetric memory over NVLink). The boundary's
reduce_scatter_tensor call on the MoE output then waits for the peer and adds
the two halves: the same bf16 sum of two fp32-rounded partials as NCCL's.

The MoE output handed back is a placeholder of the full shape; the first
fused call also runs the ordinary combine into it and checks that the
boundary's NCCL reduce-scatter of it equals the fused result bit for bit,
so a step that touches the output in between fails loudly instead.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("SGLANG_HC_CP_MOE_FUSED_RS", "") == "1"

_state = None  # _Buffers for the CP group
_pending = None  # (placeholder, local, recv, check_input) awaiting the reduce-scatter
_checked = False
_parity = 0


@triton.jit
def _combine_split_kernel(
    y_ptr,
    loc_ptr,
    peer_ptr,
    s2d_ptr,
    w_ptr,
    topk,
    num_tokens,
    lo,
    peer_lo,
    scale,
    H: tl.constexpr,
    BLOCK: tl.constexpr,
    NUM_STAGES: tl.constexpr,
):
    # Same sum as post_reorder_deepgemm_triton_kernel; rows alternate between
    # this rank's block (local buffer) and the peer's block (peer buffer) so the
    # NVLink stores spread over the whole kernel.
    offs = BLOCK * tl.program_id(1) + tl.arange(0, BLOCK)
    mask = offs < H
    for i32 in tl.range(
        tl.program_id(0), num_tokens, tl.num_programs(0), num_stages=NUM_STAGES
    ):
        i = i32.to(tl.int64)
        mine = (i % 2) == 0
        t = tl.where(mine, lo + i // 2, peer_lo + i // 2)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for k in range(topk):
            d = tl.load(s2d_ptr + t * topk + k).to(tl.int64)
            if d >= 0:
                w = tl.load(w_ptr + t * topk + k).to(tl.float32)
                acc += tl.load(y_ptr + d * H + offs, mask=mask).to(tl.float32) * w
        acc *= scale
        r = i // 2
        if mine:
            tl.store(
                loc_ptr + r * H + offs, acc.to(loc_ptr.dtype.element_ty), mask=mask
            )
        else:
            tl.store(
                peer_ptr + r * H + offs, acc.to(peer_ptr.dtype.element_ty), mask=mask
            )


@triton.jit
def _add_kernel(a_ptr, b_ptr, o_ptr, N, BLOCK: tl.constexpr):
    o = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = o < N
    s = tl.load(a_ptr + o, mask=m).to(tl.float32) + tl.load(b_ptr + o, mask=m).to(
        tl.float32
    )
    tl.store(o_ptr + o, s.to(o_ptr.dtype.element_ty), mask=m)


class _Buffers:
    """Two receive buffers per rank (alternating by call), so a peer's write for
    layer L+1 never lands in the buffer this rank is still adding for layer L."""

    def __init__(self, group, rows: int, hidden: int, dtype, device):
        import torch.distributed._symmetric_memory as symm_mem

        name = group.group_name
        if hasattr(symm_mem, "enable_symm_mem_for_group"):
            try:
                symm_mem.enable_symm_mem_for_group(name)
            except Exception:
                pass
        self.rows, self.hidden, self.dtype = rows, hidden, dtype
        self.recv = symm_mem.empty(2, rows, hidden, device=device, dtype=dtype)
        self.handle = symm_mem.rendezvous(self.recv, name)
        rank = group.rank()
        self.peer = 1 - rank
        self.peer_recv = self.handle.get_buffer(self.peer, (2, rows, hidden), dtype)
        self.local = torch.empty(rows, hidden, device=device, dtype=dtype)


def active(running_state: dict) -> bool:
    return ENABLED and running_state.get("hc_cp_rank_rows") is not None


def combine(
    y, src2dst, topk_weights, topk, num_tokens, hidden, scale, dtype, device, rank_rows
):
    """Run the split combine for this MoE call and return the placeholder output."""
    global _state, _pending, _checked, _parity
    from sglang.srt.runtime_context import get_parallel

    if _pending is not None:
        raise RuntimeError("CP MoE fused reduce-scatter: previous output never reduced")
    p = get_parallel()
    if p.attn_cp_size != 2 or num_tokens != 2 * rank_rows:
        raise RuntimeError(
            f"CP MoE fused reduce-scatter needs CP 2, got {p.attn_cp_size} {num_tokens}/{rank_rows}"
        )
    group = p.attn_cp_group.device_group
    if (
        _state is None
        or _state.rows < rank_rows
        or _state.hidden != hidden
        or _state.dtype != dtype
    ):
        # Every CP rank sees the same rank_rows (equal padded shards), so all
        # take this collective allocation at the same call.
        _state = _Buffers(group, max(rank_rows, 1 << 15), hidden, dtype, device)
    rank = group.rank()
    lo, peer_lo = rank * rank_rows, (1 - rank) * rank_rows
    s = _state
    b = _parity
    _parity ^= 1
    local = s.local[:rank_rows]
    peer_dst = s.peer_recv[b, :rank_rows]
    block = 1024
    _combine_split_kernel[(1184, triton.cdiv(hidden, block))](
        y,
        local,
        peer_dst,
        src2dst,
        topk_weights,
        topk,
        num_tokens,
        lo,
        peer_lo,
        float(scale),
        H=hidden,
        BLOCK=block,
        NUM_STAGES=3,
    )
    placeholder = torch.empty((num_tokens, hidden), dtype=dtype, device=device)
    check_input = None
    if not _checked:
        # The caller runs the ordinary combine into the placeholder; the hook
        # reduce-scatters it with NCCL and compares.
        check_input = placeholder
    _pending = (placeholder, local, s.recv[b, :rank_rows], check_input)
    return placeholder, check_input is not None


def reduce_into(output: torch.Tensor) -> None:
    """Wait for the peer's half and write this rank's reduced rows into `output`."""
    global _pending
    placeholder, local, recv, _ = _pending
    _pending = None
    _state.handle.barrier(channel=0)
    n = local.numel()
    if output.shape != local.shape or not output.is_contiguous():
        raise RuntimeError(
            f"CP MoE fused reduce-scatter output {tuple(output.shape)} for {tuple(local.shape)}"
        )
    _add_kernel[(triton.cdiv(n, 4096),)](
        local, recv, output, n, BLOCK=4096, num_warps=8
    )


def matches(input: torch.Tensor) -> bool:
    return (
        _pending is not None
        and input.data_ptr() == _pending[0].data_ptr()
        and input.shape == _pending[0].shape
    )


def install_hook() -> None:
    from sglang.srt.distributed.parallel_state import GroupCoordinator

    original = GroupCoordinator.reduce_scatter_tensor
    if getattr(original, "_moe_rs_hook", False):
        return

    def reduce_scatter_tensor(self, output, input):
        global _checked
        if matches(input):
            check = _pending[3] is not None
            if check:
                ref = torch.empty_like(output)
                original(self, ref, input)
            reduce_into(output)
            if check:
                same = torch.equal(ref, output)
                flag = torch.tensor([0 if same else 1], device=output.device)
                torch.distributed.all_reduce(flag, group=self.device_group)
                if int(flag.item()) != 0:
                    raise RuntimeError(
                        "CP MoE fused reduce-scatter differs from NCCL's"
                    )
                _checked = True
                import logging

                logging.getLogger(__name__).info(
                    "CP MoE fused reduce-scatter check passed"
                )
            return None
        return original(self, output, input)

    reduce_scatter_tensor._moe_rs_hook = True
    GroupCoordinator.reduce_scatter_tensor = reduce_scatter_tensor


if ENABLED:
    install_hook()
