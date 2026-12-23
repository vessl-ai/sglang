"""FlashInfer 0.7 CuTe DSL KDA prefill with radix-cache checkpoints."""

from __future__ import annotations

import logging
import os
from itertools import accumulate
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.kda_input_pack import contiguous_kda_inputs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def build_flashinfer_kda_checkpoint_plan(
    forward_batch: ForwardBatch,
    metadata: ForwardMetadata,
    device: torch.device,
    chunk_size: int,
) -> None:
    """Plan scheduler-generated tracked boundaries, asserting their validity.

    Host track metadata follows build_prefill_track_plan's unaligned-row order.
    """
    extend_lens = forward_batch.extend_seq_lens_cpu
    track_lens = forward_batch.mamba_track_seqlens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    track_mask = forward_batch.mamba_prefill_track_mask_cpu

    checkpoint_counts = [length // chunk_size for length in extend_lens]
    checkpoint_starts = list(accumulate(checkpoint_counts, initial=0))
    # NOTE(kpham-sgl): FlashInfer GDN writes all periodic checkpoints for SGLang
    # to select from; FlashInfer KDA writes only mapped destinations (-1 skips).
    checkpoint_destinations = [-1] * checkpoint_starts[-1]
    num_tracked_checkpoints = 0
    tracked_boundaries = []  # (batch row, tokens into the extend), host side
    for row, tracked in enumerate(track_mask):
        if not tracked:
            continue
        relative_track_len = track_lens[row] - prefix_lens[row]
        if relative_track_len % chunk_size == 0:
            continue
        completed_chunks = relative_track_len // chunk_size
        assert 0 < completed_chunks <= checkpoint_counts[row], (
            f"Invalid KDA checkpoint metadata: row={row}, "
            f"relative_track_len={relative_track_len}, extend_len={extend_lens[row]}, "
            f"chunk_size={chunk_size}"
        )
        checkpoint_destinations[checkpoint_starts[row] + completed_chunks - 1] = (
            num_tracked_checkpoints
        )
        num_tracked_checkpoints += 1
        tracked_boundaries.append((row, completed_chunks * chunk_size))

    assert num_tracked_checkpoints == metadata.track_ssm_h_batch_src.numel(), (
        "KDA checkpoint rows disagree with the prefill tracking metadata"
    )
    metadata.state_checkpoint_cu_starts = torch.tensor(
        checkpoint_starts, dtype=torch.int64, pin_memory=True
    ).to(device, non_blocking=True)
    metadata.num_state_checkpoints = num_tracked_checkpoints
    metadata.state_checkpoint_every_n_tokens = chunk_size
    metadata.state_checkpoint_indices = torch.tensor(
        checkpoint_destinations, dtype=torch.int32, pin_memory=True
    ).to(device, non_blocking=True)
    # SGLANG_HC_KDA_PERSISTENT reads the boundaries on the host; the tensor is
    # what reaches extend(), so the host copy travels with it.
    metadata.state_checkpoint_indices.hc_tracked_boundaries = tuple(tracked_boundaries)


# SGLANG_HC_KDA_PERSISTENT=1: run packed prefill on FlashInfer's persistent
# CuTe DSL KDA kernel instead of the BT=16 engine. The engine gives every
# (sequence, head) chain one CTA, so 32*bs chains on 148 SMs run in
# ceil(32*bs/148) full-length waves; the persistent kernel packs chains onto
# resident CTAs (longest-first, cutting chains with exact FP32 state handoffs).
# It takes contiguous FP32 states and has no checkpoint output, so this route
# gathers the pool rows, and cuts every tracked chain at its boundary P into two
# consecutive pieces of one CTA: the FP32 handoff state between them is the
# checkpoint.
_HC_PERSISTENT = os.environ.get("SGLANG_HC_KDA_PERSISTENT", "") == "1"
_HC_HEAD_DIM = 128
_hc_logged = set()


def _hc_log_once(kind, msg):
    if kind not in _hc_logged:
        _hc_logged.add(kind)
        logging.getLogger(__name__).info("SGLANG_HC_KDA_PERSISTENT: %s", msg)


class _HcPersistentPlan:
    """One forward's persistent schedule with checkpoint cuts; shared by all layers."""

    def __init__(self, lens, boundaries, heads, device):
        from flashinfer.kda_kernels.persistent.forward import (
            _piece_schedule,
            _sm_count,
        )

        cut = {row: p for row, p in boundaries if 0 < p < lens[row]}
        cut_rows = sorted(cut)
        rank = {row: i for i, row in enumerate(cut_rows)}
        nck = len(cut_rows) * heads
        soff, schain, spt0, sptn, ssrc, sdst, num_slots, nbuf = _piece_schedule(
            lens, heads, _sm_count(device), torch.device("cpu")
        )
        soff, schain, spt0, sptn, ssrc, sdst = (
            t.tolist() for t in (soff, schain, spt0, sptn, ssrc, sdst)
        )
        shift = lambda b: b + nck if b >= 0 else b
        items, rename = [], {}
        for slot in range(num_slots):
            pieces = []
            for i in range(soff[slot], soff[slot + 1]):
                c, t0, tn = schain[i], spt0[i], sptn[i]
                src, dst = shift(ssrc[i]), shift(sdst[i])
                row = c // heads
                if row in cut:
                    p, ck = cut[row], rank[row] * heads + c % heads
                    if t0 < p < t0 + tn:
                        pieces.append((c, t0, p - t0, src, ck))
                        pieces.append((c, p, t0 + tn - p, ck, dst))
                        continue
                    if t0 == p:
                        rename[src] = ck  # an existing cut already lands on P
                pieces.append((c, t0, tn, src, dst))
            items.append(pieces)
        fc, ft0, ftn, fsrc, fdst, off = [], [], [], [], [], [0]
        for pieces in items:
            for c, t0, tn, src, dst in pieces:
                fc.append(c)
                ft0.append(t0)
                ftn.append(tn)
                fsrc.append(rename.get(src, src))
                fdst.append(rename.get(dst, dst))
            off.append(len(fc))
        i32 = lambda x: torch.tensor(x, dtype=torch.int32, device=device)
        i64 = lambda x: torch.tensor(x, dtype=torch.int64, device=device)
        nmid = nck + nbuf
        d = _HC_HEAD_DIM
        self.mid = torch.empty(max(nmid, 1), d, d, dtype=torch.float32, device=device)
        self.plan = (
            i32(list(accumulate(lens, initial=0))),
            i32(off),
            i32(fc),
            i32(ft0),
            i32(ftn),
            i32(fsrc),
            i32(fdst),
            num_slots,
            self.mid,
            torch.zeros(max(nmid, 1), dtype=torch.int32, device=device),
            nmid > 0,
            all(length % 32 == 0 for length in lens),
        )
        self.num_ckpt_chains = nck
        self.cut_rows = i64(cut_rows) if cut_rows else None
        final_rows = [row for row, p in boundaries if p == lens[row]]
        self.final_rows = i64(final_rows) if final_rows else None


_HC_PLANS: dict = {}
_HC_BLOCK = 4096


@triton.jit
def _hc_gather_f32_kernel(
    pool, slots, dst, slot_stride, ROW: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row).to(tl.int64)
    x = tl.load(pool + slot * slot_stride + offs)
    tl.store(dst + row.to(tl.int64) * ROW + offs, x.to(tl.float32))


@triton.jit
def _hc_scatter_cast_kernel(
    src, slots, pool, slot_stride, ROW: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(slots + row).to(tl.int64)
    x = tl.load(src + row.to(tl.int64) * ROW + offs)
    tl.store(pool + slot * slot_stride + offs, x.to(pool.dtype.element_ty))


def _hc_rows_contiguous(pool):
    d = _HC_HEAD_DIM
    return pool.stride()[1:] == (d * d, d, 1) and pool[0].numel() % _HC_BLOCK == 0


def _hc_plan(lens, boundaries, heads, device):
    key = (tuple(lens), boundaries, heads, str(device))
    plan = _HC_PLANS.get(key)
    if plan is None:
        if len(_HC_PLANS) >= 8:
            _HC_PLANS.clear()
        plan = _HC_PLANS[key] = _HcPersistentPlan(lens, boundaries, heads, device)
    return plan


def _hc_persistent_eligible(q, k, v, g, beta, lower_bound, lens):
    return (
        lens is not None
        and q.shape[0] == 1
        and q.shape[-1] == _HC_HEAD_DIM
        and q.shape[2] % 8 == 0
        and len(lens) >= 1
        and min(lens) >= 2
        and sum(lens) == q.shape[1]
        and lower_bound is not None
        and -5.0 <= float(lower_bound) < 0.0
        and not torch.cuda.is_current_stream_capturing()
        and all(
            t.dtype == torch.bfloat16 and t.is_contiguous() and t.data_ptr() % 16 == 0
            for t in (q, k, v, g, beta)
        )
    )


def _hc_persistent_extend(
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    A_log,
    dt_bias,
    lower_bound,
    lens,
    boundaries,
    track_state,
):
    from flashinfer.kda_kernels.persistent.forward import fwd

    heads = q.shape[2]
    hp = _hc_plan(lens, boundaries, heads, q.device)
    fused = _hc_rows_contiguous(ssm_states)
    row = ssm_states[0].numel()
    if fused:
        slots = cache_indices
        state = torch.empty(
            (slots.numel(), *ssm_states.shape[1:]), dtype=torch.float32, device=q.device
        )
        _hc_gather_f32_kernel[(slots.numel(), row // _HC_BLOCK)](
            ssm_states, slots, state, ssm_states.stride(0), ROW=row, BLOCK=_HC_BLOCK
        )
    else:
        slots = cache_indices.to(torch.int64)
        state = ssm_states.index_select(0, slots).float()
    out = torch.empty_like(v)
    fwd(
        q,
        k,
        v,
        g,
        beta,
        _HC_HEAD_DIM**-0.5,
        out,
        A_log.reshape(-1).float().contiguous(),
        dt_bias.reshape(-1).float().contiguous(),
        float(lower_bound),
        initial_state=state,
        final_state=state,
        cu_seqlens=hp.plan[0],
        plan=hp.plan,
    )
    if track_state is not None:
        if hp.cut_rows is not None:
            track_state.index_copy_(
                0,
                hp.cut_rows,
                hp.mid[: hp.num_ckpt_chains].view(-1, *state.shape[1:]),
            )
        if hp.final_rows is not None:
            track_state.index_copy_(
                0, hp.final_rows, state.index_select(0, hp.final_rows)
            )
    if fused:
        _hc_scatter_cast_kernel[(slots.numel(), row // _HC_BLOCK)](
            state, slots, ssm_states, ssm_states.stride(0), ROW=row, BLOCK=_HC_BLOCK
        )
    else:
        ssm_states.index_copy_(0, slots, state.to(ssm_states.dtype))
    return out


def flashinfer_kda_min_engine_seqs(num_heads: int, device: torch.device) -> int:
    # FlashInfer 0.7.2 selects decomp while nseq * 2 * heads <= SM count.
    # Eager and BCG pad independently to this shared occupancy contract.
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    return sm_count // (2 * num_heads) + 1


class FlashInferKDAPrefillKernel(LinearAttnKernelBase):
    """Execute KDA prefill; FlashInfer validates the tensor contract."""

    uses_state_checkpoints = True
    # FlashInfer memoizes cu_seqlens host contents on tensor identity, but casts an
    # int32 one to a new int64 tensor per call; one int64 tensor per forward hits it.
    wants_int64_query_start_loc = True
    supports_track_state_snapshot = True
    supports_safe_gate = True

    def __init__(self):
        if torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)):
            raise ValueError("FlashInfer KDA prefill requires SM100, SM103 or SM107")
        from flashinfer import kda

        self._recurrent_kda = kda.recurrent_kda
        # Older FlashInfer installations retain the eager BCG break.
        self.prefill_graph_wrapper_cls = getattr(
            kda, "RecurrentKDAPrefillWrapper", None
        )

    def decode(self, *args, **kwargs):
        raise NotImplementedError("FlashInferKDAPrefillKernel is prefill-only")

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        lower_bound: float,
        query_start_loc_i64: Optional[torch.Tensor] = None,
        forward_metadata: Optional[ForwardMetadata] = None,
        return_intermediate_states: bool = False,
        state_checkpoint_cu_starts: Optional[torch.Tensor] = None,
        num_state_checkpoints: int = 0,
        state_checkpoint_every_n_tokens: int = 0,
        state_checkpoint_indices: Optional[torch.Tensor] = None,
        track_ssm_h_batch_src: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        needs_checkpoint = (
            return_intermediate_states and kwargs.get("track_state") is not None
        )
        checkpoints = (
            ssm_states.new_empty((num_state_checkpoints, *ssm_states.shape[1:]))
            if needs_checkpoint
            else None
        )
        num_tokens = q.shape[1]
        if (
            forward_metadata is not None
            and forward_metadata.flashinfer_kda_cu_seqlens is not None
        ):
            cu_seqlens = forward_metadata.flashinfer_kda_cu_seqlens
            cache_indices = forward_metadata.flashinfer_kda_cache_indices
            state_checkpoint_cu_starts = (
                forward_metadata.flashinfer_kda_checkpoint_cu_starts
            )
        else:
            cu_seqlens = (
                query_start_loc if query_start_loc_i64 is None else query_start_loc_i64
            )
            nseq = cu_seqlens.numel() - 1
            route_seqs = max(
                nseq,
                min(num_tokens, flashinfer_kda_min_engine_seqs(q.shape[2], q.device)),
            )
            if route_seqs > nseq:
                cu_seqlens = torch.cat(
                    (cu_seqlens, cu_seqlens[-1:].expand(route_seqs - nseq))
                )
                # Empty route rows use SGLang's reserved dummy write sink, slot 0.
                cache_indices = torch.cat(
                    (cache_indices, cache_indices.new_zeros(route_seqs - nseq))
                )
                if state_checkpoint_cu_starts is not None:
                    state_checkpoint_cu_starts = torch.cat(
                        (
                            state_checkpoint_cu_starts,
                            state_checkpoint_cu_starts[-1:].expand(route_seqs - nseq),
                        )
                    )
            cu_seqlens = cu_seqlens.to(torch.int64)
            cache_indices = cache_indices.to(torch.int32)
            if forward_metadata is not None:
                forward_metadata.flashinfer_kda_cu_seqlens = cu_seqlens
                forward_metadata.flashinfer_kda_cache_indices = cache_indices
                forward_metadata.flashinfer_kda_checkpoint_cu_starts = (
                    state_checkpoint_cu_starts
                )
        route_seqs = cu_seqlens.numel() - 1
        q, k, v, g, beta = contiguous_kda_inputs(
            q, k, v, g[:, :num_tokens], beta[:, :num_tokens]
        )
        lens = kwargs.get("extend_seq_lens_cpu")
        if _HC_PERSISTENT and _hc_persistent_eligible(
            q, k, v, g, beta, lower_bound, lens
        ):
            boundaries = (
                getattr(state_checkpoint_indices, "hc_tracked_boundaries", None)
                if needs_checkpoint
                else ()
            )
            # Persistent cuts must land on its 32-token chunks.
            if boundaries is not None and all(p % 32 == 0 for _, p in boundaries):
                output = _hc_persistent_extend(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    lower_bound=lower_bound,
                    lens=list(lens),
                    boundaries=boundaries,
                    track_state=kwargs.get("track_state") if needs_checkpoint else None,
                )
                _hc_log_once("on", "persistent KDA prefill route active")
                return (output, None) if return_intermediate_states else output
        if _HC_PERSISTENT:
            _hc_log_once("off", "fell back to the original kernel for a batch")
        if num_tokens <= route_seqs:
            # Plain prefill requires T > route_seqs; this token is outside every row.
            q, k, v, g, beta = (
                torch.nn.functional.pad(x, (0, 0) * (x.ndim - 2) + (0, 1))
                for x in (q, k, v, g, beta)
            )
        result = self._recurrent_kda(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            A_log=A_log.reshape(-1).float().contiguous(),
            # FlashInfer's grouped-CTA recurrent kernel (extends with a cached prefix)
            # indexes dt_bias as a flat [H*K] tensor and asserts a unit leading stride.
            dt_bias=dt_bias.reshape(-1).float().contiguous(),
            initial_state=ssm_states,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            lower_bound=lower_bound,
            cu_seqlens=cu_seqlens,
            ssm_state_indices=cache_indices,
            beta_is_logit=True,
            state_checkpoints=checkpoints,
            checkpoint_cu_starts=(
                state_checkpoint_cu_starts if needs_checkpoint else None
            ),
            checkpoint_state_indices=(
                state_checkpoint_indices if needs_checkpoint else None
            ),
            checkpoint_every_n_tokens=(
                state_checkpoint_every_n_tokens if needs_checkpoint else 0
            ),
            backend="cute-dsl",
        )
        if needs_checkpoint:
            kwargs["track_state"][track_ssm_h_batch_src] = checkpoints.float()
        output = result[0][:, :num_tokens]
        return (output, None) if return_intermediate_states else output
