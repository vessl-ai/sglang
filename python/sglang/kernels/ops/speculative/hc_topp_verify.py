"""EAGLE verify top-p sampling without the renormalized-probability round trip.

SGLANG_HC_TOPP_VERIFY=1 (eagle_utils.py) replaces, when TP > 1 (deterministic renorm), topk 1,
top-p without top-k, no rejection sampling,

    probs = softmax(logits / T)
    top_p_renorm_prob(probs, top_ps)          # flashinfer AIR top-p, is_deterministic=True
    draft_probs = torch.zeros_like(target)    # all-zero draft for target-only sampling
    tree_speculative_sampling_target_only(...)

with kernels from hc_topp_verify.cuh that give bitwise-identical predicts / accept_index /
accept_token_num for the same logits and coins: the same AIR threshold (exact integer histograms
built with native 32-bit shared atomics), the same renorm sum (same order, same fast-math build),
and the tree sampler reading the raw probs and applying the threshold and norm on the fly.

SGLANG_HC_TOPP_VERIFY_SPLIT=1 additionally splits the requests over the TP ranks (each rank samples
ceil(bs / world) requests, then one all-gather), instead of every rank sampling the whole batch and
rank 0 broadcasting. Per-row arithmetic is unchanged (the softmax config is the one the full batch
would get), so the result is still identical to the stock rank-0 result when the ranks' coins agree.
"""

from __future__ import annotations

import functools
import math
import os
from typing import Optional

import torch

_CUH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hc_topp_verify.cuh")
# Shared histogram copies (tuning).
_REP = int(os.environ.get("SGLANG_HC_TOPP_VERIFY_REP", "1"))
# CTAs per row; 0: flashinfer's rule.
_BLOCKS = int(os.environ.get("SGLANG_HC_TOPP_VERIFY_BLOCKS", "0"))


@functools.cache
def _renorm_module():
    from sglang.kernels.jit.utils import load_jit

    # flashinfer builds its sampling kernels with -use_fast_math; the threshold / norm floats must match.
    return load_jit(
        "hc_topp_verify_renorm",
        str(_REP),
        str(_BLOCKS),
        cuda_files=[_CUH],
        cuda_wrappers=[
            ("renorm_params", f"sglang::hc_topp::RenormParams<{_REP}, {_BLOCKS}>::run")
        ],
        extra_cuda_cflags=["--use_fast_math"],
        extra_dependencies=["flashinfer"],
    )


@functools.cache
def _tree_module(vec_size: int):
    from sglang.kernels.jit.utils import load_jit

    # built like sglang's speculative/sampling module (no fast math)
    return load_jit(
        "hc_topp_verify_tree",
        str(vec_size),
        cuda_files=[_CUH],
        cuda_wrappers=[
            ("tree_sample", f"sglang::hc_topp::tree_sample_from_raw<{vec_size}, true>")
        ],
        extra_dependencies=["flashinfer"],
    )


def _workspace_bytes(rows: int, vocab: int) -> int:
    a = lambda x: (x + 255) // 256 * 256  # noqa: E731
    buf_len = a(vocab // 32)
    return (
        a(384 * rows)
        + a(8 * 2048 * rows)
        + a(4 * 2048 * rows)
        + 2 * a(4 * buf_len * rows)
    )


_ws: dict = {}


def _workspace(rows: int, vocab: int, device) -> torch.Tensor:
    n = _workspace_bytes(rows, vocab)
    buf = _ws.get(device)
    if buf is None or buf.numel() < n:
        buf = torch.empty(n, dtype=torch.uint8, device=device)
        _ws[device] = buf
    return buf


def split_softmax_ok(logits: torch.Tensor) -> bool:
    """The stock verify softmax is the JIT kernel, which ``softmax`` below can launch on a slice."""
    from sglang.kernels.ops import sampling as ops_sampling
    from sglang.kernels.ops.sampling import softmax_jit

    return (
        logits.is_cuda
        and ops_sampling._use_jit_softmax()
        and softmax_jit.can_softmax(logits, None)
    )


def softmax(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
    config_rows: int,
) -> torch.Tensor:
    """sglang's JIT sampling softmax with the launch config it picks for ``config_rows`` rows, so a
    slice of a batch gets the same per-row bits as the whole batch."""
    from sglang.kernels.ops.sampling import softmax_jit

    out = torch.empty_like(logits, dtype=torch.float32)
    cluster_size, module = softmax_jit._precompile(logits.dtype, logits.shape[-1])(
        config_rows
    )
    module.softmax(
        logits, out, temperatures.reshape(-1), rows_per_request, cluster_size
    )
    return out


def renorm_params(probs: torch.Tensor, top_ps_per_row: torch.Tensor) -> torch.Tensor:
    """(threshold, 1 / kept mass) per row, as flashinfer's deterministic top_p_renorm_probs uses."""
    rows, vocab = probs.shape
    out = torch.empty((rows, 2), dtype=torch.float32, device=probs.device)
    _renorm_module().renorm_params(
        probs,
        top_ps_per_row.float().contiguous(),
        _workspace(rows, vocab, probs.device),
        out,
    )
    return out


def top_p_tree_sample(
    *,
    predicts: torch.Tensor,
    accept_index: torch.Tensor,
    accept_token_num: torch.Tensor,
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    probs: torch.Tensor,  # [bs * draft_tokens, vocab] softmax output, not renormalized
    top_ps_per_row: torch.Tensor,  # [bs * draft_tokens]
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    predict_offset: int = 0,  # predicts[i - predict_offset] for retrieve index i
) -> None:
    thr_norm = renorm_params(probs, top_ps_per_row)
    _tree_module(math.gcd(4, probs.shape[-1])).tree_sample(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        uniform_samples,
        uniform_samples_for_final_sampling,
        probs,
        thr_norm,
        threshold_single,
        threshold_acc,
        predict_offset,
    )


def verify_sample_requests(
    *,
    lo: int,
    hi: int,
    logits: torch.Tensor,  # [bs * dt, vocab], all requests
    temperatures: torch.Tensor,  # [bs, 1]
    top_ps: torch.Tensor,  # [bs]
    candidates: torch.Tensor,  # [bs, dt]
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    coins: torch.Tensor,  # [bs, dt]
    coins_final: torch.Tensor,  # [bs]
    depth: int,
    threshold_single: float,
    threshold_acc: float,
    predict: Optional[torch.Tensor] = None,
    accept_index: Optional[torch.Tensor] = None,
    num_correct_drafts: Optional[torch.Tensor] = None,
    per: int = 0,
) -> Optional[torch.Tensor]:
    """Sample requests [lo, hi). With the output tensors given (whole batch, lo = 0, hi = bs) they
    are written in place and None is returned. Otherwise returns this rank's part for
    ``combine_parts``: one int32 buffer [predict (per * dt) | accept_index (per * depth) | num (per)]
    whose first hi - lo requests are filled, initialized like the stock outputs (0 / -1)."""
    bs, dt = candidates.shape
    n = hi - lo
    if predict is None:
        part = torch.empty(
            per * (dt + depth + 1), dtype=torch.int32, device=logits.device
        )
        part[: per * dt].zero_()
        part[per * dt : per * (dt + depth)].fill_(-1)
        predict = part[: n * dt]
        accept_index = part[per * dt : per * dt + n * depth].view(n, depth)
        num_correct_drafts = part[per * (dt + depth) : per * (dt + depth) + n]
    else:
        part = None
    if n == 0:
        return part
    if (lo, hi) == (0, bs):
        from sglang.kernels.ops.sampling import softmax as sampling_softmax

        probs = sampling_softmax(
            logits, temperatures=temperatures, rows_per_request=dt
        )  # the stock call
    else:
        probs = softmax(
            logits[lo * dt : hi * dt], temperatures[lo:hi], dt, config_rows=bs * dt
        )
    top_p_tree_sample(
        predicts=predict,
        accept_index=accept_index,
        accept_token_num=num_correct_drafts,
        candidates=candidates[lo:hi],
        retrive_index=retrive_index[lo:hi],
        retrive_next_token=retrive_next_token[lo:hi],
        retrive_next_sibling=retrive_next_sibling[lo:hi],
        uniform_samples=coins[lo:hi],
        uniform_samples_for_final_sampling=coins_final[lo:hi],
        probs=probs,
        top_ps_per_row=torch.repeat_interleave(top_ps[lo:hi], dt, dim=0),
        threshold_single=threshold_single,
        threshold_acc=threshold_acc,
        predict_offset=lo * dt,
    )
    return part


def split_bounds(bs: int, world: int, rank: int) -> tuple[int, int, int]:
    per = -(-bs // world)
    lo = min(bs, rank * per)
    return per, lo, min(bs, lo + per)


def combine_parts(
    gathered: torch.Tensor,  # world parts of per * (dt + depth + 1), rank-major
    *,
    world: int,
    per: int,
    dt: int,
    depth: int,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
) -> None:
    bs = num_correct_drafts.shape[0]
    g = gathered.view(world, per * (dt + depth + 1))
    predict.view(bs, dt).copy_(g[:, : per * dt].reshape(world * per, dt)[:bs])
    accept_index.copy_(
        g[:, per * dt : per * (dt + depth)].reshape(world * per, depth)[:bs]
    )
    num_correct_drafts.copy_(g[:, per * (dt + depth) :].reshape(world * per)[:bs])
