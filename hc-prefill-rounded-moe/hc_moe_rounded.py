import hashlib
import logging
from functools import cache
from pathlib import Path

import torch
from sglang.kernels.jit.utils import load_jit, make_cpp_args
from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
from sglang.srt.runtime_context import get_parallel

TOP_K = 4
HIDDEN = 6144
_logged = set()
HEADER_SHA256 = "b02e5cec9a18a68b2b4ceaffdeaa6397bdd61e3a3e617a2c39341cc03169dad6"


@cache
def rounded_module():
    path = KERNEL_PATH / "csrc/moe/moe_finalize_fuse_shared.cuh"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != HEADER_SHA256:
        raise ValueError("Serving image header differs from 9e29fd260f8b")
    needle = b"        acc[e].x += sh.x;\n        acc[e].y += sh.y;"
    replacement = (
        b"        const auto routed = cast<fp32x2_t>(cast<bf16x2_t>(acc[e]));\n"
        b"        acc[e].x = routed.x + sh.x;\n"
        b"        acc[e].y = routed.y + sh.y;"
    )
    assert source.count(needle) == 1
    output = Path(__file__).with_suffix(".cuh")
    if output.read_bytes() != source.replace(needle, replacement):
        raise ValueError("Unexpected staged MiniMax rounded MoE header")
    args = make_cpp_args(torch.float32, TOP_K, 8, True, False)
    return load_jit(
        "hc_moe_finalize_rounded_shared", *args,
        cuda_files=[str(output)],
        cuda_wrappers=[("run", f"MoeFinalizeKernel<{args}>::run")],
    )


def rounded_finalize(deferred, shared):
    rows = shared.shape[0]
    if (
        shared.shape not in ((12288, HIDDEN), (16384, HIDDEN))
        or shared.dtype != torch.bfloat16
        or deferred.top_k != TOP_K
        or deferred.gemm2_out.shape[-1] != HIDDEN
        or deferred.expert_weights.dtype != torch.float32
    ):
        raise RuntimeError("Unexpected MiniMax routed or shared output")
    output = torch.empty_like(shared)
    rounded_module().run(
        output,
        deferred.gemm2_out.view(-1, HIDDEN),
        deferred.expanded_idx_to_permuted_idx.view(-1)[:rows * TOP_K],
        deferred.expert_weights.view(-1, TOP_K)[:rows],
        shared,
        True,
    )
    if rows not in _logged and torch.cuda.is_current_stream_capturing():
        _logged.add(rows)
        logging.getLogger(__name__).info(
            "hc-minimax-prefill-rounded-moe: rank=%d rows=%d",
            get_parallel().tp_group.rank_in_group,
            rows,
        )
    return output
