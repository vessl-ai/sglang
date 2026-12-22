"""Build SGLang JIT modules with nvcc on a CPU runner, without loading weights."""

import argparse
import shutil
import tempfile
from functools import partial
from pathlib import Path

import torch

from sglang.kernels import arch
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.jit.utils.compile import cache
from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.srt.environ import envs


def deepseek_v41_flash():
    """Variants observed on the A100 deployment with eight ranks."""
    from sglang.kernels.ops.activation.silu_and_mul_clamp import (
        _jit_silu_and_mul_clamp_module,
    )
    from sglang.kernels.ops.attention.dsv4 import attn, norm_rope, topk
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.kernels.ops.communication import all_reduce
    from sglang.kernels.ops.gemm.gptq_marlin import _jit_gptq_marlin_module
    from sglang.kernels.ops.moe import moe_route_warp, moe_topk_sum, moe_wna16_marlin
    from sglang.kernels.ops.quantization.gptq_marlin_repack import (
        _jit_gptq_marlin_repack_module,
    )
    from sglang.kernels.ops.sampling.argmax_jit import _jit_argmax_module

    bf16, fp32 = torch.bfloat16, torch.float32
    # scalar_types.float4_e2m1f.id. Importing sgl_kernel probes the local GPU.
    fp4_e2m1 = 562949953487106
    yield partial(_jit_gptq_marlin_module, bf16)
    for zero in (False, True):
        yield partial(
            moe_wna16_marlin._jit_moe_wna16_marlin_module,
            bf16,
            fp4_e2m1,
            is_ep=True,
            has_bias=False,
            zero_inactive_output=zero,
        )
    yield _jit_gptq_marlin_repack_module
    yield all_reduce._init_communicator
    yield all_reduce._init_ipc_manager
    yield partial(all_reduce.get_all_reduce_module, bf16, 8)
    yield norm_rope._jit_fused_rope_module
    yield partial(
        norm_rope._jit_main_k_norm_rope_flashmla_module, bf16, 512, 64, 256, KVLayout.V4
    )
    yield partial(_jit_silu_and_mul_clamp_module, bf16)
    for page_size in (128, 256):
        yield partial(
            attn._jit_fused_store_module,
            "flashmla",
            bf16,
            torch.int64,
            page_size,
            KVLayout.V4,
        )
    # On Hopper and later the factory needs a live cluster occupancy probe.
    if not arch.current_arch().supports_cluster:
        yield topk._jit_topk_v2_module
    for experts, k, token_bias in ((128, 3, False), (384, 6, True)):
        yield partial(
            moe_route_warp._jit_route_warp_module,
            experts,
            k,
            1,
            1,
            "sqrtsoftplus",
            fp32,
            fp32,
            has_bias=True,
            muse_spark=False,
            token_bias=token_bias,
        )
    yield partial(moe_topk_sum._jit_topk_sum_module, 256)
    yield partial(_jit_argmax_module, fp32)


PROFILES = {"deepseek-v4.1-flash": deepseek_v41_flash}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", help="SM:profile, e.g. 80:deepseek-v4.1-flash")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    sm, _, profile = args.target.partition(":")
    if not sm.isdecimal() or profile not in PROFILES:
        parser.error(
            f"Invalid target {args.target}. Available profiles: {list(PROFILES)}"
        )

    # Set the target before importing any ops. No runtime device queries are needed.
    device = CudaArch()
    device.major, device.minor = divmod(int(sm), 10)
    arch._DEVICE_ARCH = device

    with tempfile.TemporaryDirectory() as tmp:
        envs.SGLANG_JIT_CACHE_DIR.set(tmp)
        envs.SGLANG_CRASH_ON_JIT_COMPILE.set(args.verify)
        envs.SGLANG_JIT_FORCE_RECOMPILE.set(not args.verify)
        builders = list(PROFILES[profile]())
        if args.verify:
            for build in builders:
                build()
            print(f"{args.target} loaded {len(builders)} modules without compilation")
            return

        print(f"{args.target} building {len(builders)} modules", flush=True)
        parallel_compile(builders, max_workers=4)
        libraries = sorted(Path(tmp).glob("*/*/build-*/deps-*/*.so"))
        if len(libraries) != len(builders):
            raise RuntimeError(
                f"Expected {len(builders)} modules, got {len(libraries)}"
            )
        for library in libraries:
            relative = library.relative_to(tmp)
            print(relative)
            dest = cache.PREBUILT_ROOT / relative.parent
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(library, dest)
            shutil.copy2(library.with_name("sgl_deps.json"), dest)


if __name__ == "__main__":
    main()
