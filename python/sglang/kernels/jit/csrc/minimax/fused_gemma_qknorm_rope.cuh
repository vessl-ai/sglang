#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

// Up to this many norm "groups" are fused into one launch. A group is a
// contiguous run of heads (within the per-token row) that share one norm
// weight and all receive RoPE. Heads not covered by any group (e.g. the V /
// index-V regions) are simply never assigned a job and left untouched.
//
// For MiniMax-M3 the groups are, in order: Q (main), K (main), index-Q,
// index-K -- which is why 4 slots are enough. This mirrors the multi-branch
// single-launch design of fused_store_kv_index.cuh (one kernel handles main
// K/V + index K/V), here applied to GemmaRMSNorm + partial RoPE.
constexpr int kMaxGroups = 4;

struct FusedGemmaQKNormParams {
  bf16_t* __restrict__ qkv;
  const bf16_t* __restrict__ weight[kMaxGroups];  // per-group norm weight [head_dim]
  uint32_t group_offset[kMaxGroups];              // head offset of the group in the row
  uint32_t group_count[kMaxGroups];               // number of heads in the group
  uint32_t num_groups;
  uint32_t total_heads;  // sum of group_count[0..num_groups)
  // Non-null for a group that also writes its output as fp8_e4m3,
  // dense [T, count, head_dim]; only the Q groups use it.
  fp8_e4m3_t* __restrict__ fp8_out[kMaxGroups];
  int64_t fp8_token_stride[kMaxGroups];
  const float* __restrict__ cos_sin_cache;
  const void* __restrict__ positions;  // dtype depends on PosT template
  uint32_t num_tokens;
  int64_t token_stride;
  float eps;
};

template <typename PosT, int64_t kHeadDim, int64_t kRopeDim, bool kUsePDL>
struct FusedTrait {
  static_assert(kHeadDim == 128 && kRopeDim == 64, "kernel specialized for HEAD_DIM=128, ROTARY_DIM=64");
  // 16 lanes per head, 8 contiguous elements (one 16-byte load) per lane.
  static constexpr uint32_t kWorkerSize = 16;
  static constexpr uint32_t kVec = kHeadDim / kWorkerSize;
  // Lanes [0, 4) hold rope elements [0, 32), lanes [4, 8) their partners [32, 64).
  static constexpr uint32_t kRopeLanes = kRopeDim / kVec;
  static constexpr uint32_t kPartnerXor = kRopeLanes / 2;
  SGL_DEVICE static void forward(const FusedGemmaQKNormParams& params) {
    using namespace device;
    const auto tx = threadIdx.x;
    const auto bx = blockIdx.x;
    const auto lane_id = tx % kWorkerSize;
    const auto work_id = (bx * blockDim.x + tx) / kWorkerSize;
    const auto total_heads = params.total_heads;
    // Both 16-lane halves of a warp must reach the shuffles, so out-of-range lanes stay.
    const bool active = work_id < params.num_tokens * total_heads;
    const auto safe_work = active ? work_id : 0u;
    const auto token_id = safe_work / total_heads;
    const auto grouped_head = safe_work % total_heads;

    uint32_t g = 0, base = 0;
    for (uint32_t i = 0; i < params.num_groups; ++i) {
      const auto cnt = params.group_count[i];
      if (grouped_head < base + cnt) {
        g = i;
        break;
      }
      base += cnt;
    }
    const auto local_head = grouped_head - base;
    const auto head_id = params.group_offset[g] + local_head;
    const auto elem = lane_id * kVec;
    const auto input = params.qkv + token_id * params.token_stride + head_id * kHeadDim + elem;

    bf16_t w_bf16[kVec];
    *reinterpret_cast<uint4*>(w_bf16) = *reinterpret_cast<const uint4*>(params.weight[g] + elem);
    const auto rope_idx = static_cast<const PosT*>(params.positions)[token_id];
    PDLWaitPrimary<kUsePDL>();

    bf16_t x_bf16[kVec];
    *reinterpret_cast<uint4*>(x_bf16) = *reinterpret_cast<const uint4*>(input);
    float n[kVec];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t e = 0; e < kVec; e += 2) {
      const auto [x0, x1] = cast<fp32x2_t>(bf16x2_t{x_bf16[e], x_bf16[e + 1]});
      n[e] = x0;
      n[e + 1] = x1;
      ss += x0 * x0 + x1 * x1;
    }
#pragma unroll
    for (uint32_t off = kWorkerSize / 2; off > 0; off /= 2) {
      ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    const auto inv_rms = rsqrtf(ss / static_cast<float>(kHeadDim) + params.eps);
#pragma unroll
    for (uint32_t e = 0; e < kVec; e += 2) {
      const auto [w0, w1] = cast<fp32x2_t>(bf16x2_t{w_bf16[e], w_bf16[e + 1]});
      n[e] = n[e] * inv_rms * (1.0f + w0);
      n[e + 1] = n[e + 1] * inv_rms * (1.0f + w1);
    }

    float partner[kVec];
#pragma unroll
    for (uint32_t e = 0; e < kVec; ++e) {
      partner[e] = __shfl_xor_sync(0xffffffffu, n[e], kPartnerXor);
    }
    device::PDLTriggerSecondary<kUsePDL>();
    float o[kVec];
    if (lane_id < kRopeLanes) {
      const bool first_half = lane_id < kPartnerXor;
      const auto cs = params.cos_sin_cache + rope_idx * kRopeDim + (lane_id % kPartnerXor) * kVec;
#pragma unroll
      for (uint32_t e = 0; e < kVec; ++e) {
        const auto cos = cs[e];
        const auto sin = cs[e + kRopeDim / 2];
        o[e] = first_half ? n[e] * cos - partner[e] * sin : n[e] * cos + partner[e] * sin;
      }
    } else {
#pragma unroll
      for (uint32_t e = 0; e < kVec; ++e)
        o[e] = n[e];
    }
    if (!active) return;

    bf16_t o_bf16[kVec];
#pragma unroll
    for (uint32_t e = 0; e < kVec; e += 2) {
      const auto [b0, b1] = cast<bf16x2_t>(fp32x2_t{o[e], o[e + 1]});
      o_bf16[e] = b0;
      o_bf16[e + 1] = b1;
    }

    // The FP8 value must equal `bf16_result.to(float8_e4m3fn)`, so it is cast
    // from the rounded BF16 and not from the fp32 accumulator.
    const auto fp8 = params.fp8_out[g];
    if (fp8 != nullptr) {
      // A group with an FP8 output is read only through it; skip its BF16 write-back.
      fp8_e4m3_t o_fp8[kVec];
#ifndef USE_ROCM
      // Packed hardware cast; same rounding and saturation as the scalar `cast` below.
#pragma unroll
      for (uint32_t e = 0; e < kVec; e += 2) {
        const auto pair = cast<fp32x2_t>(bf16x2_t{o_bf16[e], o_bf16[e + 1]});
        *reinterpret_cast<__nv_fp8x2_storage_t*>(o_fp8 + e) = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
      }
#else
#pragma unroll
      for (uint32_t e = 0; e < kVec; ++e)
        o_fp8[e] = cast<fp8_e4m3_t>(o_bf16[e]);
#endif
      const auto out = fp8 + token_id * params.fp8_token_stride[g] + local_head * kHeadDim + elem;
      *reinterpret_cast<uint2*>(out) = *reinterpret_cast<const uint2*>(o_fp8);
    } else {
      *reinterpret_cast<uint4*>(input) = *reinterpret_cast<const uint4*>(o_bf16);
    }
  }
};

template <typename Trait>
__global__ void fused_gemma_qknorm_rope_kernel(const __grid_constant__ FusedGemmaQKNormParams params) {
  return Trait::forward(params);
}

// Multi-group fused GemmaRMSNorm + partial NeoX RoPE, in place over `qkv`.
//
// Up to kMaxGroups norm groups are passed as (weight, head offset, head count)
// triples. `w0..w3` are the per-group norm weights ([head_dim] bf16 each); the
// `offN` / `cntN` scalars give each group's head offset (within the per-token
// row) and head count. These offsets/counts are host-known constants (passed as
// scalars, never device tensors) so the launch stays CUDA-graph capturable.
// Weight slots beyond `num_groups` may be dummies (e.g. == w0); the kernel
// never reads them because `num_groups` bounds the group scan. The main Q/K and
// index-Q/index-K heads are all normed and rotated in one launch; the V /
// index-V heads, lying outside every group, are left untouched.
namespace details {

template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void qknorm_rope_impl(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w0,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    int64_t off0,
    int64_t cnt0,
    int64_t off1,
    int64_t cnt1,
    int64_t off2,
    int64_t cnt2,
    int64_t off3,
    int64_t cnt3,
    int64_t num_groups,
    double eps,
    const tvm::ffi::TensorView* fp8_group_a,
    int64_t fp8_group_a_id,
    const tvm::ffi::TensorView* fp8_group_b,
    int64_t fp8_group_b_id) {
  using namespace host;
  auto N = SymbolicSize{"num_tokens"};
  auto device = SymbolicDevice{};
  constexpr auto D = HEAD_DIM;
  constexpr auto R = ROTARY_DIM;
  device.set_options<kDLGPU>();
  TensorMatcher({N, -1}).with_dtype<bf16_t>().with_device(device).verify(qkv);
  TensorMatcher({D}).with_dtype<bf16_t>().with_device(device).verify(w0).verify(w1).verify(w2).verify(w3);
  TensorMatcher({-1, R}).with_dtype<fp32_t>().with_device(device).verify(cos_sin_cache);
  TensorMatcher({N}).with_dtype<PosT>().with_device(device).verify(positions);

  RuntimeCheck(num_groups >= 1 && num_groups <= kMaxGroups);

  const tvm::ffi::TensorView weights[kMaxGroups] = {w0, w1, w2, w3};
  const int64_t offsets[kMaxGroups] = {off0, off1, off2, off3};
  const int64_t counts[kMaxGroups] = {cnt0, cnt1, cnt2, cnt3};

  auto params = FusedGemmaQKNormParams{};
  params.qkv = static_cast<bf16_t*>(qkv.data_ptr());
  params.cos_sin_cache = static_cast<const float*>(cos_sin_cache.data_ptr());
  params.positions = positions.data_ptr();
  params.num_tokens = static_cast<uint32_t>(N.unwrap());
  params.num_groups = static_cast<uint32_t>(num_groups);
  params.token_stride = static_cast<int64_t>(qkv.stride(0));
  // Each lane moves 16 bytes of a head with one vector access.
  RuntimeCheck(params.token_stride % 8 == 0 && reinterpret_cast<uintptr_t>(params.qkv) % 16 == 0);
  params.eps = static_cast<float>(eps);

  uint32_t total_heads = 0;
  for (int64_t i = 0; i < kMaxGroups; ++i) {
    const auto cnt = (i < num_groups) ? counts[i] : 0;
    params.weight[i] = static_cast<const bf16_t*>(weights[i].data_ptr());
    params.group_offset[i] = static_cast<uint32_t>(i < num_groups ? offsets[i] : 0);
    params.group_count[i] = static_cast<uint32_t>(cnt);
    total_heads += static_cast<uint32_t>(cnt);
  }
  params.total_heads = total_heads;

  auto bind_fp8 = [&](const tvm::ffi::TensorView* out, int64_t group_id) {
    if (out == nullptr) return;
    CHECK_HOST(group_id >= 0 && group_id < num_groups)
        << "fp8 output names group " << group_id << " but only " << num_groups << " are active";
    auto G = SymbolicSize{"fp8_heads"};
    TensorMatcher({N, G, D})  //
        .with_strides({-1, D, 1})
        .with_dtype<fp8_e4m3_t>()
        .with_device(device)
        .verify(*out);
    CHECK_HOST(G.unwrap() == counts[group_id])
        << "fp8 output has " << G.unwrap() << " heads, group " << group_id << " has " << counts[group_id];
    params.fp8_out[group_id] = static_cast<fp8_e4m3_t*>(out->data_ptr());
    params.fp8_token_stride[group_id] = out->stride(0);
  };
  bind_fp8(fp8_group_a, fp8_group_a_id);
  bind_fp8(fp8_group_b, fp8_group_b_id);

  using Trait = FusedTrait<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>;
  const auto needed_threads = static_cast<int64_t>(params.num_tokens) * total_heads * Trait::kWorkerSize;
  RuntimeCheck(needed_threads < std::numeric_limits<uint32_t>::max());
  if (needed_threads == 0) return;
  const uint32_t block_size = 256u;
  const uint32_t num_blocks = div_ceil(static_cast<uint32_t>(needed_threads), block_size);
  LaunchKernel(num_blocks, block_size, device.unwrap())  //
      .enable_pdl(kUsePDL)(fused_gemma_qknorm_rope_kernel<Trait>, params);
}

}  // namespace details

/// \brief Grouped GemmaRMSNorm + partial NeoX RoPE, in place over `qkv`.
template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void fused_gemma_qknorm_rope(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w0,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    int64_t off0,
    int64_t cnt0,
    int64_t off1,
    int64_t cnt1,
    int64_t off2,
    int64_t cnt2,
    int64_t off3,
    int64_t cnt3,
    int64_t num_groups,
    double eps) {
  details::qknorm_rope_impl<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>(
      qkv,
      w0,
      w1,
      w2,
      w3,
      cos_sin_cache,
      positions,
      off0,
      cnt0,
      off1,
      cnt1,
      off2,
      cnt2,
      off3,
      cnt3,
      num_groups,
      eps,
      nullptr,
      -1,
      nullptr,
      -1);
}

/// \brief As above, additionally emitting two groups as dense FP8 tensors.
///
/// `fp8_a` / `fp8_b` are `[num_tokens, group_head_count, head_dim]` fp8_e4m3
/// buffers for groups `group_a` / `group_b`, equal to the BF16 output cast to
/// FP8. The BF16 write-back is kept.
template <typename PosT, int64_t HEAD_DIM, int64_t ROTARY_DIM, bool kUsePDL>
void fused_gemma_qknorm_rope_fp8(
    tvm::ffi::TensorView qkv,
    tvm::ffi::TensorView w0,
    tvm::ffi::TensorView w1,
    tvm::ffi::TensorView w2,
    tvm::ffi::TensorView w3,
    tvm::ffi::TensorView cos_sin_cache,
    tvm::ffi::TensorView positions,
    tvm::ffi::TensorView fp8_a,
    tvm::ffi::TensorView fp8_b,
    int64_t off0,
    int64_t cnt0,
    int64_t off1,
    int64_t cnt1,
    int64_t off2,
    int64_t cnt2,
    int64_t off3,
    int64_t cnt3,
    int64_t num_groups,
    int64_t group_a,
    int64_t group_b,
    double eps) {
  details::qknorm_rope_impl<PosT, HEAD_DIM, ROTARY_DIM, kUsePDL>(
      qkv,
      w0,
      w1,
      w2,
      w3,
      cos_sin_cache,
      positions,
      off0,
      cnt0,
      off1,
      cnt1,
      off2,
      cnt2,
      off3,
      cnt3,
      num_groups,
      eps,
      &fp8_a,
      group_a,
      &fp8_b,
      group_b);
}

}  // namespace sglang
