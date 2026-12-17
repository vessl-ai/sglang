#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/math.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <sgl_kernel/vec.cuh>
#include <sgl_kernel/warp.cuh>

#include <sgl_kernel/deepseek_v4/fp8_utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

using deepseek_v4::fp8::cast_to_ue8m0;
using deepseek_v4::fp8::pack_fp8;

// Fused per-token group quant to FP8-e4m3 with a UE8M0 scale + scatter: each
// group of kGroupSize columns gets one UE8M0 exponent (ceil(log2(absmax /
// FP8_MAX)), via the dsv4 ``cast_to_ue8m0``/``pack_fp8`` primitives), and the
// fp8 row + scale bytes are written straight into the permuted grouped-GEMM
// input -- replicating each token to its ``topk`` destination rows -- so no
// separate fill_gateup_input_triton_kernel launch or x_q/x_sf buffers are needed.
struct PerTokenQuantUe8m0ScatterParams {
  const bf16_t* __restrict__ x;              // [num_tokens, hidden]
  fp8_e4m3_t* __restrict__ gateup_input;     // [E, m_max, hidden]
  int32_t* __restrict__ gateup_input_scale;  // [E, num_groups/4, m_max] int32 (MN-major), written as bytes
  const int32_t* __restrict__ src2dst;       // [num_tokens, topk] -> dst row = expert*m_max + slot
  const int32_t* __restrict__ topk_ids;      // [num_tokens, topk]; <0 = skip
  uint32_t num_tokens;
  uint32_t hidden;
  uint32_t num_groups;  // hidden / kGroupSize
  uint32_t topk;
  uint32_t m_max;
};

template <uint32_t kGroupSize, uint32_t kTopK, bool kUsePDL>
__global__ __launch_bounds__(1024, 2) void  //
    per_token_quant_ue8m0_scatter_kernel(const PerTokenQuantUe8m0ScatterParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kVecElems = 8;  // 8 bf16 = 16B load per thread
  static_assert(kGroupSize % kVecElems == 0, "group_size must be a multiple of 8");
  static_assert(kTopK <= kWarpThreads, "kTopK must fit in a warp for the lane-parallel scale write");
  constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;
  using InputVec = AlignedVector<bf16x2_t, kVecElems / 2>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  const uint32_t token_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();

  const auto token_in = params.x + static_cast<uint64_t>(token_id) * params.hidden;

  InputVec in_vec;
  in_vec.load(token_in, tid);
  float local_max = 0.0f;
  float vals[kVecElems];
#pragma unroll
  for (uint32_t i = 0; i < kVecElems / 2; ++i) {
    const auto [v0, v1] = cast<fp32x2_t>(in_vec[i]);
    vals[2 * i + 0] = v0;
    vals[2 * i + 1] = v1;
    local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
  }
  // Butterfly reduce: every thread of the group ends up with the group absmax
  // (so all of them can write scale bytes below, no broadcast needed).
  local_max = warp::reduce_max<kThreadsPerGroup>(local_max);
  const float absmax = fmaxf(local_max, 1e-10f);
  const float raw_scale = absmax / math::FP8_E4M3_MAX;
  const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
  const float inv_scale = __uint_as_float((127u + 127u - ue8m0_exp) << 23);

  OutputVec out_vec;
#pragma unroll
  for (uint32_t i = 0; i < kVecElems / 2; ++i) {
    out_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
  }

  // Read this token's kTopK destinations once (fully unrolled).
  const auto* src2dst_row = params.src2dst + static_cast<uint64_t>(token_id) * kTopK;
  int32_t dst_rows[kTopK];
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    dst_rows[i] = src2dst_row[i];
  }

  const uint32_t group_id = tid / kThreadsPerGroup;
  const uint32_t within_group = tid % kThreadsPerGroup;
  const uint32_t c = group_id / 4u;  // packed int32 index along the group axis
  const uint32_t b = group_id % 4u;  // byte within that int32
  const uint64_t scale_g4 = params.num_groups / 4u;
  auto* scale_bytes = reinterpret_cast<uint8_t*>(params.gateup_input_scale);

  // 1) Output fp8: every thread replicates its 16B chunk to all kTopK dst rows.
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    out_vec.store(params.gateup_input + static_cast<uint64_t>(dst) * params.hidden, tid);
  }

  // 2) Scale bytes: distribute the kTopK experts across the group's threads
  // (each already holds the group exponent) so they write in parallel instead
  // of one leader looping. lane `within_group` handles experts {within_group,
  // within_group + kThreadsPerGroup, ...}; for kTopK <= kThreadsPerGroup that is
  // exactly one expert per lane (no loop).
#pragma unroll
  for (uint32_t i = within_group; i < kTopK; i += kThreadsPerGroup) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    const uint32_t expert = static_cast<uint32_t>(dst) / params.m_max;
    const uint32_t m = static_cast<uint32_t>(dst) % params.m_max;
    // int32 element [expert, c, m] of [E, G/4, m_max], byte b within it.
    const uint64_t int32_index =
        static_cast<uint64_t>(expert) * scale_g4 * params.m_max + static_cast<uint64_t>(c) * params.m_max + m;
    scale_bytes[int32_index * 4u + b] = static_cast<uint8_t>(ue8m0_exp);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kGroupSize, int64_t kTopK, bool kUsePDL>
void per_token_quant_ue8m0_scatter(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gateup_input,
    tvm::ffi::TensorView gateup_input_scale,
    tvm::ffi::TensorView src2dst,
    tvm::ffi::TensorView topk_ids,
    int64_t topk,
    int64_t m_max) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto M = SymbolicSize{"num_tokens"};
  auto H = SymbolicSize{"hidden"};
  auto E = SymbolicSize{"num_experts"};
  auto MM = SymbolicSize{"m_max"};
  auto G4 = SymbolicSize{"num_groups_div_4"};
  device.set_options<kDLGPU>();
  TensorMatcher({M, H})  // x
      .with_dtype<bf16_t>()
      .with_device(device)
      .verify(x);
  TensorMatcher({E, MM, H})  // gateup_input
      .with_dtype<fp8_e4m3_t>()
      .with_device(device)
      .verify(gateup_input);
  TensorMatcher({E, G4, MM})  // gateup_input_scale
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(gateup_input_scale);
  TensorMatcher({M.unwrap() * kTopK})  // src2dst, flat [num_tokens, topk]
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(src2dst);
  TensorMatcher({M, kTopK})  // topk_ids, not read by the kernel
      .with_dtype<int32_t, int64_t>()
      .with_device(device)
      .verify(topk_ids);

  const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
  const uint32_t hidden = static_cast<uint32_t>(H.unwrap());
  CHECK_HOST(hidden % kGroupSize == 0) << "hidden " << hidden << " not divisible by group_size " << kGroupSize;
  const uint32_t num_groups = hidden / static_cast<uint32_t>(kGroupSize);
  CHECK_HOST(num_groups % 4 == 0) << "num_groups must be a multiple of 4 for int32 packing";
  CHECK_HOST(static_cast<uint32_t>(G4.unwrap()) * 4 == num_groups) << "scale G/4 mismatch";
  CHECK_HOST(MM.unwrap() == m_max) << "m_max mismatch";
  const uint32_t threads = hidden / 8;  // kVecElems
  CHECK_HOST(threads <= 1024) << "hidden/8 must be <= 1024, got " << threads;
  CHECK_HOST(topk == kTopK) << "topk does not match compiled template";

  const auto params = PerTokenQuantUe8m0ScatterParams{
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .gateup_input = static_cast<fp8_e4m3_t*>(gateup_input.data_ptr()),
      .gateup_input_scale = static_cast<int32_t*>(gateup_input_scale.data_ptr()),
      .src2dst = static_cast<const int32_t*>(src2dst.data_ptr()),
      .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
      .num_tokens = num_tokens,
      .hidden = hidden,
      .num_groups = num_groups,
      .topk = static_cast<uint32_t>(kTopK),
      .m_max = static_cast<uint32_t>(m_max),
  };
  if (num_tokens == 0) return;
  constexpr auto kernel = per_token_quant_ue8m0_scatter_kernel<kGroupSize, kTopK, kUsePDL>;
  LaunchKernel(num_tokens, threads, device.unwrap())  //
      .enable_pdl(kUsePDL)(kernel, params);
}

// SGLANG_HC_MOE_GLUE: the dispatch index (global -> local expert id, per-expert
// slot via atomics, src2dst) fused into the quant + scatter above, so the chain
// route > map-to-local (6 torch kernels) > zero > dispatch_index > scatter
// becomes route > this kernel. Slots come from a persistent zeroed counter; the
// last CTA to finish publishes the counts to masked_m and re-zeroes the counter
// and ticket for the next call. Row placement inside an expert's region follows
// atomic order, exactly as in fused_moe_dispatch_index; every written row and
// scale byte is the same as the original two-kernel path.
struct HcDispatchQuantScatterParams {
  const bf16_t* __restrict__ x;              // [num_tokens, hidden]
  fp8_e4m3_t* __restrict__ gateup_input;     // [E, m_max, hidden]
  int32_t* __restrict__ gateup_input_scale;  // [E, num_groups/4, m_max] int32 (MN-major)
  int32_t* __restrict__ src2dst;             // [num_tokens, topk] out
  const int32_t* __restrict__ topk_ids;      // [num_tokens, topk] global ids; <0 = skip
  int32_t* __restrict__ masked_m;            // [E] out
  int32_t* __restrict__ counter;             // [>=E] persistent, zero between calls
  uint32_t* __restrict__ ticket;             // [1] persistent, zero between calls
  int32_t expert_start;
  uint32_t num_experts;
  uint32_t num_tokens;
  uint32_t hidden;
  uint32_t num_groups;
  uint32_t m_max;
};

template <uint32_t kGroupSize, uint32_t kTopK, bool kUsePDL>
__global__ __launch_bounds__(1024, 2) void  //
    hc_dispatch_quant_scatter_kernel(const HcDispatchQuantScatterParams __grid_constant__ params) {
  using namespace device;
  constexpr uint32_t kVecElems = 8;
  static_assert(kGroupSize % kVecElems == 0, "group_size must be a multiple of 8");
  static_assert(kTopK <= kWarpThreads, "kTopK must fit in a warp");
  constexpr uint32_t kThreadsPerGroup = kGroupSize / kVecElems;
  using InputVec = AlignedVector<bf16x2_t, kVecElems / 2>;
  using OutputVec = AlignedVector<fp8x2_e4m3_t, kVecElems / 2>;

  __shared__ int32_t s_dst[kTopK];
  __shared__ bool s_is_last;

  const uint32_t token_id = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  PDLWaitPrimary<kUsePDL>();

  if (tid < kTopK) {
    const uint64_t slot_idx = static_cast<uint64_t>(token_id) * kTopK + tid;
    const int32_t expert = params.topk_ids[slot_idx] - params.expert_start;
    int32_t dst = -1;
    if (expert >= 0 && static_cast<uint32_t>(expert) < params.num_experts) {
      const int32_t slot = atomicAdd(params.counter + expert, 1);
      dst = expert * static_cast<int32_t>(params.m_max) + slot;
    }
    params.src2dst[slot_idx] = dst;
    s_dst[tid] = dst;
  }

  const auto token_in = params.x + static_cast<uint64_t>(token_id) * params.hidden;
  InputVec in_vec;
  in_vec.load(token_in, tid);
  float local_max = 0.0f;
  float vals[kVecElems];
#pragma unroll
  for (uint32_t i = 0; i < kVecElems / 2; ++i) {
    const auto [v0, v1] = cast<fp32x2_t>(in_vec[i]);
    vals[2 * i + 0] = v0;
    vals[2 * i + 1] = v1;
    local_max = fmaxf(local_max, fmaxf(fabsf(v0), fabsf(v1)));
  }
  local_max = warp::reduce_max<kThreadsPerGroup>(local_max);
  const float absmax = fmaxf(local_max, 1e-10f);
  const float raw_scale = absmax / math::FP8_E4M3_MAX;
  const uint32_t ue8m0_exp = cast_to_ue8m0(raw_scale);
  const float inv_scale = __uint_as_float((127u + 127u - ue8m0_exp) << 23);

  OutputVec out_vec;
#pragma unroll
  for (uint32_t i = 0; i < kVecElems / 2; ++i) {
    out_vec[i] = pack_fp8(vals[2 * i + 0] * inv_scale, vals[2 * i + 1] * inv_scale);
  }

  __syncthreads();
  int32_t dst_rows[kTopK];
#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    dst_rows[i] = s_dst[i];
  }

  const uint32_t group_id = tid / kThreadsPerGroup;
  const uint32_t within_group = tid % kThreadsPerGroup;
  const uint32_t c = group_id / 4u;
  const uint32_t b = group_id % 4u;
  const uint64_t scale_g4 = params.num_groups / 4u;
  auto* scale_bytes = reinterpret_cast<uint8_t*>(params.gateup_input_scale);

#pragma unroll
  for (uint32_t i = 0; i < kTopK; ++i) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    out_vec.store(params.gateup_input + static_cast<uint64_t>(dst) * params.hidden, tid);
  }

#pragma unroll
  for (uint32_t i = within_group; i < kTopK; i += kThreadsPerGroup) {
    const int32_t dst = dst_rows[i];
    if (dst < 0) continue;
    const uint32_t expert = static_cast<uint32_t>(dst) / params.m_max;
    const uint32_t m = static_cast<uint32_t>(dst) % params.m_max;
    const uint64_t int32_index =
        static_cast<uint64_t>(expert) * scale_g4 * params.m_max + static_cast<uint64_t>(c) * params.m_max + m;
    scale_bytes[int32_index * 4u + b] = static_cast<uint8_t>(ue8m0_exp);
  }

  // Every slot atomic of this CTA returned before the barrier above, so after
  // the fence the ticket orders them before the last CTA's reads.
  if (tid == 0) {
    __threadfence();
    const uint32_t done = atomicAdd(params.ticket, 1u);
    s_is_last = (done == gridDim.x - 1);
  }
  __syncthreads();
  if (s_is_last) {
    __threadfence();
    for (uint32_t e = tid; e < params.num_experts; e += blockDim.x) {
      params.masked_m[e] = atomicExch(params.counter + e, 0);
    }
    if (tid == 0) atomicExch(params.ticket, 0u);
  }

  PDLTriggerSecondary<kUsePDL>();
}

template <int64_t kGroupSize, int64_t kTopK, bool kUsePDL>
void hc_dispatch_quant_scatter(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gateup_input,
    tvm::ffi::TensorView gateup_input_scale,
    tvm::ffi::TensorView src2dst,
    tvm::ffi::TensorView topk_ids,
    tvm::ffi::TensorView masked_m,
    tvm::ffi::TensorView counter,
    tvm::ffi::TensorView ticket,
    int64_t expert_start,
    int64_t m_max) {
  using namespace host;
  auto device = SymbolicDevice{};
  auto M = SymbolicSize{"num_tokens"};
  auto H = SymbolicSize{"hidden"};
  auto E = SymbolicSize{"num_experts"};
  auto MM = SymbolicSize{"m_max"};
  auto G4 = SymbolicSize{"num_groups_div_4"};
  auto C = SymbolicSize{"counter_size"};
  device.set_options<kDLGPU>();
  TensorMatcher({M, H}).with_dtype<bf16_t>().with_device(device).verify(x);
  TensorMatcher({E, MM, H}).with_dtype<fp8_e4m3_t>().with_device(device).verify(gateup_input);
  TensorMatcher({E, G4, MM}).with_dtype<int32_t>().with_device(device).verify(gateup_input_scale);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(src2dst);
  TensorMatcher({M, kTopK}).with_dtype<int32_t>().with_device(device).verify(topk_ids);
  TensorMatcher({E}).with_dtype<int32_t>().with_device(device).verify(masked_m);
  TensorMatcher({C}).with_dtype<int32_t>().with_device(device).verify(counter);
  TensorMatcher({1}).with_dtype<int32_t>().with_device(device).verify(ticket);

  const uint32_t num_tokens = static_cast<uint32_t>(M.unwrap());
  const uint32_t hidden = static_cast<uint32_t>(H.unwrap());
  const uint32_t num_experts = static_cast<uint32_t>(E.unwrap());
  RuntimeCheck(hidden % kGroupSize == 0, "hidden ", hidden, " not divisible by group_size ", kGroupSize);
  const uint32_t num_groups = hidden / static_cast<uint32_t>(kGroupSize);
  RuntimeCheck(num_groups % 4 == 0, "num_groups must be a multiple of 4 for int32 packing");
  RuntimeCheck(static_cast<uint32_t>(G4.unwrap()) * 4 == num_groups, "scale G/4 mismatch");
  RuntimeCheck(static_cast<uint32_t>(MM.unwrap()) == static_cast<uint32_t>(m_max), "m_max mismatch");
  RuntimeCheck(static_cast<uint32_t>(C.unwrap()) >= num_experts, "counter smaller than num_experts");
  const uint32_t threads = hidden / 8;
  RuntimeCheck(threads <= 1024 && threads >= kTopK, "hidden/8 must be in [topk, 1024], got ", threads);
  RuntimeCheck(num_tokens > 0, "hc_dispatch_quant_scatter needs at least one token");

  const auto params = HcDispatchQuantScatterParams{
      .x = static_cast<const bf16_t*>(x.data_ptr()),
      .gateup_input = static_cast<fp8_e4m3_t*>(gateup_input.data_ptr()),
      .gateup_input_scale = static_cast<int32_t*>(gateup_input_scale.data_ptr()),
      .src2dst = static_cast<int32_t*>(src2dst.data_ptr()),
      .topk_ids = static_cast<const int32_t*>(topk_ids.data_ptr()),
      .masked_m = static_cast<int32_t*>(masked_m.data_ptr()),
      .counter = static_cast<int32_t*>(counter.data_ptr()),
      .ticket = static_cast<uint32_t*>(ticket.data_ptr()),
      .expert_start = static_cast<int32_t>(expert_start),
      .num_experts = num_experts,
      .num_tokens = num_tokens,
      .hidden = hidden,
      .num_groups = num_groups,
      .m_max = static_cast<uint32_t>(m_max),
  };
  constexpr auto kernel = hc_dispatch_quant_scatter_kernel<kGroupSize, kTopK, kUsePDL>;
  LaunchKernel(num_tokens, threads, device.unwrap())  //
      .enable_pdl(kUsePDL)(kernel, params);
}

}  // namespace sglang
