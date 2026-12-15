// Top-p verify sampling for EAGLE (SGLANG_HC_TOPP_VERIFY=1), bitwise identical
// to the stock path
//   probs -> flashinfer top_p_renorm_probs(is_deterministic=True) -> zeros_like
//   draft_probs
//         -> sglang TreeSpeculativeSamplingTargetOnly
//
// 1. Threshold: flashinfer's deterministic AIR top-p (air_top_p.cuh, 3 radix
// passes), copied with the
//    histogram build changed. Stock: one 64-bit shared atomicAdd (a CAS loop) +
//    one 32-bit per element. Here: three native 32-bit shared atomics (count,
//    mantissa >> 12, mantissa & 0xfff), recombined exactly; next-pass
//    candidates staged in shared memory (one global atomic per block instead of
//    one per candidate); loads issued ahead. The histograms are exact integers,
//    so they and every float derived from them are unchanged. Built with
//    --use_fast_math like flashinfer's module.
// 2. Norm: the same per-thread strided sum and cub BlockReduce<float, 1024> as
// AirTopPRenormApply,
//    with loads batched ahead of the (unchanged-order) adds. The renormalized
//    rows are never written.
// 3. Tree sampling: TreeSpeculativeSamplingTargetOnly reading probs and
// computing
//    q = (p >= threshold) ? p * norm : 0 on the fly (ftz, as Apply), and
//    emulating the all-zero draft_probs plus the kernel's own
//    "draft_probs[rejected] = target_probs[rejected]" writes in registers.
//    predicts are indexed retrieve index - pred_offset (a slice of the batch).

#include <sgl_kernel/tensor.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <flashinfer/sampling.cuh>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

#include <cub/cub.cuh>
#include <cuda/atomic>

#include <cstdint>

#ifndef HC_TOPP_PREFETCH
#define HC_TOPP_PREFETCH 4
#endif

namespace sglang::hc_topp {

using IdxT = int;
using AccT = float;
using T = float;
using Bits = uint32_t;
using HisT = uint64_t;

constexpr int BITS_PER_PASS = 11;
constexpr int NUM_BUCKETS = 1 << BITS_PER_PASS;
constexpr int BLOCK_SIZE = 512;
constexpr int NUM_PASSES = (32 + BITS_PER_PASS - 1) / BITS_PER_PASS; // 3

struct alignas(128) Counter {
  T const *in;
  IdxT oriLen;
  AccT sum;
  IdxT len;
  float p;
  IdxT previousLen;
  Bits kthValueBits;
  alignas(128) IdxT filterCnt;
  alignas(128) uint32_t finishedBlockCnt;
};

template <typename I> constexpr __host__ __device__ I ceilDiv(I a, I b) {
  return (a + b - 1) / b;
}
template <typename I> constexpr __host__ __device__ I alignTo(I a, I b) {
  return ceilDiv(a, b) * b;
}
__device__ constexpr int calcStartBit(int pass) {
  int s = 32 - (pass + 1) * BITS_PER_PASS;
  return s < 0 ? 0 : s;
}
__device__ constexpr uint32_t calcMask(int pass) {
  int n = calcStartBit(pass - 1) - calcStartBit(pass);
  return (1 << n) - 1;
}
__device__ __forceinline__ Bits twiddleIn(T key) { // selectMin = false
  Bits bits = __float_as_uint(key);
  bits = cub::Traits<T>::TwiddleIn(bits);
  return ~bits;
}
__device__ __forceinline__ T twiddleOut(Bits bits) {
  bits = ~bits;
  bits = cub::Traits<T>::TwiddleOut(bits);
  return __uint_as_float(bits);
}
__device__ __forceinline__ int calcBucket(T x, int startBit, uint32_t mask) {
  return (twiddleIn(x) >> startBit) & mask;
}
__host__ __device__ inline IdxT calcBufLen(IdxT len) {
  IdxT constexpr ratio = 2 + sizeof(IdxT) * 2 / sizeof(T);
  return alignTo<IdxT>(len / (ratio * 8), 256);
}
__device__ __forceinline__ uint32_t calcExponent(float v) {
  return __float_as_uint(v) & ~((1u << 23) - 1);
}
__device__ inline float calcFloatValue(uint32_t count, uint32_t exponent,
                                       uint64_t bitSum) {
  constexpr uint32_t numTotalBits = 64;
  constexpr uint32_t numMantissa = 23;
  uint64_t extraInMantissa = (bitSum >> numMantissa);
  extraInMantissa = (exponent == 0) ? extraInMantissa : extraInMantissa + count;
  uint32_t numExtra = numTotalBits - __clzll(extraInMantissa);
  int numNorm = (exponent == 0) ? 0 : -1;
  exponent = exponent + ((numExtra + numNorm) << numMantissa);
  uint32_t mantissa;
  if (extraInMantissa != 0) {
    int numMove = numMantissa - (numExtra - 1);
    uint32_t mask = (1u << (numExtra - 1)) - 1;
    extraInMantissa = extraInMantissa & mask;
    if (numMove > 0) {
      extraInMantissa = extraInMantissa << numMove;
      mask = (1u << numMantissa) - 1;
      mantissa = ((bitSum & mask) >> (numExtra - 1)) | extraInMantissa;
    } else {
      mantissa = extraInMantissa >> (-1 * numMove);
    }
  } else {
    mantissa = bitSum;
  }
  uint32_t bitFloat = exponent | mantissa;
  return __uint_as_float(bitFloat);
}

// Shared histograms: kRep copies (lane & (kRep - 1) picks one) of three uint32
// arrays: element count, sum of mantissa >> 12 and sum of mantissa & 0xfff.
// 32-bit shared atomics are native, the 64-bit add of the stock kernel is a CAS
// loop. The integer totals are exact (host checks the per-block element bound),
// so (hi << 12) + lo equals the stock 64-bit mantissa sum.
template <int kRep> struct SmemHist {
  uint32_t *base;
  __device__ __forceinline__ uint32_t *cnt(int r) {
    return base + (0 * kRep + r) * NUM_BUCKETS;
  }
  __device__ __forceinline__ uint32_t *hi(int r) {
    return base + (1 * kRep + r) * NUM_BUCKETS;
  }
  __device__ __forceinline__ uint32_t *lo(int r) {
    return base + (2 * kRep + r) * NUM_BUCKETS;
  }
  __device__ __forceinline__ void add(int bucket, T value) {
    const int r = (kRep == 1) ? 0 : (threadIdx.x & (kRep - 1));
    const uint32_t m = __float_as_uint(value) & ((1u << 23) - 1);
    atomicAdd(cnt(r) + bucket, 1u);
    atomicAdd(hi(r) + bucket, m >> 12);
    atomicAdd(lo(r) + bucket, m & 0xfffu);
  }
};
template <int kRep> constexpr size_t histSmemBytes() {
  return sizeof(uint32_t) * 3 * kRep * NUM_BUCKETS;
}
template <int kRep> inline size_t radixSmemBytes(IdxT len) {
  return histSmemBytes<kRep>() + 16 + sizeof(T) * calcBufLen(len);
}

// flashinfer's vectorizedProcess for float, with kPrefetch 16-byte loads issued
// before their elements are processed (the per-element work has stores the
// compiler cannot move loads across).
constexpr int kPrefetch = HC_TOPP_PREFETCH;
template <typename Func>
__device__ __forceinline__ void
vectorizedProcess(size_t threadRank, size_t numThreads, T const *in, IdxT len,
                  Func f) {
  constexpr int items = 4;
  int skipCnt = (reinterpret_cast<size_t>(in) % 16)
                    ? ((16 - reinterpret_cast<size_t>(in) % 16) / sizeof(T))
                    : 0;
  if (skipCnt > len)
    skipCnt = len;
  float4 const *inCast = reinterpret_cast<float4 const *>(in + skipCnt);
  IdxT const lenCast = (len - skipCnt) / items;
  IdxT i = threadRank;
  for (; i + (kPrefetch - 1) * numThreads < static_cast<size_t>(lenCast);
       i += kPrefetch * numThreads) {
    float4 w[kPrefetch];
#pragma unroll
    for (int u = 0; u < kPrefetch; ++u)
      w[u] = __ldg(inCast + i + u * numThreads);
#pragma unroll
    for (int u = 0; u < kPrefetch; ++u) {
      IdxT const r = skipCnt + (i + u * numThreads) * items;
      f(w[u].x, r);
      f(w[u].y, r + 1);
      f(w[u].z, r + 2);
      f(w[u].w, r + 3);
    }
  }
  for (; i < lenCast; i += numThreads) {
    float4 w = __ldg(inCast + i);
    IdxT const r = skipCnt + i * items;
    f(w.x, r);
    f(w.y, r + 1);
    f(w.z, r + 2);
    f(w.w, r + 3);
  }
  if (static_cast<IdxT>(threadRank) < skipCnt)
    f(in[threadRank], static_cast<IdxT>(threadRank));
  IdxT const remain_i = skipCnt + lenCast * items + threadRank;
  if (remain_i < len)
    f(in[remain_i], remain_i);
}

template <int kRep>
__device__ __forceinline__ void
filterAndHistogram(T const *inBuf, T *outBuf, int previousLen, Counter *counter,
                   HisT *histogram, IdxT *countHistogram, SmemHist<kRep> sh,
                   uint32_t *stageCnt, T *stage, int pass) {
  for (IdxT i = threadIdx.x; i < 3 * kRep * NUM_BUCKETS; i += blockDim.x)
    sh.base[i] = 0;
  __syncthreads();
  int const startBit = calcStartBit(pass);
  uint32_t const mask = calcMask(pass);
  if (pass == 0) {
    auto f = [startBit, mask, &sh](T value, IdxT) {
      sh.add(calcBucket(value, startBit, mask), value);
    };
    vectorizedProcess(
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x,
        static_cast<size_t>(blockDim.x) * gridDim.x, inBuf, previousLen, f);
  } else {
    IdxT *pFilterCnt = &counter->filterCnt;
    auto const kthValueBits = counter->kthValueBits;
    int const previousStartBit = calcStartBit(pass - 1);
    // Candidates for the next pass go to a shared-memory stage first and leave
    // with one global atomic per block (the stock kernel does one global atomic
    // per candidate on a single counter per row). Their order in outBuf
    // changes; the next pass only histograms them, so nothing downstream does.
    if (threadIdx.x == 0)
      *stageCnt = 0;
    __syncthreads();
    auto f = [outBuf, startBit, mask, previousStartBit, kthValueBits, stage,
              stageCnt, &sh](T value, IdxT) {
      auto const previousBits = (twiddleIn(value) >> previousStartBit)
                                << previousStartBit;
      if (previousBits == kthValueBits) {
        if (outBuf)
          stage[atomicAdd(stageCnt, 1u)] = value;
        sh.add(calcBucket(value, startBit, mask), value);
      }
    };
    vectorizedProcess(
        static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x,
        static_cast<size_t>(blockDim.x) * gridDim.x, inBuf, previousLen, f);
    if (outBuf) {
      __syncthreads();
      __shared__ IdxT base;
      const uint32_t n = *stageCnt;
      if (threadIdx.x == 0)
        base = n ? atomicAdd(pFilterCnt, static_cast<IdxT>(n)) : 0;
      __syncthreads();
      for (uint32_t i = threadIdx.x; i < n; i += blockDim.x)
        outBuf[base + i] = stage[i];
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
    uint32_t c = 0;
    uint64_t v = 0;
#pragma unroll
    for (int r = 0; r < kRep; ++r) {
      c += sh.cnt(r)[i];
      v += (static_cast<uint64_t>(sh.hi(r)[i]) << 12) + sh.lo(r)[i];
    }
    if (v != 0)
      atomicAdd(reinterpret_cast<unsigned long long *>(histogram + i),
                static_cast<unsigned long long>(v));
    if (c != 0)
      atomicAdd(countHistogram + i, static_cast<IdxT>(c));
  }
}

// Unchanged from flashinfer AirTopPRenormRadixKernel<true, float> except for
// the histogram build.
template <int kRep>
__global__ void __launch_bounds__(BLOCK_SIZE)
    RadixKernel(Counter *counters, HisT *histograms, IdxT *countHistograms,
                int const pass, T *buf1, T *buf2) {
  int const batchId = blockIdx.y;
  auto counter = counters + batchId;
  AccT currentSum;
  IdxT previousLen, currentLen;
  if (pass == 0) {
    currentSum = 0;
    previousLen = counter->len;
    currentLen = counter->len;
  } else {
    currentSum = counter->sum;
    currentLen = counter->len;
    previousLen = counter->previousLen;
  }
  if (currentLen == 0)
    return;
  IdxT const bufLen = calcBufLen(counter->oriLen);
  T const *inBuf = nullptr;
  T *outBuf = nullptr;
  {
    T *b1 = buf1 + bufLen * batchId;
    T *b2 = buf2 + bufLen * batchId;
    if (pass == 0) {
      inBuf = counter->in;
      outBuf = nullptr;
    } else if (pass == 1) {
      inBuf = counter->in;
      outBuf = b1;
    } else if (pass % 2 == 0) {
      inBuf = b1;
      outBuf = b2;
    } else {
      inBuf = b2;
      outBuf = b1;
    }
  }
  if (pass == 0 || pass == 1 || previousLen > bufLen) {
    inBuf = counter->in;
    previousLen = counter->oriLen;
  }
  if (pass == 0 || currentLen > bufLen)
    outBuf = nullptr;
  auto histogram = histograms + batchId * NUM_BUCKETS;
  auto countHistogram = countHistograms + batchId * NUM_BUCKETS;
  extern __shared__ __align__(16) uint32_t hist_smem[];
  // dynamic shared memory: histograms, then the stage counter and bufLen staged
  // candidates
  uint32_t *stageCnt = hist_smem + 3 * kRep * NUM_BUCKETS;
  T *stage = reinterpret_cast<T *>(stageCnt + 4);
  filterAndHistogram<kRep>(inBuf, outBuf, previousLen, counter, histogram,
                           countHistogram, SmemHist<kRep>{hist_smem}, stageCnt,
                           stage, pass);
  __syncthreads();
  __threadfence();
  bool isLastBlock = false;
  if (threadIdx.x == 0) {
    uint32_t finished = atomicInc(&counter->finishedBlockCnt, gridDim.x - 1);
    isLastBlock = (finished == (gridDim.x - 1));
  }
  if (__syncthreads_or(isLastBlock)) {
    AccT *histValueSmem = reinterpret_cast<AccT *>(hist_smem);
    for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
      uint64_t value = static_cast<uint64_t>(histogram[i]);
      IdxT count = countHistogram[i];
      if (count != 0) {
        uint32_t sb = calcStartBit(pass);
        uint32_t bv = counter->kthValueBits;
        if (pass == 0)
          bv = i << sb;
        histValueSmem[i] = calcFloatValue(static_cast<uint32_t>(count),
                                          calcExponent(twiddleOut(bv)), value);
      } else {
        histValueSmem[i] = 0.0f;
      }
    }
    __syncthreads();
    constexpr int WARP_SIZE = 32;
    constexpr int WARP_COUNT = NUM_BUCKETS / WARP_SIZE;
    namespace cg = cooperative_groups;
    cg::thread_block block = cg::this_thread_block();
    cg::thread_block_tile<32> warp = cg::tiled_partition<32>(block);
    AccT *histPtr = histValueSmem;
    __shared__ AccT warpSum[WARP_COUNT];
    __shared__ cuda::atomic<AccT, cuda::thread_scope_block> blockSum;
    for (int i = threadIdx.x; i < NUM_BUCKETS; i += BLOCK_SIZE)
      reduce_store_async(warp, warpSum + i / WARP_SIZE, histPtr[i],
                         cg::plus<float>{});
    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
      reduce_store_async(warp, blockSum, warpSum[threadIdx.x],
                         cg::plus<float>{});
      reduce_update_async(warp, blockSum, warpSum[threadIdx.x + WARP_SIZE],
                          cg::plus<float>{});
    }
    __syncthreads();
    if (pass == 0)
      currentSum = blockSum * counter->p;
    if (threadIdx.x == 0) {
      AccT prev = 0;
      int targetStep = 0;
      for (int i = 0; i < WARP_COUNT; i++) {
        if (warpSum[i]) {
          targetStep = i;
          if ((prev + warpSum[i]) >= currentSum)
            break;
          prev += warpSum[i];
        }
      }
      int targetIdx = 0;
      for (int i = targetStep * WARP_SIZE; i < NUM_BUCKETS; i++) {
        if (countHistogram[i]) {
          targetIdx = i;
          if ((prev + histPtr[i]) >= currentSum)
            break;
          prev += histPtr[i];
        }
      }
      counter->sum = currentSum - prev;
      counter->len = countHistogram[targetIdx];
      Bits bucket = targetIdx;
      counter->kthValueBits |= bucket << calcStartBit(pass);
    }
    __syncthreads();
    if (pass != NUM_PASSES - 1) {
      for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
        histogram[i] = 0;
        countHistogram[i] = 0;
      }
    }
    if (threadIdx.x == 0) {
      counter->previousLen = currentLen;
      counter->filterCnt = 0;
    }
  }
}

__global__ void InitKernel(Counter *counters, int len, T const *in,
                           float const *top_p_arr, HisT *histograms,
                           IdxT *countHistograms) {
  auto const batchIdx = blockIdx.x;
  Counter *counter = counters + batchIdx;
  if (threadIdx.x == 0) {
    counter->in = in + static_cast<size_t>(batchIdx) * len;
    counter->len = len;
    counter->oriLen = len;
    counter->previousLen = len;
    counter->p = top_p_arr[batchIdx];
    counter->sum = 0;
    counter->kthValueBits = 0;
    counter->finishedBlockCnt = 0;
    counter->filterCnt = 0;
  }
  HisT *hist = histograms + static_cast<size_t>(batchIdx) * NUM_BUCKETS;
  IdxT *cntHist = countHistograms + static_cast<size_t>(batchIdx) * NUM_BUCKETS;
  for (int i = threadIdx.x; i < NUM_BUCKETS; i += blockDim.x) {
    hist[i] = 0;
    cntHist[i] = 0;
  }
}

// Same sum as AirTopPRenormApplyKernel: thread t adds probs[t + 1024 k] (k
// ascending) when >= threshold, then cub BlockReduce<float, 1024>. Loads are
// issued kUnroll at a time; the adds keep their order.
constexpr int NORM_THREADS = 1024;
constexpr int NORM_UNROLL = 16;
__global__ void __launch_bounds__(NORM_THREADS)
    NormKernel(T const *probs, Counter const *counters, float *thr_norm,
               int vocabSize) {
  int const row = blockIdx.x;
  int const tid = threadIdx.x;
  T const threshold = twiddleOut(counters[row].kthValueBits);
  T const *p = probs + static_cast<size_t>(row) * vocabSize;
  float threadSum = 0.0f;
  int i = tid;
  for (; i + (NORM_UNROLL - 1) * NORM_THREADS < vocabSize;
       i += NORM_UNROLL * NORM_THREADS) {
    T v[NORM_UNROLL];
#pragma unroll
    for (int u = 0; u < NORM_UNROLL; ++u)
      v[u] = __ldg(p + i + u * NORM_THREADS);
#pragma unroll
    for (int u = 0; u < NORM_UNROLL; ++u)
      if (v[u] >= threshold)
        threadSum += v[u];
  }
  for (; i < vocabSize; i += NORM_THREADS) {
    T val = p[i];
    if (val >= threshold)
      threadSum += val;
  }
  typedef cub::BlockReduce<float, NORM_THREADS> BlockReduce;
  __shared__ typename BlockReduce::TempStorage temp;
  float totalSum = BlockReduce(temp).Sum(threadSum);
  if (tid == 0) {
    thr_norm[2 * row] = threshold;
    thr_norm[2 * row + 1] = (totalSum > 1e-8f) ? (1.0f / totalSum) : 1.0f;
  }
}

// sglang::speculative_sampling::TreeSpeculativeSamplingTargetOnly with
//   target_probs[r, v] := probs[r, v] >= thr[r] ? probs[r, v] * norm[r] : 0
//   (AirTopPRenormApply) draft_probs        := 0, except the kernel's own
//   writes draft_probs[r, tok] = target_probs[r, tok]
//                         for rejected drafts; only those on the final row are
//                         ever read back.
constexpr int kMaxRejected = 4; // chain (topk 1) needs 1

// AirTopPRenormApplyKernel is built with -use_fast_math (flashinfer JIT
// default): its compare and multiply flush denormals. This kernel is built
// without it (like the stock tree sampler), so spell those two out.
__device__ __forceinline__ float renormed(float v, float thr, float norm) {
  uint32_t keep;
  float r;
  asm("{\n .reg .pred p;\n setp.ge.ftz.f32 p, %1, %2;\n selp.u32 %0, 1, 0, "
      "p;\n}"
      : "=r"(keep)
      : "f"(v), "f"(thr));
  asm("mul.ftz.f32 %0, %1, %2;" : "=f"(r) : "f"(v), "f"(norm));
  return keep ? r : 0.0f;
}
template <uint32_t BLOCK_THREADS, cub::BlockScanAlgorithm SCAN_ALGORITHM,
          cub::BlockReduceAlgorithm REDUCE_ALGORITHM, uint32_t VEC_SIZE,
          bool DETERMINISTIC, typename DType, typename IdType, typename IdType2>
__global__ void TreeTargetOnlyFromRaw(
    IdType *predicts, IdType *accept_index, IdType *accept_token_num,
    IdType2 *candidates, IdType2 *retrive_index, IdType2 *retrive_next_token,
    IdType2 *retrive_next_sibling, DType *uniform_samples,
    DType *uniform_samples_for_final_sampling, DType const *probs,
    float const *thr_norm, uint32_t batch_size, uint32_t num_speculative_tokens,
    uint32_t num_draft_tokens, uint32_t d, DType threshold_single,
    DType threshold_acc, int64_t pred_offset) {
  using namespace flashinfer;
  using namespace flashinfer::sampling;
  const uint32_t bx = blockIdx.x, tx = threadIdx.x;

  extern __shared__ __align__(alignof(
      SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM>))
      uint8_t smem_sampling[];
  auto &temp_storage = reinterpret_cast<
      SamplingTempStorage<BLOCK_THREADS, SCAN_ALGORITHM, REDUCE_ALGORITHM> &>(
      smem_sampling);

  auto target = [&](uint32_t row, IdType2 tok) -> DType {
    return renormed(probs[static_cast<size_t>(row) * d + tok],
                    thr_norm[2 * row], thr_norm[2 * row + 1]);
  };

  DType prob_acc = 0.0;
  uint32_t cur_row = bx * num_draft_tokens;
  DType coin = uniform_samples[bx * num_draft_tokens];
  IdType2 last_accepted_retrive_idx = retrive_index[bx * num_draft_tokens];
  accept_index[bx * num_speculative_tokens] = last_accepted_retrive_idx;
  uint32_t num_accepted_tokens = 0;
  IdType2 cur_index = 0;
  IdType2 rejected[kMaxRejected] = {};
  int num_rejected = 0;

  for (uint32_t j = 1; j < num_speculative_tokens; ++j) {
    cur_index = retrive_next_token[bx * num_draft_tokens + cur_index];
    while (cur_index != -1) {
      IdType2 draft_index = retrive_index[bx * num_draft_tokens + cur_index];
      IdType2 draft_token_id = candidates[bx * num_draft_tokens + cur_index];
      DType target_prob_single = target(cur_row, draft_token_id);
      prob_acc += target_prob_single;

      const bool has_target_mass = target_prob_single > DType(0);
      if (has_target_mass && (coin < prob_acc / threshold_acc ||
                              target_prob_single >= threshold_single)) {
        prob_acc = 0.;
        cur_row = bx * num_draft_tokens + cur_index;
        num_rejected = 0;
        coin = uniform_samples[bx * num_draft_tokens + cur_index];
        predicts[last_accepted_retrive_idx - pred_offset] = draft_token_id;
        ++num_accepted_tokens;
        accept_index[bx * num_speculative_tokens + num_accepted_tokens] =
            draft_index;
        last_accepted_retrive_idx = draft_index;
        break;
      } else {
#pragma unroll
        for (int r = 0; r < kMaxRejected; ++r)
          if (r == num_rejected)
            rejected[r] = draft_token_id;
        if (num_rejected == kMaxRejected)
          __trap(); // host only enables this for chains
        ++num_rejected;
        cur_index = retrive_next_sibling[bx * num_draft_tokens + cur_index];
      }
    }
    if (cur_index == -1)
      break;
  }
  accept_token_num[bx] = num_accepted_tokens;

  coin = uniform_samples_for_final_sampling[bx];
  const bool load_p = num_accepted_tokens != num_speculative_tokens - 1;
  const float thr = thr_norm[2 * cur_row], norm = thr_norm[2 * cur_row + 1];
  DType const *row_ptr = probs + static_cast<size_t>(cur_row) * d;

  // q and p of one vector, exactly as the stock kernel would have loaded them.
  auto load_qp = [&](uint32_t i, vec_t<DType, VEC_SIZE> &q_vec,
                     vec_t<DType, VEC_SIZE> &p_vec) {
    q_vec.fill(DType(0));
    p_vec.fill(DType(0));
    const uint32_t base = (i * BLOCK_THREADS + tx) * VEC_SIZE;
    if (base < d) {
      q_vec.load(row_ptr + base);
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j)
        q_vec[j] = renormed(q_vec[j], thr, norm);
      if (load_p) {
#pragma unroll
        for (int r = 0; r < kMaxRejected; ++r) {
          const IdType2 t = rejected[r] - static_cast<IdType2>(base);
#pragma unroll
          for (uint32_t j = 0; j < VEC_SIZE; ++j)
            if (r < num_rejected && t == j)
              p_vec[j] = q_vec[j];
        }
      }
    }
  };

  DType sum_relu_q_minus_p(0);
  vec_t<DType, VEC_SIZE> q_vec, p_vec;
  DType relu_q_minus_p[VEC_SIZE];
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    load_qp(i, q_vec, p_vec);
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p[j] = max(q_vec[j] - p_vec[j], DType(0));
    }
    sum_relu_q_minus_p +=
        cub::BlockReduce<DType, BLOCK_THREADS, REDUCE_ALGORITHM>(
            temp_storage.block_prim.reduce)
            .template Sum<VEC_SIZE>(relu_q_minus_p);
    __syncthreads();
  }
  if (tx == 0) {
    temp_storage.block_aggregate.value = sum_relu_q_minus_p;
  }

  temp_storage.sampled_id = d;
  temp_storage.last_valid_id = -1;
  __syncthreads();
  sum_relu_q_minus_p = temp_storage.block_aggregate.value;
  DType u = coin * sum_relu_q_minus_p;

  DType aggregate_relu_q_minus_p(0);
  int last_valid_index = -1;
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    load_qp(i, q_vec, p_vec);
    vec_t<DType, VEC_SIZE> relu_q_minus_p_vec;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      relu_q_minus_p_vec[j] = max(q_vec[j] - p_vec[j], DType(0));
    }
    DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, SCAN_ALGORITHM,
                           REDUCE_ALGORITHM, DETERMINISTIC>(
        i, d, [&](DType x) { return x > 0; }, u, relu_q_minus_p_vec,
        aggregate_relu_q_minus_p, last_valid_index, &temp_storage);
    if (aggregate_relu_q_minus_p > u) {
      break;
    }
  }
  __syncthreads();
  int sampled_id = temp_storage.sampled_id;
  if (sampled_id == d) {
    if (temp_storage.last_valid_id == -1) {
      sampled_id = d - 1;
    } else {
      sampled_id = temp_storage.last_valid_id;
    }
  }
  predicts[last_accepted_retrive_idx - pred_offset] = sampled_id;
}

// ------------------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------------------

// flashinfer's CalcAirTopPBlockNum, with the occupancy of this kernel (dynamic
// shared memory).
template <int kRep>
inline uint32_t calcBlockNum(int batchSize, int len, int smCnt) {
  constexpr int VECTORIZED_READ_SIZE = 16;
  int activeBlocks;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &activeBlocks, RadixKernel<kRep>, BLOCK_SIZE, radixSmemBytes<kRep>(len));
  activeBlocks *= smCnt;
  IdxT bestNumBlocks = 0;
  float bestTailWavePenalty = 1.0f;
  IdxT const maxNumBlocks =
      ceilDiv<IdxT>(len, VECTORIZED_READ_SIZE / (int)sizeof(T) * BLOCK_SIZE);
  for (int numWaves = 1;; ++numWaves) {
    IdxT numBlocks = std::min(
        maxNumBlocks,
        static_cast<IdxT>(std::max(numWaves * activeBlocks / batchSize, 1)));
    IdxT itemsPerThread = ceilDiv<IdxT>(len, numBlocks * BLOCK_SIZE);
    itemsPerThread =
        alignTo<IdxT>(itemsPerThread, VECTORIZED_READ_SIZE / (int)sizeof(T));
    numBlocks = ceilDiv<IdxT>(len, itemsPerThread * BLOCK_SIZE);
    float actualNumWaves =
        static_cast<float>(numBlocks) * batchSize / activeBlocks;
    float tailWavePenalty =
        (ceilf(actualNumWaves) - actualNumWaves) / ceilf(actualNumWaves);
    if (tailWavePenalty < 0.15f) {
      bestNumBlocks = numBlocks;
      break;
    } else if (tailWavePenalty < bestTailWavePenalty) {
      bestNumBlocks = numBlocks;
      bestTailWavePenalty = tailWavePenalty;
    }
    if (numBlocks == maxNumBlocks)
      break;
  }
  return bestNumBlocks;
}

inline size_t align256(size_t x) { return (x + 255) / 256 * 256; }

// probs [rows, d] fp32, top_ps [rows] fp32, workspace uint8 (>= workspace
// bytes, see python), thr_norm [rows, 2] fp32 out: (threshold, 1 / kept mass)
// per row.
template <int kRep, int kBlocksOverride> struct RenormParams {
  static void run(tvm::ffi::TensorView probs, tvm::ffi::TensorView top_ps,
                  tvm::ffi::TensorView workspace,
                  tvm::ffi::TensorView thr_norm) {
    using namespace host;
    SymbolicSize rows{"rows"}, vocab{"vocab"}, two{"two"};
    SymbolicDevice device;
    TensorMatcher({rows, vocab})
        .with_dtype<float>()
        .with_device<kDLCUDA>(device)
        .verify(probs);
    TensorMatcher({rows}).with_dtype<float>().with_device(device).verify(
        top_ps);
    TensorMatcher({rows, two})
        .with_dtype<float>()
        .with_device(device)
        .verify(thr_norm);
    const uint32_t bs = static_cast<uint32_t>(rows.unwrap());
    const uint32_t d = static_cast<uint32_t>(vocab.unwrap());
    if (bs == 0)
      return;
    const auto dev = device.unwrap();
    int smCnt;
    cudaDeviceGetAttribute(&smCnt, cudaDevAttrMultiProcessorCount,
                           dev.device_id);
    const size_t smem = radixSmemBytes<kRep>(d);
    RuntimeCheck(
        smem <= 200 * 1024,
        "hc_topp: vocab too large for the shared-memory candidate stage");
    cudaFuncSetAttribute(RadixKernel<kRep>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                         static_cast<int>(smem));
    const uint32_t blockNum = kBlocksOverride > 0
                                  ? kBlocksOverride
                                  : calcBlockNum<kRep>(bs, d, smCnt);
    // exact 32-bit shared sums: (elements per block) * 4095 must stay below
    // 2^32
    CHECK_HOST(
        static_cast<uint64_t>(ceilDiv<uint32_t>(d, blockNum) + 4 * BLOCK_SIZE) *
            4095u <
        (1ull << 32));
    const IdxT bufLen = calcBufLen(d);
    const size_t countersSize = align256(sizeof(Counter) * bs);
    const size_t histSize = align256(sizeof(HisT) * NUM_BUCKETS * bs);
    const size_t countHistSize = align256(sizeof(IdxT) * NUM_BUCKETS * bs);
    const size_t buf1Size = align256(sizeof(T) * bufLen * bs);
    CHECK_HOST(static_cast<size_t>(workspace.size(0)) >=
               countersSize + histSize + countHistSize + 2 * buf1Size);
    uint8_t *ws = static_cast<uint8_t *>(workspace.data_ptr());
    Counter *counters = reinterpret_cast<Counter *>(ws);
    HisT *histograms = reinterpret_cast<HisT *>(ws + countersSize);
    IdxT *countHistograms =
        reinterpret_cast<IdxT *>(ws + countersSize + histSize);
    T *buf1 =
        reinterpret_cast<T *>(ws + countersSize + histSize + countHistSize);
    T *buf2 = reinterpret_cast<T *>(ws + countersSize + histSize +
                                    countHistSize + buf1Size);
    const T *in = static_cast<const T *>(probs.data_ptr());

    LaunchKernel(bs, 256, dev)(InitKernel, counters, static_cast<int>(d), in,
                               static_cast<const float *>(top_ps.data_ptr()),
                               histograms, countHistograms);
    for (int pass = 0; pass < NUM_PASSES; ++pass) {
      LaunchKernel(dim3(blockNum, bs), BLOCK_SIZE, dev,
                   smem)(RadixKernel<kRep>, counters, histograms,
                         countHistograms, pass, buf1, buf2);
    }
    LaunchKernel(bs, NORM_THREADS, dev)(
        NormKernel, in, static_cast<const Counter *>(counters),
        static_cast<float *>(thr_norm.data_ptr()), static_cast<int>(d));
  }
};

template <uint32_t VecSize, bool Deterministic>
void tree_sample_from_raw(
    tvm::ffi::TensorView predicts, tvm::ffi::TensorView accept_index,
    tvm::ffi::TensorView accept_token_num, tvm::ffi::TensorView candidates,
    tvm::ffi::TensorView retrive_index, tvm::ffi::TensorView retrive_next_token,
    tvm::ffi::TensorView retrive_next_sibling,
    tvm::ffi::TensorView uniform_samples,
    tvm::ffi::TensorView uniform_samples_for_final_sampling,
    tvm::ffi::TensorView probs, tvm::ffi::TensorView thr_norm,
    double threshold_single, double threshold_acc, int64_t pred_offset) {
  using namespace host;
  using namespace flashinfer::sampling;
  SymbolicSize batch_size{"batch_size"}, draft_tokens{"draft_tokens"},
      spec_tokens{"spec_tokens"}, vocab_size{"vocab_size"}, rows{"rows"},
      two{"two"};
  SymbolicDevice device;
  TensorMatcher({batch_size, draft_tokens})
      .with_dtype<int64_t>()
      .with_device<kDLCUDA>(device)
      .verify(candidates)
      .verify(retrive_index)
      .verify(retrive_next_token)
      .verify(retrive_next_sibling);
  TensorMatcher({batch_size, spec_tokens})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(accept_index);
  TensorMatcher({batch_size})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(accept_token_num);
  TensorMatcher({batch_size.unwrap() * draft_tokens.unwrap()})
      .with_dtype<int32_t>()
      .with_device(device)
      .verify(predicts);
  TensorMatcher({batch_size, draft_tokens})
      .with_dtype<float>()
      .with_device(device)
      .verify(uniform_samples);
  TensorMatcher({batch_size})
      .with_dtype<float>()
      .with_device(device)
      .verify(uniform_samples_for_final_sampling);
  TensorMatcher({rows, vocab_size})
      .with_dtype<float>()
      .with_device(device)
      .verify(probs);
  TensorMatcher({rows, two})
      .with_dtype<float>()
      .with_device(device)
      .verify(thr_norm);
  CHECK_HOST(rows.unwrap() == batch_size.unwrap() * draft_tokens.unwrap());
  CHECK_HOST(two.unwrap() == 2);
  CHECK_HOST(draft_tokens.unwrap() > 0 && spec_tokens.unwrap() > 0);
  CHECK_HOST(std::gcd(int64_t{4}, vocab_size.unwrap()) == VecSize);
  if (batch_size.unwrap() == 0)
    return;

  constexpr uint32_t block_threads = 1024;
  constexpr size_t smem_size =
      sizeof(SamplingTempStorage<block_threads, SCAN_ALGO, REDUCE_ALGO>);
  constexpr auto kernel =
      TreeTargetOnlyFromRaw<block_threads, SCAN_ALGO, REDUCE_ALGO, VecSize,
                            Deterministic, float, int32_t, int64_t>;
  runtime::set_max_dynamic_smem_per_device<kernel>(device.unwrap().device_id,
                                                   smem_size);
  LaunchKernel(static_cast<uint32_t>(batch_size.unwrap()), block_threads,
               device.unwrap(), smem_size)(
      kernel, static_cast<int32_t *>(predicts.data_ptr()),
      static_cast<int32_t *>(accept_index.data_ptr()),
      static_cast<int32_t *>(accept_token_num.data_ptr()),
      static_cast<int64_t *>(candidates.data_ptr()),
      static_cast<int64_t *>(retrive_index.data_ptr()),
      static_cast<int64_t *>(retrive_next_token.data_ptr()),
      static_cast<int64_t *>(retrive_next_sibling.data_ptr()),
      static_cast<float *>(uniform_samples.data_ptr()),
      static_cast<float *>(uniform_samples_for_final_sampling.data_ptr()),
      static_cast<const float *>(probs.data_ptr()),
      static_cast<const float *>(thr_norm.data_ptr()),
      static_cast<uint32_t>(batch_size.unwrap()),
      static_cast<uint32_t>(spec_tokens.unwrap()),
      static_cast<uint32_t>(draft_tokens.unwrap()),
      static_cast<uint32_t>(vocab_size.unwrap()),
      static_cast<float>(threshold_single),
      std::max(static_cast<float>(threshold_acc), 1e-9f), pred_offset);
}

} // namespace sglang::hc_topp
