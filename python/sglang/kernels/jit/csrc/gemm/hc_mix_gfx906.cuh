#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

/**
 * \brief Hyper-connection input mix for a few rows on gfx906 (decode and
 * speculative verify), as two bandwidth-shaped passes over the fp16 weights:
 *
 *   t[m, l]   = fp16(silu((x[m, :] . w_down[l, :]) / HC))
 *   out[m, j] = fp16(mean_g sigmoid(t[m, :] . w_up[g * H + j, :]) * x[m, g * H + j])
 *
 * Products and sums are fp32; t is rounded to fp16 between the passes, like the
 * Triton kernels in gfx906_gemv.py. gfx906 has no float atomics, so there is no
 * split-K: the down pass gives each CTA kDownRows whole weight rows, with every
 * weight load issued before the first FMA; the up pass gives each half-wave one
 * contiguous LOWRANK-element weight row (32 lanes x 16 B for LOWRANK = 256).
 * Rows beyond M are never touched; kMaxM only sizes the unrolled row loop.
 */

namespace hc_mix_gfx906 {

constexpr int kThreads = 256;
constexpr int kWave = 64;
constexpr int kWaves = kThreads / kWave;

__device__ __forceinline__ void unpack8(const uint4& v, float (&f)[8]) {
  const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 p = __half22float2(h[i]);
    f[2 * i] = p.x;
    f[2 * i + 1] = p.y;
  }
}

__device__ __forceinline__ float dot8(const float (&a)[8], const uint4& wv) {
  float w[8];
  unpack8(wv, w);
  float s = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) s += a[e] * w[e];
  return s;
}

template <int kWidth>
__device__ __forceinline__ float group_sum(float v) {
#pragma unroll
  for (int o = kWidth / 2; o > 0; o >>= 1) v += __shfl_xor(v, o, kWave);
  return v;
}

template <int kHc, int kHidden, int kLowRank, int kRows, int kMaxM>
__global__ __launch_bounds__(kThreads) void down_kernel(
    const __half* __restrict__ x, const __half* __restrict__ w, __half* __restrict__ t, int M) {
  constexpr int K = kHc * kHidden;
  constexpr int kVecsPerThread = K / 8 / kThreads;
  static_assert(K % (8 * kThreads) == 0, "HC * H must be a multiple of 2048");
  static_assert(kLowRank % kRows == 0, "LOWRANK must be a multiple of the rows per CTA");

  const int tid = threadIdx.x;
  const int l0 = blockIdx.x * kRows;

  uint4 wv[kRows][kVecsPerThread];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(l0 + r) * K);
#pragma unroll
    for (int i = 0; i < kVecsPerThread; ++i) wv[r][i] = wr[tid + i * kThreads];
  }

  float acc[kMaxM][kRows];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m)
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[m][r] = 0.0f;

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * K);
#pragma unroll
      for (int i = 0; i < kVecsPerThread; ++i) {
        float xf[8];
        unpack8(xr[tid + i * kThreads], xf);
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[m][r] += dot8(xf, wv[r][i]);
      }
    }
  }

  __shared__ float red[kWaves][kMaxM * kRows];
  const int wave = tid / kWave;
  const int lane = tid % kWave;
#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
      const float s = group_sum<kWave>(acc[m][r]);
      if (lane == 0) red[wave][m * kRows + r] = s;
    }
  }
  __syncthreads();
  if (tid < kMaxM * kRows) {
    const int m = tid / kRows;
    const int r = tid % kRows;
    if (m < M) {
      float a = 0.0f;
#pragma unroll
      for (int v = 0; v < kWaves; ++v) a += red[v][tid];
      a *= 1.0f / kHc;
      t[static_cast<int64_t>(m) * kLowRank + l0 + r] = __float2half(a / (1.0f + expf(-a)));
    }
  }
}

template <int kHc, int kHidden, int kLowRank, int kJPerWave, int kMaxM>
__global__ __launch_bounds__(kThreads) void up_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ t,
    const __half* __restrict__ w,
    __half* __restrict__ out,
    int M) {
  constexpr int K = kHc * kHidden;
  constexpr int kLanesPerRow = kLowRank / 8;           // 32: one 16 B vector per lane
  constexpr int kRowsPerPass = kWave / kLanesPerRow;   // 2 weight rows per wave pass
  constexpr int kPasses = kHc / kRowsPerPass;          // 2 for HC = 4
  static_assert(kLowRank % 8 == 0 && kWave % kLanesPerRow == 0, "LOWRANK must split a wave evenly");
  static_assert(kHc % kRowsPerPass == 0, "HC must be a multiple of the rows per wave pass");
  static_assert(kHidden % (kWaves * kJPerWave) == 0, "H must split over the CTA");

  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int part = lane / kLanesPerRow;  // which of the rows in a pass
  const int sub = lane % kLanesPerRow;   // 16 B slot in the row
  const int j0 = (blockIdx.x * kWaves + wave) * kJPerWave;

  uint4 wv[kJPerWave][kPasses];
#pragma unroll
  for (int jj = 0; jj < kJPerWave; ++jj) {
#pragma unroll
    for (int s = 0; s < kPasses; ++s) {
      const int g = part + kRowsPerPass * s;
      wv[jj][s] = reinterpret_cast<const uint4*>(w + static_cast<int64_t>(g * kHidden + j0 + jj) * kLowRank)[sub];
    }
  }

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      float tf[8];
      unpack8(reinterpret_cast<const uint4*>(t + static_cast<int64_t>(m) * kLowRank)[sub], tf);
      const __half* xm = x + static_cast<int64_t>(m) * K;
#pragma unroll
      for (int jj = 0; jj < kJPerWave; ++jj) {
        float v = 0.0f;
#pragma unroll
        for (int s = 0; s < kPasses; ++s) {
          const int g = part + kRowsPerPass * s;
          const float d = group_sum<kLanesPerRow>(dot8(tf, wv[jj][s]));
          v += __half2float(xm[g * kHidden + j0 + jj]) / (1.0f + expf(-d));
        }
#pragma unroll
        for (int o = kLanesPerRow; o < kWave; o <<= 1) v += __shfl_xor(v, o, kWave);
        if (lane == 0) out[static_cast<int64_t>(m) * kHidden + j0 + jj] = __float2half(v * (1.0f / kHc));
      }
    }
  }
}

}  // namespace hc_mix_gfx906

template <int64_t kHc, int64_t kHidden, int64_t kLowRank, int64_t kDownRows, int64_t kUpJ, int64_t kMaxM>
struct HcMixGfx906Kernel {
  static constexpr auto down =
      hc_mix_gfx906::down_kernel<int(kHc), int(kHidden), int(kLowRank), int(kDownRows), int(kMaxM)>;
  static constexpr auto up =
      hc_mix_gfx906::up_kernel<int(kHc), int(kHidden), int(kLowRank), int(kUpJ), int(kMaxM)>;

  /**
   * \param x      [M, HC * H] fp16, normalized hyper input
   * \param w_down [LOWRANK, HC * H] fp16
   * \param w_up   [HC * H, LOWRANK] fp16
   * \param t      [M, LOWRANK] fp16 scratch
   * \param out    [M, H] fp16
   */
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView w_down,
      const tvm::ffi::TensorView w_up,
      const tvm::ffi::TensorView t,
      const tvm::ffi::TensorView out) {
    using namespace host;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({M, kHc * kHidden}).with_dtype<fp16_t>().with_device(device).verify(x);
    TensorMatcher({kLowRank, kHc * kHidden}).with_dtype<fp16_t>().with_device(device).verify(w_down);
    TensorMatcher({kHc * kHidden, kLowRank}).with_dtype<fp16_t>().with_device(device).verify(w_up);
    TensorMatcher({M, kLowRank}).with_dtype<fp16_t>().with_device(device).verify(t);
    TensorMatcher({M, kHidden}).with_dtype<fp16_t>().with_device(device).verify(out);
    const auto m = static_cast<int>(M.unwrap());
    RuntimeCheck(m > 0 && m <= kMaxM, "hc_mix_gfx906: rows ", m, " outside 1..", kMaxM);

    const auto* xp = static_cast<const __half*>(x.data_ptr());
    auto* tp = static_cast<__half*>(t.data_ptr());
    LaunchKernel(kLowRank / kDownRows, hc_mix_gfx906::kThreads, device.unwrap())(
        down, xp, static_cast<const __half*>(w_down.data_ptr()), tp, m);
    LaunchKernel(kHidden / (hc_mix_gfx906::kWaves * kUpJ), hc_mix_gfx906::kThreads, device.unwrap())(
        up, xp, static_cast<const __half*>(tp), static_cast<const __half*>(w_up.data_ptr()),
        static_cast<__half*>(out.data_ptr()), m);
  }
};

}  // namespace sglang
