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


// ---------------------------------------------------------------------------
// Q8_0 weights in the split layout: int8 values [rows, cols] plus one fp16
// scale per 32 values [rows, cols / 32] (the GGUF block bytes, reordered).
// int8 -> fp16 is exact, v_dot2_f32_f16 forms exact products and adds in fp32,
// and each 16-value partial is scaled once in fp32, so this is closer to the
// real-valued weights than the fp16 copy (which rounds d * q to fp16).
// ---------------------------------------------------------------------------

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ void i8x4_to_h2x2(uint32_t word, h2_t& lo, h2_t& hi) {
  const uint32_t u = word ^ 0x80808080u;
  const uint32_t a = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
  const uint32_t b = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
  const h2_t bias = {static_cast<_Float16>(1152.0f), static_cast<_Float16>(1152.0f)};
  lo = __builtin_bit_cast(h2_t, a) - bias;
  hi = __builtin_bit_cast(h2_t, b) - bias;
}

__device__ __forceinline__ void unpack_q16(const uint4& v, h2_t (&q)[8]) {
  i8x4_to_h2x2(v.x, q[0], q[1]);
  i8x4_to_h2x2(v.y, q[2], q[3]);
  i8x4_to_h2x2(v.z, q[4], q[5]);
  i8x4_to_h2x2(v.w, q[6], q[7]);
}

__device__ __forceinline__ void load_h16(const __half* p, h2_t (&h)[8]) {
  const uint4 a = reinterpret_cast<const uint4*>(p)[0];
  const uint4 b = reinterpret_cast<const uint4*>(p)[1];
  const h2_t* ha = reinterpret_cast<const h2_t*>(&a);
  const h2_t* hb = reinterpret_cast<const h2_t*>(&b);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    h[i] = ha[i];
    h[4 + i] = hb[i];
  }
}

__device__ __forceinline__ float dot16(const h2_t (&a)[8], const h2_t (&b)[8]) {
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_fdot2(a[i], b[i], s, false);
  return s;
}

template <int kCtrl>
__device__ __forceinline__ float dpp(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), kCtrl, 0xF, 0xF, true));
}

// Sum over each 16-lane DPP row, left in every lane of the row.
__device__ __forceinline__ float row16_sum(float v) {
  v += dpp<0xB1>(v);
  v += dpp<0x4E>(v);
  v += dpp<0x141>(v);
  v += dpp<0x140>(v);
  return v;
}

__device__ __forceinline__ float lane_f(float v, int lane) {
  return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), lane));
}

template <int kHc, int kHidden, int kLowRank, int kRows, int kMaxM>
__global__ __launch_bounds__(kThreads) void down_q8_kernel(
    const __half* __restrict__ x,
    const int8_t* __restrict__ wq,
    const _Float16* __restrict__ wd,
    __half* __restrict__ t,
    int M) {
  constexpr int K = kHc * kHidden;
  constexpr int kVecs = K / 16 / kThreads;
  static_assert(K % (16 * kThreads) == 0, "HC * H must be a multiple of 4096");
  static_assert(kLowRank % kRows == 0, "LOWRANK must be a multiple of the rows per CTA");

  const int tid = threadIdx.x;
  const int l0 = blockIdx.x * kRows;

  uint4 qv[kRows][kVecs];
  _Float16 dv[kRows][kVecs];
#pragma unroll
  for (int r = 0; r < kRows; ++r) {
    const int64_t row = l0 + r;
#pragma unroll
    for (int i = 0; i < kVecs; ++i) {
      const int v = tid + i * kThreads;
      qv[r][i] = reinterpret_cast<const uint4*>(wq + row * K)[v];
      dv[r][i] = wd[row * (K / 32) + (v >> 1)];
    }
  }

  h2_t qh[kRows][kVecs][8];
#pragma unroll
  for (int r = 0; r < kRows; ++r)
#pragma unroll
    for (int i = 0; i < kVecs; ++i) unpack_q16(qv[r][i], qh[r][i]);

  float acc[kMaxM][kRows];
#pragma unroll
  for (int m = 0; m < kMaxM; ++m)
#pragma unroll
    for (int r = 0; r < kRows; ++r) acc[m][r] = 0.0f;

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
#pragma unroll
      for (int i = 0; i < kVecs; ++i) {
        h2_t xh[8];
        load_h16(x + static_cast<int64_t>(m) * K + 16 * (tid + i * kThreads), xh);
#pragma unroll
        for (int r = 0; r < kRows; ++r) acc[m][r] += dot16(qh[r][i], xh) * static_cast<float>(dv[r][i]);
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
      const float v = row16_sum(acc[m][r]);
      const float s = (lane_f(v, 0) + lane_f(v, 16)) + (lane_f(v, 32) + lane_f(v, 48));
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

// One wave per kJPerWave output columns j: the 4 weight rows g * H + j (g < HC)
// sit in the wave's four 16-lane DPP rows, 16 B of int8 per lane.
template <int kHc, int kHidden, int kLowRank, int kJPerWave, int kMaxM>
__global__ __launch_bounds__(kThreads) void up_q8_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ t,
    const int8_t* __restrict__ wq,
    const _Float16* __restrict__ wd,
    __half* __restrict__ out,
    int M) {
  constexpr int K = kHc * kHidden;
  static_assert(kLowRank == 256 && kHc == 4, "Q8 up pass: LOWRANK 256 (16 lanes x 16 B) and HC 4");
  static_assert(kHidden % (kWaves * kJPerWave) == 0, "H must split over the CTA");

  const int tid = threadIdx.x;
  const int wave = tid / kWave;
  const int lane = tid % kWave;
  const int g = lane / 16;
  const int sub = lane % 16;
  const int j0 = (blockIdx.x * kWaves + wave) * kJPerWave;

  uint4 qv[kJPerWave];
  _Float16 dv[kJPerWave];
#pragma unroll
  for (int jj = 0; jj < kJPerWave; ++jj) {
    const int64_t row = static_cast<int64_t>(g) * kHidden + j0 + jj;
    qv[jj] = reinterpret_cast<const uint4*>(wq + row * kLowRank)[sub];
    dv[jj] = wd[row * (kLowRank / 32) + (sub >> 1)];
  }
  h2_t qh[kJPerWave][8];
#pragma unroll
  for (int jj = 0; jj < kJPerWave; ++jj) unpack_q16(qv[jj], qh[jj]);

#pragma unroll
  for (int m = 0; m < kMaxM; ++m) {
    if (m < M) {
      h2_t th[8];
      load_h16(t + static_cast<int64_t>(m) * kLowRank + 16 * sub, th);
      const __half* xm = x + static_cast<int64_t>(m) * K + static_cast<int64_t>(g) * kHidden + j0;
#pragma unroll
      for (int jj = 0; jj < kJPerWave; ++jj) {
        const float d = row16_sum(dot16(qh[jj], th) * static_cast<float>(dv[jj]));
        const float v = __half2float(xm[jj]) / (1.0f + expf(-d));
        const float s = (lane_f(v, 0) + lane_f(v, 16)) + (lane_f(v, 32) + lane_f(v, 48));
        if (lane == 0) out[static_cast<int64_t>(m) * kHidden + j0 + jj] = __float2half(s * (1.0f / kHc));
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

template <int64_t kHc, int64_t kHidden, int64_t kLowRank, int64_t kDownRows, int64_t kUpJ, int64_t kMaxM>
struct HcMixQ8Gfx906Kernel {
  static constexpr auto down =
      hc_mix_gfx906::down_q8_kernel<int(kHc), int(kHidden), int(kLowRank), int(kDownRows), int(kMaxM)>;
  static constexpr auto up =
      hc_mix_gfx906::up_q8_kernel<int(kHc), int(kHidden), int(kLowRank), int(kUpJ), int(kMaxM)>;

  /**
   * \param x      [M, HC * H] fp16, normalized hyper input
   * \param down_q [LOWRANK, HC * H] int8,  down_d [LOWRANK, HC * H / 32] fp16
   * \param up_q   [HC * H, LOWRANK] int8,  up_d   [HC * H, LOWRANK / 32] fp16
   * \param t      [M, LOWRANK] fp16 scratch
   * \param out    [M, H] fp16
   */
  static void
  run(const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView down_q,
      const tvm::ffi::TensorView down_d,
      const tvm::ffi::TensorView up_q,
      const tvm::ffi::TensorView up_d,
      const tvm::ffi::TensorView t,
      const tvm::ffi::TensorView out) {
    using namespace host;
    constexpr int64_t K = kHc * kHidden;
    auto M = SymbolicSize{"num_tokens"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({M, K}).with_dtype<fp16_t>().with_device(device).verify(x);
    TensorMatcher({kLowRank, K}).with_dtype<int8_t>().with_device(device).verify(down_q);
    TensorMatcher({kLowRank, K / 32}).with_dtype<fp16_t>().with_device(device).verify(down_d);
    TensorMatcher({K, kLowRank}).with_dtype<int8_t>().with_device(device).verify(up_q);
    TensorMatcher({K, kLowRank / 32}).with_dtype<fp16_t>().with_device(device).verify(up_d);
    TensorMatcher({M, kLowRank}).with_dtype<fp16_t>().with_device(device).verify(t);
    TensorMatcher({M, kHidden}).with_dtype<fp16_t>().with_device(device).verify(out);
    const auto m = static_cast<int>(M.unwrap());
    RuntimeCheck(m > 0 && m <= kMaxM, "hc_mix_q8_gfx906: rows ", m, " outside 1..", kMaxM);

    const auto* xp = static_cast<const __half*>(x.data_ptr());
    auto* tp = static_cast<__half*>(t.data_ptr());
    LaunchKernel(kLowRank / kDownRows, hc_mix_gfx906::kThreads, device.unwrap())(
        down,
        xp,
        static_cast<const int8_t*>(down_q.data_ptr()),
        static_cast<const _Float16*>(down_d.data_ptr()),
        tp,
        m);
    LaunchKernel(kHidden / (hc_mix_gfx906::kWaves * kUpJ), hc_mix_gfx906::kThreads, device.unwrap())(
        up,
        xp,
        static_cast<const __half*>(tp),
        static_cast<const int8_t*>(up_q.data_ptr()),
        static_cast<const _Float16*>(up_d.data_ptr()),
        static_cast<__half*>(out.data_ptr()),
        m);
  }
};

}  // namespace sglang
