#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

/**
 * \brief y[m, n] = sum_k x[m, k] * W[n, k] for 1-8 fp16 rows of x and a Q8_0
 * weight in the "split" row layout: [K int8 values][K/32 fp16 block scales],
 * the same bytes as a GGUF Q8_0 row (34-byte blocks) reordered so the values are
 * 16-byte aligned. gfx906 decode / speculative verify.
 *
 * Exactness: int8 -> fp16 is exact (byte-permute trick), v_dot2_f32_f16 forms exact fp16 x fp16
 * products and adds them in fp32, the block sum is scaled once in fp32. The
 * activations stay fp16 (the q8_1 MMVQ path rounds them to 8 bits first).
 *
 * Mapping: a lane owns 16 consecutive values per chunk (one 16 B load plus its
 * block's scale); kLanesPerRow lanes cover a row, a wave covers
 * kRowsPerPass rows per pass and kPasses passes, all loads issued first. The
 * x rows live in registers for the whole CTA.
 */

namespace q8_gemv_gfx906 {

constexpr int kThreads = 256;
constexpr int kWave = 64;
constexpr int kWaves = kThreads / kWave;

typedef _Float16 h2_t __attribute__((ext_vector_type(2)));

// Four int8 of `word` -> two exact half2: bias each byte to unsigned (^ 0x80),
// place it under an 0x64 high byte (fp16 1024 + u, exact for u < 1024) with one
// v_perm_b32 per pair, then subtract 1024 + 128 in packed fp16 (exact).
__device__ __forceinline__ void i8x4_to_h2x2(uint32_t word, h2_t& lo, h2_t& hi) {
  const uint32_t u = word ^ 0x80808080u;
  const uint32_t a = __builtin_amdgcn_perm(0x64646464u, u, 0x04010400u);
  const uint32_t b = __builtin_amdgcn_perm(0x64646464u, u, 0x04030402u);
  const h2_t bias = {static_cast<_Float16>(1152.0f), static_cast<_Float16>(1152.0f)};
  lo = __builtin_bit_cast(h2_t, a) - bias;
  hi = __builtin_bit_cast(h2_t, b) - bias;
}

template <int kCtrl>
__device__ __forceinline__ float dpp(float v) {
  return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, v), kCtrl, 0xF, 0xF, true));
}

// Sum over each 16-lane DPP row, left in every lane of the row: quad_perm
// [1,0,3,2] and [2,3,0,1], then row_half_mirror and row_mirror. VALU only.
__device__ __forceinline__ float row16_sum(float v) {
  v += dpp<0xB1>(v);
  v += dpp<0x4E>(v);
  v += dpp<0x141>(v);
  v += dpp<0x140>(v);
  return v;
}

template <int kK, int kM, int kPasses>
__global__ __launch_bounds__(kThreads) void kernel(
    const __half* __restrict__ x,
    const uint8_t* __restrict__ w,
    __half* __restrict__ y,
    int N,
    int64_t row_stride,
    int64_t y_stride) {
  constexpr int kLanesPerRow = (kK / 16 < kWave) ? kK / 16 : kWave;
  constexpr int kChunks = kK / (16 * kLanesPerRow);
  constexpr int kRowsPerPass = kWave / kLanesPerRow;
  static_assert(kK % 32 == 0, "K must be a multiple of the Q8_0 block");
  static_assert(kK % (16 * kLanesPerRow) == 0, "K must split evenly over the lanes");

  const int wave = threadIdx.x / kWave;
  const int lane = threadIdx.x % kWave;
  const int sub = lane % kLanesPerRow;
  const int part = lane / kLanesPerRow;

  // x[m, chunk * 16 * kLanesPerRow + sub * 16 + (0..15)] as 8 half2
  h2_t xr[kM][kChunks][8];
#pragma unroll
  for (int m = 0; m < kM; ++m) {
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const uint4* p = reinterpret_cast<const uint4*>(x + static_cast<int64_t>(m) * kK + c * 16 * kLanesPerRow + sub * 16);
      const uint4 a = p[0];
      const uint4 b = p[1];
      const h2_t* ha = reinterpret_cast<const h2_t*>(&a);
      const h2_t* hb = reinterpret_cast<const h2_t*>(&b);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        xr[m][c][i] = ha[i];
        xr[m][c][4 + i] = hb[i];
      }
    }
  }

  const int row0 = (blockIdx.x * kWaves + wave) * kPasses * kRowsPerPass;

  uint4 q[kPasses][kChunks];
  _Float16 d[kPasses][kChunks];
#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int row = row0 + p * kRowsPerPass + part;
    const bool valid = row < N;
    const uint8_t* wr = w + static_cast<int64_t>(valid ? row : 0) * row_stride;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      const int e0 = c * 16 * kLanesPerRow + sub * 16;
      q[p][c] = *reinterpret_cast<const uint4*>(wr + e0);
      d[p][c] = *reinterpret_cast<const _Float16*>(wr + kK + (e0 / 32) * 2);
    }
  }

#pragma unroll
  for (int p = 0; p < kPasses; ++p) {
    const int row = row0 + p * kRowsPerPass + part;
    float acc[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
      h2_t qh[8];
      const uint32_t words[4] = {q[p][c].x, q[p][c].y, q[p][c].z, q[p][c].w};
#pragma unroll
      for (int i = 0; i < 4; ++i) i8x4_to_h2x2(words[i], qh[2 * i], qh[2 * i + 1]);
      const float scale = static_cast<float>(d[p][c]);
#pragma unroll
      for (int m = 0; m < kM; ++m) {
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) s = __builtin_amdgcn_fdot2(qh[i], xr[m][c][i], s, false);
        acc[m] += s * scale;
      }
    }
#pragma unroll
    for (int m = 0; m < kM; ++m) {
      float v = row16_sum(acc[m]);
      if constexpr (kLanesPerRow == 64) {
        const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
        const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
        const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
        const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
        v = (r0 + r1) + (r2 + r3);
      } else if constexpr (kLanesPerRow == 32) {
        const float r0 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 0));
        const float r1 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 16));
        const float r2 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 32));
        const float r3 = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 48));
        v = part == 0 ? r0 + r1 : r2 + r3;
      } else {
        static_assert(kLanesPerRow == 16, "rows of 16, 32 or 64 lanes");
      }
      if (sub == 0 && row < N) y[static_cast<int64_t>(m) * y_stride + row] = __float2half(v);
    }
  }
}

}  // namespace q8_gemv_gfx906

template <int64_t kK, int64_t kM, int64_t kPasses>
struct Q8_0GemvGfx906Kernel {
  static constexpr auto kernel = q8_gemv_gfx906::kernel<int(kK), int(kM), int(kPasses)>;
  static constexpr int kLanesPerRow = (kK / 16 < 64) ? int(kK / 16) : 64;
  static constexpr int kRowsPerCta = q8_gemv_gfx906::kWaves * int(kPasses) * (64 / kLanesPerRow);

  /**
   * \param x [M, K] fp16, contiguous
   * \param w [N, >= K + K / 16] uint8, split Q8_0 rows (row stride may exceed the row)
   * \param y [M, N] fp16, contiguous
   */
  static void run(const tvm::ffi::TensorView x, const tvm::ffi::TensorView w, const tvm::ffi::TensorView y) {
    using namespace host;
    auto N = SymbolicSize{"rows"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({kM, kK}).with_dtype<fp16_t>().with_device(device).verify(x);
    TensorMatcher({kM, N}).with_dtype<fp16_t>().with_device(device).verify(y);
    TensorMatcher({N, -1}).with_strides({-1, 1}).with_dtype<uint8_t>().with_device(device).verify(w);
    RuntimeCheck(w.size(1) >= kK + kK / 16, "q8_0 gemv: weight row shorter than K + K/16 bytes");
    RuntimeCheck(w.stride(0) % 16 == 0, "q8_0 gemv: rows must be 16-byte aligned");
    RuntimeCheck(reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0, "q8_0 gemv: weight not 16-byte aligned");
    const int n = static_cast<int>(N.unwrap());
    const int ctas = (n + kRowsPerCta - 1) / kRowsPerCta;
    LaunchKernel(ctas, q8_gemv_gfx906::kThreads, device.unwrap())(
        kernel,
        static_cast<const __half*>(x.data_ptr()),
        static_cast<const uint8_t*>(w.data_ptr()),
        static_cast<__half*>(y.data_ptr()),
        n,
        static_cast<int64_t>(w.stride(0)),
        static_cast<int64_t>(y.stride(0)));
  }
};

}  // namespace sglang
