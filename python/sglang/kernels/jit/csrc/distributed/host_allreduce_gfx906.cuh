#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>

#include <cstdint>

namespace sglang {

/**
 * \brief Two-rank all-reduce through pinned host memory, for GPUs without
 * peer-to-peer access (gfx906 cards behind a PCIe root that blocks P2P, or in a
 * VM/LXC). RCCL needs ~50 us for a decode-sized tensor there; this needs one
 * PCIe write of the local slice, one flag round trip and one PCIe read of the
 * peer's slice.
 *
 * Both ranks map the same host buffer (a shared-memory file registered with
 * hipHostRegister, fine-grained):
 *   flags[rank][slot][block]                 (128 B apart)
 *   data [rank][slot][block][kSliceBytes]
 * Each CTA owns a fixed slice and its own flag and sequence counter, so CTAs
 * never wait on each other. Sequence numbers live in device memory and are
 * advanced by the kernel, which keeps it valid under graph replay. Slots
 * alternate by sequence parity: a rank rewrites slot s only two calls later,
 * after it has seen the peer's flag of the call in between, which the peer
 * raises only after it finished reading slot s.
 *
 * Every launch must run on both ranks in the same order with the same size
 * (the same contract as an RCCL collective). Both ranks add rank 0's value to
 * rank 1's in fp32, so the outputs are bitwise equal.
 */

namespace host_ar_gfx906 {

constexpr int kThreads = 256;
constexpr int kBlocks = 16;
constexpr int64_t kFlagStride = 128;
constexpr int64_t kSliceBytes = 8192;
constexpr int64_t kDataOffset = 65536;
constexpr int64_t kBufferBytes = kDataOffset + 2 * 2 * kBlocks * kSliceBytes;
static_assert(2 * 2 * kBlocks * kFlagStride <= kDataOffset, "flags overlap data");

__device__ __forceinline__ uint4 load_system(const uint4* p) {
  const uint64_t* q = reinterpret_cast<const uint64_t*>(p);
  const uint64_t lo = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  const uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
  uint4 r;
  r.x = static_cast<uint32_t>(lo);
  r.y = static_cast<uint32_t>(lo >> 32);
  r.z = static_cast<uint32_t>(hi);
  r.w = static_cast<uint32_t>(hi >> 32);
  return r;
}

template <typename T>
__device__ __forceinline__ uint4 add_vec(const uint4& a, const uint4& b);

template <>
__device__ __forceinline__ uint4 add_vec<__half>(const uint4& a, const uint4& b) {
  uint4 r;
  const __half2* x = reinterpret_cast<const __half2*>(&a);
  const __half2* y = reinterpret_cast<const __half2*>(&b);
  __half2* z = reinterpret_cast<__half2*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 fx = __half22float2(x[i]);
    const float2 fy = __half22float2(y[i]);
    z[i] = __floats2half2_rn(fx.x + fy.x, fx.y + fy.y);
  }
  return r;
}

template <>
__device__ __forceinline__ uint4 add_vec<float>(const uint4& a, const uint4& b) {
  uint4 r;
  const float* x = reinterpret_cast<const float*>(&a);
  const float* y = reinterpret_cast<const float*>(&b);
  float* z = reinterpret_cast<float*>(&r);
#pragma unroll
  for (int i = 0; i < 4; ++i) z[i] = x[i] + y[i];
  return r;
}

template <typename T>
__global__ __launch_bounds__(kThreads) void kernel(
    const uint4* __restrict__ in,
    uint4* __restrict__ out,
    int64_t vecs_per_block,
    char* host,
    uint32_t* counters,
    int rank,
    uint64_t timeout_ticks) {
  const int b = blockIdx.x;
  const int tid = threadIdx.x;
  const int peer = 1 - rank;

  __shared__ uint32_t s_seq;
  if (tid == 0) s_seq = counters[b] + 1;
  __syncthreads();
  const uint32_t seq = s_seq;
  const int slot = static_cast<int>(seq & 1u);

  const int64_t v0 = b * vecs_per_block;
  uint4* mine = reinterpret_cast<uint4*>(host + kDataOffset + ((rank * 2 + slot) * kBlocks + b) * kSliceBytes);
  const uint4* theirs =
      reinterpret_cast<const uint4*>(host + kDataOffset + ((peer * 2 + slot) * kBlocks + b) * kSliceBytes);
  uint32_t* my_flag = reinterpret_cast<uint32_t*>(host + ((rank * 2 + slot) * kBlocks + b) * kFlagStride);
  const uint32_t* peer_flag = reinterpret_cast<const uint32_t*>(host + ((peer * 2 + slot) * kBlocks + b) * kFlagStride);

  for (int64_t i = tid; i < vecs_per_block; i += kThreads) mine[i] = in[v0 + i];
  __threadfence_system();
  __syncthreads();

  if (tid == 0) {
    __hip_atomic_store(my_flag, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t t0 = wall_clock64();
    while (__hip_atomic_load(peer_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
      __builtin_amdgcn_s_sleep(1);
      // A peer that never arrives (crashed rank) must not pin the GPU forever.
      if (wall_clock64() - t0 > timeout_ticks) __builtin_trap();
    }
    counters[b] = seq;
  }
  __syncthreads();

  for (int64_t i = tid; i < vecs_per_block; i += kThreads) {
    const uint4 a = in[v0 + i];
    const uint4 p = load_system(theirs + i);
    // rank 0's value first on both ranks: bitwise equal outputs
    out[v0 + i] = rank == 0 ? add_vec<T>(a, p) : add_vec<T>(p, a);
  }
}

}  // namespace host_ar_gfx906

template <typename DType>
struct HostAllReduceGfx906 {
  static constexpr auto kernel = host_ar_gfx906::kernel<DType>;

  static int64_t buffer_bytes() {
    return host_ar_gfx906::kBufferBytes;
  }

  /**
   * \param input    contiguous, bytes a multiple of 16 * kBlocks, at most kBlocks * kSliceBytes
   * \param output   same shape/dtype/device as input
   * \param host_ptr device address of the registered shared host buffer
   * \param counters [kBlocks] int32 on the device, zero at start, private to this buffer
   */
  static void run(
      const tvm::ffi::TensorView input,
      const tvm::ffi::TensorView output,
      int64_t host_ptr,
      const tvm::ffi::TensorView counters,
      int64_t rank,
      int64_t timeout_ticks) {
    using namespace host;
    auto N = SymbolicSize{"numel"};
    auto device = SymbolicDevice{};
    device.set_options<kDLGPU>();
    TensorMatcher({N}).with_dtype<DType>().with_device(device).verify(input).verify(output);
    TensorMatcher({host_ar_gfx906::kBlocks}).with_dtype<int32_t>().with_device(device).verify(counters);
    const int64_t bytes = N.unwrap() * static_cast<int64_t>(sizeof(DType));
    RuntimeCheck(bytes % (16 * host_ar_gfx906::kBlocks) == 0, "host all-reduce: ", bytes, " bytes not a multiple");
    RuntimeCheck(bytes <= host_ar_gfx906::kBlocks * host_ar_gfx906::kSliceBytes, "host all-reduce: too large");
    RuntimeCheck(rank == 0 || rank == 1, "host all-reduce: two ranks only");
    const int64_t vecs_per_block = bytes / 16 / host_ar_gfx906::kBlocks;
    LaunchKernel(host_ar_gfx906::kBlocks, host_ar_gfx906::kThreads, device.unwrap())(
        kernel,
        static_cast<const uint4*>(input.data_ptr()),
        static_cast<uint4*>(output.data_ptr()),
        vecs_per_block,
        reinterpret_cast<char*>(host_ptr),
        static_cast<uint32_t*>(counters.data_ptr()),
        static_cast<int>(rank),
        static_cast<uint64_t>(timeout_ticks));
  }
};

}  // namespace sglang
