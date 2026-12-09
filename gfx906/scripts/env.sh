# Runtime environment for SGLang on gfx906 with ROCm 10.2.  Source it:
#   source gfx906/scripts/env.sh
# Every path can be overridden by exporting it first.

GFX906_REPO="${GFX906_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
GFX906_VENV="${GFX906_VENV:-$GFX906_REPO/.venv-gfx906}"
export ROCM_HOME="${ROCM_HOME:-/opt/rocm/core-10.2}"
export ROCM_PATH="$ROCM_HOME"

# rocBLAS kernels for gfx906 ship with ROCm (Tensile library).
export ROCBLAS_TENSILE_LIBPATH="${ROCBLAS_TENSILE_LIBPATH:-$ROCM_HOME/lib/rocblas/library}"
# RCCL built for gfx906 (unpacked by setup.sh).
export SGLANG_NCCL_SO_PATH="${SGLANG_NCCL_SO_PATH:-$GFX906_VENV/rccl/lib/librccl.so}"
export LD_LIBRARY_PATH="$GFX906_VENV/rccl/lib:$ROCM_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [ -d "$ROCM_HOME/lib/rocm_sysdeps/lib" ]; then
  export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$ROCM_HOME/lib/rocm_sysdeps/lib"
fi
export TRITON_LIBHIP_PATH="$ROCM_HOME/lib/libamdhip64.so"
export PATH="$GFX906_VENV/bin:$ROCM_HOME/bin:$PATH"

# Compiled gfx906 GGUF kernels (MMVQ / MMQ / MoE) from the gfx906-vllm wheel,
# loaded by the sgl_kernel shim (setup.sh extracts them).
export SGLANG_GFX906_GGUF_LIB="${SGLANG_GFX906_GGUF_LIB:-$GFX906_REPO/gfx906/kernels/vllm-gfx906/_C.abi3.so}"

# Most gfx906 boards on consumer/workstation PCIe have no usable P2P; set to 0
# if yours does.
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"
# RCCL defaults to 64 point-to-point channels per peer, which costs ~2.4 GB of VRAM
# per GPU across SGLang's TP communicators for send/recv that TP=2 never uses
# (measured: 3.16 GB -> 0.75 GB used before weight load). 4 leaves it to the KV cache.
export NCCL_MAX_P2P_NCHANNELS="${NCCL_MAX_P2P_NCHANNELS:-4}"

export PYTHONPATH="$GFX906_REPO/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_USE_AITER=0
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$GFX906_REPO/.cache/triton}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$GFX906_REPO/.cache/inductor}"
