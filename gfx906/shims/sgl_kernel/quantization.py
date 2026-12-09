"""gfx906 shim for sgl_kernel.quantization — torch/Triton fallbacks.

The CUDA wheel ships hand-written CUDA GGUF kernels (ggml_dequantize,
ggml_mul_mat_a8, ggml_moe_a8_vec, ...).  gfx906 (wave64, no tensor cores) has
no CUDA wheel, so we provide torch/Triton implementations here.  rocBLAS
gemm_ex is shape-flaky on gfx906, so the matmuls go through a Triton kernel
(validated across every model gemm shape) rather than torch.matmul.

Signatures mirror sgl_kernel.quantization (the CUDA wheel):
    ggml_dequantize(weight, type, rows, cols, dtype) -> (rows, cols) tensor
    ggml_mul_mat_vec_a8(W, x, type, row)             -> (x.shape[0], row)
    ggml_mul_mat_a8(W, x, type, row)                 -> (x.shape[0], row)
    ggml_moe_a8_vec(X, W, topk_ids, top_k, type, row, tokens) -> (tokens*top_k, row)
    ggml_moe_a8(X, W, sorted_ids, expert_ids, ntp, type, row, top_k, tokens)
"""

import torch
import triton
import triton.language as tl

try:
    from transformers.integrations.gguf.dequant import dequantize as _tf_dequantize
except Exception:  # pragma: no cover — transformers always present in this venv
    _tf_dequantize = None

from sgl_kernel import _stub

# GGML type ids for the non-quant types that arrive pre-dequantized from the
# reader: F16 lands as float16, BF16 lands as raw uint8 byte pairs.
_GGML_F16 = 1
_GGML_BF16 = 30


@triton.jit
def _mm_kernel(
    a_ptr, b_ptr, c_ptr, M, N, K,
    sam, sak, sbn, sbk, scm, scn,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MASK: tl.constexpr,
):
    """c = a @ b^T  with a:(M,K), b:(N,K) row-major, c:(M,N) row-major."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        if MASK:
            a = tl.load(
                a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak,
                mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_n[None, :] * sbn + offs_k[:, None] * sbk,
                mask=(offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0,
            )
        else:
            a = tl.load(a_ptr + offs_m[:, None] * sam + offs_k[None, :] * sak)
            b = tl.load(b_ptr + offs_n[None, :] * sbn + offs_k[:, None] * sbk)
        acc += tl.dot(a.to(b_ptr.dtype.element_ty), b)
    if MASK:
        tl.store(
            c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn, acc,
            mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
        )
    else:
        tl.store(c_ptr + offs_m[:, None] * scm + offs_n[None, :] * scn, acc)


def _triton_matmul(x, w):
    """y = x @ w.T with a Triton fp16 matmul (rocBLAS gemm_ex is flaky on gfx906).

    x: (M, K) activation, w: (N, K) weight -> returns (M, N) = x @ w.T.
    Both operands are made contiguous first; strides are passed to the kernel.
    """
    x = x.contiguous()
    w = w.to(x.dtype).contiguous()
    M, K = x.shape
    N = w.shape[0]
    y = torch.empty(M, N, dtype=x.dtype, device=x.device)
    BM = BN = BK = 64
    mask = (M % BM != 0) or (N % BN != 0) or (K % BK != 0)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _mm_kernel[grid](
        x, w, y, M, N, K,
        x.stride(0), x.stride(1), w.stride(0), w.stride(1),
        y.stride(0), y.stride(1),
        BM, BN, BK, mask, num_warps=4, num_stages=2,
    )
    return y


def ggml_dequantize(W, type, m, n, dtype):
    """Dequantize a packed GGUF tensor to ``dtype``, shape (m, n).

    Quant types go through transformers' torch ``dequantize`` (flat uint8 ->
    flat values, then reshaped).  F16 arrives pre-dequantized as float16 and
    BF16 arrives as raw uint8 byte pairs, so those two bypass the block decoder.
    """
    if type == _GGML_F16:
        return W.to(dtype)
    if type == _GGML_BF16:
        return W.contiguous().view(torch.bfloat16).to(dtype)
    data = W.contiguous().view(-1)
    values = _tf_dequantize(data, type, dtype)
    return values.reshape(m, n)


def _dequant_weight(W, type, dtype):
    """Dequantize a packed (out, in_bytes) weight to a (out, in) float tensor."""
    from gguf import GGML_QUANT_SIZES

    block_size, type_size = GGML_QUANT_SIZES[type]
    n = W.shape[-1] // type_size * block_size
    return ggml_dequantize(W, type, W.shape[0], n, dtype)


def ggml_mul_mat_vec_a8(W, X, type, row):
    """Y = X @ W^T for a decode batch (X is (vecs, K), W is (row, K_bytes))."""
    Wd = _dequant_weight(W, type, X.dtype)
    return _triton_matmul(X, Wd)


def ggml_mul_mat_a8(W, X, type, row):
    """Y = X @ W^T for a prefill batch (X is (batch, K), W is (row, K_bytes))."""
    Wd = _dequant_weight(W, type, X.dtype)
    return _triton_matmul(X, Wd)


def ggml_moe_a8_vec(X, W, topk_ids, top_k, type, row, tokens):
    """Per-token gather MoE: Y[r] = dequant(W[flat_ids[r]]) @ X[r // top_k].

    X is (tokens, K) activations, W is (E, N, K_bytes) packed expert weights,
    topk_ids is (tokens, top_k) int32.  Output is (tokens*top_k, row): output
    row r reads expert flat_ids[r] and input row r // top_k.  Experts are
    dequantized once per call and cached across the rows that reuse them.
    """
    flat = topk_ids.reshape(-1).tolist()
    Y = torch.empty(tokens * top_k, row, dtype=X.dtype, device=X.device)
    cache = {}
    for r in range(tokens * top_k):
        e = int(flat[r])
        if e not in cache:
            cache[e] = _dequant_weight(W[e], type, X.dtype)
        # gfx906 rocBLAS gemm_ex is shape-flaky for bf16, so route this
        # per-expert matvec through the Triton kernel (same reason as
        # ggml_mul_mat_vec_a8 / ggml_mul_mat_a8 above).  _triton_matmul(x, w)
        # computes x @ w.T, so pass the single input row as a (1, K) activation
        # and the cached dequantized expert as w, then take the single row back.
        Y[r] = _triton_matmul(X[r // top_k].unsqueeze(0), cache[e])[0]
    return Y


def ggml_moe_a8(X, W, sorted_token_ids, expert_ids, num_tokens_post_padded,
               type, row, top_k, tokens):
    """MMQ block-aligned MoE path.

    Unused for this model: w13 experts are IQ3_S/IQ4_XS (I-Matrix), which are
    MMVQ types, so fused_moe_gguf takes the ``ggml_moe_a8_vec`` branch and this
    MMQ kernel is never called.  It exists so the import resolves.
    """
    raise NotImplementedError(
        "ggml_moe_a8 (MMQ path) is unused for this model's IQ3_S/IQ4_XS experts"
    )


# --- Optional compiled gfx906 GGUF kernels -----------------------------------
# gfx906-vllm (github.com/ttdxq/gfx906-vllm, Apache-2.0) ships int8-dot GGUF
# MMVQ/MMQ/MoE kernels tuned for gfx906 in vllm/_C.abi3.so.  Their op schemas
# match sgl_kernel.quantization (same llama.cpp lineage).  When
# SGLANG_GFX906_GGUF_LIB points at that library and it loads against this
# torch build, the ops below replace the dequantize-per-call fallbacks above.
# SGLANG_GFX906_GGUF_KERNELS=0 forces the fallback.
import os as _os
import warnings as _warnings


def _load_gfx906_gguf_ops():
    path = _os.environ.get("SGLANG_GFX906_GGUF_LIB")
    if not path or _os.environ.get("SGLANG_GFX906_GGUF_KERNELS", "1") == "0":
        return None
    try:
        torch.ops.load_library(path)
        ops = torch.ops._C
        ops.ggml_dequantize, ops.ggml_mul_mat_vec_a8, ops.ggml_moe_a8_vec  # probe
        return ops
    except Exception as e:  # wrong torch ABI, missing file, ...
        _warnings.warn(
            f"gfx906 GGUF kernels not loaded from {path} ({e!r}); "
            "using the torch/Triton fallback"
        )
        return None


_gguf_ops = _load_gfx906_gguf_ops()
GFX906_GGUF_KERNELS = _gguf_ops is not None

if GFX906_GGUF_KERNELS:

    _fallback_ggml_dequantize = ggml_dequantize

    def ggml_dequantize(W, type, m, n, dtype):  # noqa: F811
        # F16/BF16 are not block-quantized, and the compiled kernels are GPU-only:
        # CPU tensors (load-time transforms) take the torch decoder.
        if type in (_GGML_F16, _GGML_BF16) or not W.is_cuda:
            return _fallback_ggml_dequantize(W, type, m, n, dtype)
        return _gguf_ops.ggml_dequantize(W, type, m, n, dtype)

    def ggml_mul_mat_vec_a8(W, X, type, row):  # noqa: F811
        return _gguf_ops.ggml_mul_mat_vec_a8(W, X, type, row)

    def ggml_mul_mat_a8(W, X, type, row):  # noqa: F811
        return _gguf_ops.ggml_mul_mat_a8(W, X, type, row)

    def ggml_moe_a8_vec(X, W, topk_ids, top_k, type, row, tokens):  # noqa: F811
        return _gguf_ops.ggml_moe_a8_vec(X, W, topk_ids, top_k, type, row, tokens)

    def ggml_moe_a8(X, W, sorted_token_ids, expert_ids,  # noqa: F811
                    num_tokens_post_padded, type, row, top_k, tokens,
                    block_size=0, fused_silu=False, quant_x=None):
        # block_size 32 / 64: the gfx906 grouped prefill tiles (fp16 X only);
        # 0: the per-type legacy MMQ tile.
        return _gguf_ops.ggml_moe_a8(X, W, sorted_token_ids, expert_ids,
                                     num_tokens_post_padded, type, row, top_k,
                                     tokens, block_size=block_size,
                                     fused_silu=fused_silu, quant_x=quant_x)

    def ggml_moe_get_block_size(type):
        return int(_gguf_ops.ggml_moe_get_block_size(type))


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _stub