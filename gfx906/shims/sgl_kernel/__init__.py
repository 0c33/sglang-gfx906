"""gfx906 shim for sgl_kernel (CUDA-only upstream).

Implements the small subset of ops SGLang needs for dense models on ROCm
using pure torch, and raises for anything CUDA-specific that is actually
called (so failures are loud instead of silent).
"""
import os
import torch

_CLAMP = float(os.environ.get("SGLANG_FP16_ACT_CLAMP", "0") or 0)


def _maybe_clamp(t):
    if _CLAMP > 0 and t.is_floating_point() and t.dtype != torch.float32:
        return t.clamp(-_CLAMP, _CLAMP)
    return t


def _triton_ops():
    # One Triton kernel per op instead of a chain of torch kernels (gfx906 decode
    # is launch-bound). Lazy: sglang is importable only once PYTHONPATH is set.
    from sglang.kernels.ops import gfx906_ops

    return gfx906_ops


def silu_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    if input.is_cuda:
        return _triton_ops().act_and_mul(input, out, clamp=_CLAMP)
    d = input.shape[-1] // 2
    gate, up = input[..., :d], input[..., d:]
    res = torch.nn.functional.silu(gate) * up
    res = _maybe_clamp(res)
    if out is not None:
        out.copy_(res)
        return out
    return res


def gelu_and_mul(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    if input.is_cuda:
        return _triton_ops().act_and_mul(input, out, gelu=True, clamp=_CLAMP)
    d = input.shape[-1] // 2
    gate, up = input[..., :d], input[..., d:]
    res = torch.nn.functional.gelu(gate) * up
    res = _maybe_clamp(res)
    if out is not None:
        out.copy_(res)
        return out
    return res


def gelu_and_mul_tanh(input: torch.Tensor, out: torch.Tensor = None) -> torch.Tensor:
    d = input.shape[-1] // 2
    gate, up = input[..., :d], input[..., d:]
    res = torch.nn.functional.gelu(gate, approximate="tanh") * up
    if out is not None:
        out.copy_(res)
        return out
    return res


def silu_and_mul_scaled(input, scale, out=None):
    res = silu_and_mul(input) * scale
    if out is not None:
        out.copy_(res)
        return out
    return res


def rmsnorm(input: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, out=None):
    dtype = input.dtype
    x = input.to(torch.float32)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    res = (x.to(dtype) * weight).to(dtype)
    if out is not None:
        out.copy_(res)
        return out
    return res


def fused_add_rmsnorm(input: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6):
    x = input.to(torch.float32) + residual.to(torch.float32)
    residual_out = x.to(input.dtype)
    var = x.pow(2).mean(-1, keepdim=True)
    x = x * torch.rsqrt(var + eps)
    input.copy_((x.to(input.dtype) * weight).to(input.dtype))
    return input, residual_out


def moe_sum(input: torch.Tensor, output: torch.Tensor = None) -> torch.Tensor:
    """Sum the top-k dimension of ``input`` into ``output``.

    Mirrors the CUDA ``moe_sum(input, output)`` kernel: ``input`` is
    ``[num_tokens, top_k, hidden]`` and ``output`` is ``[num_tokens, hidden]``,
    i.e. ``output = input.sum(1)``.  The CUDA kernel sums the top-k axis with a
    per-token reduction; here we just let torch do it.
    """
    res = input.sum(1) if input.dim() == 3 else input.sum(0)
    if output is not None:
        output.copy_(res)
        return output
    return res


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    moe_softcapping: float = 0.0,
    correction_bias=None,
):
    """Top-k softmax MoE routing for gfx906 (mirrors the CUDA topk_softmax kernel).

    ``gating_output`` is ``[num_tokens, num_experts]`` router logits. Applies an
    optional tanh softcap (``moe_softcapping``), an optional correction bias, a
    softmax over *all* experts, then selects the top-k experts and gathers their
    softmax weights. ``renormalize`` rescales the selected weights so they sum to
    1. Results are written in place into ``topk_weights`` / ``topk_ids``.

    This is the gfx906 replacement for the CUDA ``topk_softmax`` kernel: on
    gfx906 the CUDA-only ``sgl_kernel:topk_softmax`` AOT target falls through to
    ``_stub`` (NotImplementedError), so the router needs a torch/Triton path.
    """
    if gating_output.is_cuda and gating_output.dim() == 2:
        _triton_ops().topk_softmax(
            topk_weights, topk_ids, gating_output, renormalize,
            moe_softcapping, correction_bias,
        )
        return
    x = gating_output.float()
    if moe_softcapping and float(moe_softcapping) > 0:
        x = torch.tanh(x / float(moe_softcapping)) * float(moe_softcapping)
    if correction_bias is not None:
        x = x + correction_bias.to(x.dtype)
    k = topk_ids.shape[-1]
    idx = torch.topk(x, k, dim=-1, sorted=False).indices
    probs = torch.softmax(x, dim=-1)
    w = torch.gather(probs, -1, idx)
    if renormalize:
        w = w / w.sum(dim=-1, keepdim=True)
    topk_weights.copy_(w.to(topk_weights.dtype))
    topk_ids.copy_(idx.to(topk_ids.dtype))


def rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox=True):
    """vLLM's rotary_embedding op (in place on query / key): cos_sin_cache rows
    are [cos | sin] for the rotary dims, applied to the first rot_dim of every
    head; fp32 arithmetic, one rounding back to the tensor's dtype."""
    pos = positions.reshape(-1)
    tokens = pos.numel()
    cs = cos_sin_cache.index_select(0, pos.long()).float()
    rot = cs.shape[-1]
    cos, sin = cs[:, None, : rot // 2], cs[:, None, rot // 2 :]
    for x in (query, key):
        if x is None:
            continue
        xs = x.view(tokens, -1, head_size)
        xr = xs[..., :rot].float()
        if is_neox:
            x1, x2 = xr[..., : rot // 2], xr[..., rot // 2 :]
            out = torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)
        else:
            x1, x2 = xr[..., 0::2], xr[..., 1::2]
            out = torch.stack((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).flatten(-2)
        xs[..., :rot].copy_(out)
    return query, key


def _stub(*args, **kwargs):
    raise NotImplementedError(
        "sgl_kernel shim: this CUDA-specific op is not available on gfx906. "
        "If you hit this error at runtime, the selected backend/quant path "
        "needs adjustment."
    )


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return _stub
