"""Single-kernel Triton versions of small ops that the gfx906 ``sgl_kernel`` shim
otherwise runs as chains of torch kernels (5-10 launches each, every layer).

On gfx906 a decode step is ~3000 kernels; each launch costs several us of GPU
time even inside a HIP graph, so collapsing these chains matters as much as
speeding up the GEMVs. Numerics: fp32 internally, one rounding to the output
dtype (the torch chains round after every op).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


# --------------------------------------------------------------------------- #
# silu(gate) * up
# --------------------------------------------------------------------------- #
@triton.jit
def _silu_and_mul_kernel(
    x_ptr,
    out_ptr,
    D,
    stride_x,
    stride_o,
    clamp,
    USE_CLAMP: tl.constexpr,
    GELU: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = col < D
    g = tl.load(x_ptr + row * stride_x + col, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(x_ptr + row * stride_x + D + col, mask=mask, other=0.0).to(tl.float32)
    if GELU:
        a = 0.5 * g * (1.0 + tl.math.erf(g * 0.7071067811865476))
    else:
        a = g * tl.sigmoid(g)
    y = a * u
    if USE_CLAMP:
        y = tl.minimum(tl.maximum(y, -clamp), clamp)
    tl.store(out_ptr + row * stride_o + col, y.to(out_ptr.dtype.element_ty), mask=mask)


def act_and_mul(
    x: torch.Tensor, out: torch.Tensor | None = None, *, gelu: bool = False, clamp: float = 0.0
) -> torch.Tensor:
    d = x.shape[-1] // 2
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    rows = x2.shape[0]
    if out is None:
        out = torch.empty((*x.shape[:-1], d), dtype=x.dtype, device=x.device)
    o2 = out.view(-1, d)
    if rows == 0:
        return out
    block = min(1024, triton.next_power_of_2(d))
    _silu_and_mul_kernel[(rows, triton.cdiv(d, block))](
        x2, o2, d, x2.stride(0), o2.stride(0), float(clamp),
        USE_CLAMP=clamp > 0, GELU=gelu, BLOCK=block, num_warps=4,
    )
    return out


# --------------------------------------------------------------------------- #
# MoE router: softmax over all experts + top-k (+ renormalize)
# --------------------------------------------------------------------------- #
@triton.jit
def _topk_softmax_kernel(
    logits_ptr,
    bias_ptr,
    w_ptr,
    id_ptr,
    E,
    stride_l,
    softcap,
    K: tl.constexpr,
    BLOCK_E: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    SOFTCAP: tl.constexpr,
    RENORM: tl.constexpr,
):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_E)
    mask = offs < E
    x = tl.load(logits_ptr + row * stride_l + offs, mask=mask, other=-float("inf")).to(tl.float32)
    if SOFTCAP:
        x = tl.where(mask, softcap * (2.0 * tl.sigmoid(2.0 * x / softcap) - 1.0), -float("inf"))
    if HAS_BIAS:
        x = x + tl.load(bias_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.max(x, 0)
    p = tl.exp(x - m)
    p = tl.where(mask, p, 0.0)
    s = tl.sum(p, 0)
    # Selection is on the (biased) logits, the weights are their softmax probs,
    # exactly as the torch reference: topk(x) then gather(softmax(x)).
    # One reduction per pick: the logit's order-preserving int32 bits in the high
    # word and the inverted index in the low word, so the max is the largest
    # logit and, among equal ones, the lowest index (torch.topk tie order is
    # unspecified). The weight is recomputed from the decoded logit.
    bits = x.to(tl.int32, bitcast=True)
    okey = tl.where(bits >= 0, bits, bits ^ 0x7FFFFFFF)
    key = (okey.to(tl.int64) << 32) | (BLOCK_E - 1 - offs).to(tl.int64)
    key = tl.where(mask, key, -9223372036854775807 - 1)
    total = 0.0
    for k in tl.static_range(K):
        best = tl.max(key, 0)
        idx = (BLOCK_E - 1 - (best & 0xFFFFFFFF)).to(tl.int32)
        ob = (best >> 32).to(tl.int32)
        xb = tl.where(ob >= 0, ob, ob ^ 0x7FFFFFFF).to(tl.float32, bitcast=True)
        wk = tl.exp(xb - m) / s
        tl.store(id_ptr + row * K + k, idx)
        tl.store(w_ptr + row * K + k, wk)
        total += wk
        key = tl.where(key == best, -9223372036854775807 - 1, key)
    if RENORM:
        for k in tl.static_range(K):
            wk = tl.load(w_ptr + row * K + k)
            tl.store(w_ptr + row * K + k, wk / total)


def topk_softmax(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gating_output: torch.Tensor,
    renormalize: bool = False,
    moe_softcapping: float = 0.0,
    correction_bias: torch.Tensor | None = None,
) -> None:
    t, e = gating_output.shape
    k = topk_ids.shape[-1]
    if t == 0:
        return
    w = topk_weights if (topk_weights.dtype == torch.float32 and topk_weights.is_contiguous()) else torch.empty((t, k), dtype=torch.float32, device=gating_output.device)
    ids = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else torch.empty((t, k), dtype=torch.int32, device=gating_output.device)
    g = gating_output if gating_output.stride(-1) == 1 else gating_output.contiguous()
    softcap = float(moe_softcapping or 0.0)
    _topk_softmax_kernel[(t,)](
        g,
        correction_bias if correction_bias is not None else g,
        w,
        ids,
        e,
        g.stride(0),
        softcap if softcap > 0 else 1.0,
        K=k,
        BLOCK_E=triton.next_power_of_2(e),
        HAS_BIAS=correction_bias is not None,
        SOFTCAP=softcap > 0,
        RENORM=bool(renormalize),
        num_warps=1,  # one wave: in-wave reductions (~10 us vs ~18 us at 4 warps)
    )
    if w is not topk_weights:
        topk_weights.copy_(w)
    if ids is not topk_ids:
        topk_ids.copy_(ids)


# --------------------------------------------------------------------------- #
# MoE combine: out[t] = sum_k w[t, k] * expert_out[t*K + k]   (ids < 0 skipped)
# --------------------------------------------------------------------------- #
@triton.jit
def _moe_weighted_sum_kernel(
    x_ptr,
    w_ptr,
    id_ptr,
    out_ptr,
    H,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(K):
        eid = tl.load(id_ptr + t * K + k)
        wk = tl.load(w_ptr + t * K + k).to(tl.float32)
        wk = tl.where(eid >= 0, wk, 0.0)
        v = tl.load(x_ptr + (t * K + k) * H + offs, mask=mask, other=0.0).to(tl.float32)
        acc += tl.where(eid >= 0, v * wk, 0.0)
    tl.store(out_ptr + t * H + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


def moe_weighted_sum(
    expert_out: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    t, k = topk_ids.shape
    h = out.shape[-1]
    if t == 0:
        return out
    x = expert_out.reshape(t * k, h)
    if not x.is_contiguous():
        x = x.contiguous()
    block = min(1024, triton.next_power_of_2(h))
    _moe_weighted_sum_kernel[(t, triton.cdiv(h, block))](
        x, topk_weights.contiguous(), topk_ids.contiguous(), out, h,
        K=k, BLOCK=block, num_warps=4,
    )
    return out
