"""Skinny (decode-size) fp16/bf16 GEMV and the Qwen4 hyper-connection mix for GPUs
without matrix cores or float atomics (gfx906).

rocBLAS picks 64x64 macro-tiles for an M=1 GEMM on gfx906 and spends ~0.3 ms on a
1 MiB router weight; the persistent HC-mix kernel accumulates its down projection
with fp32 global atomics, which gfx906 emulates with CAS loops (~0.27 ms per mix).
These kernels stream each weight row exactly once, reduce in registers, and never
use atomics, so they are bandwidth-bound like a GEMV should be.

Numerics follow the paths they replace: fp32 accumulation, the HC low-rank
activation rounded to the input dtype before the up projection (as in
``hc_mix._hc_mix_persistent_kernel``), sigmoid gate and mean in fp32.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

GEMV_MAX_ROWS = 16


@triton.jit
def _gemv_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_ym,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    # Elementwise partial products stay in registers across the K loop; one
    # cross-lane reduction at the end instead of one per K step.
    acc3 = tl.zeros((ROWS, BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        mask_k = k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * stride_wn + k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        ).to(tl.float32)
        acc3 += x[:, None, :] * w[None, :, :]
    acc = tl.sum(acc3, axis=2)
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _rows_pow2(m: int) -> int:
    return max(1, triton.next_power_of_2(m))


def _gemv_config(rows: int, n: int, k: int):
    # <= 4096 fp32 partial products per program (16 per thread at 4 warps), and
    # enough programs (>= 256, ~4 per CU) to keep HBM busy on a skinny weight.
    budget = 4096
    block_k = min(max(64, triton.next_power_of_2(k)), max(64, budget // rows))
    block_n = max(1, budget // (rows * block_k))
    while block_n > 1 and triton.cdiv(n, block_n) < 256:
        block_n //= 2
    return block_n, block_k


def gemv_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= GEMV_MAX_ROWS
        and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.dim() == 2
        and weight.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and weight.shape[1] == x.shape[1]
        and x.stride(1) == 1
        and weight.stride(1) == 1
    )


def gemv(
    x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype | None = None
) -> torch.Tensor:
    """``x @ weight.T`` for a few rows; fp32 accumulation."""
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, n), dtype=out_dtype or x.dtype, device=x.device)
    rows = _rows_pow2(m)
    block_n, block_k = _gemv_config(rows, n, k)
    _gemv_kernel[(triton.cdiv(n, block_n),)](
        x,
        weight,
        y,
        m,
        n,
        k,
        x.stride(0),
        weight.stride(0),
        y.stride(0),
        ROWS=rows,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    return y


@triton.jit
def _hc_mix_down_kernel(
    x_ptr,
    w_ptr,
    t_ptr,
    M,
    K,
    LOWRANK,
    inv_hc,
    ROWS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """t[m, l] = silu((x[m] . w_down[l]) / hc), rounded to the input dtype."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < LOWRANK
    # Elementwise partial products stay in registers across the K loop; one
    # cross-lane reduction at the end instead of one per K step.
    acc3 = tl.zeros((ROWS, BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        x = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None] & (k < K)[None, :],
            other=0.0,
        ).to(tl.float32)
        w = tl.load(
            w_ptr + offs_n[:, None] * K + k[None, :],
            mask=mask_n[:, None] & (k < K)[None, :],
            other=0.0,
        ).to(tl.float32)
        acc3 += x[:, None, :] * w[None, :, :]
    acc = tl.sum(acc3, axis=2)
    a = acc * inv_hc
    t = (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty)
    tl.store(
        t_ptr + offs_m[:, None] * LOWRANK + offs_n[None, :],
        t,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _hc_mix_up_kernel(
    x_ptr,
    t_ptr,
    w_ptr,
    out_ptr,
    M,
    HS,
    LOWRANK,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_L: tl.constexpr,
):
    """out[m, j] = mean_g sigmoid(t[m] . w_up[g*HS + j]) * x[m, g*HS + j]."""
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    offs_j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    offs_l = tl.arange(0, BLOCK_L)
    mask_m = offs_m < M
    mask_j = offs_j < HS
    out = tl.zeros((ROWS, BLOCK_J), dtype=tl.float32)
    for g in tl.static_range(HC):
        acc = tl.zeros((ROWS, BLOCK_J), dtype=tl.float32)
        for l0 in range(0, LOWRANK, BLOCK_L):
            l = l0 + offs_l
            mask_l = l < LOWRANK
            t = tl.load(
                t_ptr + offs_m[:, None] * LOWRANK + l[None, :],
                mask=mask_m[:, None] & mask_l[None, :],
                other=0.0,
            ).to(tl.float32)
            w = tl.load(
                w_ptr + (g * HS + offs_j)[:, None] * LOWRANK + l[None, :],
                mask=mask_j[:, None] & mask_l[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(t[:, None, :] * w[None, :, :], axis=2)
        xg = tl.load(
            x_ptr + offs_m[:, None] * (HC * HS) + g * HS + offs_j[None, :],
            mask=mask_m[:, None] & mask_j[None, :],
            other=0.0,
        ).to(tl.float32)
        out += tl.sigmoid(acc) * xg
    out = out * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + offs_j[None, :],
        out.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_j[None, :],
    )


def hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    return (
        hyper_input_normed.is_cuda
        and hyper_input_normed.dim() == 2
        and 0 < hyper_input_normed.shape[0] <= GEMV_MAX_ROWS
        and hyper_input_normed.dtype in (torch.float16, torch.bfloat16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    m, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    assert k == hc * hs and w_down.shape[1] == k and w_up.shape == (k, lowrank)
    rows = _rows_pow2(m)
    dev = hyper_input_normed.device
    t = torch.empty((m, lowrank), dtype=hyper_input_normed.dtype, device=dev)
    out = torch.empty((m, hs), dtype=hyper_input_normed.dtype, device=dev)
    block_n, block_k = _gemv_config(rows, lowrank, k)
    _hc_mix_down_kernel[(triton.cdiv(lowrank, block_n),)](
        hyper_input_normed,
        w_down,
        t,
        m,
        k,
        lowrank,
        1.0 / hc,
        ROWS=rows,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=4,
    )
    block_l = min(256, triton.next_power_of_2(lowrank))
    block_j = max(1, 4096 // (rows * block_l))
    while block_j > 1 and triton.cdiv(hs, block_j) < 256:
        block_j //= 2
    _hc_mix_up_kernel[(triton.cdiv(hs, block_j),)](
        hyper_input_normed,
        t,
        w_up,
        out,
        m,
        hs,
        lowrank,
        1.0 / hc,
        ROWS=rows,
        HC=hc,
        BLOCK_J=block_j,
        BLOCK_L=block_l,
        num_warps=4,
    )
    return out
