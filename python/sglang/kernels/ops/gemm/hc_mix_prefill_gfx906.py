"""Hyper-connection input mix for prefill-sized row counts on gfx906 (Triton).

    out = mean_h( sigmoid( silu(x @ Wd^T / hc) @ Wu^T )[:, h] * x[:, h] )

x is [M, hc * hs], Wd [R, hc * hs], Wu [hc * hs, R], out [M, hs]. The reference
(`HyperConnection._mix_compute`) runs two generic GEMMs and four full-width
elementwise passes, rounding to fp16 after each. Here:

* `_hc_down` computes the [M, R] projection with split-K (R is only 256, so an
  unsplit grid has too few tiles to fill the GPU); `hc_mix_prefill` sums the fp32
  partials and applies silu(. / hc) once in fp32.
* `_hc_up_mix` computes the up projection one stream at a time and folds the
  sigmoid gate, the multiply by x and the mean over streams into the epilogue, so
  the [M, hc * hs] gate never reaches memory.

Both accumulate in fp32 and round to fp16 once, at the end of each stage.
"""

import os
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_down(
    x_ptr,
    w_ptr,
    p_ptr,
    M,
    sxm,
    swn,
    spm,
    sps,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    split = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    k_span: tl.constexpr = K // SPLIT
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, k_span, BK):
        offs_k = split * k_span + k0 + tl.arange(0, BK)
        a = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * sxm + offs_k[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        b = tl.load(w_ptr + offs_n[None, :] * swn + offs_k[:, None])
        acc += tl.dot(a, b)
    tl.store(
        p_ptr + split * sps + offs_m[:, None].to(tl.int64) * spm + offs_n[None, :],
        acc,
        mask=m_mask[:, None],
    )


@triton.jit
def _hc_up_mix(
    z_ptr,
    w_ptr,
    x_ptr,
    o_ptr,
    M,
    szm,
    swn,
    sxm,
    som,
    HS: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < M
    rows = offs_m[:, None].to(tl.int64)
    out = tl.zeros((BM, BN), dtype=tl.float32)
    # A rolled loop: unrolled (tl.static_range), the compiler overlaps the
    # streams' loads and the kernel spills to scratch.
    for h in range(HC):
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k0 in range(0, R, BK):
            offs_k = k0 + tl.arange(0, BK)
            a = tl.load(
                z_ptr + rows * szm + offs_k[None, :], mask=m_mask[:, None], other=0.0
            )
            b = tl.load(w_ptr + (h * HS + offs_n[None, :]) * swn + offs_k[:, None])
            acc += tl.dot(a, b)
        gate = tl.sigmoid(acc)
        xv = tl.load(
            x_ptr + rows * sxm + h * HS + offs_n[None, :], mask=m_mask[:, None], other=0.0
        )
        out += gate * xv.to(tl.float32)
    out = out / HC
    tl.store(
        o_ptr + rows * som + offs_n[None, :],
        out.to(o_ptr.dtype.element_ty),
        mask=m_mask[:, None],
    )


# (BM, BN, BK, SPLIT, warps, stages) and (BM, BN, BK, warps, stages); tuned on
# gfx906 (Radeon Pro VII) for M = 2048, hc * hs = 8192, R = 256, restricted to
# configs that do not spill registers. A spilling kernel needs scratch memory that
# the HIP runtime allocates outside PyTorch's pool; with the KV pool and HIP graphs
# filling VRAM, that failed at ~32k context (surfacing as hipErrorNoBinaryForGpu
# at the next launch). gfx906/tests/test_hc_mix_prefill_guard.py checks spills.
# Faster spilling configs exist (4.37 vs ~4.4 ms per 2048 rows); the generic path
# takes 6.52 ms.
_DOWN_CFG: Tuple[int, int, int, int, int, int] = (128, 128, 16, 16, 4, 2)
_UP_CFG: Tuple[int, int, int, int, int] = (64, 64, 16, 4, 1)


def set_configs(down=None, up=None) -> None:
    """Benchmark hook: override the launch configs."""
    global _DOWN_CFG, _UP_CFG
    if down is not None:
        _DOWN_CFG = tuple(down)
    if up is not None:
        _UP_CFG = tuple(up)


def hc_mix_prefill_supported(
    x: torch.Tensor, down: torch.Tensor, up: torch.Tensor, hc: int, hs: int
) -> bool:
    if os.environ.get("SGLANG_GFX906_HC_PREFILL_TRITON", "1") == "0":
        return False
    rank = down.shape[0]
    return (
        x.is_cuda
        and x.dtype == torch.float16
        and down.dtype == torch.float16
        and up.dtype == torch.float16
        and x.dim() == 2
        and x.shape[1] == hc * hs
        and x.stride(1) == 1
        and down.shape == (rank, hc * hs)
        and up.shape == (hc * hs, rank)
        and down.is_contiguous()
        and up.is_contiguous()
        and (hc * hs) % (_DOWN_CFG[3] * _DOWN_CFG[2]) == 0
        and rank % _DOWN_CFG[1] == 0
        and rank % _UP_CFG[2] == 0
        and hs % _UP_CFG[1] == 0
    )


def hc_mix_prefill(
    x: torch.Tensor,
    down: torch.Tensor,
    up: torch.Tensor,
    hc: int,
    hs: int,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    M, K = x.shape
    R = down.shape[0]
    bm, bn, bk, split, warps, stages = _DOWN_CFG
    partials = torch.empty((split, M, R), dtype=torch.float32, device=x.device)
    _hc_down[(triton.cdiv(M, bm), R // bn, split)](
        x,
        down,
        partials,
        M,
        x.stride(0),
        down.stride(0),
        partials.stride(1),
        partials.stride(0),
        N=R,
        K=K,
        SPLIT=split,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=warps,
        num_stages=stages,
    )
    z = torch.nn.functional.silu(partials.sum(0) / hc).to(torch.float16)
    if out is None:
        out = torch.empty((M, hs), dtype=torch.float16, device=x.device)
    bm, bn, bk, warps, stages = _UP_CFG
    _hc_up_mix[(triton.cdiv(M, bm), hs // bn)](
        z,
        up,
        x,
        out,
        M,
        z.stride(0),
        up.stride(0),
        x.stride(0),
        out.stride(0),
        HS=hs,
        R=R,
        HC=hc,
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=warps,
        num_stages=stages,
    )
    return out
