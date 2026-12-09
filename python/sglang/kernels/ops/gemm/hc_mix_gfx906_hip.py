"""HIP hyper-connection input mix for 1-8 rows on gfx906 (decode / speculative verify).

Same math and rounding as ``gfx906_gemv.hc_mix`` (fp32 products and sums, the
low-rank activation rounded to fp16 between the two passes), with fewer weight
passes stalled on memory latency. See ``kernels/jit/csrc/gemm/hc_mix_gfx906.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 8
# Tuned on a Radeon Pro VII (60 CUs) for HC = 4, H = 2048, LOWRANK = 256.
DOWN_ROWS = 2
UP_J = 2


def _max_m(m: int) -> int:
    for mm in (1, 2, 4, 8):
        if m <= mm:
            return mm
    raise ValueError(m)


@cache_once
def _module(
    hc: int, hs: int, lowrank: int, down_rows: int, up_j: int, max_m: int
) -> Module:
    args = make_cpp_args(hc, hs, lowrank, down_rows, up_j, max_m)
    return load_jit(
        "hc_mix_gfx906",
        *args,
        cuda_files=["gemm/hc_mix_gfx906.cuh"],
        cuda_wrappers=[("hc_mix", f"HcMixGfx906Kernel<{args}>::run")],
    )


def supported(
    x: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor, hc: int, hs: int
) -> bool:
    lowrank = w_down.shape[0] if w_down.dim() == 2 else 0
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.dtype == torch.float16
        and w_down.dtype == torch.float16
        and w_up.dtype == torch.float16
        and x.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
        and x.shape[1] == hc * hs
        and w_down.shape == (lowrank, hc * hs)
        and w_up.shape == (hc * hs, lowrank)
        # one 16 B vector per lane, a weight row per half-wave; whole CTAs
        and lowrank == 256
        and hc % 2 == 0
        and (hc * hs) % 2048 == 0
        and lowrank % DOWN_ROWS == 0
        and hs % (4 * UP_J) == 0
    )


def hc_mix(
    x: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    down_rows: int = DOWN_ROWS,
    up_j: int = UP_J,
) -> torch.Tensor:
    m = x.shape[0]
    lowrank = w_down.shape[0]
    t = torch.empty((m, lowrank), dtype=x.dtype, device=x.device)
    out = torch.empty((m, hs), dtype=x.dtype, device=x.device)
    _module(hc, hs, lowrank, down_rows, up_j, _max_m(m)).hc_mix(x, w_down, w_up, t, out)
    return out


# ---------------------------------------------------------------------------
# Q8_0 weights (the GGUF hc_*_down_inject / hc_*_up tensors, no fp16 copy).
# ---------------------------------------------------------------------------

Q8_DOWN_ROWS = 2
Q8_UP_J = 2
_Q8_BLOCK = 32
_Q8_BLOCK_BYTES = 34


def q8_split(raw: torch.Tensor, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    """First ``rows`` GGUF Q8_0 rows [R, cols / 32 * 34] uint8 -> (int8 values
    [rows, cols], fp16 scales [rows, cols / 32]); the same bytes, reordered."""
    nb = raw.shape[1] // _Q8_BLOCK_BYTES
    blocks = raw[:rows].reshape(rows, nb, _Q8_BLOCK_BYTES)
    q = blocks[:, :, 2:].contiguous().view(torch.int8).reshape(rows, nb * _Q8_BLOCK)
    d = blocks[:, :, :2].contiguous().view(torch.float16).reshape(rows, nb)
    return q, d


def q8_dequant(q: torch.Tensor, d: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """Same values as the GGUF Q8_0 dequantizer: fp32(d) * q rounded once."""
    return (q.float() * d.float().repeat_interleave(_Q8_BLOCK, dim=1)).to(dtype)


@cache_once
def _q8_module(
    hc: int, hs: int, lowrank: int, down_rows: int, up_j: int, max_m: int
) -> Module:
    args = make_cpp_args(hc, hs, lowrank, down_rows, up_j, max_m)
    return load_jit(
        "hc_mix_q8_gfx906",
        *args,
        cuda_files=["gemm/hc_mix_gfx906.cuh"],
        cuda_wrappers=[("hc_mix_q8", f"HcMixQ8Gfx906Kernel<{args}>::run")],
    )


# hc_mix_q8 takes 9-16 rows as two launches of at most MAX_ROWS (rows are
# independent: same result per row; the Q8 weights are only 2 x 2 MB).
Q8_ROWS_MAX = 16


def q8_supported(x: torch.Tensor, hc: int, hs: int, lowrank: int) -> bool:
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= Q8_ROWS_MAX
        and x.dtype == torch.float16
        and x.is_contiguous()
        and x.shape[1] == hc * hs
        and lowrank == 256
        and hc == 4
        and (hc * hs) % 4096 == 0
        and lowrank % Q8_DOWN_ROWS == 0
        and hs % (4 * Q8_UP_J) == 0
    )


def hc_mix_q8(
    x: torch.Tensor,
    down_q: torch.Tensor,
    down_d: torch.Tensor,
    up_q: torch.Tensor,
    up_d: torch.Tensor,
    hc: int,
    hs: int,
    down_rows: int = Q8_DOWN_ROWS,
    up_j: int = Q8_UP_J,
) -> torch.Tensor:
    m = x.shape[0]
    if m > MAX_ROWS:
        h = (m + 1) // 2
        return torch.cat(
            (
                hc_mix_q8(x[:h], down_q, down_d, up_q, up_d, hc, hs, down_rows, up_j),
                hc_mix_q8(x[h:], down_q, down_d, up_q, up_d, hc, hs, down_rows, up_j),
            )
        )
    lowrank = down_q.shape[0]
    t = torch.empty((m, lowrank), dtype=x.dtype, device=x.device)
    out = torch.empty((m, hs), dtype=x.dtype, device=x.device)
    _q8_module(hc, hs, lowrank, down_rows, up_j, _max_m(m)).hc_mix_q8(
        x, down_q, down_d, up_q, up_d, t, out
    )
    return out
