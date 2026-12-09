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
