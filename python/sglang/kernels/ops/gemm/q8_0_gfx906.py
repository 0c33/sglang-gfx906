"""Q8_0 GEMV for 1-8 fp16 rows on gfx906, on "split" Q8_0 rows.

A GGUF Q8_0 row is K/32 blocks of [fp16 scale][32 x int8] (34 bytes, only 2-byte
aligned). The split layout holds the same bytes per row as [K x int8][K/32 x fp16]
so a lane reads 16 values with one aligned load. ``to_split`` / ``to_gguf`` convert
in either direction, losslessly; see ``kernels/jit/csrc/gemm/q8_0_gemv_gfx906.cuh``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

MAX_ROWS = 8
# 9-16 rows (speculative verify with 3-5 requests): one launch while the x rows
# still fit in registers, else two launches of at most 8 rows each (the weight is
# read twice; still 4-6x faster than the GGUF-layout copy plus MMQ it replaces).
# Rows are independent, so every path gives the same result per row.
ROWS_MAX = 16
_ONE_LAUNCH_ROWS = 12
_ONE_LAUNCH_MAX_K = 2048
PASSES = 4
_BLOCK = 32
_BLOCK_BYTES = 34


def row_bytes(k: int) -> int:
    return k // _BLOCK * _BLOCK_BYTES


def to_split(w: torch.Tensor, k: int) -> torch.Tensor:
    """[N, >= row_bytes(k)] GGUF Q8_0 rows -> [N, row_bytes(k)] split rows."""
    n = w.shape[0]
    blocks = w[:, : row_bytes(k)].reshape(n, k // _BLOCK, _BLOCK_BYTES)
    return torch.cat(
        (blocks[:, :, 2:].reshape(n, k), blocks[:, :, :2].reshape(n, k // 16)), dim=1
    )


def to_gguf(w: torch.Tensor, k: int) -> torch.Tensor:
    """[N, >= row_bytes(k)] split rows -> [N, row_bytes(k)] GGUF Q8_0 rows."""
    n = w.shape[0]
    qs = w[:, :k].reshape(n, k // _BLOCK, _BLOCK)
    scales = w[:, k : k + k // 16].reshape(n, k // _BLOCK, 2)
    return torch.cat((scales, qs), dim=2).reshape(n, row_bytes(k))


def k_of(w: torch.Tensor) -> int:
    return w.shape[1] // _BLOCK_BYTES * _BLOCK


@cache_once
def _module(k: int, m: int, passes: int) -> Module:
    args = make_cpp_args(k, m, passes)
    return load_jit(
        "q8_0_gemv_gfx906",
        *args,
        cuda_files=["gemm/q8_0_gemv_gfx906.cuh"],
        cuda_wrappers=[("gemv", f"Q8_0GemvGfx906Kernel<{args}>::run")],
    )


def supported(x: torch.Tensor, k: int) -> bool:
    """gemv_rows applies (1 to ROWS_MAX rows); gemv itself takes up to MAX_ROWS."""
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= ROWS_MAX
        and x.dtype == torch.float16
        and x.shape[1] == k
        and x.is_contiguous()
        and k % 256 == 0
    )


def gemv(x: torch.Tensor, w: torch.Tensor, k: int, passes: int = PASSES) -> torch.Tensor:
    """x [M, K] fp16 @ split-Q8_0 w [N, >= K + K/16].T -> [M, N] fp16, one launch
    (M <= MAX_ROWS, or up to _ONE_LAUNCH_ROWS for K <= _ONE_LAUNCH_MAX_K)."""
    m = x.shape[0]
    y = torch.empty((m, w.shape[0]), dtype=x.dtype, device=x.device)
    _module(k, m, passes).gemv(x, w, y)
    return y


def gemv_rows(x: torch.Tensor, w: torch.Tensor, k: int) -> torch.Tensor:
    """gemv for 1 to ROWS_MAX rows (see ROWS_MAX)."""
    m = x.shape[0]
    if m <= MAX_ROWS or (m <= _ONE_LAUNCH_ROWS and k <= _ONE_LAUNCH_MAX_K):
        return gemv(x, w, k)
    h = (m + 1) // 2
    y = torch.empty((m, w.shape[0]), dtype=x.dtype, device=x.device)
    _module(k, h, PASSES).gemv(x[:h], w, y[:h])
    _module(k, m - h, PASSES).gemv(x[h:], w, y[h:])
    return y
