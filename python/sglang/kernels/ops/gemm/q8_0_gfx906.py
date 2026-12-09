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
    return (
        x.is_cuda
        and x.dim() == 2
        and 0 < x.shape[0] <= MAX_ROWS
        and x.dtype == torch.float16
        and x.shape[1] == k
        and x.is_contiguous()
        and k % 256 == 0
    )


def gemv(x: torch.Tensor, w: torch.Tensor, k: int, passes: int = PASSES) -> torch.Tensor:
    """x [M <= 8, K] fp16 @ split-Q8_0 w [N, >= K + K/16].T -> [M, N] fp16."""
    m = x.shape[0]
    y = torch.empty((m, w.shape[0]), dtype=x.dtype, device=x.device)
    _module(k, m, passes).gemv(x, w, y)
    return y
