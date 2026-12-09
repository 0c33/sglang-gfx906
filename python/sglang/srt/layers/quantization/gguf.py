# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from: https://github.com/vllm-project/vllm/blob/ab3e80042eac24dd362408e6d63ad98768046359/vllm/model_executor/layers/quantization/gguf.py
from __future__ import annotations

import logging
import warnings
from typing import TYPE_CHECKING, Any, List, Optional

import gguf
import torch
from gguf import GGMLQuantizationType as WeightType
from torch.nn.parameter import Parameter, UninitializedParameter

from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
)
from sglang.srt.hardware_backend.npu.utils import npu_format_cast
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
    moe_align_block_size,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import get_bool_env_var, is_cuda, is_hip, is_musa, is_npu, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_xpu = is_xpu()
_is_musa = is_musa()
_is_npu = is_npu()
_musa_apply_gguf_moe_weights = None

if _is_cuda:
    from sgl_kernel import moe_sum
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.activation.activation import gelu_and_mul, silu_and_mul
    from sglang.kernels.ops.moe.gguf_moe_vec import gguf_moe_a8_vec as ggml_moe_a8_vec
    from sglang.kernels.ops.moe.gguf_moe_weights import apply_gguf_moe_weights
elif _is_musa:
    from sgl_kernel import gelu_and_mul, moe_sum, silu_and_mul
    from sgl_kernel.quantization import (
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    from sglang.kernels.ops.moe.gguf_moe_weights_aot import resolve_gguf_moe_weights

    _musa_apply_gguf_moe_weights = resolve_gguf_moe_weights("musa")
elif _is_npu:
    from gguf import dequantize as gguf_dequantize
elif _is_hip:
    # gfx906 has no CUDA wheel: the sgl_kernel shim supplies torch/Triton
    # fallbacks for the GGUF kernels (dequantize, matmul, MoE gather) plus the
    # activation/reduction ops.  see gfx906/shims/sgl_kernel/.
    from sgl_kernel import gelu_and_mul, moe_sum, silu_and_mul
    from sgl_kernel.quantization import (
        _triton_matmul as _hip_matmul,
        ggml_dequantize,
        ggml_moe_a8,
        ggml_moe_a8_vec,
        ggml_mul_mat_a8,
        ggml_mul_mat_vec_a8,
    )

    try:  # compiled gfx906 GGUF kernels (see gfx906/shims/sgl_kernel)
        from sgl_kernel.quantization import GFX906_GGUF_KERNELS as _gfx906_gguf_kernels
        from sgl_kernel.quantization import (
            ggml_moe_get_block_size as _gfx906_moe_block_size,
        )
    except ImportError:
        _gfx906_gguf_kernels = False
if not _is_hip:
    _gfx906_gguf_kernels = False

logger = logging.getLogger(__name__)


def _ordered_gguf_shard_ids(shard_ids: list) -> list:
    """Return checkpoint shards in the fused layer's logical output order."""
    if len(shard_ids) == 3 and set(shard_ids) == {"q", "k", "v"}:
        return ["q", "k", "v"]
    if all(isinstance(shard_id, int) for shard_id in shard_ids) and set(
        shard_ids
    ) == set(range(len(shard_ids))):
        return sorted(shard_ids)
    return list(shard_ids)


class GGUFConfig(QuantizationConfig):
    """Config class for GGUF."""

    def __init__(self, modules_to_not_convert: list[str] | None = None) -> None:
        super().__init__()
        if _is_hip or not (_is_cuda or _is_musa or _is_npu):
            warnings.warn(
                f"Only CUDA, MUSA and NPU support GGUF quantization currently."
            )
        self.modules_to_not_convert = modules_to_not_convert or []

    def __repr__(self) -> str:
        return "GGUFConfig()"

    def get_scaled_act_names(self) -> List[str]:
        return []

    def get_name(self) -> str:
        return "gguf"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.half, torch.bfloat16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 60 if not _is_musa else 21

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []  # no extra configs.

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> GGUFConfig:
        modules_to_not_convert = cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        return cls(modules_to_not_convert)

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if isinstance(layer, LinearBase):
            if is_layer_skipped_gguf(prefix, self.modules_to_not_convert):
                return UnquantizedLinearMethod()
            if _is_npu:
                return GGUFLinearAscendMethod(self)
            return GGUFLinearMethod(self)
        elif isinstance(layer, VocabParallelEmbedding):
            if _is_npu:
                return GGUFEmbeddingAscendMethod(self)
            return GGUFEmbeddingMethod(self)
        elif isinstance(layer, FusedMoE):
            if _is_npu:
                return GGUFMoEAscendMethod(self)
            return GGUFMoEMethod(self)
        return None


def is_layer_skipped_gguf(prefix: str, modules_to_not_convert: list[str]):
    return any(module_name in prefix for module_name in modules_to_not_convert)


UNQUANTIZED_TYPES = {WeightType.F32, WeightType.F16, WeightType.BF16}
STANDARD_QUANT_TYPES = {
    WeightType.Q4_0,
    WeightType.Q4_1,
    WeightType.Q5_0,
    WeightType.Q5_1,
    WeightType.Q8_0,
    WeightType.Q8_1,
}
KQUANT_TYPES = {
    WeightType.Q2_K,
    WeightType.Q3_K,
    WeightType.Q4_K,
    WeightType.Q5_K,
    WeightType.Q6_K,
}
IMATRIX_QUANT_TYPES = {
    WeightType.IQ1_M,
    WeightType.IQ1_S,
    WeightType.IQ2_XXS,
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
# TODO(Isotr0py): Currently, we don't have MMQ kernel for I-Matrix quantization.
# Consolidate DEQUANT_TYPES, MMVQ_QUANT_TYPES and MMQ_QUANT_TYPES after we add
# MMQ kernel for I-Matrix quantization.
DEQUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMVQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | IMATRIX_QUANT_TYPES
MMQ_QUANT_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES


def ggml_moe_get_block_size(qweight_type: int) -> int:
    if _gfx906_gguf_kernels:
        return _gfx906_moe_block_size(qweight_type)
    # MOE_X in the CUDA/MUSA GGUF MMQ kernels is 4. The released wheel's
    # Tensor-free metadata operator has no catch-all dispatch registration.
    return (
        (8 if _is_hip else 4)
        if qweight_type in MMQ_QUANT_TYPES and qweight_type != WeightType.Q8_1
        else 0
    )


def dequantize_gguf_weight(
    qweight: torch.Tensor, qweight_type: int, dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize a packed GGUF matrix using its inferred logical shape."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
    shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
    return ggml_dequantize(qweight, qweight_type, *shape, dtype)


def fused_mul_mat_gguf(
    x: torch.Tensor, qweight: torch.Tensor, qweight_type: int
) -> torch.Tensor:
    if qweight_type in IMATRIX_QUANT_TYPES:
        mmvq_safe = 8 if qweight.shape[0] > 5120 else 16
    elif qweight.shape[0] > 5120 or (_is_hip and qweight_type in MMQ_QUANT_TYPES):
        # gfx906's MMQ is slow for a few rows (speculative verify: 3 tokens per
        # request), and its MMVQ kernels take up to 16 rows for Q4/Q6_K and 8 for
        # the other types (same caps as ttdxq/gfx906-vllm for this kernel library),
        # at any matrix size.
        if _is_hip and qweight_type in MMQ_QUANT_TYPES:
            mmvq_safe = (
                16
                if qweight_type
                in (WeightType.Q4_0, WeightType.Q4_1, WeightType.Q4_K, WeightType.Q6_K)
                else 8
            )
        else:
            mmvq_safe = 2
    else:
        mmvq_safe = 6
    # HACK: when doing chunked prefill we don't generate output tokens
    # so input to logits generator is empty which causes invalid parameter
    if x.shape[0] == 0:
        return torch.empty(x.shape[0], qweight.shape[0], dtype=x.dtype, device=x.device)
    # there is no need to call any kernel for fp16/bf16
    if qweight_type in UNQUANTIZED_TYPES:
        if qweight.dtype == torch.uint8:
            # gguf-py has no numpy bfloat16: BF16 tensors arrive as raw byte
            # pairs.  Reinterpret them; multiplying the bytes as numbers gives
            # outputs ~1000x too large (Qwen4 PLE key/value, QSA indexer q/k).
            qweight = qweight.contiguous().view(
                torch.bfloat16 if qweight_type == WeightType.BF16 else torch.float16
            )
        if _is_hip:
            from sglang.kernels.ops.gemm.gfx906_gemv import gemv, gemv_supported

            # Decode rows read the weight in its own dtype; no per-call cast copy.
            if gemv_supported(x, qweight):
                return gemv(x, qweight)
        if qweight.dtype != x.dtype:
            qweight = qweight.to(x.dtype)
        if _is_hip:
            # rocBLAS gemm_ex is shape-flaky on gfx906, so route the plain
            # fp16/bf16 matmul through the validated Triton kernel instead.
            return _hip_matmul(x, qweight)
        return x @ qweight.T
    # enable MMVQ in contiguous batching with batch_size=1
    if x.shape[0] <= mmvq_safe and qweight_type in MMVQ_QUANT_TYPES:
        y = ggml_mul_mat_vec_a8(qweight, x, qweight_type, qweight.shape[0])
    # Use MMQ Kernel if it's available (standard + k-quants)
    elif qweight_type in MMQ_QUANT_TYPES:
        y = ggml_mul_mat_a8(qweight, x, qweight_type, qweight.shape[0])
    # If there is no available MMQ kernel, fallback to dequantize
    elif qweight_type in DEQUANT_TYPES:
        weight = dequantize_gguf_weight(qweight, qweight_type, x.dtype)
        y = x @ weight.T
    else:
        # Raise an error if the quantization type is not supported.
        # Might be useful if llama.cpp adds a new quantization type.
        # Wrap to GGMLQuantizationType IntEnum to make sure it's a valid type.
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")
    return y


_gfx906_q8_split = None


def _gfx906_q8_split_enabled() -> bool:
    """gfx906: store Q8_0 linear weights in the split row layout and multiply
    decode / speculative-verify rows with the fp16-activation HIP GEMV
    (``kernels/ops/gemm/q8_0_gfx906.py``). SGLANG_GFX906_Q8_GEMV=0 disables it."""
    global _gfx906_q8_split
    if _gfx906_q8_split is None:
        try:
            _gfx906_q8_split = (
                _is_hip
                and get_bool_env_var("SGLANG_GFX906_Q8_GEMV", "true")
                and "gfx906"
                in torch.cuda.get_device_properties(
                    torch.cuda.current_device()
                ).gcnArchName
            )
        except Exception:
            _gfx906_q8_split = False
    return _gfx906_q8_split


def _maybe_split_q8_0(layer: torch.nn.Module) -> None:
    """Reorder an all-Q8_0 GGUF linear weight in place to split rows (same bytes,
    same shape) and record K on the layer; apply() then uses the HIP GEMV."""
    if not _gfx906_q8_split_enabled():
        return
    qweight = layer.qweight
    if (
        isinstance(qweight, UninitializedParameter)
        or qweight.dtype != torch.uint8
        or qweight.dim() != 2
        or not qweight.is_cuda
    ):
        return
    width = qweight.shape[1]
    shard_id = getattr(qweight, "shard_id", None)
    if shard_id:
        types = {int(layer.qweight_type.shard_weight_type[i]) for i in shard_id}
        widths = {qweight.shard_offset_map[i][2] for i in shard_id}
        if types != {int(WeightType.Q8_0)} or widths != {width}:
            return
    elif int(layer.qweight_type.weight_type) != int(WeightType.Q8_0):
        return
    if width % 34:
        return
    k = width // 34 * 32
    if k % 256:
        return
    from sglang.kernels.ops.gemm import q8_0_gfx906

    qweight.data = q8_0_gfx906.to_split(qweight.data, k)
    layer._gguf_q8_split_k = k


def _q8_split_mul_mat(x: torch.Tensor, w: torch.Tensor, k: int) -> torch.Tensor:
    """x @ W.T for a split-layout Q8_0 weight (see _maybe_split_q8_0)."""
    from sglang.kernels.ops.gemm import q8_0_gfx906

    if x.shape[0] == 0:
        return torch.empty(0, w.shape[0], dtype=x.dtype, device=x.device)
    if x.dim() == 2 and x.shape[0] <= q8_0_gfx906.ROWS_MAX:
        x = x.contiguous()
        if q8_0_gfx906.supported(x, k):
            return q8_0_gfx906.gemv_rows(x, w, k)
    # Prefill: back to the GGUF block layout for the MMQ kernel (one copy per call).
    return fused_mul_mat_gguf(x, q8_0_gfx906.to_gguf(w, k), int(WeightType.Q8_0))


# gfx906 grouped MoE prefill (ttdxq/gfx906-vllm's ggml_moe_a8 with 32/64-token
# tiles): expert types with an MMQ MoE kernel, and the heuristics of its
# _gguf_moe_use_mmq / _gguf_moe_prefill_token_tile.
_HIP_IQ_MOE_MMQ_TYPES = {
    WeightType.IQ2_XS,
    WeightType.IQ2_S,
    WeightType.IQ3_XXS,
    WeightType.IQ3_S,
    WeightType.IQ4_XS,
    WeightType.IQ4_NL,
}
_HIP_MOE_MMQ_TYPES = STANDARD_QUANT_TYPES | KQUANT_TYPES | _HIP_IQ_MOE_MMQ_TYPES
# Below ~56 tokens the vector kernel is faster (IQ3_S/IQ4_XS gate-up + Q4_K down,
# gfx906/tests/tune_moe_mmq_threshold.py); captured graphs always keep it.
_HIP_MOE_MMQ_MIN_TOKENS = 64


def _hip_moe_use_mmq(qweight_type: int, num_tokens: int) -> bool:
    return qweight_type in _HIP_MOE_MMQ_TYPES and num_tokens >= _HIP_MOE_MMQ_MIN_TOKENS


def _hip_moe_token_tile(
    x: torch.Tensor, qweight_type: int, routed: int, experts: int, rows: int
) -> int:
    """Grouped tile (0 = the type's legacy MMQ tile), as gfx906-vllm picks it."""
    if (
        x.dtype != torch.float16
        or qweight_type not in _HIP_MOE_MMQ_TYPES
        or x.shape[1] < 256
        or rows < 256
        or routed < 24 * experts
    ):
        return 0
    if qweight_type in (8, 12):  # Q8_0, Q4_K: the original tile is faster
        return 0
    if qweight_type == WeightType.IQ4_NL and x.shape[1] <= 512 and routed >= 32 * experts:
        return 32
    if qweight_type in (2, 3, 10, 13, 14, 20, 23) and routed < 48 * experts:
        return 0
    if qweight_type in (2, 3, 6, 7):
        return 64
    return 32


def _moe_align_block_size_torch(
    topk_ids: torch.Tensor, block_size: int, num_experts: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """moe_align_block_size in torch ops, without a host sync: token slots
    sorted by expert, each expert padded to whole blocks with the sentinel
    ``topk_ids.numel()``; expert -1 for blocks past the end; negative (inactive)
    ids are dropped."""
    device = topk_ids.device
    flat = topk_ids.reshape(-1).to(torch.int64)
    numel = flat.numel()
    bucket = torch.where(flat < 0, num_experts, flat)
    counts = torch.zeros(num_experts + 1, dtype=torch.int64, device=device)
    counts.scatter_add_(0, bucket, torch.ones_like(bucket))
    padded = (counts[:num_experts] + block_size - 1) // block_size * block_size
    ends = torch.cumsum(padded, 0)
    starts = ends - padded
    max_padded = numel + num_experts * (block_size - 1)
    max_padded = (max_padded + block_size - 1) // block_size * block_size
    # one spare slot past the end takes the dropped (inactive) slots
    sorted_ids = torch.full((max_padded + 1,), numel, dtype=torch.int32, device=device)
    order = torch.argsort(bucket, stable=True)
    sorted_experts = bucket[order]
    first = torch.cumsum(counts, 0) - counts
    rank = torch.arange(numel, device=device) - first[sorted_experts]
    dst = torch.where(
        sorted_experts < num_experts,
        starts[sorted_experts.clamp(max=num_experts - 1)] + rank,
        max_padded,
    )
    sorted_ids.scatter_(0, dst, order.to(torch.int32))
    block_start = torch.arange(max_padded // block_size, device=device) * block_size
    total = ends[-1:]
    expert_ids = torch.searchsorted(ends, block_start, right=True)
    expert_ids = torch.where(block_start < total, expert_ids, -1).to(torch.int32)
    return sorted_ids[:max_padded], expert_ids, total.to(torch.int32)


def _hip_fused_moe_mmq(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
) -> torch.Tensor:
    """gfx906 prefill MoE: grouped MMQ over expert-sorted token blocks, so each
    expert's weights are read once per tile of tokens instead of once per token.
    The activations go in as Q8_1 blocks whose sum is the int8 values' own
    (quantize_q8_1), the arithmetic of the vector kernels."""
    from sglang.kernels.ops.gfx906_ops import moe_weighted_sum, quantize_q8_1

    num_tokens = x.shape[0]
    num_experts = w1.shape[0]
    top_k = topk_ids.shape[1]
    routed = topk_ids.numel()
    alignments = {}

    def mmq(cols, quant_x, weight, weight_type, product_top_k, tokens):
        shape = x.new_empty((0, cols))
        tile = _hip_moe_token_tile(shape, weight_type, routed, num_experts, weight.shape[1])
        block = tile or ggml_moe_get_block_size(weight_type)
        if block not in alignments:
            alignments[block] = _moe_align_block_size_torch(topk_ids, block, num_experts)
        return ggml_moe_a8(
            shape,
            weight,
            *alignments[block],
            weight_type,
            weight.shape[1],
            product_top_k,
            tokens,
            block_size=tile,
            quant_x=quant_x,
        )

    out = mmq(x.shape[1], quantize_q8_1(x), w1, qweight_type, top_k, num_tokens)
    inter = out.shape[1] // 2
    quant = quantize_q8_1(out, silu=True)
    del out
    out = mmq(inter, quant, w2, qweight_type2, 1, routed)
    result = torch.empty_like(x)
    moe_weighted_sum(out, topk_weights, topk_ids, result)
    return result


def fused_moe_gguf(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    qweight_type: int,
    qweight_type2: int,
    activation: str,
) -> torch.Tensor:
    def act(x: torch.Tensor, *, routed: bool = False):
        if activation == "silu":
            activation_fn = silu_and_mul
        elif activation == "gelu":
            activation_fn = gelu_and_mul
        else:
            raise ValueError(f"Unsupported activation: {activation}")
        if routed and _is_musa and not native_musa:
            x.masked_fill_(inactive.reshape(-1, 1), 0.0)
        return activation_fn(x)

    def sum_expert_outputs(out: torch.Tensor):
        if _is_cuda:
            apply_gguf_moe_weights(out, topk_weights, topk_ids)
        elif native_musa:
            _musa_apply_gguf_moe_weights(out, topk_weights, topk_ids)
        elif _is_hip:
            # One kernel: weight, skip inactive slots, and sum the top-k rows.
            from sglang.kernels.ops.gfx906_ops import moe_weighted_sum

            moe_weighted_sum(out, topk_weights, topk_ids, out_hidden_states)
            return
        else:
            out.masked_fill_(inactive.reshape(-1, 1), 0.0)
            valid_weights = topk_weights.masked_fill(inactive, 0.0)
            out.view(*topk_ids.shape, -1).mul_(valid_weights.unsqueeze(-1))
        moe_sum(out.view(*topk_ids.shape, -1), out_hidden_states)

    native_musa = _is_musa and _musa_apply_gguf_moe_weights is not None
    if not _is_cuda and not native_musa and not _is_hip:
        inactive = topk_ids < 0
    out_hidden_states = torch.empty_like(x)
    # unless we decent expert reuse we are better off running moe_vec kernel
    if (
        qweight_type2 in MMQ_QUANT_TYPES
        and qweight_type in MMQ_QUANT_TYPES
        and x.shape[0] > 64
        # gfx906 has no moe_align_block_size; its vector MoE kernel takes any
        # token count (the IQ-typed trunk layers already prefill through it).
        and not _is_hip
    ):
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]
        BLOCK_SIZE = ggml_moe_get_block_size(qweight_type)

        sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
            topk_ids, BLOCK_SIZE, E, pad_expert_ids=_is_cuda
        )
        if _is_musa and not native_musa:
            # Released MMQ kernels inspect a slack block before their bound check.
            block_starts = (
                torch.arange(expert_ids.numel(), device=expert_ids.device) * BLOCK_SIZE
            )
            expert_ids.masked_fill_(block_starts >= num_tokens_post_padded, -1)
        out = ggml_moe_a8(
            x,
            w1,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type,
            N,
            top_k,
            num_tokens,
        )
        out = act(out, routed=True)
        out = ggml_moe_a8(
            out,
            w2,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            qweight_type2,
            w2.shape[1],
            1,
            num_tokens * top_k,
        )
        # TODO(FlamingoPg): maybe we can use moe_sum_reduce here?
        sum_expert_outputs(out)
    elif (
        _is_hip
        and _gfx906_gguf_kernels
        and x.dtype == torch.float16
        and activation == "silu"
        and _hip_moe_use_mmq(qweight_type, x.shape[0])
        and _hip_moe_use_mmq(qweight_type2, x.shape[0])
        and not torch.cuda.is_current_stream_capturing()
        and get_bool_env_var("SGLANG_GFX906_MOE_MMQ_PREFILL", "true")
    ):
        return _hip_fused_moe_mmq(
            x, w1, w2, topk_weights, topk_ids, qweight_type, qweight_type2, activation
        )
    elif qweight_type2 in MMVQ_QUANT_TYPES and qweight_type in MMVQ_QUANT_TYPES:
        num_tokens, _ = x.shape
        E, N, _ = w1.shape
        top_k = topk_ids.shape[1]

        if _is_cuda or native_musa:
            # The vector ABI reads compact int32 IDs. Normal routes keep their
            # storage; exceptional int64 routes canonicalize negative IDs.
            safe_ids = (
                topk_ids.contiguous()
                if topk_ids.dtype == torch.int32
                else topk_ids.clamp_min(-1).to(torch.int32).contiguous()
            )
        else:
            # Older vector kernels form weight addresses before checking -1.
            safe_ids = topk_ids.clamp_min(0)
        out = ggml_moe_a8_vec(x, w1, safe_ids, top_k, qweight_type, N, num_tokens)
        out = act(out, routed=True)

        out = ggml_moe_a8_vec(
            out, w2, safe_ids, 1, qweight_type2, w2.shape[1], num_tokens * top_k
        )
        sum_expert_outputs(out)
    else:
        logger.warning_once(
            "There is no support for fast MoE kernel "
            "for current quantization method. "
            "Falling back to slow implementation. "
        )
        for tok, (w, idx) in enumerate(zip(topk_weights, topk_ids)):
            inp = x[tok].reshape((1,) + x.shape[1:])
            current_hidden_state = None
            for ww, ii in zip(w, idx):
                if ii < 0:
                    continue
                expert_up = w1[ii]

                out = fused_mul_mat_gguf(inp, expert_up, qweight_type)
                out = act(out)

                expert_down = w2[ii]
                current_state = fused_mul_mat_gguf(
                    out, expert_down, qweight_type2
                ).mul_(ww)
                if current_hidden_state is None:
                    current_hidden_state = current_state
                else:
                    current_hidden_state.add_(current_state)
            if current_hidden_state is None:
                out_hidden_states[tok].zero_()
            else:
                out_hidden_states[tok] = current_hidden_state
    return out_hidden_states


def apply_gguf_embedding(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qweight_type: int,
    hidden_size: int,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if qweight_type in UNQUANTIZED_TYPES:
        return torch.embedding(qweight, x)
    elif qweight_type in DEQUANT_TYPES:
        block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
        x_flat = x.flatten()
        assert hidden_size == qweight.shape[1] // type_size * block_size
        quant = torch.index_select(qweight, dim=0, index=x_flat)
        dequant = ggml_dequantize(
            quant, qweight_type, hidden_size, x_flat.shape[0], dtype
        )
        return dequant.view(*x.shape, hidden_size)
    else:
        qweight_type = WeightType(qweight_type)
        raise NotImplementedError(f"Unsupported GGUF quantization type: {qweight_type}")


class GGUFLinearMethod(LinearMethodBase):
    """Linear method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            qweight_type = WeightType(qweight_type)
            raise ValueError(
                f"Unsupported GGUF quantization type {qweight_type} in layer {layer}."
            )
        # For MergedColumnParallelLinear and QKVParallelLinear, we need to
        # materialize the padded weight parameter for CUDA Graph compatibility.
        self._create_padded_weight_param(layer)
        if type(self) is GGUFLinearMethod:
            _maybe_split_q8_0(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        # A single shard (e.g. a fused-in-checkpoint projection loaded as one
        # shard_id=None entry) still needs the padded parameter + offset map so
        # apply() can slice it uniformly; only skip padding when there are no
        # shards at all (whole-weight modules use the non-shard path in apply).
        if len(data_container := qweight.data_container) >= 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1, ValueError(
                f"Data container has mixed dtypes: {dtype}"
            )
            dtype = next(iter(dtype))
            # concat dim0 and pad dim1
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            # Pad the quantized weights to dense tensor, and create a map
            # with the location of each shard in the padded tensor.
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            # (dim0_start, dim0_end, dim1_size)
            shard_offset_map = dict[str, tuple[int, int, int]]()
            ordered_shard_ids = _ordered_gguf_shard_ids(shard_id)
            cursor = 0
            for idx in ordered_shard_ids:
                id_in_container = shard_id_map[idx]
                start = cursor
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
                cursor = end
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            padded_param.shard_id = ordered_shard_ids
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shard_id = layer.qweight.shard_id

        if shard_id:
            # One quantize + matmul per run of storage-adjacent shards with the
            # same quant type and full row width: a row slice of the padded
            # parameter is already contiguous, so no per-call weight copy, and the
            # outputs come back concatenated in shard order.
            qweight = layer.qweight
            groups = _gguf_shard_groups(layer, shard_id)
            width = qweight.shape[1]
            q8_k = getattr(layer, "_gguf_q8_split_k", 0)
            result = []
            for start, end, offset, qweight_type in groups:
                if q8_k:
                    result.append(_q8_split_mul_mat(x, qweight[start:end], q8_k))
                    continue
                w = (
                    qweight[start:end]
                    if offset == width
                    else qweight[start:end, :offset].contiguous()
                )
                result.append(fused_mul_mat_gguf(x, w, qweight_type))
            out = result[0] if len(result) == 1 else torch.cat(result, axis=1)
        else:
            qweight = layer.qweight
            q8_k = getattr(layer, "_gguf_q8_split_k", 0)
            if q8_k:
                out = _q8_split_mul_mat(x, qweight, q8_k)
            else:
                qweight_type = layer.qweight_type.weight_type
                out = fused_mul_mat_gguf(x, qweight, qweight_type)
        if bias is not None:
            out.add_(bias)
        return out


def _gguf_shard_groups(layer, shard_id):
    """[(row_start, row_end, byte_width, qweight_type)] for the layer's shards in
    output order, merging storage-adjacent shards of one type and width."""
    key = tuple(shard_id)
    cached = getattr(layer, "_gguf_shard_groups_cache", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    groups = []
    for idx in _ordered_gguf_shard_ids(shard_id):
        start, end, offset = layer.qweight.shard_offset_map[idx]
        qweight_type = layer.qweight_type.shard_weight_type[idx]
        if (
            groups
            and groups[-1][3] == qweight_type
            and groups[-1][2] == offset
            and groups[-1][1] == start
        ):
            groups[-1] = (groups[-1][0], end, offset, qweight_type)
        else:
            groups.append((start, end, offset, qweight_type))
    layer._gguf_shard_groups_cache = (key, groups)
    return groups


class GGUFMoEMethod(FusedMoEMethodBase):
    """MoE method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        # gate up proj
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        # gate down proj
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )

        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Materialize the packed GGUF expert weights into w13_qweight/w2_qweight.

        The loader fills each expert's quantized shard into ``data_container``
        (see the fused-MoE weight loader).  ``materialize_gguf_weights`` stitches
        those shards into the packed ``w13_qweight`` / ``w2_qweight`` Parameters so
        ``fused_moe_gguf`` can read ``w1.shape`` / ``w1[e]`` during the MoE forward.

        The Ascend method (``GGUFMoEAscendMethod``) additionally dequantizes into
        ``w13_dequant``/``w2_dequant``; the CUDA/HIP path keeps the packed
        quantized weights and dequantizes on the fly inside ``fused_moe_gguf``
        (``ggml_moe_a8_vec`` / ``fused_mul_mat_gguf``), so here we only
        materialize the packed tensors.
        """
        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        topk_weights, topk_ids, _ = topk_output
        output = fused_moe_gguf(
            x=x,
            w1=layer.w13_qweight,
            w2=layer.w2_qweight,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            qweight_type=layer.w13_qweight_type.weight_type,
            qweight_type2=layer.w2_qweight_type.weight_type,
            activation=moe_runner_config.activation,
        )
        return StandardCombineInput(hidden_states=output)


class GGUFEmbeddingMethod(GGUFLinearMethod):
    """Embedding method for GGUF.

    Args:
        quant_config: The GGUF quantization config.
    """

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type
        hidden_size = qweight.tensor_shape[1]

        return apply_gguf_embedding(
            x, qweight, qweight_type, hidden_size, dtype=self.params_dtype
        )


class GGUFUninitializedParameter(UninitializedParameter):
    cls_to_become = Parameter
    data_container: list[torch.Tensor]


# =============================================================================
# NPU-specific implementations for Ascend hardware
# =============================================================================
def ggml_dequantize_ascend(
    qweight: torch.Tensor,
    qweight_type: int,
    rows: int,
    cols: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize GGML quantized weights for NPU.

    Uses gguf library's reference implementation which supports all GGML formats
    and is guaranteed to be correct. The dequantization runs on CPU during model
    loading, then the dequantized weights are transferred to NPU for inference.
    """

    # Move to CPU for dequantization using gguf library
    qweight_cpu = qweight.cpu().numpy()

    # Use gguf library's dequantize (supports all GGML formats)
    dequant_np = gguf_dequantize(qweight_cpu, qweight_type)

    # Convert to torch and move to target device
    result = torch.from_numpy(dequant_np).to(dtype=dtype, device=qweight.device)
    result = result.reshape(rows, cols)

    return result


class GGUFLinearAscendMethod(LinearMethodBase):
    """Linear method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        self.params_dtype = params_dtype
        output_size_per_partition = sum(output_partition_sizes)

        tensor_shape = (output_size_per_partition, input_size_per_partition)
        qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
                "shard_id": [],
                "shard_id_map": {},
            },
        )
        set_weight_attrs(qweight, extra_weight_attrs)
        layer.register_parameter("qweight", qweight)

        qweight_type = Parameter(
            torch.empty(len(output_partition_sizes), dtype=torch.uint8),
            requires_grad=False,
        )
        set_weight_attrs(
            qweight_type,
            {
                "is_gguf_weight_type": True,
                "weight_type": 0,
                "shard_weight_type": {},
                "ignore_warning": True,
            },
        )
        set_weight_attrs(qweight_type, extra_weight_attrs)
        layer.register_parameter("qweight_type", qweight_type)

    def process_weights_after_loading(self, layer: torch.nn.Module):
        qweight_type = layer.qweight_type.weight_type
        if not (qweight_type in UNQUANTIZED_TYPES or qweight_type in DEQUANT_TYPES):
            raise ValueError(
                f"Unsupported GGUF quantization type {WeightType(qweight_type)} in layer."
            )
        self._create_padded_weight_param(layer)
        # Pre-dequantize weights for faster inference
        self._pre_dequantize_weights(layer)

    def _create_padded_weight_param(self, layer: torch.nn.Module):
        """Create padded weight parameter for GGUF MergedLinear layer."""
        qweight = layer.qweight
        shard_id_map = qweight.shard_id_map
        shard_id = qweight.shard_id
        # A single shard (e.g. a fused-in-checkpoint projection loaded as one
        # shard_id=None entry) still needs the padded parameter + offset map so
        # apply() can slice it uniformly; only skip padding when there are no
        # shards at all (whole-weight modules use the non-shard path in apply).
        if len(data_container := qweight.data_container) >= 1:
            dtype = {data.dtype for data in data_container}
            assert len(dtype) == 1
            dtype = next(iter(dtype))
            padded_side = max(x.size(1) for x in data_container)
            concat_side = sum(x.size(0) for x in data_container)
            padded_data = torch.zeros(
                (concat_side, padded_side), dtype=dtype, device=qweight.device
            )
            shard_offset_map = dict[str, tuple[int, int, int]]()
            for idx in shard_id:
                id_in_container = shard_id_map[idx]
                start = sum(x.size(0) for x in data_container[:id_in_container])
                end = start + data_container[id_in_container].size(0)
                size = data_container[id_in_container].size(1)
                padded_data[start:end, :size] = data_container[id_in_container]
                shard_offset_map[idx] = (start, end, size)
            qweight.data_container.clear()
            padded_param = Parameter(padded_data, requires_grad=False)
            set_weight_attrs(padded_param, vars(qweight))
            set_weight_attrs(padded_param, {"shard_offset_map": shard_offset_map})
            layer.register_parameter("qweight", padded_param)

    def _pre_dequantize_weights(self, layer: torch.nn.Module):
        """Pre-dequantize GGML weights to FP16 for faster inference.

        This eliminates runtime dequantization overhead at the cost of more memory.
        """
        qweight = layer.qweight
        qweight_type = layer.qweight_type.weight_type

        if qweight_type in UNQUANTIZED_TYPES and qweight.dtype in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
        ):
            layer.dequantized_weight = qweight
            return

        shard_id = getattr(qweight, "shard_id", None)
        has_shard_offset = hasattr(qweight, "shard_offset_map")

        if shard_id and has_shard_offset:
            # Handle sharded weights (QKV merged)
            shard_id = ["q", "k", "v"] if "q" in shard_id else shard_id
            dequant_shards = []
            for idx in shard_id:
                start, end, offset = qweight.shard_offset_map[idx]
                shard_qtype = layer.qweight_type.shard_weight_type[idx]
                shard_data = qweight[start:end, :offset].contiguous()

                block_size, type_size = gguf.GGML_QUANT_SIZES[shard_qtype]
                shape = (
                    shard_data.shape[0],
                    shard_data.shape[1] // type_size * block_size,
                )
                dequant = ggml_dequantize_ascend(
                    shard_data, shard_qtype, *shape, self.params_dtype
                )
                dequant_shards.append(dequant)

            dequant_weight = torch.cat(dequant_shards, dim=0)
        else:
            # Handle single weight
            block_size, type_size = gguf.GGML_QUANT_SIZES[qweight_type]
            shape = (qweight.shape[0], qweight.shape[1] // type_size * block_size)
            dequant_weight = ggml_dequantize_ascend(
                qweight, qweight_type, *shape, self.params_dtype
            )

        layer.dequantized_weight = dequant_weight

        if hasattr(layer, "qweight"):
            del layer.qweight
        if hasattr(layer, "qweight_type"):
            del layer.qweight_type

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Use pre-dequantized weight (always available after process_weights_after_loading)
        weight = layer.dequantized_weight
        out = x @ weight.T
        if bias is not None:
            out.add_(bias)
        return out


class GGUFMoEAscendMethod(FusedMoEMethodBase):
    """MoE method for GGUF on Ascend NPU."""

    def __init__(self, quant_config: GGUFConfig):
        self.quant_config = quant_config
        self.w13_kernel = NPUUnquantMoEMethod()
        self.w2_kernel = NPUUnquantMoEMethod()

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        tensor_shape = (num_experts, 2 * intermediate_size_per_partition, hidden_size)
        w13_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w13_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w13_qweight, extra_weight_attrs)
        layer.register_parameter("w13_qweight", w13_qweight)

        w13_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w13_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w13_qweight_type, extra_weight_attrs)
        layer.register_parameter("w13_qweight_type", w13_qweight_type)

        tensor_shape = (num_experts, intermediate_size_per_partition, hidden_size)
        w2_qweight = GGUFUninitializedParameter(requires_grad=False)
        set_weight_attrs(
            w2_qweight,
            {
                "input_dim": 1,
                "output_dim": 0,
                "tensor_shape": tensor_shape,
                "is_gguf_weight": True,
                "data_container": [],
            },
        )
        set_weight_attrs(w2_qweight, extra_weight_attrs)
        layer.register_parameter("w2_qweight", w2_qweight)

        w2_qweight_type = Parameter(
            torch.empty(1, dtype=torch.uint8), requires_grad=False
        )
        set_weight_attrs(
            w2_qweight_type,
            {"is_gguf_weight_type": True, "weight_type": 0, "ignore_warning": True},
        )
        set_weight_attrs(w2_qweight_type, extra_weight_attrs)
        layer.register_parameter("w2_qweight_type", w2_qweight_type)

        # Store params_dtype for pre-dequantization
        self.params_dtype = params_dtype

    def process_weights_after_loading(self, layer: torch.nn.Module):
        """Pre-dequantize MoE weights to FP16 for faster inference."""

        if hasattr(layer, "materialize_gguf_weights"):
            layer.materialize_gguf_weights()

        # Check if weights are actually loaded (not still UninitializedParameter/empty)
        w13_qweight = layer.w13_qweight
        w13_qtype = layer.w13_qweight_type.weight_type

        # Pre-dequantize w13 weights (gate+up projections)
        if w13_qtype not in UNQUANTIZED_TYPES:
            num_experts = w13_qweight.shape[0]
            w13_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w13_qtype]

            for e in range(num_experts):
                qweight_cpu = w13_qweight[e].cpu().numpy()
                rows = w13_qweight[e].shape[0]
                cols = w13_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w13_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w13_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w13_dequant_list.append(dequant)

            w13_full = torch.stack(w13_dequant_list, dim=0)
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w13_dequant", npu_format_cast(w13_qweight.data), persistent=False
            )

        # Pre-dequantize w2 weights (down projection)
        w2_qweight = layer.w2_qweight
        w2_qtype = layer.w2_qweight_type.weight_type

        if w2_qtype not in UNQUANTIZED_TYPES:
            num_experts = w2_qweight.shape[0]
            w2_dequant_list = []

            block_size, type_size = gguf.GGML_QUANT_SIZES[w2_qtype]

            for e in range(num_experts):
                qweight_cpu = w2_qweight[e].cpu().numpy()
                rows = w2_qweight[e].shape[0]
                cols = w2_qweight[e].shape[1] // type_size * block_size

                dequant_np = gguf_dequantize(qweight_cpu.flatten(), w2_qtype)
                dequant = (
                    torch.from_numpy(dequant_np)
                    .to(dtype=self.params_dtype, device=w2_qweight.device)
                    .reshape(rows, cols)
                    .contiguous()
                )
                w2_dequant_list.append(dequant)

            w2_full = torch.stack(w2_dequant_list, dim=0)

            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_full), persistent=False
            )
        else:
            layer.register_buffer(
                "w2_dequant", npu_format_cast(w2_qweight.data), persistent=False
            )

        if hasattr(layer, "w2_qweight"):
            del layer.w2_qweight
        if hasattr(layer, "w13_qweight"):
            del layer.w13_qweight

        # GGUF keeps full (non-intermediate-sharded) expert weights, so the
        # Ascend finalize has to all-gather the hidden dim on its own.
        from sglang.srt.hardware_backend.npu.moe import (
            standard_dispatch as ascend_dispatch,
        )

        ascend_dispatch.set_finalize_all_gather(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.w13_kernel = self.w13_kernel
        layer.w2_kernel = self.w2_kernel
        moe_runner_config.layer = layer
        moe_runner_config.use_tp_all_gather_activation = True
        self.moe_runner_config = moe_runner_config
        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        self.runner = MoeRunner(backend, moe_runner_config)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        quant_info = AscendQuantInfo(
            w13_weight=layer.w13_dequant,
            w2_weight=layer.w2_dequant,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
            w13_scale_bias=getattr(layer, "w13_scale_bias", None),
            w2_scale_bias=getattr(layer, "w2_scale_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)


class GGUFEmbeddingAscendMethod(GGUFLinearAscendMethod):
    """Embedding method for GGUF on Ascend NPU."""

    def embedding(self, layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        return torch.embedding(layer.dequantized_weight, x)
