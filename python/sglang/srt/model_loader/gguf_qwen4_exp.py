"""llama.cpp ``qwen4exp`` GGUF -> HF-layout weight transforms for Qwen4-Exp.

llama.cpp's converter rewrites several tensors.  The HF-layout model code
(Qwen3.5 gated delta-net, Gemma-style RMSNorms) needs them back in their
original form, or the model runs but produces garbage:

* ``ssm_a`` stores ``-exp(A_log)``; restore ``A_log = log(-ssm_a)``.
* Zero-centred (Gemma-style, ``x * (1 + w)``) RMSNorm weights are stored as
  ``1 + w``; subtract 1.  Plain-weight norms (``ssm_norm``) are untouched.
* With more value heads than key heads, value heads are tiled across keys
  (order ``(v_per_k, k, d)``); the gated delta-net core and its TP partitions
  expect the grouped order ``(k, v_per_k, d)``.  That affects the V rows of
  the fused qkv(+z) projection, the z rows, beta/alpha rows, the V channels of
  ``conv1d``, ``A_log``, ``dt_bias`` and the input columns of ``out_proj``.

Reference: gfx906-vllm ``model_executor/model_loader/gguf_adapters/qwen4_exp.py``
(Apache-2.0), which serves the same GGUF files correctly.

Names here are SGLang's (see ``gguf_name_maps.build_qwen4_exp_name_map``):
the fused ``attn_qkv_gate`` lands in ``linear_attn.in_proj_qkvz`` and
``ssm_beta_alpha`` in ``linear_attn.in_proj_ba``; both are split later by
the stacked-params mapping, so rows are only reordered here, never split.
"""

from typing import Iterable, Iterator, Tuple

import torch

# Gemma-style norms (GemmaRMSNorm / GroupedGemmaRMSNorm / Qwen4ExpPLEGroupedNorm).
_ONE_CENTERED_NORM_SUFFIXES = (
    ".hc_norm.weight",
    ".self_attn.q_norm.weight",
    ".self_attn.k_norm.weight",
    ".indexer.q_layernorm.weight",
    ".indexer.k_layernorm.weight",
    ".ple.norm_key.weight",
    ".ple.norm_query.weight",
    ".ple.norm_conv.weight",
)

_GGML_F16 = 1


def _restore_value_heads(
    w: torch.Tensor, v_per_k: int, k_heads: int, head_dim: int
) -> torch.Tensor:
    """Rows in tiled (v_per_k, k, d) order -> grouped (k, v_per_k, d) order."""
    return (
        w.unflatten(0, (v_per_k, k_heads, head_dim))
        .transpose(0, 1)
        .flatten(0, 2)
        .contiguous()
    )


def qwen4_exp_gguf_transform(
    weights: Iterable[Tuple[str, torch.Tensor]], text_config
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Wrap a GGUF weight stream; pass anything else through unchanged."""
    it = iter(weights)
    try:
        first = next(it)
    except StopIteration:
        return

    def chained():
        yield first
        yield from it

    if not first[0].endswith(".qweight_type"):
        # Not a GGUF stream (GGUF yields every quant type before any data).
        yield from chained()
        return

    import gguf

    k_heads = int(text_config.linear_num_key_heads)
    v_heads = int(text_config.linear_num_value_heads)
    k_dim = int(text_config.linear_key_head_dim)
    v_dim = int(text_config.linear_value_head_dim)
    v_per_k = v_heads // k_heads
    key_width = k_heads * k_dim
    value_width = v_heads * v_dim
    reorder = v_per_k > 1

    def restore(w: torch.Tensor, head_dim: int) -> torch.Tensor:
        return _restore_value_heads(w, v_per_k, k_heads, head_dim)

    qtypes: dict = {}
    # out_proj whose quant blocks straddle a value head: decoded to F16.
    out_proj_decode: set = set()

    for name, w in chained():
        if name.endswith(".qweight_type"):
            stem = name[: -len(".qweight_type")]
            qtypes[stem] = int(w)
            if reorder and stem.endswith(".linear_attn.out_proj"):
                block, _ = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(int(w))]
                if v_dim % block != 0:
                    out_proj_decode.add(stem)
                    w = torch.tensor(_GGML_F16)
            yield name, w
            continue

        if name.endswith(".linear_attn.A_log"):
            w = w.float()
            if reorder:
                w = restore(w, 1)
            if not bool((w < 0).all()):
                raise ValueError(f"{name}: GGUF ssm_a must be all negative (-exp(A_log))")
            yield name, torch.log(-w)
            continue

        if name.endswith(_ONE_CENTERED_NORM_SUFFIXES):
            yield name, w.float() - 1.0
            continue

        if reorder:
            if name.endswith(".linear_attn.dt_bias"):
                w = restore(w, 1)
            elif name.endswith(
                (".linear_attn.conv1d.weight", ".linear_attn.in_proj_qkvz.qweight",
                 ".linear_attn.in_proj_qkvz.weight")
            ):
                # rows: [q | k | v] (+ [z] for the fused qkvz projection)
                qk = w[: 2 * key_width]
                v = w[2 * key_width : 2 * key_width + value_width]
                z = w[2 * key_width + value_width :]
                parts = [qk, restore(v, v_dim)]
                if z.shape[0]:
                    if z.shape[0] != value_width:
                        raise ValueError(f"{name}: unexpected z rows {tuple(w.shape)}")
                    parts.append(restore(z, v_dim))
                w = torch.cat(parts, dim=0)
            elif name.endswith(
                (".linear_attn.in_proj_ba.qweight", ".linear_attn.in_proj_ba.weight")
            ):
                if w.shape[0] != 2 * v_heads:
                    raise ValueError(f"{name}: expected {2 * v_heads} rows, got {tuple(w.shape)}")
                b, a = w.split([v_heads, v_heads], dim=0)
                w = torch.cat([restore(b, 1), restore(a, 1)], dim=0)
            elif name.endswith(".linear_attn.out_proj.qweight"):
                stem = name[: -len(".qweight")]
                qtype = gguf.GGMLQuantizationType(qtypes[stem])
                rows = w.shape[0]
                if stem in out_proj_decode:
                    deq = torch.from_numpy(gguf.dequantize(w.numpy(), qtype))
                    w = restore(deq.T, v_dim).T.contiguous().to(torch.float16)
                elif qtype in (gguf.GGMLQuantizationType.F16,
                               gguf.GGMLQuantizationType.BF16):
                    elem = w.view(rows, v_heads * v_dim, -1)  # raw 2-byte elements
                    w = restore(elem.transpose(0, 1), v_dim).transpose(0, 1)
                    w = w.reshape(rows, -1).contiguous()
                else:
                    block, type_size = gguf.GGML_QUANT_SIZES[qtype]
                    head_bytes = v_dim // block * type_size
                    w = (
                        w.view(rows, v_per_k, k_heads, head_bytes)
                        .transpose(1, 2)
                        .reshape(rows, -1)
                        .contiguous()
                    )
            elif name.endswith(".linear_attn.out_proj.weight"):
                w = restore(w.T, v_dim).T.contiguous()
        yield name, w
