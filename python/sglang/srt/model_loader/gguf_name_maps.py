# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Per-architecture GGUF -> HF tensor name maps.

``GGUFModelLoader`` normally derives this map from ``gguf.get_tensor_name_map``,
which only covers architectures upstream gguf-py knows, and from a meta-device
``AutoModelForCausalLM.from_config`` to enumerate the HF parameter names. Neither
works for an architecture that lives outside transformers, so those are supplied
here instead.

A builder returns the complete ``{gguf_tensor_name: hf_param_name}`` map. Any
GGUF tensor left out of the map is skipped by ``gguf_quant_weights_iterator``,
which is how dummy tensors are dropped.
"""

from typing import Callable, Dict

from transformers import PretrainedConfig

# Sandwich naming: ffn_norm is the pre-FFN norm.
_MUSE_GLIMMER_LAYER_TENSORS = {
    "attn_norm": "input_layernorm",
    "post_attention_norm": "post_attn_norm",
    "ffn_norm": "post_attention_layernorm",
    "post_ffw_norm": "post_ffn_norm",
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_gate": "self_attn.output_gate_proj",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}

_MUSE_GLIMMER_GLOBAL_TENSORS = {
    "token_embd": "model.embed_tokens",
    "output_norm": "model.norm",
    "output": "lm_head",
}

# attn_q_norm/attn_k_norm omitted: Muse Glimmer's QK-norm is non-parametric.


def build_muse_glimmer_name_map(config: PretrainedConfig) -> Dict[str, str]:
    name_map = {
        f"{gguf}.weight": f"{hf}.weight"
        for gguf, hf in _MUSE_GLIMMER_GLOBAL_TENSORS.items()
    }
    for layer in range(config.num_hidden_layers):
        for gguf, hf in _MUSE_GLIMMER_LAYER_TENSORS.items():
            name_map[f"blk.{layer}.{gguf}.weight"] = f"model.layers.{layer}.{hf}.weight"
    return name_map


def _add_qwen4_exp_layer(name_map: Dict[str, str], g: str, h: str, layer_type: str) -> None:
    """GGUF ``blk.N.*`` (prefix ``g``) -> HF ``model.layers.M.*`` (prefix ``h``)."""
    if layer_type == "full_attention":
        name_map[g + "attn_q.weight"] = h + "self_attn.q_proj.weight"
        name_map[g + "attn_k.weight"] = h + "self_attn.k_proj.weight"
        name_map[g + "attn_v.weight"] = h + "self_attn.v_proj.weight"
        name_map[g + "attn_output.weight"] = h + "self_attn.o_proj.weight"
        name_map[g + "attn_q_norm.weight"] = h + "self_attn.q_norm.weight"
        name_map[g + "attn_k_norm.weight"] = h + "self_attn.k_norm.weight"
        name_map[g + "indexer.q_proj.weight"] = h + "indexer.q_proj.weight"
        name_map[g + "indexer.k_proj.weight"] = h + "indexer.k_proj.weight"
        name_map[g + "indexer.q_norm.weight"] = h + "indexer.q_layernorm.weight"
        name_map[g + "indexer.k_norm.weight"] = h + "indexer.k_layernorm.weight"
    else:
        name_map[g + "attn_qkv_gate.weight"] = h + "linear_attn.in_proj_qkvz.weight"
        name_map[g + "ssm_beta_alpha.weight"] = h + "linear_attn.in_proj_ba.weight"
        name_map[g + "ssm_out.weight"] = h + "linear_attn.out_proj.weight"
        name_map[g + "ssm_conv1d.weight"] = h + "linear_attn.conv1d.weight"
        # ssm_a / ssm_dt.bias carry no ".weight" suffix in the checkpoint.
        name_map[g + "ssm_a"] = h + "linear_attn.A_log"
        name_map[g + "ssm_dt.bias"] = h + "linear_attn.dt_bias"
        name_map[g + "ssm_norm.weight"] = h + "linear_attn.norm.weight"
    name_map[g + "ffn_gate_inp.weight"] = h + "mlp.gate.weight"
    name_map[g + "ffn_gate_inp_shexp.weight"] = h + "mlp.shared_expert_gate.weight"
    name_map[g + "ffn_gate_shexp.weight"] = h + "mlp.shared_expert.gate_proj.weight"
    name_map[g + "ffn_up_shexp.weight"] = h + "mlp.shared_expert.up_proj.weight"
    name_map[g + "ffn_down_shexp.weight"] = h + "mlp.shared_expert.down_proj.weight"
    name_map[g + "hc_attn_up.weight"] = (
        h + "attn_hyper_connection.input_mix_weight_up.weight"
    )
    name_map[g + "hc_attn_down_inject.weight"] = (
        h + "attn_hyper_connection.input_mix_weight_down.weight"
    )
    name_map[g + "hc_ffn_up.weight"] = (
        h + "mlp_hyper_connection.input_mix_weight_up.weight"
    )
    name_map[g + "hc_ffn_down_inject.weight"] = (
        h + "mlp_hyper_connection.input_mix_weight_down.weight"
    )
    name_map[g + "hc_attn_norm.weight"] = h + "attn_hyper_connection.hc_norm.weight"
    name_map[g + "hc_ffn_norm.weight"] = h + "mlp_hyper_connection.hc_norm.weight"


def build_qwen4_exp_mtp_name_map(config: PretrainedConfig) -> Dict[str, str]:
    """Name map for the Qwen4-Exp MTP draft (Qwen4ExpForCausalLMMTP) out of the
    target GGUF: its MTP block ``blk.{mtp_gguf_block}`` is a full-attention
    decoder layer plus the ``nextn`` fusion/head tensors.

    The token embedding and LM head are shared from the target at runtime
    (``set_embed_and_head``), so they are not loaded twice. ``eh_proj`` maps to
    a synthetic name that the draft's loader splits into ``fc_embedding`` and
    ``fc_hidden`` (its input columns are ``[embedding | hidden stream]``).
    Reference: gfx906-vllm ``gguf_adapters/qwen4_exp.py`` (Apache-2.0).
    """
    text = getattr(config, "text_config", config)
    src = getattr(text, "mtp_gguf_block", None)
    if src is None:
        raise ValueError("Qwen4-Exp MTP draft config lacks mtp_gguf_block")
    g = f"blk.{int(src)}."
    name_map: Dict[str, str] = {
        g + "nextn.eh_proj.weight": "eh_proj.weight",
        g + "nextn.enorm.weight": "pre_fc_norm_embedding.weight",
        g + "nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
        g + "nextn.hc_head_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
        g + "nextn.hc_head_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
        g + "nextn.hc_head_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
    }
    _add_qwen4_exp_layer(name_map, g, "model.layers.0.", "full_attention")
    return name_map


def build_qwen4_exp_name_map(config: PretrainedConfig) -> Dict[str, str]:
    """Name map for the Qwen4-Exp (qwen4_exp) GGUF checkpoint.

    ``config`` is the top-level ``Qwen4ExpConfig``; the text fields live on
    ``config.text_config`` (or the top level for text-only exports).
    """
    archs = getattr(config, "architectures", None) or []
    if archs and archs[0] == "Qwen4ExpForCausalLMMTP":
        return build_qwen4_exp_mtp_name_map(config)
    text = getattr(config, "text_config", config)
    layer_types = getattr(text, "layer_types", None) or []
    ple_layer_ids = sorted(set(getattr(text, "ple_layer_ids", None) or []))

    # Global (non-layer) tensors.  GGUF tensor names carry a ".weight"
    # suffix (e.g. ``output.weight``), so the map keys must carry it too --
    # the iterator matches ``tensor_name in gguf_to_hf_name_map`` verbatim.
    # Without the suffix these never match and the tensor is silently dropped,
    # leaving lm_head.qweight uninitialized (crash on first forward).
    name_map: Dict[str, str] = {
        "token_embd.weight": "model.embed_tokens.weight",
        "output.weight": "lm_head.weight",
        "output_hc_up.weight": "model.hyper_connection_mixer.input_mix_weight_up.weight",
        "output_hc_down.weight": "model.hyper_connection_mixer.input_mix_weight_down.weight",
        "output_hc_norm.weight": "model.hyper_connection_mixer.hc_norm.weight",
    }

    # ple_layer_ids is 1-based (HF config: [2] for Qwen4-35B-A3B), the decoder
    # layer that owns the PLE is ple_id - 1, and llama.cpp's converter writes
    # that layer's PLE tensors as blk.{ple_id - 1} (qwen4exp.ple.layers = [1]).
    # The table is stored as a single shard; split_ngram_parts>1 would need
    # shard_N naming, but the checkpoint ships one tensor.
    for ple_id in ple_layer_ids:
        layer = ple_id - 1
        name_map["per_layer_token_embd.weight"] = (
            # ".weight" suffix: the GGUF iterator rewrites it to ".qweight" /
            # ".qweight_type", which is what load_qwen4_exp_ple_shard matches.
            # Without it the table was skipped and served as all zeros.
            f"model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        )
        for gguf_suffix, hf_name in (
            ("ple_key", "key_proj"),
            ("ple_value", "value_proj"),
            ("ple_conv1d", "conv1d"),
            ("ple_norm_key", "norm_key"),
            ("ple_norm_query", "norm_query"),
            ("ple_norm_conv", "norm_conv"),
        ):
            name_map[f"blk.{layer}.{gguf_suffix}.weight"] = (
                f"model.layers.{layer}.ple.{hf_name}.weight"
            )

    for layer in range(len(layer_types)):
        _add_qwen4_exp_layer(
            name_map, f"blk.{layer}.", f"model.layers.{layer}.", layer_types[layer]
        )
    # blk.{last}.nextn.* (MTP draft heads) load only into the draft model
    # (build_qwen4_exp_mtp_name_map).

    return name_map


# Keyed by HF ``config.model_type`` (loader.py looks it up with that), which is
# not the GGUF ``general.architecture`` that GGUF_NATIVE_CONFIG_BUILDERS uses:
# llama.cpp spells the arch "muse-glimmer" while the HF config says "muse_glimmer".
GGUF_HF_NAME_MAP_BUILDERS: Dict[str, Callable[[PretrainedConfig], Dict[str, str]]] = {
    "muse_glimmer": build_muse_glimmer_name_map,
    "qwen4_exp": build_qwen4_exp_name_map,
}
