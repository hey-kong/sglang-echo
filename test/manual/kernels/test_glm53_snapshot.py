"""Offline manifest test using the unmodified Hub config and weight index."""

import json
import os
from pathlib import Path

import pytest
import torch
from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsW4AFP8MoE,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import _GlmW4A8Shards
from transformers import AutoConfig


@pytest.mark.skipif(
    not os.getenv("MODEL_PATH"), reason="set MODEL_PATH to GLM-5.3-W4A8"
)
def test_original_glm53_index():
    directory = Path(os.environ["MODEL_PATH"])
    cfg = AutoConfig.from_pretrained(directory, local_files_only=True)
    assert cfg.architectures == ["GlmMoeDsaForCausalLM"]
    q = CompressedTensorsConfig.from_config(cfg.quantization_config)
    assert q.has_w4a8_fp8_linears and q.weight_block_size == [128, 128]
    assert isinstance(
        q.get_moe_scheme(torch.nn.Module(), "model.layers.3.mlp.experts"),
        CompressedTensorsW4AFP8MoE,
    )
    assert (
        cfg.num_hidden_layers,
        cfg.index_topk,
        cfg.index_head_dim,
        cfg.index_n_heads,
    ) == (78, 2048, 128, 32)
    assert (cfg.indexer_types.count("full"), cfg.indexer_types.count("shared")) == (
        21,
        57,
    )

    # Derive the target model's parameter names from its architecture,
    # independently of the index. No weight or hidden-state allocation.
    plain = torch.empty(0, dtype=torch.bfloat16)
    fp8 = torch.empty(0, dtype=torch.float8_e4m3fn)
    params = dict.fromkeys(
        ("lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"), plain
    )
    for i in range(cfg.num_hidden_layers):
        layer = f"model.layers.{i}."
        attn = layer + "self_attn."
        mlp = layer + "mlp."
        for suffix in (
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.kv_a_layernorm",
            "self_attn.q_a_layernorm",
        ):
            params[layer + suffix + ".weight"] = plain
        projections = [
            attn + part
            for part in ("fused_qkv_a_proj_with_mqa", "q_b_proj", "kv_b_proj", "o_proj")
        ]
        if not dsa_layer_skips_topk(cfg, i):
            for part in ("wk_weights_proj.weight", "k_norm.bias", "k_norm.weight"):
                params[attn + "indexer." + part] = plain
            projections.append(attn + "indexer.wq_b")
        if i >= cfg.first_k_dense_replace:
            params[mlp + "gate.weight"] = plain
            params[mlp + "gate.e_score_correction_bias"] = plain
            for part in ("w13", "w2"):
                for suffix in ("packed", "scale", "shape"):
                    params[mlp + "experts." + part + "_weight_" + suffix] = plain
            mlp += "shared_experts."
        for name in projections + [mlp + "gate_up_proj", mlp + "down_proj"]:
            params[name + ".weight"] = fp8
            params[name + ".weight_scale_inv"] = plain
    manifest = _GlmW4A8Shards(params, cfg.n_routed_experts)
    index = json.loads((directory / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    assert len(index) == 176997
    main = [
        key
        for key in index
        if not key.startswith(f"model.layers.{cfg.num_hidden_layers}.")
    ]
    normalized = [manifest.aliases.get(key, key) for key in main]
    assert len(normalized) == len(set(normalized)) == 174660
    assert manifest.remaining == set(normalized)
