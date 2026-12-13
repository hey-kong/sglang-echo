"""CPU regressions for gpustack/GLM-5.3-W4A8, cb867a35 (no checkpoint shim)."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from sglang.srt.configs.model_config import (
    dsa_layer_skips_topk,
    get_dsa_index_head_dim,
    get_dsa_index_n_heads,
    get_dsa_index_topk,
)
from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.parameter import BlockQuantScaleParameter, ModelWeightParameter
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsW4AFP8MoE,
)
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.managers import hisparse_coordinator as coord
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
    _GlmW4A8Shards,
    _resolve_layer_weight_block_size,
)
from sglang.srt.models.deepseek_common.utils import is_wint4afp8_or_wint4a16_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FP8 = torch.float8_e4m3fn


def quantization():
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "ignore": ["lm_head", r"re:.*\.mlp\.gate$", r"re:.*\.indexer\.weights_proj$"],
        "linear_fp8_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
        "config_groups": {
            "group_0": {
                "targets": [
                    "Linear",
                    r"re:.*\.mlp\.experts\.\d+\.(gate_proj|up_proj|down_proj)$",
                ],
                "format": "pack-quantized",
                "weights": {
                    "num_bits": 4,
                    "type": "int",
                    "symmetric": True,
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "token",
                    "symmetric": True,
                    "dynamic": True,
                },
            },
            "group_1": {
                "targets": [
                    r"re:.*\.mlp\.shared_experts\.gate_up_proj$",
                    r"re:.*\.self_attn\.kv_b_proj$",
                ],
                "format": "float-quantized",
                "weights": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "block",
                    "block_structure": [128, 128],
                    "dynamic": False,
                },
                "input_activations": {
                    "num_bits": 8,
                    "type": "float",
                    "strategy": "group",
                    "group_size": 128,
                    "dynamic": True,
                },
            },
        },
    }


def test_quant_dispatch():
    q = CompressedTensorsConfig.from_config(quantization())
    assert is_wint4afp8_or_wint4a16_config(q)
    assert q.weight_block_size == [128, 128]
    layer = LinearBase.__new__(LinearBase)
    for suffix in ("mlp.shared_experts.gate_up_proj", "self_attn.kv_b_proj"):
        method = q.get_quant_method(layer, "model.layers.3." + suffix)
        assert isinstance(method, Fp8LinearMethod)
        assert _resolve_layer_weight_block_size(
            SimpleNamespace(quant_method=method), q
        ) == [128, 128]
    for suffix in ("mlp.gate", "self_attn.indexer.weights_proj"):
        assert isinstance(
            q.get_quant_method(layer, "model.layers.3." + suffix),
            UnquantizedLinearMethod,
        )
    moe = q.get_moe_scheme(torch.nn.Module(), "model.layers.3.mlp.experts")
    assert isinstance(moe, CompressedTensorsW4AFP8MoE)
    assert (moe.num_bits, moe.packed_factor, moe.group_size) == (4, 8, 128)
    assert moe.input_quant.type == "float" and moe.input_quant.dynamic


def test_group_format_and_fp8_recipe():
    raw = quantization()
    raw["format"] = "mixed-precision"
    q = CompressedTensorsConfig.from_config(raw)
    assert q.has_w4a8_fp8_linears
    assert isinstance(
        q.get_moe_scheme(torch.nn.Module(), "model.layers.3.mlp.experts"),
        CompressedTensorsW4AFP8MoE,
    )
    raw["linear_fp8_config"]["weight_block_size"] = [64, 128]
    with pytest.raises(ValueError, match="linear_fp8_config"):
        CompressedTensorsConfig.from_config(raw)


@pytest.mark.parametrize("invalid", ["format", "group_size", "activation"])
def test_reject_invalid_experts(invalid):
    raw = quantization()
    group = raw["config_groups"]["group_0"]
    if invalid == "format":
        group["format"] = "float-quantized"
    elif invalid == "activation":
        group["input_activations"]["type"] = "int"
    else:
        group["weights"]["group_size"] = 64
    q = CompressedTensorsConfig.from_config(raw)
    with pytest.raises((ValueError, RuntimeError, NotImplementedError)):
        q.get_moe_scheme(torch.nn.Module(), "model.layers.3.mlp.experts")


class Loader(DeepseekV2WeightLoaderMixin):
    def __init__(self, params):
        self.model = SimpleNamespace()
        self.config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            num_hidden_layers=78,
            num_nextn_predict_layers=1,
            n_routed_experts=1,
            q_lora_rank=2048,
        )
        self.num_fused_shared_experts = 0
        self.quant_config = CompressedTensorsConfig.from_config(quantization())
        self.params = params
        self.post_loaded = False

    def named_parameters(self):
        return self.params.items()

    def post_load_weights(self, **kwargs):
        self.post_loaded = True


@pytest.mark.parametrize("scale_first", [True, False])
@pytest.mark.parametrize("rank", range(4))
def test_tp4_merged_and_indexer(scale_first, rank):
    params, inputs = {}, []
    merged = SimpleNamespace(
        tp_group=SimpleNamespace(rank_in_group=rank, world_size=4),
        output_sizes=[512, 512],
        use_presharded_weights=False,
        quant_method=SimpleNamespace(
            quant_config=SimpleNamespace(weight_block_size=[128, 128])
        ),
    )
    loader = partial(MergedColumnParallelLinear.weight_loader_v2, merged)
    for prefix in ("model.layers.0.mlp.", "model.layers.3.mlp.shared_experts."):
        for cls, suffix, shape, dtype in [
            (ModelWeightParameter, "weight", (256, 128), FP8),
            (BlockQuantScaleParameter, "weight_scale_inv", (2, 1), torch.float32),
        ]:
            params[prefix + "gate_up_proj." + suffix] = cls(
                data=torch.empty(shape, dtype=dtype),
                input_dim=1,
                output_dim=0,
                weight_loader=loader,
            )
        for i, proj in enumerate(("gate_proj", "up_proj")):
            scale = torch.arange(1, 5).float().view(4, 1) + 4 * i
            inputs.extend(
                [
                    (prefix + proj + ".weight_scale", scale),
                    (
                        prefix + proj + ".weight",
                        scale.repeat_interleave(128, 0).expand(-1, 128).to(FP8),
                    ),
                ]
            )
    attn = "model.layers.0.self_attn."
    fused = attn + "fused_qkv_a_proj_with_mqa."
    params[fused + "weight"] = torch.empty(192, 128, dtype=FP8)
    params[fused + "weight_scale_inv"] = torch.empty(2, 1)
    for i, proj in enumerate(("q_a_proj", "kv_a_proj_with_mqa")):
        inputs.extend(
            [
                (
                    attn + proj + ".weight",
                    torch.full((128 if i == 0 else 64, 128), i + 1).to(FP8),
                ),
                (
                    attn + proj + (".weight_scale" if i == 0 else ".weight_scale_inv"),
                    torch.tensor([[3.0 + i]]),
                ),
            ]
        )
    wk = attn + "indexer."
    params[wk + "wk_weights_proj.weight"] = torch.empty(160, 128, dtype=torch.bfloat16)
    inputs.extend(
        [
            (wk + "wk.weight", torch.ones(128, 128, dtype=FP8)),
            (wk + "wk.weight_scale", torch.tensor([[2.0]])),
            (
                wk + "weights_proj.weight",
                torch.full((32, 128), 7, dtype=torch.bfloat16),
            ),
        ]
    )
    inputs.sort(key=lambda pair: "scale" in pair[0], reverse=scale_first)
    model = Loader(params)
    model.do_load_weights(inputs)
    assert model.post_loaded
    for name, tensor in params.items():
        if "gate_up_proj" in name:
            assert tensor.float().view(2, -1)[:, 0].tolist() == [rank + 1, rank + 5]
    assert params[fused + "weight_scale_inv"].flatten().tolist() == [3.0, 4.0]
    assert params[fused + "weight"].float()[[0, 128], 0].tolist() == [1.0, 2.0]
    assert params[wk + "wk_weights_proj.weight"][[0, 128], 0].tolist() == [2.0, 7.0]


def test_bad_shards():
    prefix = "model.layers.3.mlp.shared_experts.gate_up_proj."
    params = {
        prefix + "weight": torch.empty(2, 1, dtype=FP8),
        prefix + "weight_scale_inv": torch.empty(2, 1),
    }
    with pytest.raises(ValueError, match="Missing.*gate_proj"):
        Loader(params).do_load_weights([])
    shards = _GlmW4A8Shards(params, 1)
    source = prefix.replace("gate_up_proj", "gate_proj") + "weight_scale"
    assert shards.consume(source, torch.ones(1, 1)) == source + "_inv"
    with pytest.raises(ValueError, match="duplicate"):
        shards.consume(source + "_inv", torch.ones(1, 1))
    for dtype in (torch.bfloat16, torch.int32):
        params[prefix + "weight"] = torch.empty(2, 1, dtype=dtype)
        with pytest.raises(ValueError, match="Unexpected"):
            _GlmW4A8Shards(params, 1).consume(source, torch.ones(1, 1))
    experts = _GlmW4A8Shards(
        {"model.layers.3.mlp.experts.w13_weight_scale": torch.empty(1)}, 1
    )
    key = "model.layers.3.mlp.experts.0.gate_proj.weight_scale"
    assert experts.consume(key, torch.ones(1, 1, dtype=torch.bfloat16)) == key
    with pytest.raises(ValueError, match="Unexpected"):
        experts.consume(key + "_inv", torch.ones(1, 1))


@pytest.mark.parametrize("scale_first", [True, False])
def test_mixed_expert_and_kv_shards(scale_first):
    prefix = "model.layers.3."
    expert = prefix + "mlp.experts."
    routed = expert + "0."
    params = {}
    inputs = []
    calls = []

    def record(param, weight, name, *, shard_id, expert_id):
        calls.append((name, shard_id, expert_id))

    for suffix, value in (
        ("weight_shape", torch.tensor([128, 128], dtype=torch.int32)),
        ("weight_scale", torch.ones(128, 1, dtype=torch.bfloat16)),
        ("weight_packed", torch.zeros(128, 16, dtype=torch.int32)),
    ):
        for part in ("gate_proj", "up_proj", "down_proj"):
            inputs.append((routed + part + "." + suffix, value))
        for target in ("w13_", "w2_"):
            tensor = torch.empty_like(value)
            tensor.weight_loader = record
            params[expert + target + suffix] = tensor
    for part in ("mlp.shared_experts.down_proj.", "self_attn.kv_b_proj."):
        for leaf, value in (
            ("weight", torch.ones((128, 128), dtype=FP8)),
            ("weight_scale", torch.tensor([[42.0]])),
        ):
            inputs.append((prefix + part + leaf, value))
            params[
                prefix + part + leaf + ("_inv" if leaf == "weight_scale" else "")
            ] = torch.empty_like(value)
    inputs.sort(key=lambda pair: "scale" in pair[0], reverse=scale_first)
    model = Loader(params)
    model.do_load_weights(inputs)
    assert (
        len(calls) == len(set(calls)) == 8
    )  # paired gate/up shape has just one destination
    assert (expert + "w13_weight_scale", "w3", 0) in calls
    assert params[prefix + "self_attn.kv_b_proj.weight_scale_inv"].item() == 42
    assert params[prefix + "mlp.shared_experts.down_proj.weight_scale_inv"].item() == 42
    with pytest.raises(ValueError, match="duplicate"):
        model.do_load_weights(inputs + inputs[:1])
    with pytest.raises(ValueError, match="Missing"):
        model.do_load_weights(inputs[1:])
    bad = [
        (name, value.float() if name.endswith("weight_packed") else value)
        for name, value in inputs
    ]
    with pytest.raises(ValueError, match="packed INT32"):
        model.do_load_weights(bad)


@pytest.mark.parametrize("rank", range(4))
def test_int4_tp_shards_and_cutlass_layout(rank):
    q = CompressedTensorsConfig.from_config(quantization())
    scheme = q.get_moe_scheme(torch.nn.Module(), "model.layers.3.mlp.experts")
    layer = torch.nn.Module()
    scheme.create_weights(layer, 1, 512, 128, torch.bfloat16)
    tp = SimpleNamespace(
        moe_tp_size=4,
        moe_tp_rank=rank,
        use_padded_loading=False,
        use_triton_kernels=False,
        use_presharded_weights=False,
        quant_config=q,
        quant_method=scheme,
        moe_runner_config=SimpleNamespace(is_gated=True),
    )
    packed = torch.arange(512 * 64, dtype=torch.int32).reshape(512, 64)
    scales = torch.arange(512 * 4, dtype=torch.float32).reshape(512, 4)
    for source, suffix in [(packed, "packed"), (scales, "scale")]:
        gate = getattr(layer, "w13_weight_" + suffix)[0]
        down = getattr(layer, "w2_weight_" + suffix)[0]
        FusedMoE._load_w13(tp, gate, 0, "w1", source)
        FusedMoE._load_w13(tp, gate, 0, "w3", source + 1)
        FusedMoE._load_w2(tp, down, 1, "w2", source)
        torch.testing.assert_close(gate[:128], source.chunk(4, 0)[rank])
        torch.testing.assert_close(gate[128:], source.chunk(4, 0)[rank] + 1)
        torch.testing.assert_close(down, source.chunk(4, 1)[rank])
    reference = layer.w13_weight_packed.view(torch.uint8) ^ 0x88
    scheme.process_weights_after_loading(layer)
    assert layer.w13_weight_packed.dtype == torch.int8
    assert torch.equal(layer.w13_weight_packed.view(torch.uint8), reference)
    assert layer.w2_weight_scale.dtype == torch.bfloat16
    assert (
        layer.w2_weight_scale.flatten().tolist() == scales[:, rank].bfloat16().tolist()
    )


def test_indexshare_and_auto_pool():
    cfg = SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"],
        num_hidden_layers=78,
        indexer_types=["full", "full"] + ["full", "shared", "shared", "shared"] * 19,
        index_topk=2048,
        index_n_heads=32,
        index_head_dim=128,
        index_topk_freq=1,
    )
    pattern = [dsa_layer_skips_topk(cfg, i) for i in range(78)]
    assert sum(pattern) == 57 and not dsa_layer_skips_topk(cfg, 78)
    assert (
        get_dsa_index_topk(cfg),
        get_dsa_index_n_heads(cfg),
        get_dsa_index_head_dim(cfg),
    ) == (2048, 32, 128)
    with patch.object(coord, "get_parallel", return_value=SimpleNamespace(pp_size=1)):
        assert coord.resolve_shared_index_layers(hf_text_config=cfg) == pattern
    groups, slots = coord._build_prefetch_groups(pattern)
    assert 0 not in groups and 1 not in groups
    assert (
        groups[2] == [3, 4, 5] and groups[6] == [7, 8, 9] and groups[74] == [75, 76, 77]
    )
    assert slots[75:] == [0, 1, 2]
    physical = SimpleNamespace(page_size=64, available_size=lambda: 4 * 2048 + 256 + 63)
    alloc = SimpleNamespace(hisparse_attn_allocator=physical, compress_ratio=1)
    assert coord.resolve_auto_echo_pool_size(alloc, 4, 2048, 6144, 0) == 8192
    with pytest.raises(ValueError, match="prefill slots"):
        coord.resolve_auto_echo_pool_size(alloc, 4, 2048, 6144, 1)


def test_flashmla_pd_stride():
    from sglang.srt.mem_cache import kv_cache_configurator as kv
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost

    hf = SimpleNamespace(architectures=["GlmMoeDsaForCausalLM"], index_topk=2048)
    model = SimpleNamespace(hf_config=hf, kv_lora_rank=512, qk_rope_head_dim=64)
    for role in ("prefill", "decode"):
        kernel = SimpleNamespace(
            dsa_prefill_backend="flashmla_kv", dsa_decode_backend="flashmla_kv"
        )
        with (
            patch.object(
                kv, "get_disagg", return_value=SimpleNamespace(disaggregation_mode=role)
            ),
            patch.object(kv, "get_exec", return_value=SimpleNamespace(kernel=kernel)),
        ):
            dim = kv.calculate_mla_kv_cache_dim(model_config=model, kv_cache_dtype=FP8)
        assert dim == 512 + 4 * 4 + 64 * 2
    buf = torch.zeros((2, 64, 1, dim), dtype=torch.uint8)
    device = SimpleNamespace(kv_buffer=buf, layer_num=2, page_size=64)
    host = SimpleNamespace(
        kv_buffer=buf,
        layer_num=2,
        page_size=64,
        _is_dummy=False,
        layout="layer_first",
        data_refs=list(buf),
        token_stride_size=dim,
    )
    assert (
        MLATokenToKVPool.get_contiguous_buf_infos(device)[2]
        == MLATokenToKVPoolHost.get_contiguous_buf_infos(host)[2]
        == [64 * 656] * 2
    )


@pytest.mark.parametrize("capacity", [8191, 8193, 8128, True])
def test_fixed_size_rejected_before_allocation(capacity):
    from sglang.kernels.ops.kvcache.echo import EchoCache

    c = SimpleNamespace(
        device="cuda",
        is_m3_hisparse=False,
        page_size=64,
        top_k=2048,
        token_to_kv_pool_allocator=SimpleNamespace(hisparse_attn_allocator=None),
    )
    with (
        patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        pytest.raises(ValueError, match="page aligned"),
    ):
        EchoCache(c, capacity, 4, 0.5)


def test_fixed_mla_capacity():
    from sglang.kernels.ops.kvcache.echo import _reserve_echo_pool
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator

    physical = PagedTokenToKVPoolAllocator(
        size=8192 + 4 * 64,
        page_size=64,
        dtype=FP8,
        device="cpu",
        kvcache=None,
        need_sort=False,
    )
    assert _reserve_echo_pool(physical, 8192) == 5 * 64
    assert physical.available_size() == 4 * 64
