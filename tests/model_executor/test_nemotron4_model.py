# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NT4 checkpoint, online-MoE, target and MTP integration contracts."""

import pytest
import torch
from torch import nn

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.config.speculative import SpeculativeConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.model_loader.reload import (
    finalize_layerwise_reload,
    initialize_layerwise_reload,
    record_metadata_for_reloading,
)
from vllm.model_executor.models.nemotron4 import (
    Nemotron4Attention,
    Nemotron4AttentionLayer,
    Nemotron4ForCausalLM,
    Nemotron4MoE,
    Nemotron4ShortcutMoEAttentionLayer,
)
from vllm.model_executor.models.nemotron4_mtp import Nemotron4MTP
from vllm.model_executor.models.nemotron4_vl import Nemotron4ForConditionalGeneration
from vllm.model_executor.models.registry import ModelRegistry
from vllm.transformers_utils.configs.nemotron4 import (
    Nemotron4Config,
    Nemotron4TextConfig,
)
from vllm.utils.torch_utils import set_default_torch_dtype


def _config(**overrides):
    values = dict(
        architectures=["Nemotron4ForCausalLM"],
        layer_types=["mlp"],
        hidden_size=512,
        vocab_size=128,
        intermediate_size=512,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=128,
        rms_norm_eps=1e-5,
        mlp_hidden_act="relu2",
        activation_clamp_value=0.25,
        gdp_num_heads=4,
        gdp_num_groups=4,
        gdp_head_dim=128,
        gdp_key_head_dim=128,
        gdp_num_householder=2,
        gdp_conv_kernel=4,
        gdp_norm_eps=1e-5,
        n_routed_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=512,
        moe_latent_size=512,
        moe_shared_expert_intermediate_size=512,
        moe_use_norm_before_up_proj=True,
        moe_shortcut_post_norm=False,
        routed_scaling_factor=2.5,
        wide_residual_num_streams=3,
        wide_residual_learned_retention=True,
        wide_residual_retention_max_forget=0.1,
        residual_in_fp32=True,
        num_nextn_predict_layers=2,
        mtp_use_repeated_layer=True,
        tie_word_embeddings=False,
    )
    values.update(overrides)
    return Nemotron4TextConfig(**values)


def _save_config(path, config, multimodal=False):
    if multimodal:
        config = Nemotron4Config(
            architectures=["Nemotron4ForConditionalGeneration"],
            text_config=config,
            vision_config=dict(
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                patch_size=14,
                image_size=28,
            ),
            image_token_id=1,
            spatial_merge_size=2,
            vision_feature_layer=-1,
            projector_hidden_act="gelu",
            multimodal_projector_bias=False,
            projector_norm_eps=1e-5,
        )
    config.save_pretrained(path)
    return ModelConfig(
        str(path),
        dtype="bfloat16",
        max_model_len=128,
        skip_tokenizer_init=True,
        enforce_eager=True,
        quantization="online",
        quantization_config=QuantizationConfigArgs(moe="nvfp4_per_token"),
    )


def _initialize(module):
    for param in module.parameters():
        if param.is_floating_point():
            param.data.uniform_(-0.03, 0.03)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "arch",
    ["Nemotron4ForCausalLM", "Nemotron4ForConditionalGeneration", "Nemotron4MTPModel"],
)
def test_native_model_registry(arch):
    info = ModelRegistry.models[arch].inspect_model_cls()
    assert info.supports_multimodal == (arch == "Nemotron4ForConditionalGeneration")
    assert info.is_hybrid == (arch != "Nemotron4MTPModel")


@pytest.mark.cpu_test
@pytest.mark.parametrize("wrapped", [False, True])
def test_mtp_config_keeps_online_quantization_and_repeated_depth(tmp_path, wrapped):
    model_config = _save_config(tmp_path, _config(), wrapped)
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=3,
        target_model_config=model_config,
        target_parallel_config=ParallelConfig(),
    )
    draft = spec.draft_model_config
    assert draft.hf_config.model_type == "nemotron4_mtp"
    assert draft.hf_config.architectures == ["Nemotron4MTPModel"]
    assert draft.hf_config.num_nextn_predict_layers == 2
    assert not spec.use_multi_module_mtp()
    assert draft.quantization == "online"
    assert draft.quantization_config == model_config.quantization_config
    assert draft.quantization_config is not model_config.quantization_config
    assert model_config.hf_text_config.model_type == "nemotron4_text"


@pytest.mark.cpu_test
@pytest.mark.parametrize("wrapped", [False, True])
def test_target_and_drafter_route_checkpoint_names(wrapped):
    prefix = "model.language_model." if wrapped else "model."
    target = Nemotron4ForCausalLM.hf_to_vllm_mapper
    draft = Nemotron4MTP.hf_to_vllm_mapper
    assert target.map_name(prefix + "mtp.layers.0.enorm.weight") is None
    assert draft.map_name(prefix + "layers.0.mlp.up_proj.weight") is None
    assert (
        draft.map_name(prefix + "mtp.layers.0.enorm.weight")
        == "model.layers.0.enorm.weight"
    )
    assert draft.map_name(prefix + "embed_tokens.weight") == "model.embed_tokens.weight"
    assert draft.map_name("lm_head.weight") == "lm_head.weight"
    assert (
        target.map_name(prefix + "layers.0.self_attn.q_proj.weight")
        == "model.layers.0.self_attn.qkv_proj.weight"
    )


@pytest.mark.cpu_test
def test_shortcut_layers_count_their_attention_and_gdp(tmp_path):
    config = _config(
        layer_types=[
            "mlp",
            "linear_attention",
            "attn",
            "shortcut_moe_attn",
            "shortcut_moe_gdp",
        ]
    )
    model = _save_config(tmp_path, config)
    assert model.get_num_layers_by_block_type(ParallelConfig(), "attention") == 2
    assert model.get_num_layers_by_block_type(ParallelConfig(), "linear_attention") == 2


@pytest.mark.parametrize("backend", ["flashinfer_prims", "flashinfer_trtllm"])
@pytest.mark.parametrize("bias_space", ["score", "logit"])
@pytest.mark.parametrize("expert_layout", ["fused", "per_expert"])
@torch.inference_mode()
def test_online_moe_loads_checkpoint_weights_and_refits(
    tmp_path, dist_init, workspace_init, backend, bias_space, expert_layout
):
    config = _config(
        hidden_size=768,
        moe_router_bias_space=bias_space,
        moe_use_norm_before_up_proj=False,
    )
    mc = _save_config(tmp_path, config)
    vc = VllmConfig(model_config=mc)
    vc.kernel_config.moe_backend = backend
    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
        set_forward_context(None, vc),
    ):
        moe = Nemotron4MoE(
            config, quant_config=vc.quant_config, prefix="model.layers.0.moe"
        )
        _initialize(moe)
        experts = moe.experts.routed_experts
        record_metadata_for_reloading(moe)
        checkpoint = {}
        for name, value in moe.named_parameters():
            name = name.replace(
                "experts.routed_experts.w13_weight", "experts.up_proj"
            ).replace("experts.routed_experts.w2_weight", "experts.down_proj")
            weight = torch.randn(value.shape, dtype=value.dtype) * 0.03
            if expert_layout == "per_expert" and name in (
                "experts.up_proj",
                "experts.down_proj",
            ):
                projection = name.split(".")[1]
                for expert_id, expert_weight in enumerate(weight):
                    checkpoint[f"experts.{expert_id}.{projection}.weight"] = (
                        expert_weight
                    )
            else:
                checkpoint[name] = weight
        loaded = moe.load_weights(checkpoint.items())
        assert "experts.routed_experts.w13_weight" in loaded
        experts.quant_method.process_weights_after_loading(experts)
        assert experts.w13_weight.dtype == experts.w2_weight.dtype == torch.uint8
        routed, shared = (
            torch.randn(17, config.hidden_size),
            torch.randn(17, config.hidden_size),
        )
        logits, _ = moe.gate(routed)
        scores, ids = moe.experts.router.select_experts(routed, logits)
        selection = (
            logits + moe.gate.e_score_correction_bias
            if bias_space == "logit"
            else logits.sigmoid() + moe.gate.e_score_correction_bias
        )
        expected_ids = selection.topk(config.num_experts_per_tok, dim=-1).indices
        assert torch.equal(ids.sort(-1).values.long(), expected_ids.sort(-1).values)
        expected_scores = logits.gather(1, ids.long()).sigmoid()
        expected_scores = (
            expected_scores
            / expected_scores.sum(-1, keepdim=True)
            * config.routed_scaling_factor
        )
        torch.testing.assert_close(scores, expected_scores)
        initial = moe(routed, shared)
        assert torch.isfinite(initial).all()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = moe(routed, shared)
        pointers = {name: value.data_ptr() for name, value in moe.named_parameters()}
        initialize_layerwise_reload(moe)
        updated = {name: value * 0.6 for name, value in checkpoint.items()}
        moe.load_weights(updated.items())
        finalize_layerwise_reload(moe, mc)
        experts.quant_method.finalize_weight_reload(experts)
        assert pointers == {
            name: value.data_ptr() for name, value in moe.named_parameters()
        }
        graph.replay()
        actual = moe(routed, shared)
        torch.testing.assert_close(captured, actual, atol=0, rtol=0)
        assert not torch.equal(initial, actual)


@pytest.mark.parametrize("wrapped", [False, True])
@torch.inference_mode()
def test_target_checkpoint_load_and_multimodal_embeddings(
    tmp_path, dist_init, workspace_init, wrapped
):
    mc = _save_config(tmp_path, _config(), wrapped)
    vc = VllmConfig(model_config=mc)
    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
        set_forward_context(None, vc),
    ):
        cls = Nemotron4ForConditionalGeneration if wrapped else Nemotron4ForCausalLM
        model = cls(vllm_config=vc)
        _initialize(model)
        checkpoint = {}
        for name, value in model.named_parameters():
            source = name
            if wrapped:
                source = source.replace(
                    "language_model.model.", "model.language_model."
                ).replace("language_model.lm_head.", "lm_head.")
                if source.startswith(("vision_tower.", "multi_modal_projector.")):
                    source = "model." + source
            checkpoint[source] = value.detach().clone()
        for value in model.parameters():
            value.zero_()
        loaded = model.load_weights(checkpoint.items())
        assert set(dict(model.named_parameters())) <= loaded
        tokens = torch.tensor([2, 3, 4], dtype=torch.long)
        hidden = model(tokens, torch.arange(3))
        assert hidden.shape == (3, 512) and torch.isfinite(hidden).all()
        assert model.compute_logits(hidden).shape == (3, 128)
        if wrapped:
            images = torch.randn(1, 3, 28, 28)
            embeddings = model.embed_multimodal(pixel_values=images)
            assert len(embeddings) == 1 and embeddings[0].shape == (1, 512)
            merged = model.embed_input_ids(
                tokens, embeddings, is_multimodal=torch.tensor([True, False, False])
            )
            torch.testing.assert_close(merged[0], embeddings[0][0])
            conditioned = model(None, torch.arange(3), inputs_embeds=merged)
            assert not torch.equal(conditioned, hidden)


def _dense_prefill(attention, q, k, v):
    """Dense NoPE oracle for model tests; cache integration is tested separately."""
    heads, kv_heads, dim = (
        attention.num_heads,
        attention.num_kv_heads,
        attention.head_dim,
    )
    q = q.view(-1, heads, dim).transpose(0, 1)
    k = (
        k.view(-1, kv_heads, dim)
        .transpose(0, 1)
        .repeat_interleave(heads // kv_heads, 0)
    )
    v = (
        v.view(-1, kv_heads, dim)
        .transpose(0, 1)
        .repeat_interleave(heads // kv_heads, 0)
    )
    return (
        torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        .transpose(0, 1)
        .reshape(-1, heads * dim)
    )


@pytest.mark.parametrize("backend", ["flashinfer_prims", "flashinfer_trtllm"])
@pytest.mark.parametrize("repeated", [False, True])
@torch.inference_mode()
def test_mtp_loads_own_blocks_and_refits_captured_decode(
    tmp_path, dist_init, workspace_init, monkeypatch, backend, repeated
):
    """Exercise real online experts and QKV loaders with a dense attention oracle."""
    from functools import partial

    from vllm.model_executor.model_loader.utils import process_weights_after_loading

    config = _config(
        mtp_use_repeated_layer=repeated, moe_shortcut_disable_mtp=not repeated
    )
    mc = _save_config(tmp_path, config, multimodal=True)
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=2,
        target_model_config=mc,
        target_parallel_config=ParallelConfig(),
    )
    vc = VllmConfig(model_config=mc, speculative_config=spec)
    vc.kernel_config.moe_backend = backend
    monkeypatch.setattr(Nemotron4AttentionLayer, "impl", Nemotron4Attention)
    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
        set_forward_context(None, vc),
    ):
        model = Nemotron4MTP(vllm_config=vc)
        assert len(model.model.layers) == (1 if repeated else 2)
        _initialize(model)
        record_metadata_for_reloading(model)
        checkpoint = {}
        expected_parameters = {}
        for name, param in model.named_parameters():
            value = torch.randn(param.shape, dtype=param.dtype, device="cuda") * 0.03
            expected_parameters[name] = value
            if name.startswith("model.layers."):
                source = name.replace(
                    "model.layers.", "model.language_model.mtp.layers.", 1
                )
            elif name.startswith("model.embed_tokens."):
                source = name.replace(
                    "model.embed_tokens.", "model.language_model.embed_tokens.", 1
                )
            else:
                source = name
            source = source.replace(
                "experts.routed_experts.w13_weight", "experts.up_proj"
            ).replace("experts.routed_experts.w2_weight", "experts.down_proj")
            if ".qkv_proj.weight" in source:
                attention = model.get_submodule(name.rsplit(".qkv_proj.weight", 1)[0])
                for shard, tensor in zip(
                    ("q", "k", "v"),
                    value.split(
                        [attention.q_size, attention.kv_size, attention.kv_size]
                    ),
                ):
                    checkpoint[source.replace("qkv_proj", shard + "_proj")] = (
                        tensor.clone()
                    )
            else:
                checkpoint[source] = value
        # Target-only weights must be skipped, even when their shapes differ.
        checkpoint["model.language_model.layers.0.mlp.up_proj.weight"] = torch.zeros(
            3, 5
        )
        loaded = model.load_weights(checkpoint.items())
        assert set(expected_parameters) <= loaded
        for name, value in model.named_parameters():
            if name in expected_parameters and ".experts.routed_experts." not in name:
                torch.testing.assert_close(
                    value, expected_parameters[name], atol=0, rtol=0
                )
        process_weights_after_loading(model, mc, torch.device("cuda"))
        for block in model.model.layers.values():
            attention = block.block.self_attn
            monkeypatch.setattr(
                attention.attn, "forward", partial(_dense_prefill, attention)
            )
            assert (
                block.block.moe.experts.routed_experts.w13_weight.dtype == torch.uint8
            )
        tokens = torch.tensor([2, 3, 4], dtype=torch.long)
        hidden = torch.randn(3, 512)
        positions = torch.arange(3)
        first = model(tokens, positions, hidden, spec_step_idx=0)
        second = model(tokens, positions, hidden, spec_step_idx=1)
        cycled = model(tokens, positions, hidden, spec_step_idx=2)
        torch.testing.assert_close(first, cycled, atol=0, rtol=0)
        if repeated:
            torch.testing.assert_close(first, second, atol=0, rtol=0)
        else:
            assert not torch.equal(first, second)
        assert model.compute_logits(first).shape == (3, 128)
        assert model.get_top_tokens(first).shape == (3,)
        assert model.embed_input_ids(tokens).shape == (3, 512)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = model(tokens, positions, hidden, spec_step_idx=0)
        pointers = {name: value.data_ptr() for name, value in model.named_parameters()}
        initialize_layerwise_reload(model)
        model.load_weights((name, value * 0.75) for name, value in checkpoint.items())
        finalize_layerwise_reload(model, mc)
        for block in model.model.layers.values():
            experts = block.block.moe.experts.routed_experts
            experts.quant_method.finalize_weight_reload(experts)
        assert pointers == {
            name: value.data_ptr() for name, value in model.named_parameters()
        }
        graph.replay()
        eager = model(tokens, positions, hidden, spec_step_idx=0)
        torch.testing.assert_close(captured, eager, atol=0, rtol=0)
        assert not torch.equal(first, eager)


@torch.inference_mode()
def test_full_hybrid_model_constructs_and_requires_every_indexer(
    tmp_path, dist_init, workspace_init
):
    from vllm.model_executor.models.nemotron4 import check_sdsa_indexer_loaded

    config = _config(
        head_dim=256,
        layer_types=[
            "linear_attention",
            "mlp",
            "attn",
            "shortcut_moe_attn",
            "shortcut_moe_gdp",
        ],
    )
    mc = _save_config(tmp_path, config, multimodal=True)
    vc = VllmConfig(model_config=mc)
    vc.kernel_config.moe_backend = "flashinfer_prims"
    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        model = Nemotron4ForConditionalGeneration(vllm_config=vc)
        params = dict(model.named_parameters())
        experts = [
            p
            for name, p in params.items()
            if name.endswith(("w13_weight", "w2_weight"))
        ]
        assert experts and all(p.is_meta for p in experts)
        indexer = {name for name in params if ".indexer." in name}
        assert len(indexer) == 4
        check_sdsa_indexer_loaded(model, indexer)
        with pytest.raises(ValueError, match="missing SDSA indexer"):
            check_sdsa_indexer_loaded(model, indexer - {next(iter(indexer))})
        assert model.get_mamba_state_dtype_from_config(vc)[1] == torch.float32
        assert model.get_mamba_state_shape_from_config(vc)[1] == (4, 128, 128)


@torch.inference_mode()
def test_shortcut_routed_input_precedes_mixer_shared_input_follows(
    tmp_path, dist_init, workspace_init, monkeypatch
):
    config = _config()
    mc = _save_config(tmp_path, config)
    vc = VllmConfig(model_config=mc)
    vc.kernel_config.moe_backend = "flashinfer_prims"
    monkeypatch.setattr(Nemotron4AttentionLayer, "impl", Nemotron4Attention)

    class Recorder(nn.Module):
        def forward(self, routed, shared):
            self.routed, self.shared = routed.clone(), shared.clone()
            return torch.zeros_like(shared)

    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        block = Nemotron4ShortcutMoEAttentionLayer(
            config,
            0,
            mc,
            vc.cache_config,
            vc.quant_config,
            vc.parallel_config,
            prefix="model.layers.0",
        )
        _initialize(block)
        recorder = Recorder()
        block.moe = recorder
        monkeypatch.setattr(block, "mix", lambda value: value + 0.2)
        streams = torch.randn(
            7,
            config.hidden_size * config.wide_residual_num_streams,
            dtype=torch.float32,
        )
        expected_routed = block.shortcut_read.read(
            streams, block.shortcut_input_layernorm
        )
        mixer_input = block.mixer_residual_connection.read(
            streams, block.input_layernorm
        )
        updated, expected_shared = block.mixer_residual_connection.write_read(
            streams,
            mixer_input + 0.2,
            block.moe_residual_connection,
            block.pre_moe_layernorm,
        )
        block(streams)
        torch.testing.assert_close(recorder.routed, expected_routed)
        torch.testing.assert_close(recorder.shared, expected_shared)
        assert not torch.equal(recorder.routed, recorder.shared)
