# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NT4 checkpoint, online-MoE, target and MTP integration contracts."""

import math
from pathlib import Path

import pytest
import torch
from torch import nn

from vllm.config import ModelConfig, ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.config.quantization import QuantizationConfigArgs
from vllm.config.speculative import SpeculativeConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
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


def _save_config(
    path: Path,
    config: Nemotron4TextConfig,
    multimodal: bool = False,
    *,
    moe_quantization: str = "nvfp4_per_token",
) -> ModelConfig:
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
        quantization_config=QuantizationConfigArgs(moe=moe_quantization),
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


@pytest.mark.parametrize(
    "backend", ["flashinfer_prims", "flashinfer_trtllm", "flashinfer_cutlass"]
)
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
    block_fp8 = backend == "flashinfer_cutlass"
    mc = _save_config(
        tmp_path,
        config,
        moe_quantization="fp8_per_block" if block_fp8 else "nvfp4_per_token",
    )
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
        expected_dtype = torch.float8_e4m3fn if block_fp8 else torch.uint8
        assert experts.w13_weight.dtype == experts.w2_weight.dtype == expected_dtype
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
        capturer = RoutedExpertsCapturer(32, vc)
        bind_routed_experts_capturer(moe, capturer)
        torch.testing.assert_close(moe(routed, shared), initial, atol=0, rtol=0)
        torch.testing.assert_close(
            capturer.snapshot_routing_data(17)[:, 0].long(), ids.long()
        )
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = moe(routed, shared)
        pointers = {name: value.data_ptr() for name, value in moe.named_parameters()}
        capture_pointer = capturer.device_buffer.data_ptr()
        kernel = experts.quant_method.moe_kernel
        if block_fp8:
            clamp_pointer = kernel.fused_experts.gemm1_clamp_limit.data_ptr()
        for scale in (0.6, 1.3):
            initialize_layerwise_reload(moe)
            updated = {name: value * scale for name, value in checkpoint.items()}
            # Move selection across refits so stale captured routes cannot pass.
            updated["gate.e_score_correction_bias"] = torch.tensor(
                [0.0, 2.0, 3.0, 0.0] if scale < 1 else [3.0, 0.0, 0.0, 2.0],
                device="cuda",
                dtype=torch.float32,
            )
            moe.load_weights(updated.items())
            finalize_layerwise_reload(moe, mc)
            experts.quant_method.finalize_weight_reload(experts)
            if block_fp8:
                assert experts.quant_method.moe_kernel is kernel
                assert (
                    kernel.fused_experts.gemm1_clamp_limit.data_ptr() == clamp_pointer
                )
                assert kernel.fused_experts.w1_scale is experts.w13_weight_scale_inv
                assert kernel.fused_experts.w2_scale is experts.w2_weight_scale_inv
            assert pointers == {
                name: value.data_ptr() for name, value in moe.named_parameters()
            }
            assert capturer.device_buffer.data_ptr() == capture_pointer
            capturer.device_buffer.fill_(-1)
            graph.replay()
            recorded = capturer.snapshot_routing_data(17).clone()
            assert (capturer.device_buffer[17:] == -1).all()
            actual = moe(routed, shared)
            torch.testing.assert_close(captured, actual, atol=0, rtol=0)
            assert not torch.equal(initial, actual)
            logits, _ = moe.gate(routed)
            selection = logits if bias_space == "logit" else logits.sigmoid()
            expected = (
                (selection + updated["gate.e_score_correction_bias"])
                .topk(config.num_experts_per_tok, dim=-1)
                .indices
            )
            torch.testing.assert_close(
                recorded[:, 0].long().sort(-1).values,
                expected.sort(-1).values,
            )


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


@pytest.mark.parametrize(
    "backend", ["flashinfer_prims", "flashinfer_trtllm", "flashinfer_cutlass"]
)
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
    block_fp8 = backend == "flashinfer_cutlass"
    mc = _save_config(
        tmp_path,
        config,
        multimodal=True,
        moe_quantization="fp8_per_block" if block_fp8 else "nvfp4_per_token",
    )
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
            assert block.block.moe.experts.routed_experts.w13_weight.dtype == (
                torch.float8_e4m3fn if block_fp8 else torch.uint8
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
        kernels = [
            block.block.moe.experts.routed_experts.quant_method.moe_kernel
            for block in model.model.layers.values()
        ]
        initialize_layerwise_reload(model)
        model.load_weights((name, value * 0.75) for name, value in checkpoint.items())
        finalize_layerwise_reload(model, mc)
        for block, kernel in zip(model.model.layers.values(), kernels):
            experts = block.block.moe.experts.routed_experts
            experts.quant_method.finalize_weight_reload(experts)
            if block_fp8:
                assert experts.quant_method.moe_kernel is kernel
                assert kernel.fused_experts.w1_scale is experts.w13_weight_scale_inv
                assert kernel.fused_experts.w2_scale is experts.w2_weight_scale_inv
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


@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize(
    "hidden_replay,history_pool",
    [(False, False), (False, True), (True, False), (True, True)],
)
@pytest.mark.parametrize("replay_window", [0, 4])
@torch.inference_mode()
def test_gdp_cached_speculation_matches_accepted_sequence(
    tmp_path,
    dist_init,
    workspace_init,
    capture,
    hidden_replay,
    history_pool,
    replay_window,
    monkeypatch,
):
    """Real GDP conv+recurrence: prefix hit, mixed prefill/decode, rejects and reuse."""
    from tests.kernels.mamba.test_gdp_replayssm import reference
    from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
    from vllm.config import CacheConfig
    from vllm.config.mamba import MambaConfig
    from vllm.model_executor.layers.mamba.mamba_mixer2 import (
        share_replayssm_ring_trackers,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
    from vllm.model_executor.layers.mamba.ops.ssu_dispatch import _ReplaySSMGroupContext
    from vllm.model_executor.models.nemotron4 import Nemotron4GDPMixer
    from vllm.v1.attention.backends.gdp_attn import GDPAttentionMetadataBuilder
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridAttnMetadata

    monkeypatch.setenv("VLLM_GDP_REPLAY_HIDDEN_INPUTS", str(int(hidden_replay)))
    torch.manual_seed(32)
    cfg = _config(
        layer_types=["linear_attention"],
        gdp_head_dim=64,
        gdp_num_householder=3,
        gdp_num_heads=2,
        gdp_num_groups=2,
    )
    mc = _save_config(tmp_path, cfg)
    spec = SpeculativeConfig(
        method="mtp",
        num_speculative_tokens=7,
        target_model_config=mc,
        target_parallel_config=ParallelConfig(),
    )
    vc = VllmConfig(
        model_config=mc,
        speculative_config=spec,
        cache_config=CacheConfig(
            use_replayssm=True,
            replayssm_buffer_len=replay_window,
            block_size=16,
            mamba_block_size=16,
            mamba_cache_mode="align",
            enable_prefix_caching=True,
        ),
        mamba_config=MambaConfig(backend="flashinfer"),
    )
    vc.cache_config.hash_block_size = vc.cache_config.cache_hit_alignment_tokens = 16
    with (
        set_current_vllm_config(vc),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        mixer = Nemotron4GDPMixer(
            cfg, mc, vc.cache_config, vc.quant_config, prefix="model.layers.0.mixer"
        )
        _initialize(mixer)
        cache_spec = mixer.get_kv_cache_spec(vc)
        assert cache_spec.num_speculative_blocks == 0
        assert cache_spec.num_prefill_checkpoint_blocks == 0
        assert cache_spec.prefill_checkpoint_alignment is None
        assert len(cache_spec.replayssm_shapes) == (1 if hidden_replay else 4)
        blocks = 20
        pages = torch.zeros(
            blocks, 1, 1, cache_spec.page_size_bytes + 64, dtype=torch.uint8
        )
        mixer.bind_kv_cache(pages)
        rings = []
        for shape, dtype in zip(
            mixer.get_replayssm_state_shape(), mixer.get_replayssm_state_dtype()
        ):
            size = math.prod(shape)
            ring_slots = 2 if history_pool else blocks
            backing = torch.zeros(ring_slots, size + 32, dtype=dtype)
            rings.append(backing[:, :size].view(ring_slots, *shape))
        mixer.replayssm_cache = tuple(rings)
        share_replayssm_ring_trackers([mixer.prefix], {mixer.prefix: mixer})
        history_indices = None
        if history_pool:
            history_indices = torch.tensor([0, 1], dtype=torch.int32)
            mixer._replayssm_history_slots = torch.full(
                (blocks,), -1, dtype=torch.int32
            )
            mixer._replayssm_history_slots[torch.tensor([3, 10])] = history_indices
        builder = GDPAttentionMetadataBuilder(
            cache_spec, [mixer.prefix], vc, torch.device("cuda")
        )
        table = torch.tensor(
            [[1, 2, 3, 4, 5, 6, 7, 8], [10, 11, 12, 13, 14, 15, 16, 17]],
            dtype=torch.int32,
        )
        group = _ReplaySSMGroupContext.create([mixer], table, "align", 16, 2)
        weight = mixer.conv1d.weight[:, 0].float()

        def tokens(length):
            hidden = torch.randn(length, cfg.hidden_size)
            projected, _ = mixer.in_proj(hidden)
            _, x, b, a = projected.split(
                [
                    mixer.value_dim,
                    mixer.conv_dim,
                    mixer.num_householder * mixer.num_heads,
                    mixer.num_heads,
                ],
                dim=-1,
            )
            return x.clone(), a.clone(), b.clone(), hidden

        histories, gates_a, gates_b, initial_hidden = map(
            list, zip(tokens(35), tokens(7))
        )

        def metadata(lengths, query, prefilling, accepted=None):
            common = create_common_attn_metadata(
                BatchSpec(lengths, query), 16, torch.device("cuda")
            )
            common = common.replace(
                block_table_tensor=table[: len(query)],
                is_prefilling=torch.tensor(prefilling, device="cpu", dtype=torch.bool),
            )
            runner_metadata = MambaHybridAttnMetadata(
                is_prefilling=common.is_prefilling, num_accepted_tokens=accepted
            )
            return builder.build(
                0, common, **runner_metadata.get_extra_attn_kwargs(builder, len(query))
            )

        def run(meta, x, a, b, hidden):
            out = torch.zeros(x.shape[0], mixer.num_heads, mixer.head_dim)
            with set_forward_context({mixer.prefix: meta}, vc):
                mixer._forward(x, b, a, out, hidden)
            return out

        def oracle(x, a, b):
            # Independent causal convolution, followed by the FP32 GDP recurrence.
            convolved = torch.nn.functional.conv1d(
                x.float().T[None],
                weight[:, None],
                padding=mixer.conv_kernel_size - 1,
                groups=mixer.conv_dim,
            )[0, :, : x.shape[0]].T
            convolved = torch.nn.functional.silu(convolved).to(torch.bfloat16)
            v, k, q = mixer._split_heads(convolved, l2norm_qk=False)
            state = torch.zeros(
                mixer.num_heads, mixer.head_dim, mixer.key_head_dim, dtype=torch.float32
            )
            return reference(
                state,
                q,
                k,
                v,
                a,
                b.reshape(-1, mixer.num_householder, mixer.num_heads),
                mixer.A_log,
                mixer.dt_bias,
            )

        # Ordinary GDP's scheduler ends the first chunk at the reusable
        # boundary. The suffix must not change that cached canonical state.
        if history_pool:
            assert history_indices is not None
            assert mixer._replayssm_history_slots is not None
            mixer._replayssm_history_slots[1] = history_indices[0]
        prefill = metadata([16, 7], [16, 7], [True, True])
        result = run(
            prefill,
            torch.cat([histories[0][:16], histories[1]]),
            torch.cat([gates_a[0][:16], gates_a[1]]),
            torch.cat([gates_b[0][:16], gates_b[1]]),
            torch.cat([initial_hidden[0][:16], initial_hidden[1]]),
        )
        refs = [oracle(*values) for values in zip(histories, gates_a, gates_b)]
        torch.testing.assert_close(
            result[:16].float(), refs[0][0][:16], atol=0.002, rtol=0.04
        )
        torch.testing.assert_close(
            result[16:].float(), refs[1][0], atol=0.002, rtol=0.04
        )
        conv = (
            mixer.kv_cache[0]
            if is_conv_state_dim_first()
            else mixer.kv_cache[0].transpose(-1, -2)
        )
        prefix_state = mixer.kv_cache[1][1].clone()
        prefix_conv = conv[1].clone()
        group.migrate_live_slots(
            idx_mapping=None,
            src_cols=torch.tensor([0], dtype=torch.int32),
            dst_cols=torch.tensor([2], dtype=torch.int32),
            initial_state_cols=torch.tensor([0], dtype=torch.int32),
            num_reqs=1,
            request_history_slots=None
            if history_indices is None
            else history_indices[:1],
        )
        suffix = run(
            metadata([35], [19], [True]),
            histories[0][16:],
            gates_a[0][16:],
            gates_b[0][16:],
            initial_hidden[0][16:],
        )
        torch.testing.assert_close(
            suffix.float(), refs[0][0][16:], atol=0.002, rtol=0.04
        )
        torch.testing.assert_close(mixer.kv_cache[1][1], prefix_state, atol=0, rtol=0)
        torch.testing.assert_close(conv[1], prefix_conv, atol=0, rtol=0)
        torch.testing.assert_close(prefix_state, refs[0][1][15], atol=0.008, rtol=0.05)
        torch.testing.assert_close(
            conv[1, :, :3], histories[0][13:16].T, atol=0, rtol=0
        )

        # A new request resumes from the prefix with stale destination rings.
        # The second row continues as chunked prefill while row zero verifies drafts.
        table[0] = torch.tensor([1, 3, 4, 5, 6, 7, 8, 9], dtype=torch.int32)
        mixer._replayssm_ring_start[3] = 5
        mixer._replayssm_prev_num_accepted[3] = 4
        group.migrate_live_slots(
            idx_mapping=None,
            src_cols=torch.tensor([-1, 0], dtype=torch.int32),
            dst_cols=torch.tensor([1, 0], dtype=torch.int32),
            initial_state_cols=torch.tensor([0, 0], dtype=torch.int32),
            num_reqs=2,
            request_history_slots=history_indices,
        )
        group.reset_new_slots(
            idx_mapping=None,
            src_cols=torch.tensor([-1, 0], dtype=torch.int32),
            dst_cols=torch.tensor([1, 0], dtype=torch.int32),
            num_reqs=2,
        )
        histories[0], gates_a[0], gates_b[0] = (
            histories[0][:16],
            gates_a[0][:16],
            gates_b[0][:16],
        )
        previous_accepted = torch.ones(2, dtype=torch.int32)
        live_cols = torch.tensor([1, 0], dtype=torch.int32)
        for step in range(14):
            computed = [h.shape[0] for h in histories]
            queries = [3, 5 if step == 0 else 2]
            new_x, new_a, new_b, new_hidden = map(
                list, zip(*(tokens(n) for n in queries))
            )
            lengths = [c + n for c, n in zip(computed, queries)]
            src_cols = live_cols
            dst_cols = torch.tensor([(n - 1) // 16 for n in lengths], dtype=torch.int32)
            group.migrate_live_slots(
                idx_mapping=None,
                src_cols=src_cols,
                dst_cols=dst_cols,
                initial_state_cols=src_cols,
                num_reqs=2,
                request_history_slots=history_indices,
            )
            meta = metadata(lengths, queries, [False, step == 0], previous_accepted)
            x, a, b = map(torch.cat, (new_x, new_a, new_b))
            before = [t.clone() for t in (*mixer.kv_cache, *rings)]
            result = run(meta, x, a, b, torch.cat(new_hidden))
            if capture and step > 0:
                for tensor, saved in zip((*mixer.kv_cache, *rings), before):
                    tensor.copy_(saved)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = run(meta, x, a, b, torch.cat(new_hidden))
                for tensor, saved in zip((*mixer.kv_cache, *rings), before):
                    tensor.copy_(saved)
                graph.replay()
                torch.testing.assert_close(captured, result, atol=0, rtol=0)
            accepts = [1 + step % 3, queries[1] if step == 0 else 1 + step % 2]
            expected = []
            offset = 0
            for row in range(2):
                full = [
                    torch.cat(pair)
                    for pair in zip(
                        (histories[row], gates_a[row], gates_b[row]),
                        (new_x[row], new_a[row], new_b[row]),
                    )
                ]
                ref, states = oracle(*full)
                torch.testing.assert_close(
                    result[offset : offset + queries[row]].float(),
                    ref[-queries[row] :],
                    atol=0.004,
                    rtol=0.06,
                    msg=lambda message, step=step, row=row: (
                        f"step={step}, row={row}: {message}"
                    ),
                )
                histories[row], gates_a[row], gates_b[row] = [
                    t[: computed[row] + accepts[row]] for t in full
                ]
                expected.append(states[computed[row] + accepts[row] - 1])
                offset += queries[row]
            group.postprocess(
                idx_mapping=None,
                query_metadata=torch.tensor(
                    [0, queries[0], sum(queries)], dtype=torch.int32
                ),
                query_metadata_is_cumulative=True,
                num_computed_tokens=torch.tensor(computed, dtype=torch.int32),
                num_computed_is_post_step=False,
                num_accepted_tokens=torch.tensor(accepts, dtype=torch.int32),
                is_prefilling=torch.tensor([False, step == 0], dtype=torch.bool),
                live_cols=dst_cols,
                num_reqs=2,
            )
            group.materialize()
            live = table.gather(1, dst_cols.long()[:, None]).flatten()
            mixer.materialize_replayssm(
                live,
                torch.tensor([18, 19], dtype=torch.int32),
                mixer._replayssm_ring_start[live],
                mixer._replayssm_prev_num_accepted[live],
            )
            torch.testing.assert_close(
                mixer.kv_cache[1][18:20], torch.stack(expected), atol=0.01, rtol=0.07
            )
            live_cols = dst_cols
            previous_accepted = torch.tensor(
                [accepts[0], 1 if step == 0 else accepts[1]], dtype=torch.int32
            )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "mamba, cache, error",
    [
        ({"backend": "triton"}, {}, "requires --mamba-backend flashinfer"),
        (
            {"backend": "flashinfer", "enable_stochastic_rounding": True},
            {"mamba_ssm_cache_dtype": "float16"},
            "requires deterministic FP32 state",
        ),
        (
            {"backend": "flashinfer"},
            {"mamba_ssm_cache_dtype": "float16"},
            "requires FP32 SSM state",
        ),
    ],
)
def test_gdp_replay_rejects_incompatible_state_contract(tmp_path, mamba, cache, error):
    from vllm.config import CacheConfig
    from vllm.config.mamba import MambaConfig

    mc = _save_config(tmp_path, _config(layer_types=["linear_attention"]))
    with pytest.raises(ValueError, match=error):
        VllmConfig(
            model_config=mc,
            cache_config=CacheConfig(use_replayssm=True, **cache),
            mamba_config=MambaConfig(**mamba),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [False, True])
def test_hidden_replay_copy_contract_without_current_config(monkeypatch, enabled):
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum as Kind

    monkeypatch.setenv("VLLM_GDP_REPLAY_HIDDEN_INPUTS", str(int(enabled)))
    for model in (Nemotron4ForCausalLM, Nemotron4ForConditionalGeneration):
        funcs = model.get_mamba_state_copy_funcs({Kind.GDP, Kind.GDN_ATTN})
        assert len(funcs[Kind.GDP]) == (3 if enabled else 2)
        assert len(funcs[Kind.GDN_ATTN]) == 2


@pytest.mark.cpu_test
@pytest.mark.parametrize("window", [0, 1, 8, 16])
def test_hidden_gdp_replay_small_windows_keep_mtp_rollback(
    tmp_path, monkeypatch, window
):
    from vllm.config import CacheConfig
    from vllm.config.mamba import MambaConfig

    monkeypatch.setenv("VLLM_GDP_REPLAY_HIDDEN_INPUTS", "1")
    mc = _save_config(tmp_path, _config(layer_types=["linear_attention"]))
    vc = VllmConfig(
        model_config=mc,
        speculative_config=SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=7,
            target_model_config=mc,
            target_parallel_config=ParallelConfig(),
        ),
        cache_config=CacheConfig(use_replayssm=True, replayssm_buffer_len=window),
        mamba_config=MambaConfig(backend="flashinfer"),
    )
    assert vc.cache_config.replayssm_buffer_len == window
    # Query width is independent of the checkpoint threshold.
    from types import SimpleNamespace

    from vllm.model_executor.models.nemotron4 import Nemotron4GDPMixer

    mixer = SimpleNamespace(
        use_replayssm=True,
        use_hidden_replayssm=True,
        replayssm_buffer_len=window,
        num_spec=7,
        config=mc.hf_text_config,
    )
    assert Nemotron4GDPMixer.get_replayssm_state_shape(mixer) == (
        (max(window, 8) + 8 + 3, mc.hf_text_config.hidden_size),
    )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    "window,value_dtype",
    [(0, torch.float32), (1, torch.bfloat16), (16, torch.bfloat16)],
)
def test_gdp_replay_correction_history_budget(window, value_dtype):
    from types import SimpleNamespace

    from vllm.model_executor.models.nemotron4 import Nemotron4GDPMixer

    mixer = SimpleNamespace(
        use_replayssm=True,
        use_hidden_replayssm=False,
        replayssm_buffer_len=window,
        num_spec=7,
        num_heads=40,
        num_householder=3,
        key_head_dim=128,
        head_dim=64,
        model_config=SimpleNamespace(dtype=torch.bfloat16),
    )
    shapes = Nemotron4GDPMixer.get_replayssm_state_shape(mixer)
    dtypes = Nemotron4GDPMixer.get_replayssm_state_dtype(mixer)
    assert dtypes == (torch.bfloat16, value_dtype, torch.float32, torch.float32)
    slot_bytes = sum(
        math.prod(shape) * torch.tensor([], dtype=dtype).element_size()
        for shape, dtype in zip(shapes, dtypes, strict=True)
    )
    assert slot_bytes == (window + 8) * (62080 if window == 0 else 46720)


@pytest.mark.cpu_test
@pytest.mark.parametrize("enabled", [False, True])
def test_gdp_replay_history_layout_participates_in_config_hash(
    tmp_path, monkeypatch, enabled
):
    from vllm.config import CacheConfig
    from vllm.config.mamba import MambaConfig

    mc = _save_config(tmp_path, _config(layer_types=["linear_attention"]))
    vc = VllmConfig(
        model_config=mc,
        cache_config=CacheConfig(use_replayssm=enabled),
        mamba_config=MambaConfig(backend="flashinfer"),
    )
    monkeypatch.setenv("VLLM_GDP_REPLAY_HIDDEN_INPUTS", "0")
    projected = vc.compute_hash()
    monkeypatch.setenv("VLLM_GDP_REPLAY_HIDDEN_INPUTS", "1")
    hidden = vc.compute_hash()
    assert (projected != hidden) == enabled


@pytest.mark.cpu_test
@pytest.mark.parametrize("capability", [90, 100, 103])
@pytest.mark.parametrize("replay", [False, True])
def test_gdp_prefill_routes_hopper_and_commits_state(monkeypatch, capability, replay):
    """Hopper avoids cuDNN in both paths, preserving fresh/resumed state slots."""
    import sys
    from types import SimpleNamespace

    from vllm.model_executor.models import nemotron4

    monkeypatch.setattr(
        nemotron4.current_platform, "is_device_capability", lambda cc: cc == capability
    )
    monkeypatch.setattr(nemotron4, "USE_DEFAULT_FLA_NORM", True)
    monkeypatch.setattr(nemotron4, "causal_conv1d_fn", lambda x, *a, **kw: x)
    q = torch.zeros(3, 2, 128)
    k = torch.zeros(3, 3, 2, 128)
    v = torch.zeros(3, 3, 2, 64)
    output = torch.empty_like(v[:, 0])
    state = torch.full((4, 2, 64, 128), 7.0)
    slots = torch.tensor([3, 1])
    has_initial = torch.tensor([True, False])
    cu = torch.tensor([0, 1, 3], dtype=torch.int32)

    def prefill(**kwargs):
        assert kwargs.get("backend", "auto") == ("cake" if capability == 90 else "auto")
        assert kwargs["output_final_state"] is True
        assert kwargs["use_qk_l2norm_in_kernel"] is False
        torch.testing.assert_close(kwargs["cu_seqlens"], cu)
        if replay:
            assert kwargs["cu_seqlens_cpu"] is cu
        torch.testing.assert_close(kwargs["initial_state"][0], state[3])
        assert kwargs["initial_state"][1].count_nonzero() == 0
        return kwargs["output"].fill_(5), kwargs["initial_state"] + 1

    monkeypatch.setitem(
        sys.modules,
        "flashinfer.gdp_prefill",
        SimpleNamespace(chunk_gated_delta_product=prefill),
    )
    mixer = SimpleNamespace(
        use_hidden_replayssm=False,
        kv_cache=(None, state),
        activation="silu",
        num_heads=2,
        num_householder=3,
        A_log=torch.zeros(2),
        dt_bias=torch.zeros(2),
        _split_heads=lambda *a, **kw: (v, k, q),
    )
    metadata = SimpleNamespace(
        num_prefills=2,
        state_indices_tensor_p=slots,
        has_initial_states_p=has_initial,
        query_start_loc_p=cu,
        prefill_cu_cpu=cu,
        non_spec_state_indices_tensor=slots,
        non_spec_query_start_loc=cu,
        has_initial_state=has_initial,
    )
    mixed, b, a = torch.zeros(3, 1), torch.zeros(3, 6), torch.zeros(3, 2)
    if replay:
        nemotron4.Nemotron4GDPMixer._prefill_replayssm(
            mixer, metadata, mixed, b, a, None, None, output
        )
    else:
        result = nemotron4.Nemotron4GDPMixer._non_spec_branch(
            mixer, metadata, mixed, b, a, None, None, state, output
        )
        assert result is output
    torch.testing.assert_close(output, torch.full_like(output, 5))
    # Only the selected slots change, with fresh state reset before the update.
    torch.testing.assert_close(state[:, 0, 0, 0], torch.tensor([7.0, 1.0, 7.0, 8.0]))
