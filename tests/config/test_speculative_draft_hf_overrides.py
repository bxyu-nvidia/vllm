# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for draft config overrides used by SpeculativeConfig.

Callable ``hf_overrides`` on the target model config (e.g. the
``dummy_hf_overrides`` shrink used by ``tests/models/test_initialization.py``)
must also be applied when building the draft ``ModelConfig``. Otherwise a
draft belonging to a large target model is instantiated at full size even
when the target itself is shrunk — which is what kept spec-decode archs like
``EagleMistralLarge3ForCausalLM`` stuck at ``is_available_online=False``
("TODO: revert once figuring out OOM in CI").
"""

import copy
import functools
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from transformers import Glm5NextConfig, PreTrainedConfig

from vllm.config.load import LoadConfig
from vllm.config.parallel import ParallelConfig
from vllm.config.quantization import QuantizationConfigArgs
from vllm.config.speculative import SpeculativeConfig
from vllm.model_executor.layers.quantization.online.base import OnlineQuantizationConfig
from vllm.model_executor.model_loader.weight_utils import get_quant_config


def _make_hf_config(**kwargs) -> PreTrainedConfig:
    defaults = dict(
        architectures=["LlamaForCausalLM"],
        model_type="llama",
        num_hidden_layers=64,
    )
    defaults.update(kwargs)
    return PreTrainedConfig(**defaults)


@pytest.mark.cpu_test
def test_dict_overrides_are_not_forwarded_to_draft():
    """Dict overrides are target-specific key patches; the draft must get
    only the architecture-mapping override."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(
        {"max_position_embeddings": 1234}
    )
    assert composed is SpeculativeConfig.hf_config_override


@pytest.mark.cpu_test
def test_none_overrides_fall_back_to_arch_mapping():
    composed = SpeculativeConfig.compose_draft_hf_overrides(None)
    assert composed is SpeculativeConfig.hf_config_override


def _make_speculative_config(
    hf_kwargs: dict, architecture: str, **speculative_kwargs
) -> SpeculativeConfig:
    hf_config = SpeculativeConfig.hf_config_override(_make_hf_config(**hf_kwargs))
    draft = MagicMock(
        hf_config=hf_config, architectures=hf_config.architectures, max_model_len=128
    )
    draft.registry.inspect_model_cls.return_value = (None, architecture)
    target = MagicMock(max_model_len=128, quantization=None, hf_overrides={})
    target.hf_config.model_type = hf_kwargs["model_type"]

    with patch("vllm.config.speculative.ModelConfig", return_value=draft):
        return SpeculativeConfig(
            model="draft",
            **speculative_kwargs,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("hf_kwargs", "n_predict", "architecture"),
    [
        (
            dict(
                model_type="deepseek_v4",
                num_nextn_predict_layers=3,
                dspark_block_size=5,
            ),
            3,
            "DSparkDraftModel",
        ),
        (
            dict(
                model_type="deepseek_v41",
                num_nextn_predict_layers=3,
                dspark_block_size=5,
            ),
            3,
            "DSparkV41DraftModel",
        ),
        (
            dict(
                model_type="gemma4_text",
                architectures=["Gemma4DSparkModel"],
                block_size=5,
            ),
            None,
            "Gemma4DSparkModel",
        ),
    ],
)
@pytest.mark.parametrize("speculative_kwargs", [{"num_speculative_tokens": 5}, {}])
def test_dspark_width_is_independent_of_mtp_stages(
    hf_kwargs, n_predict, architecture, speculative_kwargs
):
    config = _make_speculative_config(
        hf_kwargs, architecture, method="dspark", **speculative_kwargs
    )

    assert config.num_speculative_tokens == 5
    assert getattr(config.draft_model_config.hf_config, "n_predict", None) == n_predict
    assert config.draft_model_config.hf_config.architectures == [architecture]


@pytest.mark.cpu_test
def test_mtp_stages_are_independent_of_dspark_width():
    hf_kwargs = dict(
        model_type="deepseek_v4", num_nextn_predict_layers=3, dspark_block_size=5
    )
    config = _make_speculative_config(
        hf_kwargs, "DeepSeekV4MTPModel", method="mtp", num_speculative_tokens=6
    )

    assert config.num_speculative_tokens == 6
    assert config.draft_model_config.hf_config.n_predict == 3
    assert config.draft_model_config.hf_config.architectures == ["DeepSeekV4MTPModel"]

    with pytest.raises(ValueError, match="must be divisible by n_predict=3"):
        _make_speculative_config(
            hf_kwargs, "DeepSeekV4MTPModel", method="mtp", num_speculative_tokens=5
        )


@pytest.mark.cpu_test
def test_callable_overrides_reach_the_draft_config():
    """A callable override (config-to-config transform) composes with the
    architecture-mapping override and is applied to the draft config."""

    def shrink(hf_config: PreTrainedConfig) -> PreTrainedConfig:
        hf_config.num_hidden_layers = 1
        return hf_config

    composed = SpeculativeConfig.compose_draft_hf_overrides(shrink)
    assert composed is not SpeculativeConfig.hf_config_override

    out = composed(_make_hf_config())
    # The shrink transform must have been applied to the draft config.
    assert out.num_hidden_layers == 1


@pytest.mark.cpu_test
def test_arch_mapping_applies_before_callable_override():
    """The static arch-mapping override runs first, so the user callable
    observes (and may adjust) the post-mapping config."""
    seen_architectures: list[str] = []

    def record(hf_config: PreTrainedConfig) -> PreTrainedConfig:
        seen_architectures.append(hf_config.architectures[0])
        return hf_config

    composed = SpeculativeConfig.compose_draft_hf_overrides(record)

    # MiMo is one of the arch-mapped model types: hf_config_override
    # rewrites architectures to ["MiMoMTPModel"].
    mimo = _make_hf_config(
        architectures=["MiMoForCausalLM"],
        model_type="mimo",
        num_nextn_predict_layers=1,
    )
    composed(mimo)
    assert seen_architectures == ["MiMoMTPModel"]


@pytest.mark.cpu_test
def test_inkling_override_exposes_all_mtp_depths():
    text_config = _make_hf_config(
        architectures=["InklingForCausalLM"],
        model_type="inkling_model",
        local_layer_ids=[1, 3],
    )
    config = _make_hf_config(
        architectures=["InklingForConditionalGeneration"],
        model_type="inkling_mm_model",
        text_config=text_config,
        mtp_config={
            "num_nextn_predict_layers": 8,
            "local_layer_ids": [0, 2, 4],
        },
    )

    out = SpeculativeConfig.hf_config_override(config)

    assert out is text_config
    assert out.model_type == "inkling_mtp"
    assert out.architectures == ["InklingMTPModel"]
    # Multi-module MTP: every checkpoint depth is exposed (module i drafts
    # speculative token i), no longer clamped to the first depth.
    assert out.n_predict == 8
    assert out.num_nextn_predict_layers == 8
    assert out.chain_hidden_post_norm is False
    assert out.local_layer_ids == [0, 2, 4]


def _module_level_shrink(hf_config: PreTrainedConfig) -> PreTrainedConfig:
    hf_config.num_hidden_layers = 1
    return hf_config


@pytest.mark.cpu_test
def test_composed_override_is_picklable():
    """The draft ``ModelConfig`` is sent to spawned engine-core processes, so
    the composed override must be picklable. A nested local closure is not
    (it raised ``Can't get local object`` on DFlashDraftModel); a
    ``functools.partial`` over a module-referenceable static method is.
    Guard against regressing to a closure."""
    composed = SpeculativeConfig.compose_draft_hf_overrides(_module_level_shrink)

    assert isinstance(composed, functools.partial)
    assert composed.func is SpeculativeConfig._apply_composed_hf_override

    out = composed(_make_hf_config())
    assert out.num_hidden_layers == 1


def _make_mtp_speculative_config(
    override: bool | None,
    checkpoint_value: bool,
) -> SpeculativeConfig:
    draft_hf_config = _make_hf_config(
        architectures=["Qwen4ExpMTP"],
        model_type="qwen4_exp_mtp",
        n_predict=1,
        index_share_for_mtp_iteration=checkpoint_value,
    )
    draft_model_config = MagicMock(
        model="draft",
        hf_config=draft_hf_config,
        architectures=draft_hf_config.architectures,
        max_model_len=128,
    )
    target_model_config = MagicMock(
        model="target",
        max_model_len=128,
        quantization=None,
        hf_overrides={},
    )

    with patch("vllm.config.speculative.ModelConfig", return_value=draft_model_config):
        return SpeculativeConfig(
            model="draft",
            method="mtp",
            num_speculative_tokens=1,
            index_share_for_mtp_iteration=override,
            target_model_config=target_model_config,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("override", "checkpoint_value", "expected"),
    [(None, True, True), (False, True, False), (True, False, True)],
)
def test_mtp_index_share_override(
    override: bool | None, checkpoint_value: bool, expected: bool
):
    speculative_config = _make_mtp_speculative_config(override, checkpoint_value)
    assert (
        speculative_config.draft_model_config.hf_config.index_share_for_mtp_iteration
        is expected
    )


@pytest.mark.cpu_test
def test_glm5_next_mtp_override_promotes_index_share():
    """The flag lives on text_config, but the MTP proposers read the draft config."""
    config = Glm5NextConfig(
        architectures=["Glm5NextForConditionalGeneration"],
        text_config={
            "num_nextn_predict_layers": 1,
            "index_share_for_mtp_iteration": True,
        },
    )

    draft_config = SpeculativeConfig.hf_config_override(config)

    assert draft_config.architectures == ["Glm5NextMTPModel"]
    assert draft_config.n_predict == 1
    assert draft_config.index_share_for_mtp_iteration is True


@pytest.mark.cpu_test
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("checkpoint_depth", [2, 3])
@pytest.mark.parametrize("draft_length", [1, 2, 3, 5, 6])
def test_nemotron4_repeated_mtp_accepts_arbitrary_draft_lengths(
    repeated, checkpoint_depth, draft_length
):
    """A shared MTP layer can draft arbitrary K without changing checkpoint depths."""
    hf_config = SpeculativeConfig.hf_config_override(
        _make_hf_config(
            model_type="nemotron4_text",
            num_nextn_predict_layers=checkpoint_depth,
            mtp_use_repeated_layer=repeated,
        )
    )
    draft = MagicMock(
        model="draft",
        hf_config=hf_config,
        architectures=hf_config.architectures,
        max_model_len=128,
    )
    target = MagicMock(
        model="target", max_model_len=128, quantization=None, hf_overrides={}
    )
    target.using_transformers_backend.return_value = False
    error = (
        draft_length > checkpoint_depth
        and draft_length % checkpoint_depth != 0
        and not repeated
    )
    expectation = (
        pytest.raises(ValueError, match="divisible") if error else nullcontext()
    )
    with patch("vllm.config.speculative.ModelConfig", return_value=draft), expectation:
        config = SpeculativeConfig(
            model="draft",
            method="mtp",
            num_speculative_tokens=draft_length,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        )
        assert config.num_speculative_tokens == draft_length
        assert config.draft_model_config.hf_config.n_predict == checkpoint_depth
        assert config.use_multi_module_mtp() == (not repeated and draft_length > 1)


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("model_type", "multimodal_architecture"),
    [
        ("nemotron_h", "NemotronH_Super_Omni_Reasoning_V3"),
        ("nemotron_h_puzzle", "NemotronH_Omni_Reasoning_V3"),
        ("nemotron4_text", "Nemotron4ForConditionalGeneration"),
    ],
)
@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("draft_quantization", [None, "fp8_per_tensor"])
def test_nemotron_mtp_inherits_experts_only_online_quantization(
    tmp_path: Path,
    model_type: str,
    multimodal_architecture: str,
    wrapped: bool,
    draft_quantization: str | None,
) -> None:
    """MTP must load with the target's online MoE recipe unless overridden."""
    text_config = _make_hf_config(model_type=model_type, num_nextn_predict_layers=1)
    hf_config = (
        _make_hf_config(
            architectures=[multimodal_architecture], text_config=text_config
        )
        if wrapped
        else text_config
    )
    target = MagicMock(
        model=str(tmp_path),
        model_weights=None,
        max_model_len=128,
        hf_config=hf_config,
        hf_text_config=text_config,
        hf_overrides={},
        quantization="online",
        quantization_config=QuantizationConfigArgs(moe="fp8_per_channel"),
    )
    target.using_transformers_backend.return_value = False

    def make_draft(**kwargs: object) -> MagicMock:
        draft_hf = SpeculativeConfig.hf_config_override(copy.deepcopy(hf_config))
        kwargs.update(
            hf_config=draft_hf, architectures=draft_hf.architectures, max_model_len=128
        )
        return MagicMock(**kwargs)

    with patch("vllm.config.speculative.ModelConfig", side_effect=make_draft):
        spec = SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=5,
            quantization=draft_quantization,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        )

    draft = spec.draft_model_config
    if draft_quantization is not None:
        assert draft.quantization == draft_quantization
        assert draft.quantization_config is None
        return

    assert draft.quantization == "online"
    # Exercise the loader call that previously constructed OnlineQuantizationConfig
    # without its required args, instead of only checking constructor wiring.
    with patch(
        "vllm.model_executor.model_loader.weight_utils.get_quantization_config",
        return_value=OnlineQuantizationConfig,
    ):
        quant_config = get_quant_config(draft, LoadConfig())
    assert isinstance(quant_config, OnlineQuantizationConfig)
    assert quant_config.args == target.quantization_config
    assert quant_config.args.linear is None
    assert quant_config.args.moe == target.quantization_config.moe
    assert quant_config.args is not target.quantization_config
    quant_config.args.ignore.append("draft_only")
    assert target.quantization_config.ignore == []
