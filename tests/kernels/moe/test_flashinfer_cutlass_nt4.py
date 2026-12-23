# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU contract tests for NT4 FP8 CUTLASS selection and parameter forwarding."""

import math
from unittest.mock import patch

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.experts import (
    flashinfer_cutlass_moe as adapter,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kFp8Static128BlockSym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
    kNvfp4Static,
)


def _config():
    with patch.object(adapter.current_platform, "is_cuda_alike", return_value=True):
        config = make_dummy_moe_config(
            num_experts=4,
            num_local_experts=2,
            experts_per_token=2,
            hidden_dim=128,
            intermediate_size=128,
            activation=MoEActivation.RELU2_CLAMP_NO_MUL,
        )
    config.device = "cpu"
    return config


@pytest.mark.parametrize("clamp", [None, 0.5, 7.0])
@pytest.mark.parametrize("block", [False, True])
def test_nt4_fp8_clamp_and_routing_forwarding(monkeypatch, clamp, block):
    config = _config()
    config.activation_clamp_value = clamp
    scale = torch.ones(2, 1, 1) if block else torch.ones(2)
    quant = FusedMoEQuantConfig.make(
        torch.float8_e4m3fn,
        block_shape=[128, 128] if block else None,
        w1_scale=scale,
        w2_scale=scale,
        a1_scale=torch.ones(1),
        a2_gscale=torch.ones(1),
        g1_alphas=torch.ones(2),
        g2_alphas=torch.ones(2),
        # The NT4 model's activation clamp must take precedence over SwiGLU metadata.
        gemm1_clamp_limit=99.0,
    )
    experts = adapter.FlashInferExperts(config, quant)
    torch.testing.assert_close(
        experts.gemm1_clamp_limit, torch.full((2,), 0.0 if clamp is None else clamp)
    )
    assert experts.expects_unquantized_inputs == block
    captured = {}

    def kernel(**kwargs):
        captured.update(kwargs)
        kwargs["output"].fill_(3.0)

    monkeypatch.setattr(adapter, "flashinfer_cutlass_fused_moe", kernel)
    monkeypatch.setattr(adapter, "activation_to_flashinfer_type", lambda act: act)
    weights = torch.tensor([[0.123456, 0.0]], dtype=torch.float32)
    ids = torch.tensor([[3, 2]], dtype=torch.int64)
    output = torch.empty(1, 128, dtype=torch.bfloat16)
    kwargs = dict(
        output=output,
        hidden_states=torch.zeros(
            1, 128, dtype=torch.bfloat16 if block else torch.float8_e4m3fn
        ),
        w1=torch.zeros(2, 128, 128, dtype=torch.float8_e4m3fn),
        w2=torch.zeros(2, 128, 128, dtype=torch.float8_e4m3fn),
        topk_weights=weights,
        topk_ids=ids,
        activation=MoEActivation.RELU2_CLAMP_NO_MUL,
        global_num_experts=4,
        expert_map=None,
        a1q_scale=None,
        a2_scale=None,
        workspace13=None,
        workspace2=None,
        expert_tokens_meta=None,
        apply_router_weight_on_input=False,
    )
    experts.apply(**kwargs)
    assert captured["swiglu_limit"] is experts.gemm1_clamp_limit
    assert captured["swiglu_alpha"] is None and captured["swiglu_beta"] is None
    assert captured["token_final_scales"] is weights
    assert captured["token_selected_experts"].dtype == torch.int32
    assert captured["activation_type"] == MoEActivation.RELU2_CLAMP_NO_MUL
    assert captured["use_deepseek_fp8_block_scale"] == block
    torch.testing.assert_close(output, torch.full_like(output, 3.0))
    kwargs["apply_router_weight_on_input"] = True
    with pytest.raises(ValueError, match="after ReLU squared"):
        experts.apply(**kwargs)


@pytest.mark.parametrize("clamp", [0.0, -1.0, math.inf, math.nan])
def test_nt4_fp8_invalid_clamp(clamp):
    config = _config()
    config.activation_clamp_value = clamp
    with pytest.raises(ValueError, match="positive and finite"):
        adapter.FlashInferExperts(config, FusedMoEQuantConfig.make(torch.float8_e4m3fn))


@pytest.mark.parametrize(
    "scheme,dtype,bias,supported",
    [
        ((kFp8Static128BlockSym, kFp8Dynamic128Sym), torch.bfloat16, False, True),
        ((kFp8StaticTensorSym, kFp8StaticTensorSym), torch.bfloat16, False, True),
        ((kFp8StaticTensorSym, kFp8StaticTensorSym), torch.float16, False, False),
        ((kFp8StaticTensorSym, kFp8StaticTensorSym), torch.bfloat16, True, False),
        ((None, None), torch.bfloat16, False, False),
        ((kNvfp4Static, kNvfp4Dynamic), torch.bfloat16, False, False),
    ],
)
def test_nt4_fp8_supported_configs(scheme, dtype, bias, supported):
    config = _config()
    config.in_dtype = dtype
    config.has_bias = bias
    cls = adapter.FlashInferExperts
    # Mock hardware discovery only; exercise the real capability and scheme checks.
    with (
        patch.object(cls, "_supports_current_device", return_value=True),
        patch.object(
            adapter.current_platform, "has_device_capability", return_value=True
        ),
        patch.object(
            adapter.current_platform, "is_device_capability", return_value=True
        ),
    ):
        actual, reason = cls.is_supported_config(
            cls, config, *scheme, cls.activation_format()
        )
    assert actual is supported, reason
    if not supported:
        assert "NT4 CUTLASS" in reason
