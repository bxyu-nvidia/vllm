# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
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
"""Inference-only Nemotron4 multi-token-prediction (MTP) draft head.

The head is a DeepSeek-style shell -- `enorm`/`hnorm`/`eh_proj`/`final_layernorm`
-- around one Nemotron4 shortcut-MoE attention block, or, with
`moe_shortcut_disable_mtp`, attention then MoE. The block runs outside the
wide residual streams: the checkpoint carries no stream read/write logits, and
`eh_proj` is `[hidden, 2 * hidden]`, so the head works on a single hidden state.
`mtp_use_repeated_layer` means one physical block serves every predict step.
"""

from collections.abc import Iterable

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import CacheConfig, ModelConfig, VllmConfig
from vllm.config.parallel import ParallelConfig
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ColumnParallelLinear
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.transformers_utils.configs.nemotron4 import Nemotron4TextConfig

from .interfaces import LocalArgmaxMixin, SupportsPP, SupportsQuant
from .nemotron4 import (
    Nemotron4Attention,
    Nemotron4AttentionLayer,
    Nemotron4MoEAttentionLayer,
    Nemotron4ShortcutMoEAttentionLayer,
    check_sdsa_indexer_loaded,
)
from .nemotron_h_mtp import NemotronHMTP
from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix


class Nemotron4MTPLayer(nn.Module):
    """Fuse the next-token embedding with the target hidden state, then refine."""

    def __init__(
        self,
        config: Nemotron4TextConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.eh_proj = ColumnParallelLinear(
            input_size=config.hidden_size * 2,
            output_size=config.hidden_size,
            bias=False,
            gather_output=True,
            quant_config=quant_config,
            prefix=f"{prefix}.eh_proj",
        )
        # Outside the residual streams: no learned stream ports in the checkpoint.
        self.block: nn.Module
        if config.moe_shortcut_disable_mtp:
            self.block = Nemotron4MoEAttentionLayer(
                config,
                layer_idx,
                model_config,
                cache_config,
                quant_config,
                parallel_config,
                prefix=f"{prefix}.block",
            )
        else:
            self.block = Nemotron4ShortcutMoEAttentionLayer(
                config,
                layer_idx,
                model_config,
                cache_config,
                quant_config,
                parallel_config,
                prefix=f"{prefix}.block",
                wide_residual=False,
            )
        self.final_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self, inputs_embeds: torch.Tensor, hidden_states: torch.Tensor
    ) -> torch.Tensor:
        fused = torch.cat(
            [self.enorm(inputs_embeds), self.hnorm(hidden_states)], dim=-1
        )
        hidden_states, _ = self.eh_proj(fused)
        hidden_states = self.block(hidden_states)
        return self.final_layernorm(hidden_states)


class Nemotron4MultiTokenPredictor(nn.Module):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        quant_config: QuantizationConfig | None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        assert draft_model_config is not None
        config = draft_model_config.hf_config.get_text_config()
        self.config = config

        self.num_mtp_layers = getattr(config, "num_nextn_predict_layers", 1)
        # One physical block reused for every predict step.
        self.repeated_layer = bool(getattr(config, "mtp_use_repeated_layer", False))
        num_blocks = 1 if self.repeated_layer else self.num_mtp_layers

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        self.layers = nn.ModuleDict(
            {
                str(i): Nemotron4MTPLayer(
                    config,
                    config.num_hidden_layers + i,
                    vllm_config.model_config,
                    vllm_config.cache_config,
                    quant_config,
                    vllm_config.parallel_config,
                    prefix=f"{prefix}.layers.{i}",
                )
                for i in range(num_blocks)
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
    ) -> torch.Tensor:
        if inputs_embeds is None:
            assert input_ids is not None
            inputs_embeds = self.embed_input_ids(input_ids)
        idx = 0 if self.repeated_layer else spec_step_idx % len(self.layers)
        return self.layers[str(idx)](inputs_embeds, hidden_states)


@support_torch_compile
class Nemotron4MTP(LocalArgmaxMixin, nn.Module, SupportsPP, SupportsQuant):
    # The draft head consumes only the `mtp.*` subtree plus the shared embedding
    # and head; everything else in the checkpoint belongs to the target.
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.layers.": None,
            "model.norm.": None,
            "model.residual_readout.": None,
            "model.language_model.mtp.": "model.",
            "model.mtp.": "model.",
            "model.embed_tokens.": "model.embed_tokens.",
            "model.language_model.embed_tokens.": "model.embed_tokens.",
            "model.language_model.": None,
            "model.vision_tower.": None,
            "model.multi_modal_projector.": None,
            "model.video_patch_conv.": None,
        },
        orig_to_new_stacked={
            ".self_attn.q_proj": (".self_attn.qkv_proj", "q"),
            ".self_attn.k_proj": (".self_attn.qkv_proj", "k"),
            ".self_attn.v_proj": (".self_attn.qkv_proj", "v"),
        },
    )

    packed_modules_mapping = {"qkv_proj": ["q_proj", "k_proj", "v_proj"]}

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        speculative_config = vllm_config.speculative_config
        assert speculative_config is not None
        draft_model_config = speculative_config.draft_model_config
        assert draft_model_config is not None
        config = draft_model_config.hf_config.get_text_config()
        self.config = config
        self.vllm_config = vllm_config

        self.model = Nemotron4MultiTokenPredictor(
            vllm_config=vllm_config,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=self.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.logits_processor = LogitsProcessor(config.vocab_size)

    _find_quant_config = staticmethod(NemotronHMTP._find_quant_config)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        spec_step_idx: int = 0,
        **kwargs: object,
    ) -> torch.Tensor:
        assert hidden_states is not None
        return self.model(
            input_ids, positions, hidden_states, inputs_embeds, spec_step_idx
        )

    # All MTP steps share one LM head, so spec_step_idx is unused.
    def compute_logits(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def get_top_tokens(
        self, hidden_states: torch.Tensor, spec_step_idx: int = 0
    ) -> torch.Tensor:
        return super().get_top_tokens(hidden_states)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        if Nemotron4AttentionLayer.impl is Nemotron4Attention:  # no indexer to load
            weights = ((name, w) for name, w in weights if ".indexer." not in name)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def validate_checkpoint_weights(self, loaded: set[str]) -> None:
        """Called by the checkpoint loader once every checkpoint weight is loaded."""
        check_sdsa_indexer_loaded(self, loaded)
