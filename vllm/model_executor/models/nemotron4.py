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
"""Inference-only Nemotron4 model compatible with HuggingFace weights."""

import os
from collections.abc import Callable, Iterable
from dataclasses import replace
from itertools import islice

import torch
from torch import nn

from vllm import envs, ir
from vllm.compilation.decorators import support_torch_compile
from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.config.parallel import ParallelConfig
from vllm.distributed import (
    get_pp_group,
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.distributed.utils import divide
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.activation import get_act_fn
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention.sdsa_attention import SdsaAttention
from vllm.model_executor.layers.attention.sdsa_prefill import (
    SDSA_CONFIG,
    set_top_k,
    top_k_source,
)
from vllm.model_executor.layers.fused_moe import FusedMoEFactory, GateLinear
from vllm.model_executor.layers.layernorm import RMSNorm, RMSNormGated
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.mamba.abstract import MambaBase
from vllm.model_executor.layers.mamba.mamba_utils import (
    MambaStateCopyFunc,
    MambaStateCopyFuncCalculator,
    MambaStateDtypeCalculator,
    MambaStateShapeCalculator,
    get_temporal_copy_spec,
    is_conv_state_dim_first,
)
from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
    causal_conv1d_fn,
    causal_conv1d_update,
)
from vllm.model_executor.layers.mamba.ops.gdp_hidden_replayssm import (
    store_hidden_prefill_context,
    sync_hidden_context,
)
from vllm.model_executor.layers.mamba.ops.gdp_replayssm import (
    gdp_replayssm_decode,
    gdp_replayssm_materialize,
    gdp_replayssm_prefill_inputs,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader
from vllm.model_executor.utils import set_weight_attrs
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors
from vllm.third_party.flash_linear_attention.ops.chunk import l2norm_fwd
from vllm.third_party.flash_linear_attention.ops.l2norm import USE_DEFAULT_FLA_NORM
from vllm.transformers_utils.configs.nemotron4 import Nemotron4TextConfig
from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.gdp_attn import GDPAttentionMetadata
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.worker.workspace import current_workspace_manager

from .interfaces import (
    IsHybrid,
    SupportsMambaPrefixCaching,
    SupportsPP,
    SupportsReplaySSM,
)
from .utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)

# The SDSA indexer caches projected keys in the model dtype;
# VLLM_NVFP4_SDSA=True quantizes its keys and queries to NVFP4 instead.
_NVFP4_INDEXER = os.environ.get("VLLM_NVFP4_SDSA", "").lower() in ("1", "true")

logger = init_logger(__name__)


def _hidden_replay_enabled(cache_config):
    return cache_config.use_replayssm and envs.VLLM_GDP_REPLAY_HIDDEN_INPUTS


class Nemotron4ClampedActivation(nn.Module):
    """Soft-clamps the pre-activation to `activation_clamp_value` before relu2."""

    def __init__(self, config: Nemotron4TextConfig) -> None:
        super().__init__()
        self.clamp_value = config.activation_clamp_value
        self.act_fn = get_act_fn(config.mlp_hidden_act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.clamp_value is not None:
            x = (self.clamp_value * torch.tanh(x.float() / self.clamp_value)).to(
                x.dtype
            )
        return self.act_fn(x)


class Nemotron4MLP(nn.Module):
    def __init__(
        self,
        config: Nemotron4TextConfig,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        bias: bool = False,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.up_proj = ColumnParallelLinear(
            input_size=hidden_size,
            output_size=intermediate_size,
            bias=bias,
            quant_config=quant_config,
            prefix=f"{prefix}.up_proj",
        )
        self.down_proj = RowParallelLinear(
            input_size=intermediate_size,
            output_size=hidden_size,
            bias=bias,
            quant_config=quant_config,
            reduce_results=reduce_results,
            prefix=f"{prefix}.down_proj",
        )
        self.act_fn = Nemotron4ClampedActivation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, _ = self.up_proj(x)
        x = self.act_fn(x)
        x, _ = self.down_proj(x)
        return x


class Nemotron4Attention(nn.Module):
    def __init__(
        self,
        config: Nemotron4TextConfig,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5

        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # NoPE: position information only enters the model through the GDP mixers.
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        output, _ = self.o_proj(self.attn(q, k, v))
        return output


class Nemotron4SparseAttention(nn.Module):
    def __init__(
        self,
        config: Nemotron4TextConfig,
        cache_config: CacheConfig | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        assert config.num_key_value_heads == 1, "SDSA attends over one KV head"
        assert cache_config is not None
        self.num_heads = divide(
            config.num_attention_heads, get_tensor_model_parallel_world_size()
        )
        self.head_dim = config.head_dim
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            config.num_attention_heads,
            total_num_kv_heads=1,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        # A 128-dim query and key head, named as DeepSeek V3.2's indexer.
        self.indexer = nn.ModuleDict(
            {
                name: ReplicatedLinear(
                    config.hidden_size,
                    128,
                    bias=False,
                    quant_config=quant_config,
                    prefix=f"{prefix}.indexer.{name}",
                )
                for name in ("q_proj", "k_proj")
            }
        )
        self.attn = SdsaAttention(
            num_heads=self.num_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
            indexer_dtype="nvfp4"
            if _NVFP4_INDEXER
            else str(self.indexer["k_proj"].params_dtype).removeprefix("torch."),
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v = qkv.split(
            [self.num_heads * self.head_dim, self.head_dim, self.head_dim], dim=-1
        )
        indexer_q, _ = self.indexer["q_proj"](hidden_states)
        indexer_k, _ = self.indexer["k_proj"](hidden_states)
        output, _ = self.o_proj(self.attn(indexer_q, indexer_k, q, k, v))
        return output


def _pad_spec_window(t: torch.Tensor, dst: torch.Tensor, size: int) -> torch.Tensor:
    """Scatter ragged spec-decode tokens into a rectangular per-request block."""
    return t.new_zeros((size, *t.shape[1:])).index_copy_(0, dst, t)


def _make_gdp_sharded_weight_loader(
    blocks: list[tuple[int, int]], tp_size: int, tp_rank: int
):
    """Shard a fused GDP projection by head rather than by flat column.

    `blocks` describes the checkpoint packing as `(rows, num_householder)` per
    block. Keys, values and betas are laid out householder-major, so a
    contiguous column shard would hand a rank a mixture of householder slots
    instead of a head subset; slice each householder separately so every rank
    gets the same heads from all of them.
    """
    for rows, householder in blocks:
        assert (rows // householder) % tp_size == 0, (
            "every GDP projection block must shard evenly across heads"
        )

    def weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        shards = []
        offset = 0
        for rows, householder in blocks:
            per_householder = rows // householder
            shard = per_householder // tp_size
            for j in range(householder):
                start = offset + j * per_householder + tp_rank * shard
                shards.append(loaded_weight[start : start + shard])
            offset += rows
        param.data.copy_(torch.cat(shards, dim=0).reshape(param.shape))

    return weight_loader


def _install_gdp_in_proj_loaders(
    in_proj: nn.Module, blocks: list[tuple[int, int]], tp_size: int, tp_rank: int
) -> None:
    """Give the fused GDP projection's weight and block scales the head-wise loader.

    The default column-parallel loader would shard by flat column. A quantized
    checkpoint's block scales with one row per weight row (e.g. MXFP8 ``weight_scale``
    of shape [rows, K / 32]) follow the weight's row layout, so they need the same
    sharding; otherwise a rank pairs its weight rows with the wrong scales whenever
    ``tp_size > 1``. Scales with coarser rows (e.g. FP8 128x128 block scales) or no
    row dimension (per-tensor) are not row-aligned and keep their loader.
    """
    in_proj.weight.weight_loader = _make_gdp_sharded_weight_loader(
        blocks, tp_size, tp_rank
    )
    weight_rows = in_proj.weight.shape[0]
    for scale_name in ("weight_scale", "weight_scale_inv"):
        scale = getattr(in_proj, scale_name, None)
        if scale is not None and scale.dim() == 2 and scale.shape[0] == weight_rows:
            scale.weight_loader = _make_gdp_sharded_weight_loader(
                blocks, tp_size, tp_rank
            )


class Nemotron4GDPMixer(nn.Module, MambaBase):
    """Gated DeltaProduct linear attention.

    Every token takes `gdp_num_householder` delta-rule steps instead of one,
    which raises the rank of the state transition without widening the state:
    keys, values and betas are projected per householder, while the query, the
    decay and the output gate stay per token.
    """

    def __init__(
        self,
        config: Nemotron4TextConfig,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.model_config = model_config
        self.cache_config = cache_config
        self.prefix = prefix
        self.activation = "silu"

        tp_size = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        if config.gdp_num_groups != config.gdp_num_heads:
            raise NotImplementedError(
                "Nemotron4 GDP expects gdp_num_groups == gdp_num_heads"
            )

        self.num_heads = divide(config.gdp_num_heads, tp_size)
        self.num_groups = divide(config.gdp_num_groups, tp_size)
        self.head_dim = config.gdp_head_dim
        self.key_head_dim = config.gdp_key_head_dim
        self.num_householder = config.gdp_num_householder
        self.conv_kernel_size = config.gdp_conv_kernel
        # Every dimension below is this rank's share.
        self.value_dim = self.num_heads * self.head_dim
        self.key_dim = self.num_groups * self.key_head_dim
        self.conv_dim = (
            self.num_householder * self.value_dim
            + (self.num_householder + 1) * self.key_dim
        )

        n = self.num_householder
        value_dim = config.gdp_num_heads * self.head_dim
        key_dim = config.gdp_num_groups * self.key_head_dim
        # The checkpoint packs [gate, conv inputs, per-householder beta, decay],
        # with the conv inputs in turn packed [value, key, query].
        in_proj_blocks = [
            (value_dim, 1),
            (n * value_dim, n),
            (n * key_dim, n),
            (key_dim, 1),
            (n * config.gdp_num_heads, n),
            (config.gdp_num_heads, 1),
        ]
        conv_blocks = in_proj_blocks[1:4]
        projection_size = sum(rows for rows, _ in in_proj_blocks)

        self.in_proj = ColumnParallelLinear(
            config.hidden_size,
            projection_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.in_proj",
        )
        _install_gdp_in_proj_loaders(self.in_proj, in_proj_blocks, tp_size, tp_rank)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        set_weight_attrs(
            self.conv1d.weight,
            {
                "weight_loader": _make_gdp_sharded_weight_loader(
                    conv_blocks, tp_size, tp_rank
                )
            },
        )
        # fp32 like Mamba2's A: the GDP kernels read them in fp32, and a model-dtype
        # parameter would cost two cast kernels per layer on every decode step.
        # requires_grad=False: `.float()` now returns the parameter itself, and the
        # CuTe-DSL decode kernel cannot DLPack-export a tensor that requires grad.
        self.dt_bias = nn.Parameter(
            torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
        )
        self.A_log = nn.Parameter(
            torch.empty(self.num_heads, dtype=torch.float32), requires_grad=False
        )
        set_weight_attrs(self.A_log, {"weight_loader": sharded_weight_loader(0)})
        set_weight_attrs(self.dt_bias, {"weight_loader": sharded_weight_loader(0)})
        self.g_clamp_value = config.gdp_g_clamp_value
        self.norm = RMSNormGated(
            self.value_dim,
            eps=config.gdp_norm_eps,
            group_size=self.value_dim // self.num_groups,
            norm_before_gate=False,
        )
        set_weight_attrs(self.norm.weight, {"weight_loader": sharded_weight_loader(0)})
        self.out_proj = RowParallelLinear(
            value_dim,
            config.hidden_size,
            bias=False,
            input_is_parallel=True,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )

        vllm_config = get_current_vllm_config()
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self
        self.kv_cache = (torch.tensor([]), torch.tensor([]))
        self.num_spec = vllm_config.num_speculative_tokens
        self.use_replayssm = vllm_config.cache_config.use_replayssm
        self.use_flashinfer_replayssm = self.use_replayssm
        self.replayssm_kind = "gdp"
        self.replayssm_buffer_len: int = vllm_config.cache_config.replayssm_buffer_len
        self.mamba_config = vllm_config.mamba_config
        self.use_hidden_replayssm = _hidden_replay_enabled(vllm_config.cache_config)
        self.replayssm_max_batch = vllm_config.scheduler_config.max_num_seqs
        self._replayssm_history_slots: torch.Tensor | None = None
        if self.use_hidden_replayssm:
            if (self.key_head_dim, self.head_dim, self.conv_kernel_size) != (
                128,
                64,
                4,
            ):
                raise ValueError("Hidden GDP replay requires K128/V64/conv4")
            assert model_config is not None
            if model_config.dtype != torch.bfloat16:
                raise ValueError("Hidden GDP replay requires BF16 projection inputs")
            if self.num_groups != self.num_heads:
                raise ValueError("Hidden GDP replay requires one key group per head")
            self.kv_cache += (torch.tensor([]),)

    @property
    def mamba_type(self) -> MambaAttentionBackendEnum:
        return (
            MambaAttentionBackendEnum.GDP
            if self.use_replayssm
            else MambaAttentionBackendEnum.GDN_ATTN
        )

    def get_state_dtype(self) -> tuple[torch.dtype, ...]:
        assert self.model_config is not None and self.cache_config is not None
        result = MambaStateDtypeCalculator.gated_delta_product_state_dtype(
            self.model_config.dtype,
            self.cache_config.mamba_cache_dtype,
            self.cache_config.mamba_ssm_cache_dtype,
        )
        return (
            result + (self.model_config.dtype,) if self.use_hidden_replayssm else result
        )

    def get_state_shape(self) -> tuple[tuple[int, ...], ...]:
        # The calculator shards internally, so feed it the unsharded counts.
        result = MambaStateShapeCalculator.gated_delta_product_state_shape(
            get_tensor_model_parallel_world_size(),
            self.config.gdp_num_groups,
            self.config.gdp_num_heads,
            self.key_head_dim,
            self.head_dim,
            self.conv_kernel_size,
            self.num_householder,
            self.num_spec,
        )
        return (
            result + ((3, self.config.hidden_size),)
            if self.use_hidden_replayssm
            else result
        )

    @property
    def replayssm_commit_first_token(self) -> bool:
        """Native W0 can retain the first, unconditionally accepted input token."""
        assert self.model_config is not None
        state = self.kv_cache[1]
        return (
            self.use_replayssm
            and not self.use_hidden_replayssm
            and self.replayssm_buffer_len == 0
            and state.is_cuda
            and state.shape[-2:] == (64, 128)
            and self.model_config.dtype == torch.bfloat16
        )

    def get_replayssm_state_shape(self) -> tuple[tuple[int, ...], ...]:
        if not self.use_replayssm:
            return ()
        length = self.replayssm_buffer_len + 1 + self.num_spec
        if self.use_hidden_replayssm:
            history = max(self.replayssm_buffer_len, 1 + self.num_spec)
            return ((history + 1 + self.num_spec + 3, self.config.hidden_size),)
        return (
            (self.num_heads, length, self.num_householder, self.key_head_dim),
            (self.num_heads, length, self.num_householder, self.head_dim),
            (self.num_heads, length),
            (self.num_heads, length, self.num_householder),
        )

    def get_replayssm_state_dtype(self) -> tuple[torch.dtype, ...]:
        if not self.use_replayssm:
            return ()
        assert self.model_config is not None
        if self.use_hidden_replayssm:
            return (self.model_config.dtype,)
        # Native W0 caches the exact FP32 Householder corrections. The pool
        # remains bounded by live requests; physical prefix slots hold no history.
        value_dtype = self.model_config.dtype
        if (
            self.replayssm_buffer_len == 0
            and self.model_config.dtype == torch.bfloat16
            and (self.key_head_dim, self.head_dim) == (128, 64)
            and 1 <= self.num_householder <= 4
        ):
            value_dtype = torch.float32
        return (self.model_config.dtype, value_dtype, torch.float32, torch.float32)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec | None:
        spec = super().get_kv_cache_spec(vllm_config)
        if self.use_replayssm and isinstance(spec, MambaSpec):
            assert self.cache_config is not None
            return replace(
                spec,
                # cuDNN exports only the final state. Preserve ordinary GDP's
                # scheduler-aligned chunks instead of splitting every layer.
                num_prefill_checkpoint_blocks=0,
                prefill_checkpoint_alignment=None,
                replayssm_pool_size=(
                    self.replayssm_max_batch
                    if self.cache_config.mamba_cache_mode == "align"
                    else 0
                ),
            )
        return spec

    def _hidden_replay_scratch(self, batch):
        from flashinfer.mamba import allocate_checkpointing_gdp_scratch

        # Sequential GDP layers share this resource; workspace lanes isolate
        # overlapping microbatches. Reserve before memory profiling/graph capture.
        key = (
            "gdp_hidden_replay",
            self.config.hidden_size,
            self.num_heads,
            self.num_householder,
            self.replayssm_buffer_len,
            self.replayssm_max_batch,
        )
        scratch = current_workspace_manager().get_persistent_resource(
            key,
            lambda: allocate_checkpointing_gdp_scratch(
                self.replayssm_max_batch,
                self.config.hidden_size,
                self.num_heads,
                self.num_householder,
                max(self.replayssm_buffer_len, 1 + self.num_spec),
                device=self.A_log.device,
            ),
        )
        assert batch <= self.replayssm_max_batch
        return tuple(x[:batch] for x in scratch)

    def materialize_replayssm(self, src, dst, start, count):
        if self.use_hidden_replayssm:
            from flashinfer.mamba import gdp_replayssm_materialize as materialize

            materialize(
                self.kv_cache[1],
                self.replayssm_cache[0],
                src,
                dst,
                start,
                count,
                self.in_proj.weight,
                self.conv1d.weight[:, 0, :],
                self.A_log,
                self.dt_bias,
                self._hidden_replay_scratch(src.numel()),
                num_householder=self.num_householder,
                g_clamp_value=self.g_clamp_value,
                pad_slot_id=NULL_BLOCK_ID,
                history_slot_indices=getattr(self, "_replayssm_history_slots", None),
                canonical_context=(
                    self.kv_cache[2]
                    if getattr(self, "_replayssm_history_slots", None) is not None
                    else None
                ),
            )
            if getattr(self, "_replayssm_history_slots", None) is not None:
                return
            sync_hidden_context(
                self.kv_cache[2],
                self.replayssm_cache[0],
                dst,
                None,
                count,
                None,
                self.replayssm_buffer_len,
                2,
            )
            return
        gdp_replayssm_materialize(
            self.kv_cache[1],
            self.replayssm_cache,
            src,
            dst,
            start,
            count,
            history_slot_indices=getattr(self, "_replayssm_history_slots", None),
        )

    def _forward_replayssm(
        self, metadata, mixed_vkq, b, a, core_out, hidden_states=None
    ):
        conv = self.kv_cache[0]
        if not is_conv_state_dim_first():
            conv = conv.transpose(-1, -2)
        weight = self.conv1d.weight[:, 0, :]
        nd = metadata.num_decode_tokens
        if metadata.num_decodes:
            slots = metadata.replayssm_state_indices_d
            assert slots is not None
            cu = metadata.query_start_loc_d
            if cu is None:
                cu = torch.arange(
                    slots.numel() + 1, dtype=torch.int32, device=slots.device
                )
            mixed = causal_conv1d_update(
                mixed_vkq[:nd],
                conv,
                weight,
                None,
                self.activation,
                conv_state_indices=slots,
                num_accepted_tokens=metadata.num_accepted_tokens,
                query_start_loc=cu,
                max_query_len=1 + self.num_spec,
                out=torch.empty_like(mixed_vkq[:nd]),
            )
            v, k, q = self._split_heads(mixed, l2norm_qk=False)
            if self.use_hidden_replayssm:
                from flashinfer.mamba import checkpointing_gdp

                assert hidden_states is not None
                sync_hidden_context(
                    self.kv_cache[2],
                    self.replayssm_cache[0],
                    slots,
                    self._replayssm_ring_start,
                    self._replayssm_prev_num_accepted,
                    cu,
                    self.replayssm_buffer_len,
                    0,
                    history_slots=getattr(self, "_replayssm_history_slots", None),
                )
                checkpointing_gdp(
                    self.kv_cache[1],
                    self.replayssm_cache[0],
                    self._replayssm_ring_start,
                    self._replayssm_prev_num_accepted,
                    hidden_states[:nd].unsqueeze(0),
                    q.unsqueeze(0),
                    k.unsqueeze(0),
                    v.unsqueeze(0),
                    a[:nd].unsqueeze(0),
                    b[:nd].reshape(1, nd, self.num_householder, self.num_heads),
                    self.A_log,
                    self.dt_bias,
                    self.in_proj.weight,
                    weight,
                    core_out[:nd].unsqueeze(0),
                    slots,
                    self._hidden_replay_scratch(slots.numel()),
                    num_householder=self.num_householder,
                    g_clamp_value=self.g_clamp_value,
                    pad_slot_id=NULL_BLOCK_ID,
                    cu_seqlens=cu,
                    logical_window=self.replayssm_buffer_len,
                    history_slot_indices=getattr(
                        self, "_replayssm_history_slots", None
                    ),
                )
                sync_hidden_context(
                    self.kv_cache[2],
                    self.replayssm_cache[0],
                    slots,
                    self._replayssm_ring_start,
                    self._replayssm_prev_num_accepted,
                    cu,
                    self.replayssm_buffer_len,
                    1,
                    history_slots=getattr(self, "_replayssm_history_slots", None),
                )
            else:
                gdp_replayssm_decode(
                    self.kv_cache[1],
                    self.replayssm_cache,
                    self._replayssm_ring_start,
                    self._replayssm_prev_num_accepted,
                    q,
                    k,
                    v,
                    a[:nd],
                    b[:nd],
                    self.A_log,
                    self.dt_bias,
                    slots,
                    cu,
                    core_out[:nd],
                    self.replayssm_buffer_len,
                    commit_first_token=self.replayssm_commit_first_token,
                    history_slot_indices=getattr(
                        self, "_replayssm_history_slots", None
                    ),
                )
        if metadata.num_prefills:
            count = metadata.num_prefill_tokens
            self._prefill_replayssm(
                metadata,
                mixed_vkq[nd : nd + count],
                b[nd : nd + count],
                a[nd : nd + count],
                conv,
                weight,
                core_out[nd : nd + count],
                None if hidden_states is None else hidden_states[nd : nd + count],
            )

    def _prefill_replayssm(
        self, metadata, mixed, b, a, conv, weight, output, hidden_states=None
    ):
        from flashinfer.gdp_prefill import chunk_gated_delta_product

        slots = metadata.state_indices_tensor_p
        has_initial = metadata.has_initial_states_p
        cu = metadata.query_start_loc_p
        assert slots is not None and has_initial is not None and cu is not None
        if self.use_hidden_replayssm:
            assert hidden_states is not None
            store_hidden_prefill_context(
                hidden_states,
                self.kv_cache[2],
                slots,
                cu,
                has_initial,
                None,
            )
            # Prefill resets replay cursors to zero. Seed now because its final
            # checkpoint may be published before the first decode import.
            sync_hidden_context(
                self.kv_cache[2],
                self.replayssm_cache[0],
                slots,
                None,
                None,
                None,
                self.replayssm_buffer_len,
                3,
                history_slots=getattr(self, "_replayssm_history_slots", None),
            )
        initial = torch.where(
            has_initial[:, None, None, None], self.kv_cache[1][slots], 0
        ).contiguous()
        mixed = causal_conv1d_fn(
            mixed.transpose(0, 1),
            weight,
            None,
            activation=self.activation,
            conv_states=conv,
            has_initial_state=has_initial,
            cache_indices=slots,
            query_start_loc=cu,
            metadata=metadata,
        ).transpose(0, 1)
        if (
            not USE_DEFAULT_FLA_NORM
            and mixed.dtype == torch.bfloat16
            and mixed.stride(-1) == 1
            and self.key_head_dim == 128
            and self.head_dim == 64
            and self.num_groups == self.num_heads
            and 1 <= self.num_householder <= 4
        ):
            v, k, q = gdp_replayssm_prefill_inputs(
                mixed, self.num_heads, self.num_householder
            )
        else:
            v, k, q = self._split_heads(mixed)
        decay = (
            -self.A_log.exp() * nn.functional.softplus(a.float() + self.dt_bias)
        ).exp()
        beta = b.reshape(-1, self.num_householder, self.num_heads).sigmoid().float()

        _, final = chunk_gated_delta_product(
            q=q,
            k=k.flatten(0, 1),
            v=v.flatten(0, 1),
            g=decay,
            beta=beta.flatten(0, 1),
            num_householder=self.num_householder,
            initial_state=initial,
            output_final_state=True,
            cu_seqlens=cu,
            cu_seqlens_cpu=metadata.prefill_cu_cpu,
            backend="cake" if current_platform.is_device_capability(90) else "auto",
            use_qk_l2norm_in_kernel=False,
            output=output,
        )
        self.kv_cache[1][slots] = final

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # Only the conv and the recurrence need the mamba metadata, so only they
        # sit in the opaque op; inductor fuses the projections' glue and the norm.
        projected, _ = self.in_proj(hidden_states)
        return self._forward_projected(projected, hidden_states)

    def _forward_projected(
        self, projected: torch.Tensor, hidden_states: torch.Tensor | None = None
    ) -> torch.Tensor:
        num_tokens = projected.size(0)
        gate, mixed_vkq, b, a = projected.split(
            [
                self.value_dim,
                self.conv_dim,
                self.num_householder * self.num_heads,
                self.num_heads,
            ],
            dim=-1,
        )
        # The gate crosses the opaque GDP op partition. Materialize its row
        # stride so Inductor GEMM padding cannot change that boundary layout.
        gate = gate.contiguous()
        if self.g_clamp_value is not None:
            a = self.clamp_decay_input(a)
        # Zeros: the op leaves padded rows, and all rows of profile runs, unwritten.
        core_out = torch.zeros(
            (num_tokens, self.num_heads, self.head_dim),
            dtype=projected.dtype,
            device=projected.device,
        )
        # `clone`, not `contiguous`: a single token leaves b/a as one-row views into
        # the projection, which `contiguous` keeps as-is, and the GDP kernels need
        # them 16-byte aligned. Copying here lets inductor fuse the copies.
        torch.ops.vllm.nemotron4_gdp(
            mixed_vkq,
            b.clone(),
            a.clone(),
            core_out,
            self.prefix,
            hidden_states if self.use_hidden_replayssm else None,
        )
        core_out = self.norm(core_out.reshape(num_tokens, self.value_dim), gate)
        output, _ = self.out_proj(core_out)
        return output

    def clamp_decay_input(self, a: torch.Tensor) -> torch.Tensor:
        """Apply `g.clamp_min(-gdp_g_clamp_value)` through the decay logits `a`.

        Pretraining lower-bounds the GDP log decay `g` for numerical stability at
        scale. Every GDP kernel (prefill, decode, spec-verify) computes
        `g = -exp(A_log) * softplus(a + dt_bias)` from `a` itself, so the clamp is
        applied to `a` and the kernels stay unchanged. `g` only falls as `a`
        rises, so with `c = gdp_g_clamp_value`, `g >= -c` is exactly the per-head
        bound `a <= softplus^-1(c * exp(-A_log)) - dt_bias
        = log(exp(c * exp(-A_log)) - 1) - dt_bias`, up to rounding the bound to
        the dtype of `a`. Example: c = 5, A_log = 0, dt_bias = 0 gives
        `a <= 4.993` and `g = -softplus(4.993) = -5`.
        """
        assert self.g_clamp_value is not None
        softplus_bound = torch.expm1(self.g_clamp_value * torch.exp(-self.A_log))
        upper = torch.log(softplus_bound.clamp_min(torch.finfo(torch.float32).tiny))
        return torch.minimum(a.float(), upper - self.dt_bias).to(a.dtype)

    def _forward(
        self,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        core_out: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
    ) -> None:
        if self.use_hidden_replayssm:
            self._hidden_replay_scratch(self.replayssm_max_batch)
        context_metadata = get_forward_context().attn_metadata
        metadata = (
            context_metadata.get(self.prefix)
            if isinstance(context_metadata, dict)
            else context_metadata
        )
        if isinstance(metadata, GDPAttentionMetadata):
            self._forward_replayssm(metadata, mixed_vkq, b, a, core_out, hidden_states)
            return
        if not isinstance(metadata, GDNAttentionMetadata):
            # Profile and warmup runs carry no mamba metadata.
            return
        attn_metadata = metadata

        num_actual_tokens = attn_metadata.num_actual_tokens
        spec_masks = attn_metadata.spec_sequence_masks
        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self.kv_cache[1]

        mixed_vkq = mixed_vkq[:num_actual_tokens]
        b = b[:num_actual_tokens]
        a = a[:num_actual_tokens]
        core_out = core_out[:num_actual_tokens]

        # Speculative rows are interleaved with ordinary ones, so peel them out
        # and run the two through their own conv and recurrence.
        only_spec = (
            spec_masks is not None
            and attn_metadata.num_prefills == 0
            and attn_metadata.num_decodes == 0
        )
        if spec_masks is None:
            parts = [(None, mixed_vkq, b, a)]
        elif only_spec:
            parts = [(attn_metadata.spec_token_indx, mixed_vkq, b, a)]
        else:
            spec_idx = attn_metadata.spec_token_indx
            non_idx = attn_metadata.non_spec_token_indx
            assert spec_idx is not None and non_idx is not None
            parts = [
                (spec_idx, *(t.index_select(0, spec_idx) for t in (mixed_vkq, b, a))),
                (None, *(t.index_select(0, non_idx) for t in (mixed_vkq, b, a))),
            ]

        conv_weights = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        results: list[tuple[torch.Tensor | None, torch.Tensor]] = []
        for token_idx, vkq, b_part, a_part in parts:
            is_spec = spec_masks is not None and (only_spec or token_idx is not None)
            if is_spec:
                core = self._spec_branch(
                    attn_metadata,
                    vkq,
                    b_part,
                    a_part,
                    conv_weights,
                    conv_state,
                    ssm_state,
                    out=core_out if only_spec else None,
                )
            else:
                if attn_metadata.num_prefills == 0 and attn_metadata.num_decodes == 0:
                    continue
                core = self._non_spec_branch(
                    attn_metadata,
                    vkq,
                    b_part,
                    a_part,
                    conv_weights,
                    conv_state,
                    ssm_state,
                    out=core_out if spec_masks is None else None,
                )
            results.append((token_idx if not only_spec else None, core))

        if not results or spec_masks is None:
            return
        if only_spec:
            if results[0][1].data_ptr() != core_out.data_ptr():  # ragged windows
                core_out.copy_(results[0][1])
            return
        spec_idx = attn_metadata.spec_token_indx
        non_idx = attn_metadata.non_spec_token_indx
        for idx, part in zip((spec_idx, non_idx), (r[1] for r in results)):
            core_out.index_copy_(0, idx, part)

    def _split_heads(self, mixed_vkq: torch.Tensor, l2norm_qk: bool = True):
        """Split the conv output into value, key and query, L2-normalising q/k.

        With ``l2norm_qk=False`` the consumer is the MTP kernel, which normalises
        q/k itself and reads the strided views as they are.
        """
        num_tokens = mixed_vkq.size(0)
        value, key, query = mixed_vkq.split(
            [
                self.num_householder * self.value_dim,
                self.num_householder * self.key_dim,
                self.key_dim,
            ],
            dim=-1,
        )
        value = value.reshape(
            num_tokens, self.num_householder, self.num_heads, self.head_dim
        )
        key = key.reshape(
            num_tokens, self.num_householder, self.num_groups, self.key_head_dim
        )
        query = query.reshape(num_tokens, self.num_groups, self.key_head_dim)
        if not l2norm_qk:
            return value, key, query
        # The prefill kernel needs contiguous inputs, and `chunk_gated_delta_product`
        # accepts a `use_qk_l2norm_in_kernel` flag but never reads it.
        return (
            value.contiguous(),
            l2norm_fwd(key.contiguous()),
            l2norm_fwd(query.contiguous()),
        )

    def _gdp_decode_kernel(self) -> Callable[..., tuple[torch.Tensor, torch.Tensor]]:
        from flashinfer.cake_gdp import cake_gated_delta_product_mtp

        logger.info_once("Using upstream CAKE GDP decode and MTP kernels")
        return cake_gated_delta_product_mtp

    def _spec_branch(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Verify a drafted window; the MTP kernel takes it as T tokens per row."""
        spec_indices = attn_metadata.spec_state_indices_tensor
        num_accepted = attn_metadata.num_accepted_tokens
        query_start_loc = attn_metadata.spec_query_start_loc
        assert spec_indices is not None and num_accepted is not None
        assert query_start_loc is not None

        batch = attn_metadata.num_spec_decodes
        width = spec_indices.size(-1)
        gated_delta_product_mtp = self._gdp_decode_kernel()
        mixed_vkq = causal_conv1d_update(
            mixed_vkq,
            conv_state,
            conv_weights,
            None,
            self.activation,
            conv_state_indices=spec_indices[:, 0][:batch],
            num_accepted_tokens=num_accepted,
            query_start_loc=query_start_loc,
            max_query_len=width,
            validate_data=False,
            out=torch.empty_like(mixed_vkq),
        )
        # These depend only on the step's metadata, so the first GDP layer builds
        # them and the layers sharing the metadata reuse them. A graph capture
        # builds them again, so that its replays do too.
        cache_key = (mixed_vkq.size(0), torch.cuda.is_current_stream_capturing())
        cached = getattr(attn_metadata, "_gdp_spec_slots", None)
        if cached is not None and cached[0] == cache_key:
            dst, slots, read = cached[1]
        else:
            # A proposer may draft fewer than num_spec tokens, leaving the
            # windows ragged, while the MTP kernel wants a rectangular
            # [batch, width] block.
            dst = None
            if mixed_vkq.size(0) != batch * width:
                starts = query_start_loc[:batch].long()
                lens = query_start_loc[1 : batch + 1].long() - starts
                rows = torch.repeat_interleave(
                    torch.arange(batch, device=lens.device), lens
                )
                offsets = torch.arange(
                    mixed_vkq.size(0), device=lens.device
                ) - torch.repeat_interleave(starts, lens)
                dst = rows * width + offsets

            # Resume from the snapshot taken after the last accepted token; that
            # is what makes a rejected draft roll back rather than corrupt the
            # state. vLLM marks unallocated slots with NULL_BLOCK_ID (0); the
            # kernel skips on -1, so without this it writes state into slot 0,
            # which belongs to another request.
            slots = (
                spec_indices[:batch]
                .to(torch.int32)
                .masked_fill(spec_indices[:batch] == NULL_BLOCK_ID, -1)
            )
            # Gather before masking: num_accepted counts the *previous* window,
            # which may be longer than this one, and a masked slot would read as
            # -1 and silently restart the recurrence from a zero state.
            read = slots.gather(1, (num_accepted[:batch].long() - 1).unsqueeze(1))
            if dst is not None:
                # Padded steps must neither snapshot nor write the end state; -1
                # also lands in slots[:, -1] for short rows, skipping that write.
                padded = torch.ones(batch * width, dtype=torch.bool, device=dst.device)
                padded[dst] = False
                slots = slots.masked_fill(padded.view(batch, width), -1)
            spec_slots = (cache_key, (dst, slots, read))
            attn_metadata._gdp_spec_slots = spec_slots  # type: ignore[attr-defined]
        if dst is not None:
            mixed_vkq, b, a = (
                _pad_spec_window(t, dst, batch * width) for t in (mixed_vkq, b, a)
            )

        value, key, query = self._split_heads(mixed_vkq, l2norm_qk=False)
        core_out, _ = gated_delta_product_mtp(
            q=query.reshape(batch, width, self.num_groups, self.key_head_dim),
            k=key.reshape(
                batch, width, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                batch, width, self.num_householder, self.num_heads, self.head_dim
            ),
            initial_state=ssm_state,
            initial_state_indices=read.squeeze(1).contiguous(),
            A_log=self.A_log.float(),
            a=a.reshape(batch, width, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(batch, width, self.num_householder, self.num_heads),
            ssm_state_indices=slots,
            disable_state_update=False,
            use_qk_l2norm=True,
            output=None
            if out is None or dst is not None
            else out.view(batch, width, self.num_heads, self.head_dim),
        )
        core_out = core_out.reshape(batch * width, self.num_heads, self.head_dim)
        return core_out if dst is None else core_out.index_select(0, dst)

    def _non_spec_branch(
        self,
        attn_metadata: GDNAttentionMetadata,
        mixed_vkq: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        conv_weights: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        state_indices = attn_metadata.non_spec_state_indices_tensor
        query_start_loc = attn_metadata.non_spec_query_start_loc
        assert state_indices is not None and query_start_loc is not None

        if attn_metadata.num_prefills > 0:
            mixed_vkq = causal_conv1d_fn(
                mixed_vkq.transpose(0, 1),
                conv_weights,
                None,
                activation=self.activation,
                conv_states=conv_state,
                has_initial_state=attn_metadata.has_initial_state,
                cache_indices=state_indices,
                query_start_loc=query_start_loc,
                metadata=attn_metadata,
            ).transpose(0, 1)
        else:
            mixed_vkq = causal_conv1d_update(
                mixed_vkq,
                conv_state,
                conv_weights,
                None,
                self.activation,
                conv_state_indices=state_indices[: attn_metadata.num_decodes],
                validate_data=True,
                out=torch.empty_like(mixed_vkq),
            )
        # The decode kernel L2-normalises q/k itself (same rsqrt(sum + 1e-6) as
        # l2norm_fwd, in fp32), saving two kernels per layer and step.
        value, key, query = self._split_heads(
            mixed_vkq, l2norm_qk=attn_metadata.num_prefills > 0
        )
        num_tokens = query.size(0)

        if attn_metadata.num_prefills > 0:
            # The prefill entry takes the decay already in linear space, whose
            # neutral value is 1.0, not the log-space decay the model projects.
            decay = -self.A_log.float().exp() * nn.functional.softplus(
                a.float() + self.dt_bias.float()
            )
            beta = b.reshape(num_tokens, self.num_householder, self.num_heads).sigmoid()
            has_initial_state = attn_metadata.has_initial_state
            assert has_initial_state is not None
            initial_state = ssm_state[state_indices].contiguous()
            initial_state[~has_initial_state] = 0
            from flashinfer.gdp_prefill import chunk_gated_delta_product

            logger.info_once("Using upstream FlashInfer GDP prefill")

            core_out, last_state = chunk_gated_delta_product(
                q=query,
                k=key.flatten(0, 1),
                v=value.flatten(0, 1),
                g=decay.exp(),
                beta=beta.flatten(0, 1).float(),
                num_householder=self.num_householder,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=query_start_loc,
                use_qk_l2norm_in_kernel=False,  # q/k are normalised above
                output=out,
                backend="cake" if current_platform.is_device_capability(90) else "auto",
            )
            ssm_state[state_indices] = last_state.to(ssm_state.dtype)
            return core_out

        # Decode applies the gating itself, so it takes the raw logits in the
        # model dtype -- unlike prefill, which consumes fp32 gates directly.
        num_decodes = attn_metadata.num_decodes
        decode_indices = state_indices[:num_decodes].to(torch.int32)
        gated_delta_product_mtp = self._gdp_decode_kernel()
        core_out, _ = gated_delta_product_mtp(
            q=query.reshape(num_decodes, 1, self.num_groups, self.key_head_dim),
            k=key.reshape(
                num_decodes, 1, self.num_householder, self.num_groups, self.key_head_dim
            ),
            v=value.reshape(
                num_decodes, 1, self.num_householder, self.num_heads, self.head_dim
            ),
            initial_state=ssm_state,
            initial_state_indices=decode_indices,
            A_log=self.A_log.float(),
            a=a.reshape(num_decodes, 1, self.num_heads),
            dt_bias=self.dt_bias.float(),
            b=b.reshape(num_decodes, 1, self.num_householder, self.num_heads),
            ssm_state_indices=decode_indices.unsqueeze(1),
            disable_state_update=False,
            use_qk_l2norm=True,  # q/k are not normalised above for decode
            output=None
            if out is None
            else out.view(num_decodes, 1, self.num_heads, self.head_dim),
        )
        return core_out.reshape(num_tokens, self.num_heads, self.head_dim)


def nemotron4_gdp(
    mixed_vkq: torch.Tensor,
    b: torch.Tensor,
    a: torch.Tensor,
    core_out: torch.Tensor,
    layer_name: str,
    hidden_states: torch.Tensor | None = None,
) -> None:
    self = get_forward_context().no_compile_layers[layer_name]
    self._forward(mixed_vkq, b, a, core_out, hidden_states)


direct_register_custom_op(
    op_name="nemotron4_gdp",
    op_func=nemotron4_gdp,
    mutates_args=["core_out"],
)


class Nemotron4MoEOutput(nn.Module):
    def __init__(self, norm, projection):
        super().__init__()
        self.norm = norm
        self.projection = projection

    def forward(self, hidden_states):
        # The runner reduces FP32 latent partials before this nonlinear transform.
        # params_dtype is the activation dtype even for quantized projections
        # or a disabled output norm.
        hidden_states = hidden_states.to(self.projection.params_dtype)
        if torch.compiler.is_compiling():
            hidden_states = self.norm(hidden_states)
        else:
            # Eager execution inside the opaque MoE runner cannot fuse the
            # native norm. Do not mutate dispatch priority while tracing.
            with ir.ops.rms_norm.set_priority(["vllm_c", "native"]):
                hidden_states = self.norm(hidden_states)
        return self.projection(hidden_states)[0]


class Nemotron4MoE(nn.Module):
    """NT4 latent MoE on the local online-quantization and refit runner."""

    def __init__(
        self,
        config: Nemotron4TextConfig,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.routed_scaling_factor = config.routed_scaling_factor
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.gate = GateLinear(
            config.hidden_size,
            config.n_routed_experts,
            out_dtype=torch.float32,
            force_fp32_compute=True,
            prefix=f"{prefix}.gate",
        )
        self.gate.e_score_correction_bias = nn.Parameter(
            torch.empty(config.n_routed_experts, dtype=torch.float32)
        )
        self.fc1_latent_proj = ReplicatedLinear(
            config.hidden_size,
            config.moe_latent_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1_latent_proj",
        )
        self.fc2_norm = (
            RMSNorm(config.moe_latent_size, eps=config.rms_norm_eps)
            if config.moe_use_norm_before_up_proj
            else nn.Identity()
        )
        self.fc2_latent_proj = ReplicatedLinear(
            config.moe_latent_size,
            config.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2_latent_proj",
        )
        self.shared_experts = (
            Nemotron4MLP(
                config,
                config.hidden_size,
                config.moe_shared_expert_intermediate_size,
                quant_config=quant_config,
                reduce_results=False,
                prefix=f"{prefix}.shared_experts",
            )
            if config.moe_shared_expert_intermediate_size is not None
            else None
        )
        self.experts = FusedMoEFactory(
            num_experts=config.n_routed_experts,
            top_k=self.top_k,
            hidden_size=config.moe_latent_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.experts",
            renormalize=self.top_k > 1,
            activation="relu2_clamp_no_mul",
            activation_clamp_value=config.activation_clamp_value,
            # Logit-space selection replaces the fused sigmoid top-k router and
            # applies the bias and routed_scaling_factor itself.
            custom_routing_function=(
                self.route_logit_space
                if config.moe_router_bias_space == "logit"
                else None
            ),
            scoring_func="sigmoid",
            e_score_correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            shared_experts=self.shared_experts,
            routed_input_transform=self.fc1_latent_proj,
            routed_output_transform=Nemotron4MoEOutput(
                self.fc2_norm, self.fc2_latent_proj
            ),
            router_logits_dtype=torch.float32,
            ckpt_names=("up_proj", "down_proj", None),
        )

    def route_logit_space(
        self,
        hidden_states: torch.Tensor,
        gating_output: torch.Tensor,
        topk: int,
        renormalize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select `topk(logits + bias)`; weight by the unbiased sigmoid scores."""
        logits = gating_output.float()
        topk_ids = torch.topk(
            logits + self.gate.e_score_correction_bias,
            k=topk,
            dim=-1,
            sorted=envs.VLLM_BATCH_INVARIANT,
        )[1]
        topk_weights = logits.gather(1, topk_ids).sigmoid()
        if renormalize:
            topk_weights = topk_weights / (
                topk_weights.sum(dim=-1, keepdim=True) + 1e-20
            )
        return topk_weights * self.routed_scaling_factor, topk_ids

    def forward(self, routed_hidden_states, shared_hidden_states):
        # The routed branch reads the pre-mixer state; shared experts read the
        # post-mixer state. The local runner owns dispatch, reduction and refit.
        router_logits, _ = self.gate(routed_hidden_states)
        latent, _ = self.fc1_latent_proj(routed_hidden_states)
        return self.experts(
            latent, router_logits, shared_experts_input=shared_hidden_states
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded = set()
        other = []
        experts = self.experts.routed_experts
        fused_names = {
            f"experts.{projection}{suffix}": (parameter + target, shard)
            for projection, parameter, shard in (
                ("up_proj", "w13", "w1"),
                ("down_proj", "w2", "w2"),
            )
            for suffix, target in (
                ("", "_weight"),
                ("_scale", "_weight_scale"),
                ("_scale_2", "_weight_scale_2"),
                ("_input_scale", "_input_scale"),
            )
        }
        for name, weight in weights:
            # Fused expert tensors: "experts.{up,down}_proj" (weights) and, for MXFP8
            # checkpoints written with fused experts, "experts.{up,down}_proj_scale".
            if name in fused_names:
                param_name, shard_id = fused_names[name]
                param = getattr(experts, param_name)
                for expert_id, expert_weight in enumerate(weight):
                    param.weight_loader(
                        param,
                        expert_weight,
                        param_name,
                        shard_id,
                        expert_id,
                        return_success=False,
                    )
                loaded.add(f"experts.routed_experts.{param_name}")
            else:
                other.append((name, weight))
        return loaded | AutoWeightsLoader(self).load_weights(other)


@triton.jit
def _wide_residual_kernel(
    streams_ptr,
    update_ptr,
    new_streams_ptr,
    write_logit_ptr,
    retention_logit_ptr,
    read_logit0_ptr,
    norm_weight0_ptr,
    out0_ptr,
    read_logit1_ptr,
    norm_weight1_ptr,
    out1_ptr,
    retention_max_forget,
    eps,
    HIDDEN: tl.constexpr,
    NUM_STREAMS: tl.constexpr,
    NUM_READS: tl.constexpr,
    WRITE: tl.constexpr,
    RETENTION: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One token: optionally write the update into every stream, then read one
    or two sigmoid-weighted mixes of the streams, each through its RMSNorm."""
    token = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    row = token * NUM_STREAMS * HIDDEN + cols
    if WRITE:
        update = tl.load(update_ptr + token * HIDDEN + cols, mask=mask, other=0.0)
        update = update.to(tl.float32)
    mix0 = tl.zeros([BLOCK], dtype=tl.float32)
    mix1 = tl.zeros([BLOCK], dtype=tl.float32)
    for k in tl.static_range(NUM_STREAMS):
        stream = tl.load(streams_ptr + row + k * HIDDEN, mask=mask, other=0.0)
        if WRITE:
            stream = stream.to(tl.float32)
            if RETENTION:
                forget = tl.sigmoid(-tl.load(retention_logit_ptr + k).to(tl.float32))
                stream = stream * (1.0 - retention_max_forget * forget)
            write = 2.0 * tl.sigmoid(tl.load(write_logit_ptr + k).to(tl.float32))
            stream = (stream + update * write).to(new_streams_ptr.dtype.element_ty)
            tl.store(new_streams_ptr + row + k * HIDDEN, stream, mask=mask)
        stream = stream.to(tl.float32)
        mix0 += tl.sigmoid(tl.load(read_logit0_ptr + k).to(tl.float32)) * stream
        if NUM_READS == 2:
            mix1 += tl.sigmoid(tl.load(read_logit1_ptr + k).to(tl.float32)) * stream
    out = token * HIDDEN + cols
    weight = tl.load(norm_weight0_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mix0 *= tl.rsqrt(tl.sum(mix0 * mix0, axis=0) / HIDDEN + eps) * weight
    tl.store(out0_ptr + out, mix0.to(out0_ptr.dtype.element_ty), mask=mask)
    if NUM_READS == 2:
        weight = tl.load(norm_weight1_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mix1 *= tl.rsqrt(tl.sum(mix1 * mix1, axis=0) / HIDDEN + eps) * weight
        tl.store(out1_ptr + out, mix1.to(out1_ptr.dtype.element_ty), mask=mask)


def nemotron4_wide_residual(
    streams: torch.Tensor,
    read_logit0: torch.Tensor,
    norm_weight0: torch.Tensor,
    out0: torch.Tensor,
    eps: float,
    read_logit1: torch.Tensor | None = None,
    norm_weight1: torch.Tensor | None = None,
    out1: torch.Tensor | None = None,
    update: torch.Tensor | None = None,
    write_logit: torch.Tensor | None = None,
    retention_logit: torch.Tensor | None = None,
    retention_max_forget: float = 0.0,
    new_streams: torch.Tensor | None = None,
) -> None:
    """Into `new_streams`, if given, the streams with `update` written through
    `write_logit` (and `retention_logit`); into `out0` (and `out1`), the read of
    those streams through `read_logit0` (`read_logit1`) and an RMSNorm with
    `norm_weight0` (`norm_weight1`)."""
    hidden = out0.shape[-1]
    _wide_residual_kernel[(streams.shape[0],)](
        streams,
        streams if update is None else update,
        streams if new_streams is None else new_streams,
        read_logit0 if write_logit is None else write_logit,
        read_logit0 if retention_logit is None else retention_logit,
        read_logit0,
        norm_weight0,
        out0,
        read_logit0 if read_logit1 is None else read_logit1,
        norm_weight0 if norm_weight1 is None else norm_weight1,
        out0 if out1 is None else out1,
        retention_max_forget,
        eps,
        HIDDEN=hidden,
        NUM_STREAMS=streams.shape[-1] // hidden,
        NUM_READS=1 if out1 is None else 2,
        WRITE=new_streams is not None,
        RETENTION=retention_logit is not None,
        BLOCK=triton.next_power_of_2(hidden),
        num_warps=8,
    )


direct_register_custom_op(
    op_name="nemotron4_wide_residual",
    op_func=nemotron4_wide_residual,
    mutates_args=["out0", "out1", "new_streams"],
)


# Widest token row (per stream) that `_wide_residual_kernel` keeps in registers.
_WIDE_RESIDUAL_MAX_HIDDEN = 16384


def _fuses_wide_residual(streams: torch.Tensor, *norms: RMSNorm) -> bool:
    """Whether `_wide_residual` can read the streams through these norms."""
    return (
        HAS_TRITON
        and streams.is_cuda
        and streams.is_contiguous()
        and norms[0].hidden_size <= _WIDE_RESIDUAL_MAX_HIDDEN
        and all(
            norm.has_weight
            and norm.variance_size_override is None
            and norm.variance_epsilon == norms[0].variance_epsilon
            for norm in norms
        )
    )


def _wide_residual(
    streams: torch.Tensor,
    reads: list[tuple[torch.Tensor, RMSNorm]],
    write: tuple["Nemotron4WideResidualConnection", torch.Tensor] | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The streams, with `write`'s update written through its port if given,
    and their reads through each (read logits, norm) of `reads`.

    One pass over each token's streams, where the reductions Inductor makes of
    the PyTorch ports take several: 2-5x the time at decode batch sizes, where
    either runs a token per thread block.
    """
    outs = [
        torch.empty(
            (streams.shape[0], norm.hidden_size),
            dtype=norm.weight.dtype,
            device=streams.device,
        )
        for _, norm in reads
    ]
    kwargs: dict[str, torch.Tensor | float] = {}
    if len(reads) == 2:
        kwargs.update(read_logit1=reads[1][0], norm_weight1=reads[1][1].weight)
        kwargs.update(out1=outs[1])
    new_streams = streams
    if write is not None:
        port, update = write
        new_streams = torch.empty_like(streams)
        kwargs.update(update=update.contiguous(), new_streams=new_streams)
        kwargs.update(write_logit=port.write_logit)
        kwargs.update(retention_logit=port.retention_logit)
        kwargs.update(retention_max_forget=port.retention_max_forget)
    logit, norm = reads[0]
    torch.ops.vllm.nemotron4_wide_residual(
        streams, logit, norm.weight, outs[0], norm.variance_epsilon, **kwargs
    )
    return new_streams, outs


class Nemotron4WideResidualRead(nn.Module):
    """Mixes the residual streams down to one backbone-width activation."""

    def __init__(self, config: Nemotron4TextConfig) -> None:
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.logit = nn.Parameter(torch.empty(self.num_streams))

    @property
    def read_logits(self) -> torch.Tensor:
        return self.logit

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        streams = streams.unflatten(-1, (self.num_streams, -1))
        factors = torch.sigmoid(self.logit.float()).to(streams.dtype)
        return torch.matmul(factors, streams)

    def read(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        """The read through `norm`."""
        if _fuses_wide_residual(streams, norm):
            return _wide_residual(streams, [(self.logit, norm)])[1][0]
        return norm(self(streams).to(norm.weight.dtype))


class Nemotron4WideResidualConnection(nn.Module):
    """Per-branch read and write ports into the residual streams."""

    def __init__(self, config: Nemotron4TextConfig) -> None:
        super().__init__()
        self.num_streams = config.wide_residual_num_streams
        self.retention_max_forget = config.wide_residual_retention_max_forget
        self.read_logit = nn.Parameter(torch.empty(self.num_streams))
        self.write_logit = nn.Parameter(torch.empty(self.num_streams))
        if config.wide_residual_learned_retention:
            self.retention_logit = nn.Parameter(torch.empty(self.num_streams))
        else:
            self.register_parameter("retention_logit", None)

    @property
    def read_logits(self) -> torch.Tensor:
        return self.read_logit

    def read(self, streams: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        if _fuses_wide_residual(streams, norm):
            return _wide_residual(streams, [(self.read_logit, norm)])[1][0]
        streams = streams.unflatten(-1, (self.num_streams, -1))
        factors = torch.sigmoid(self.read_logit.float()).to(streams.dtype)
        return norm(torch.matmul(factors, streams).to(norm.weight.dtype))

    def write(self, streams: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        """`Y_k = gamma_k X_k + 2 sigmoid(w_k) U` for every stream `k`."""
        streams = streams.unflatten(-1, (self.num_streams, -1))
        update = update.to(streams.dtype).unsqueeze(-2)
        write = 2.0 * torch.sigmoid(self.write_logit.float())
        write = write.to(streams.dtype).unsqueeze(-1)
        if self.retention_logit is not None:
            retention = 1.0 - self.retention_max_forget * torch.sigmoid(
                -self.retention_logit.float()
            )
            streams = streams * retention.to(streams.dtype).unsqueeze(-1)
        return torch.addcmul(streams, update, write).flatten(-2)

    def write_read(
        self,
        streams: torch.Tensor,
        update: torch.Tensor,
        port: "Nemotron4WideResidualConnection",
        norm: RMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The streams after `write(streams, update)`, and their read through
        `port` and `norm`."""
        if _fuses_wide_residual(streams, norm):
            streams, (read,) = _wide_residual(
                streams, [(port.read_logit, norm)], write=(self, update)
            )
            return streams, read
        streams = self.write(streams, update)
        return streams, port.read(streams, norm)


def _read_pair(
    streams: torch.Tensor,
    first: tuple[nn.Module, RMSNorm],
    second: tuple[nn.Module, RMSNorm],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The streams' reads through two (port, norm) pairs, in one pass where the
    ports are wide."""
    (port0, norm0), (port1, norm1) = first, second
    wide = (Nemotron4WideResidualRead, Nemotron4WideResidualConnection)
    if (
        isinstance(port0, wide)
        and isinstance(port1, wide)
        and _fuses_wide_residual(streams, norm0, norm1)
    ):
        _, (read0, read1) = _wide_residual(
            streams, [(port0.read_logits, norm0), (port1.read_logits, norm1)]
        )
        return read0, read1
    return port0.read(streams, norm0), port1.read(streams, norm1)


class Nemotron4PlainResidualRead(nn.Module):
    """Wide-residual read for a block that carries one hidden state.

    The MTP head runs a shortcut-MoE block outside the residual streams, so the
    checkpoint has no read logits and the read is the identity.
    """

    def __init__(self, config: Nemotron4TextConfig | None = None) -> None:
        super().__init__()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def read(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(hidden_states.to(norm.weight.dtype))


class Nemotron4PlainResidualConnection(nn.Module):
    """Ordinary pre-norm residual behind the wide-residual port interface."""

    def __init__(self, config: Nemotron4TextConfig | None = None) -> None:
        super().__init__()

    def read(self, hidden_states: torch.Tensor, norm: RMSNorm) -> torch.Tensor:
        return norm(hidden_states.to(norm.weight.dtype))

    def write(self, hidden_states: torch.Tensor, update: torch.Tensor) -> torch.Tensor:
        return hidden_states + update.to(hidden_states.dtype)

    def write_read(
        self,
        hidden_states: torch.Tensor,
        update: torch.Tensor,
        port: "Nemotron4PlainResidualConnection",
        norm: RMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_states = self.write(hidden_states, update)
        return hidden_states, port.read(hidden_states, norm)


class Nemotron4GDPLayer(nn.Module):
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
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer = Nemotron4GDPMixer(
            config,
            model_config,
            cache_config,
            quant_config,
            prefix=f"{prefix}.mixer",
        )
        self.residual_connection = Nemotron4WideResidualConnection(config)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        branch_input = self.residual_connection.read(streams, self.input_layernorm)
        return self.residual_connection.write(streams, self.mixer(branch_input))


class Nemotron4MLPLayer(nn.Module):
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
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = Nemotron4MLP(
            config,
            config.hidden_size,
            config.intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.residual_connection = Nemotron4WideResidualConnection(config)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        branch_input = self.residual_connection.read(streams, self.input_layernorm)
        return self.residual_connection.write(streams, self.mlp(branch_input))


class Nemotron4AttentionLayer(nn.Module):
    # VLLM_SDSA_CONFIG debug_full_attention: full attention instead of SDSA.
    impl = (
        Nemotron4Attention
        if SDSA_CONFIG.debug_full_attention
        else Nemotron4SparseAttention
    )

    def __init__(
        self, config, layer_idx, model_config, cache_config, quant_config, *_, prefix=""
    ):
        super().__init__()
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = self.impl(
            config, cache_config, quant_config, prefix=f"{prefix}.self_attn"
        )
        self.residual_connection = Nemotron4WideResidualConnection(config)

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        x = self.residual_connection.read(streams, self.input_layernorm)
        return self.residual_connection.write(streams, self.self_attn(x))


class Nemotron4ShortcutMoELayer(nn.Module):
    """Mixer and MoE branches sharing one block.

    The routed branch reads the block input before the mixer writes back, so
    routing never observes the mixer output; the shared branch reads after.
    Subclasses own the mixer and implement `mix`.
    """

    def __init__(
        self,
        config: Nemotron4TextConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        wide_residual: bool = True,
    ) -> None:
        super().__init__()
        # The MTP head reuses this block outside the residual streams, where the
        # ports degenerate to identity reads and ordinary residual adds.
        read_cls = (
            Nemotron4WideResidualRead if wide_residual else Nemotron4PlainResidualRead
        )
        conn_cls = (
            Nemotron4WideResidualConnection
            if wide_residual
            else Nemotron4PlainResidualConnection
        )
        self.shortcut_read = read_cls(config)
        self.shortcut_input_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mixer_residual_connection = conn_cls(config)
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = Nemotron4MoE(
            config,
            quant_config=quant_config,
            parallel_config=parallel_config,
            prefix=f"{prefix}.moe",
        )
        self.shortcut_post_norm = (
            RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if config.moe_shortcut_post_norm
            else None
        )
        self.moe_residual_connection = conn_cls(config)

    def mix(self, hidden_states: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, streams: torch.Tensor) -> torch.Tensor:
        routed_input, mixer_input = _read_pair(
            streams,
            (self.shortcut_read, self.shortcut_input_layernorm),
            (self.mixer_residual_connection, self.input_layernorm),
        )
        mixer_output = self.mix(mixer_input)
        streams, shared_input = self.mixer_residual_connection.write_read(
            streams, mixer_output, self.moe_residual_connection, self.pre_moe_layernorm
        )
        moe_output = self.moe(routed_input, shared_input)
        if self.shortcut_post_norm is not None:
            moe_output = self.shortcut_post_norm(moe_output)
        return self.moe_residual_connection.write(streams, moe_output)


class Nemotron4ShortcutMoEAttentionLayer(Nemotron4ShortcutMoELayer):
    def __init__(
        self,
        config: Nemotron4TextConfig,
        layer_idx: int,
        model_config: ModelConfig | None = None,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        parallel_config: ParallelConfig | None = None,
        prefix: str = "",
        wide_residual: bool = True,
    ) -> None:
        super().__init__(
            config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            parallel_config,
            prefix=prefix,
            wide_residual=wide_residual,
        )
        self.self_attn = Nemotron4AttentionLayer.impl(
            config, cache_config, quant_config, prefix=f"{prefix}.self_attn"
        )

    def mix(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.self_attn(hidden_states)


class Nemotron4MoEAttentionLayer(nn.Module):
    """Attention then MoE on a plain residual.

    The MTP block under `moe_shortcut_disable_mtp`: the routed and shared
    experts both read the post-attention state.
    """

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
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = Nemotron4AttentionLayer.impl(
            config, cache_config, quant_config, prefix=f"{prefix}.self_attn"
        )
        self.pre_moe_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.moe = Nemotron4MoE(
            config,
            quant_config=quant_config,
            parallel_config=parallel_config,
            prefix=f"{prefix}.moe",
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states)
        )
        moe_input = self.pre_moe_layernorm(hidden_states)
        return hidden_states + self.moe(moe_input, moe_input)


class Nemotron4ShortcutMoEGDPLayer(Nemotron4ShortcutMoELayer):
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
        super().__init__(
            config,
            layer_idx,
            model_config,
            cache_config,
            quant_config,
            parallel_config,
            prefix=prefix,
        )
        self.mixer = Nemotron4GDPMixer(
            config, model_config, cache_config, quant_config, prefix=f"{prefix}.mixer"
        )

    def mix(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.mixer(hidden_states)


def check_sdsa_indexer_loaded(model: nn.Module, loaded: set[str]) -> None:
    """Refuse to serve SDSA layers whose indexer the checkpoint did not provide."""
    required = {
        f"{name}.indexer.{projection}.weight"
        for name, module in model.named_modules()
        if isinstance(module, Nemotron4SparseAttention)
        for projection in ("q_proj", "k_proj")
    }
    if missing := required - loaded:
        raise ValueError(
            f"The checkpoint is missing SDSA indexer weights {sorted(missing)}; "
            "for a dense checkpoint serve it with "
            "VLLM_SDSA_CONFIG='{\"debug_full_attention\": true}'."
        )


ALL_LAYER_TYPES = {
    "linear_attention": Nemotron4GDPLayer,
    "mlp": Nemotron4MLPLayer,
    "attn": Nemotron4AttentionLayer,
    "shortcut_moe_attn": Nemotron4ShortcutMoEAttentionLayer,
    "shortcut_moe_gdp": Nemotron4ShortcutMoEGDPLayer,
}


@support_torch_compile
class Nemotron4TextModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: Nemotron4TextConfig = vllm_config.model_config.hf_text_config
        self.config = config
        index_topk = getattr(config, "index_topk", None)
        sdsa = set_top_k(index_topk)
        logger.info_once(
            "SDSA config: %s (top_k from %s)",
            sdsa,
            top_k_source(index_topk),
            scope="global",
        )

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
        )

        def get_layer(prefix: str):
            layer_idx = extract_layer_index(prefix)
            layer_class = ALL_LAYER_TYPES[config.layer_types[layer_idx]]
            return layer_class(
                config,
                layer_idx,
                vllm_config.model_config,
                vllm_config.cache_config,
                vllm_config.quant_config,
                vllm_config.parallel_config,
                prefix=prefix,
            )

        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers, get_layer, prefix=f"{prefix}.layers"
        )
        self.residual_readout = Nemotron4WideResidualRead(config)
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states"], config.hidden_size * config.wide_residual_num_streams
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                inputs_embeds = self.embed_tokens(input_ids)
            # Every block reads and writes the replicated full-width stream.
            streams = inputs_embeds.repeat(1, self.config.wide_residual_num_streams)
            if self.config.residual_in_fp32:
                streams = streams.float()
        else:
            assert intermediate_tensors is not None
            streams = intermediate_tensors["hidden_states"]

        for layer in islice(self.layers, self.start_layer, self.end_layer):
            streams = layer(streams)

        if not get_pp_group().is_last_rank:
            return IntermediateTensors({"hidden_states": streams})

        return self.residual_readout.read(streams, self.norm)


class Nemotron4ForCausalLM(
    nn.Module, SupportsPP, IsHybrid, SupportsMambaPrefixCaching, SupportsReplaySSM
):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "model.language_model.mtp.": None,  # consumed by Nemotron4MTP
            "model.mtp.": None,
            "model.language_model.": "model.",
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
        config = vllm_config.model_config.hf_text_config
        self.quant_config = vllm_config.quant_config
        self.config = config
        self.model = Nemotron4TextModel(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )
        self.lm_head = ParallelLMHead(
            config.vocab_size,
            config.hidden_size,
            quant_config=vllm_config.quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        if config.tie_word_embeddings:
            self.lm_head = self.lm_head.tie_weights(self.model.embed_tokens)
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        result = MambaStateDtypeCalculator.gated_delta_product_state_dtype(
            vllm_config.model_config.dtype,
            vllm_config.cache_config.mamba_cache_dtype,
            vllm_config.cache_config.mamba_ssm_cache_dtype,
        )
        return (
            result + (vllm_config.model_config.dtype,)
            if _hidden_replay_enabled(vllm_config.cache_config)
            else result
        )

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> (
        tuple[tuple[int, int], tuple[int, int, int]]
        | tuple[tuple[int, int], tuple[int, int, int], tuple[int, int]]
    ):
        config = vllm_config.model_config.hf_text_config
        result = MambaStateShapeCalculator.gated_delta_product_state_shape(
            vllm_config.parallel_config.tensor_parallel_size,
            config.gdp_num_groups,
            config.gdp_num_heads,
            config.gdp_key_head_dim,
            config.gdp_head_dim,
            config.gdp_conv_kernel,
            config.gdp_num_householder,
            vllm_config.num_speculative_tokens,
        )
        return (
            result + ((3, config.hidden_size),)
            if _hidden_replay_enabled(vllm_config.cache_config)
            else result
        )

    @classmethod
    def get_mamba_state_copy_func(cls) -> tuple[MambaStateCopyFunc, ...]:
        return MambaStateCopyFuncCalculator.gated_delta_net_state_copy_func()

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        # Workers may request this mapping outside a current-config context.
        # GDP identifies ReplaySSM; ordinary CAKE uses GDN_ATTN.
        base = cls.get_mamba_state_copy_func()
        return {
            kind: base + (get_temporal_copy_spec,)
            if kind == MambaAttentionBackendEnum.GDP
            and envs.VLLM_GDP_REPLAY_HIDDEN_INPUTS
            else base
            for kind in mamba_types
        }

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        if Nemotron4AttentionLayer.impl is Nemotron4Attention:  # no indexer to load
            weights = ((name, w) for name, w in weights if ".indexer." not in name)
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)

    def validate_checkpoint_weights(self, loaded: set[str]) -> None:
        """Called by the checkpoint loader once every checkpoint weight is loaded."""
        check_sdsa_indexer_loaded(self, loaded)
