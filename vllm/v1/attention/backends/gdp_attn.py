# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP ReplaySSM uses the shared Mamba scheduling and acceptance contract."""

from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import AttentionBackend, CommonAttentionMetadata
from vllm.v1.attention.backends.mamba_attn import (
    BaseMambaAttentionMetadata,
    BaseMambaAttentionMetadataBuilder,
)


class GDPAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDP_ATTN"

    @staticmethod
    def get_builder_cls() -> type["GDPAttentionMetadataBuilder"]:
        return GDPAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True


@dataclass
class GDPAttentionMetadata(BaseMambaAttentionMetadata):
    checkpoint_meta: MambaPrefillCheckpointMetadata | None = None
    checkpoint_tokens: torch.Tensor | None = None
    checkpoint_rows: torch.Tensor | None = None
    checkpoint_cu: torch.Tensor | None = None
    checkpoint_cu_cpu: torch.Tensor | None = None
    checkpoint_state_rows: torch.Tensor | None = None
    prefill_cu_cpu: torch.Tensor | None = None


class GDPAttentionMetadataBuilder(
    BaseMambaAttentionMetadataBuilder[GDPAttentionMetadata]
):
    metadata_cls = GDPAttentionMetadata
    needs_replayssm_ssu_scratch = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.checkpoint_builder = MambaPrefillCheckpointBuilder(
            self.vllm_config, self.kv_cache_spec
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
        **kwargs: Any,
    ) -> GDPAttentionMetadata:
        common = super().build(
            common_prefix_len, common_attn_metadata, fast_build, **kwargs
        )
        if not common.num_prefills:
            return common
        first = common.num_decodes
        cu = common_attn_metadata.query_start_loc_cpu[first:] - common.num_decode_tokens
        checkpoint = self.checkpoint_builder.build(
            common_attn_metadata, list(range(first, common.num_reqs))
        )
        if checkpoint is None:
            return replace(common, prefill_cu_cpu=cu)
        assert checkpoint.offsets is not None
        history = self.vllm_config.model_config.hf_text_config.gdp_conv_kernel - 1
        if any(0 < offset < history for offset in checkpoint.offsets):
            raise ValueError(
                f"GDP prefill checkpoints need at least {history} query tokens; "
                "increase --prefix-match-unit to cover convolution history"
            )
        tokens: list[int] = []
        rows: list[int] = []
        checkpoint_cu, state_rows = [0], []
        for row, offset in enumerate(checkpoint.offsets):
            state_rows.append(len(rows) if offset else 0)
            if offset:
                rows.append(row)
                start = int(cu[row])
                tokens.extend(range(start, start + offset))
                checkpoint_cu.append(checkpoint_cu[-1] + offset)
        device = common_attn_metadata.query_start_loc.device

        def upload(data, dtype=torch.int64):
            return async_tensor_h2d(data, dtype=dtype, device=device)

        return replace(
            common,
            checkpoint_meta=checkpoint,
            prefill_cu_cpu=cu,
            checkpoint_tokens=upload(tokens),
            checkpoint_rows=upload(rows),
            checkpoint_cu=upload(checkpoint_cu, torch.int32),
            checkpoint_cu_cpu=torch.tensor(
                checkpoint_cu, dtype=torch.int32, device="cpu"
            ),
            checkpoint_state_rows=upload(state_rows),
        )

    def update_block_table(self, metadata, blk_table, slot_mapping):
        updated = super().update_block_table(metadata, blk_table, slot_mapping)
        if metadata.checkpoint_meta is None:
            return updated
        return replace(
            updated,
            checkpoint_meta=metadata.checkpoint_meta.regather_state_indices(blk_table),
        )
