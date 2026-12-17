# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP ReplaySSM uses the shared Mamba scheduling and acceptance contract."""

from dataclasses import dataclass, replace
from typing import Any

import torch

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
    prefill_cu_cpu: torch.Tensor | None = None


class GDPAttentionMetadataBuilder(
    BaseMambaAttentionMetadataBuilder[GDPAttentionMetadata]
):
    metadata_cls = GDPAttentionMetadata
    needs_replayssm_ssu_scratch = False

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
        return replace(common, prefill_cu_cpu=cu)
