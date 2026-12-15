# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from typing import ClassVar

import torch

from vllm import _custom_ops as ops
from vllm import nm4_switches
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.sdsa_prefill import (
    PAGE,
    SDSA_CONFIG,
    SdsaPrefillPlan,
    _fused,
    _sample_capacity,
    _sample_offsets,
)
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.workspace import current_workspace_manager

SDSA_CORE_HEAD_SIZE = 256


@triton.jit(do_not_specialize=["num_tokens", "num_decodes", "rows", "lo", "hi"])
def _decode_metadata_kernel(
    lengths_ptr,
    token_requests_ptr,
    dense_lens_ptr,
    fused_lens_ptr,
    fused_ends_ptr,
    num_tokens,
    num_decodes,
    rows,
    lo,
    hi,
    BLOCK_SIZE: tl.constexpr,
):
    block = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    tl.store(token_requests_ptr + block, block // rows, mask=block < num_tokens)

    mask = block < num_decodes
    length = tl.load(lengths_ptr + block, mask=mask, other=0)
    fused = (lo <= length) & (length < hi)
    if dense_lens_ptr is not None:
        dense_len = tl.where(fused, 0, length).to(tl.int32)
        tl.store(dense_lens_ptr + block, dense_len, mask=mask)
    if fused_lens_ptr is not None:
        fused_len = tl.where(fused, length, 0).to(tl.int32)
        tl.store(fused_lens_ptr + block, fused_len, mask=mask)
        column = tl.arange(0, 128)[None, :]
        ends = tl.maximum(fused_len[:, None].to(tl.int64) - rows + 1 + column, 0)
        ends = tl.where(column >= rows, 0, ends).to(tl.int32)
        tl.store(
            fused_ends_ptr + block[:, None].to(tl.int64) * 128 + column,
            ends,
            mask=mask[:, None],
        )


def decode_metadata(
    lengths: torch.Tensor,
    rows: int,
    rule: bool | tuple[int, int],
    token_requests: torch.Tensor,
    dense_lens: torch.Tensor,
    fused_lens: torch.Tensor,
    fused_ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Write the token requests, the dense and fused lengths (None for the
    selector `rule` gives no request) and the fused tile ends of `lengths`'
    decode requests of `rows` tokens each, in one launch."""
    num_decodes = len(lengths)
    tokens = token_requests[: num_decodes * rows]
    dense = None if rule is True else dense_lens[:num_decodes]
    fused = None if rule is False else fused_lens[:num_decodes]
    if num_decodes:
        # Lengths are far below 2**63 - 1, so it bounds all of them, as inf does.
        lo, hi = (0, 2**63 - 1) if rule is True else (0, 0) if rule is False else rule
        lo, hi = (min(max(v, -(2**63)), 2**63 - 1) for v in (lo, hi))
        _decode_metadata_kernel[(triton.cdiv(len(tokens), 32),)](
            lengths,
            tokens,
            dense,
            fused,
            fused_ends,
            len(tokens),
            num_decodes,
            rows,
            lo,
            hi,
            BLOCK_SIZE=32,
        )
    return tokens, dense, fused


def decode_metadata_torch(
    lengths: torch.Tensor,
    rows: int,
    rule: bool | tuple[int, int],
    token_requests: torch.Tensor,
    dense_lens: torch.Tensor,
    fused_lens: torch.Tensor,
    fused_ends: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """`decode_metadata` computed with torch ops, the reference path."""
    num_decodes = len(lengths)
    fused = _fused(rule, lengths)
    dense = fused_out = None
    if rule is not True:
        dense = dense_lens[:num_decodes]
        dense.copy_(lengths.masked_fill(fused, 0))
    if rule is not False:
        fused_out = fused_lens[:num_decodes]
        fused_out.copy_(lengths.masked_fill(~fused, 0))
        column = torch.arange(128, device=lengths.device)
        ends = (fused_out[:, None] - rows + 1 + column).clamp(min=0)
        fused_ends[:num_decodes] = ends.masked_fill(column >= rows, 0)
    tokens = token_requests[: num_decodes * rows]
    torch.arange(len(tokens), out=tokens).floor_divide_(rows)
    return tokens, dense, fused_out


class SdsaIndexerBackend(AttentionBackend):
    """The indexer's key cache: packed NVFP4 keys and their scales."""

    @staticmethod
    def get_name() -> str:
        return "SDSA_INDEXER"

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return SdsaIndexerMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [PAGE]

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False


@dataclass
class SdsaPagesMetadata(AttentionMetadata):
    """A step's token count and the request page table for one cache group.

    Indexer and core metadata use this schema but have independent page IDs.
    """

    num_actual_tokens: int
    block_table: torch.Tensor


class SdsaPagesMetadataBuilder(AttentionMetadataBuilder[SdsaPagesMetadata]):
    # CUDA graphs for pure-decode steps, speculative ones included, as DSA's.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaPagesMetadata:
        return SdsaPagesMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
        )


@dataclass
class SdsaIndexerMetadata(SdsaPagesMetadata):
    """Decode requests come first, `decode_rows` tokens each (1 + k with k
    drafts, as DSA's; unequal ones as one-row requests), with their pages in
    `block_table`; the prefill plan covers the rest of the batch. A decode
    request takes the dense or the fused selector (SdsaConfig.decode_fused):
    its length for the one it does not take is 0, and a selector that takes
    none has no lengths. `fused_ends` are its rows' ends in its 128-row tile.
    The step's query tokens go to query rows query_slots: decode tokens to
    their own rows, then prefill tokens to their rows in the plan's tiles."""

    num_decodes: int
    decode_rows: int
    decode_request_indices: torch.Tensor | None
    query_slots: torch.Tensor
    token_requests: torch.Tensor
    dense_lens: torch.Tensor | None
    fused_lens: torch.Tensor | None
    fused_ends: torch.Tensor
    sample_offsets: torch.Tensor
    prefill: SdsaPrefillPlan | None


class SdsaIndexerMetadataBuilder(SdsaPagesMetadataBuilder):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        config, device = self.vllm_config, self.device
        # Decode requests, or their tokens when flattened.
        assert self.reorder_batch_threshold is not None
        rows = config.scheduler_config.max_num_seqs * self.reorder_batch_threshold
        self.token_requests = torch.zeros(rows, dtype=torch.int32, device=device)
        self.decode_slots = torch.arange(rows, dtype=torch.int64, device=device)
        self.dense_lens, self.fused_lens = torch.zeros(2, rows).to(self.token_requests)
        self.fused_ends = torch.zeros(rows, 128).to(self.token_requests)
        capacity = _sample_capacity(config.model_config.max_model_len)
        self.sample_offsets = _sample_offsets(capacity, device)
        self.heads = config.model_config.get_num_attention_heads(config.parallel_config)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaIndexerMetadata:
        common = common_attn_metadata
        # DSA's indexer builder (DeepseekV32IndexerMetadataBuilder) uses this
        # split too. It puts the decode requests first in the batch.
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, num_tokens, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold
        )
        query_lens = torch.diff(common.query_start_loc_cpu)
        rows = int(query_lens[:num_decodes].max()) if num_decodes else 1
        lengths = common.seq_lens[:num_decodes]
        table = common.block_table_tensor[:num_decodes]
        request_indices = None
        if ((query_lens[:num_decodes] != rows) & (query_lens[:num_decodes] > 0)).any():
            # Decodes of unequal lengths: each token a one-row decode of its own
            # length, as DSA's builder flattens them.
            starts = common.query_start_loc[: num_decodes + 1]
            request = torch.arange(num_decodes, device=self.device).repeat_interleave(
                starts.diff(), output_size=num_tokens
            )
            token = torch.arange(num_tokens, device=self.device)
            lengths = lengths[request] - starts[request + 1] + token + 1
            table, num_decodes, rows = table[request], num_tokens, 1
            request_indices = request
        rule = SDSA_CONFIG.fused("decode")
        build_decode_metadata = (
            decode_metadata if nm4_switches.HOST2 else decode_metadata_torch
        )
        tokens, dense_lens, fused_lens = build_decode_metadata(
            lengths,
            rows,
            rule,
            self.token_requests,
            self.dense_lens,
            self.fused_lens,
            self.fused_ends,
        )
        prefill = None
        if num_prefills or rule is not False:
            self.sample_offsets.copy_(
                _sample_offsets(len(self.sample_offsets), self.device)
            )
        if num_prefills:
            requests = slice(common.num_reqs - num_prefills, common.num_reqs)
            seq_lens = common.seq_lens_cpu_upper_bound
            assert seq_lens is not None
            prefill = SdsaPrefillPlan(
                first_row=num_decodes * rows,
                query_lens=tuple(query_lens[requests].tolist()),
                context_lens=tuple(seq_lens[requests].tolist()),
                seq_lens=common.seq_lens[requests],
                block_table=common.block_table_tensor[requests],
                sample_offsets=self.sample_offsets,
                heads=self.heads,
                kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
            )
        return SdsaIndexerMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=table,
            num_decodes=num_decodes,
            decode_rows=rows,
            decode_request_indices=request_indices,
            query_slots=(
                self.decode_slots[: len(tokens)]
                if prefill is None
                else prefill.query_slots
            ),
            token_requests=tokens,
            dense_lens=dense_lens,
            fused_lens=fused_lens,
            fused_ends=self.fused_ends.view(-1),
            sample_offsets=self.sample_offsets,
            prefill=prefill,
        )


class SdsaAttentionBackend(AttentionBackend):
    """Core attention over the tokens the indexer selected, in FlashAttention's
    cache layout; K/V BF16, FP8 E4M3, or packed NVFP4."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        return replace(
            spec,
            num_head_slots=2 * spec.num_kv_heads,
            state_content_bytes=nvfp4_kv_cache_full_dim(spec.head_size),
        )

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]
    # Attention caches the K/V first, with SdsaAttentionImpl.do_kv_cache_update.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [PAGE]  # the indexer's page; the Top-K maps keys to slots with it

    @staticmethod
    def get_name() -> str:
        return "SDSA"

    @staticmethod
    def get_impl_cls() -> type["SdsaAttentionImpl"]:
        return SdsaAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["SdsaPagesMetadataBuilder"]:
        return SdsaPagesMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == SDSA_CORE_HEAD_SIZE

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 10

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        # The core reads each layer's pages as one pool of token rows, so the
        # layer stays outermost and its pages dense.
        # NVFP4 separates K/V head slots and uses HND block-scale swizzling.
        return (KVCacheLayout.LBHNC,)


# The core kernel runs one request per CTA row of its grid (grid z <= 65535).
_CORE_MAX_ROWS = 65535
# The kernel's smaller query tile (Q64). A token's heads may be split into
# requests of at most this many heads each.
_CORE_HEADS_PER_REQUEST = 64
# FlashInfer's recommended trtllm-gen workspace size (decode.py: "The
# recommended size is 128MB"); the launcher's multi-CTA scratch takes it all.
_CORE_WORKSPACE_BYTES = 128 << 20
# Bound selected-token NVFP4 conversion scratch, independent of cache capacity.
_NVFP4_MAX_REQUESTS = 32
_NVFP4_PREFILL_WORKSPACE_BYTES = 256 << 20


class SdsaAttentionImpl(AttentionImpl):
    """MQA over each query's selected tokens. K and V are views of the cache's
    [K | V] rows as page-size-1 pages, so there is no paging and no plan.

    Each phase's core (SdsaConfig) attends in one of three ways. "token": a
    token runs FlashInfer's trtllm-gen head-dim-256 static token-sparse kernel
    as one or more requests, each with an equal share of its heads, whose page
    list is its selected slots, as vLLM's FlashInfer sparse MLA backend
    (FlashInferMLASparseImpl) gives that kernel its selections. "fa4": a token
    is a FlashAttention 4 batch over its selected slots. "union": a group of
    consecutive prefill tokens is an FA4 batch over the union of their
    selections (SdsaPrefillPlan.run), each token's bitmask over it its mask,
    the group's heads in one tile (PackGQA).
    K/V are BF16, FP8 E4M3 or packed NVFP4 with per-tensor scales; for FP8/NVFP4 the
    query arrives quantized by Attention with the layer's q scale, as in vLLM's
    FlashInfer backend.
    """

    supports_quant_query_input = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        *,
        topk_indices_buffer: torch.Tensor,
        valid_counts_buffer: torch.Tensor,
        indexer_name: str,
    ) -> None:
        if num_kv_heads != 1:
            raise ValueError("SDSA requires one KV head")
        if head_size != SDSA_CORE_HEAD_SIZE:
            raise NotImplementedError("SDSA core attention serves head size 256")
        # trtllm_fmha_kernel_launcher.cu: num_qo_heads / num_kv_heads <= 128.
        if num_heads > 128:
            raise NotImplementedError("SDSA core attention serves at most 128 heads")
        if kv_cache_dtype not in SdsaAttentionBackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                f"SDSA core does not support {kv_cache_dtype} K/V"
            )
        if alibi_slopes is not None or sliding_window is not None or sinks is not None:
            raise NotImplementedError(
                "SDSA does not support ALiBi, sliding window, or sinks"
            )
        if logits_soft_cap:
            raise NotImplementedError("SDSA does not support logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("SDSA supports decoder self-attention only")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("SDSA does not support KV sharing")
        self.num_heads = num_heads
        # The fewest core requests per token that each fit the Q64 tile.
        self.requests_per_token = next(
            n
            for n in range(1, num_heads + 1)
            if num_heads % n == 0 and num_heads // n <= _CORE_HEADS_PER_REQUEST
        )
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = 1
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        self.fp8_kv = is_quantized_kv_cache(kv_cache_dtype)
        self.nvfp4_kv = kv_cache_dtype == "nvfp4"
        self.topk_indices_buffer = topk_indices_buffer
        self.valid_counts_buffer = valid_counts_buffer
        self.indexer_name = indexer_name
        self.counter_bytes: int | None = None  # needs the device, known in forward
        drafts = get_current_vllm_config().num_speculative_tokens
        self.decode_core = SDSA_CONFIG.decode(
            heads=num_heads, drafts=drafts, kv_cache_dtype=kv_cache_dtype
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        # (B, 1, N, 2*D) -> ((B, N, 1, D), (B, N, 1, D)), as FlashAttention's.
        if self.nvfp4_kv:
            key_cache, value_cache = kv_cache.transpose(1, 2).chunk(2, dim=-2)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SdsaPagesMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("SDSA does not support fused output quantization")
        from flash_attn.cute.interface import _flash_attn_fwd
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.sdsa.token_sparse import token_sparse_kv_indices

        from vllm.model_executor.layers.attention.sdsa_mask import sdsa_mask_mod

        # Requested before the profiling run returns, so their memory is counted.
        manager = current_workspace_manager()
        workspace = manager.get_persistent(
            "sdsa_core_workspace", (_CORE_WORKSPACE_BYTES,), torch.uint8, zero_init=True
        )
        # Zeroed once; the kernel leaves its split-KV semaphores zeroed.
        if self.counter_bytes is None:
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

            self.counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                _CORE_MAX_ROWS, self.num_heads, num_compute_units(query.device.index)
            )
        counters = manager.get_persistent(
            ("sdsa_core_counters", self.num_heads),
            (self.counter_bytes,),
            torch.uint8,
            zero_init=True,
        )
        # The kernel reads a K and a V slot list per request; ours are one list
        # per token, repeated for each of its requests.
        max_tokens, top_k = self.topk_indices_buffer.shape
        layout = [((max_tokens, 2, top_k), torch.int32), ((max_tokens,), torch.int32)]
        nvfp4_decode_requests = min(max_tokens, _NVFP4_MAX_REQUESTS)
        nvfp4_prefill_requests = min(
            max_tokens,
            _CORE_MAX_ROWS,
            _NVFP4_PREFILL_WORKSPACE_BYTES // (2 * top_k * self.head_size),
        )
        nvfp4_requests = max(nvfp4_decode_requests, nvfp4_prefill_requests)
        if self.nvfp4_kv:
            layout.extend(
                [
                    (
                        (nvfp4_requests * top_k, 1, 1, 2 * self.head_size),
                        torch.float8_e4m3fn,
                    ),
                    ((nvfp4_requests, 2, top_k), torch.int32),
                ]
            )
        scratch = manager.get_simultaneous(*layout)
        block_tables, counts = scratch[:2]
        if self.nvfp4_kv:
            gathered, local_tables = scratch[2:]
        if attn_metadata is None:
            return output.zero_()
        num_tokens = attn_metadata.num_actual_tokens
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        indexer = metadata[self.indexer_name]
        assert isinstance(indexer, SdsaIndexerMetadata)
        decode_tokens = min(indexer.num_decodes * indexer.decode_rows, num_tokens)
        core_table = attn_metadata.block_table
        if indexer.decode_request_indices is not None:
            core_table = core_table[indexer.decode_request_indices]
        prefill = indexer.prefill

        # (B, 1, N, 2*D) -> token rows [K | V]; K and V as (B*N, 1, 1, D) views.
        block_scales = None
        if self.nvfp4_kv:
            key_cache, value_cache = kv_cache.chunk(2, dim=1)
            key_cache, key_scales = nvfp4_split_data_scale(key_cache)
            value_cache, value_scales = nvfp4_split_data_scale(value_cache)
            block_scales = (key_scales, value_scales)
            expected_dtype = torch.float8_e4m3fn
        else:
            kv_cache = kv_cache.transpose(1, 2)
            if kv_cache.stride(0) != kv_cache.shape[1] * kv_cache.stride(1):
                raise RuntimeError("SDSA core attention requires contiguous KV pages")
            rows = kv_cache.reshape(-1, 1, 1, 2 * self.head_size)
            if self.fp8_kv:
                rows = rows.view(torch.float8_e4m3fn)
            expected_dtype = rows.dtype
            key_cache, value_cache = rows.split(self.head_size, dim=-1)
        if query.dtype != expected_dtype:
            raise TypeError("SDSA core attention needs the query in the K/V dtype")
        bmm1_scale, bmm2_scale = self.scale, 1.0
        if self.fp8_kv:
            bmm1_scale *= layer._q_scale_float * layer._k_scale_float
            bmm2_scale = layer._v_scale_float
        if self.nvfp4_kv:
            # NVFP4's normalized range is 6 * 448. Convert selected K/V to
            # FP8 divided by 6, and restore that factor in the BMM scales.
            bmm1_scale *= 6.0
            bmm2_scale *= 6.0

        def flash(q, out, page_table, lengths, **kwargs) -> None:
            # A 0-dim scale expands to stride 0 everywhere; for one row PyTorch
            # calls that contiguous, so FA4 passes it on and CuTe rejects the 0
            # last stride.
            v_descale = (
                layer._v_scale.reshape(1, 1).expand(len(lengths), 1)
                if self.fp8_kv
                else None
            )
            _flash_attn_fwd(
                q,
                key_cache,
                value_cache,
                page_table=page_table,
                seqused_k=lengths,
                softmax_scale=bmm1_scale,
                v_descale=v_descale,
                out=out,
                **kwargs,
            )

        def per_token(core, tokens, slots, lengths) -> None:
            """Each of `tokens` attends to its lengths[t] slots: as an FA4 batch
            whose page table is slots[t] ("fa4"), or as trtllm-gen requests of
            an equal share of its heads, whose K and V lists are slots[r]
            ("token")."""
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = output[tokens].view_as(q)
            keys, values = key_cache, value_cache
            if self.nvfp4_kv:
                from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache

                keys, values = gathered[: len(lengths) * top_k].chunk(2, dim=-1)
                gather_nvfp4_kv_cache(
                    (key_cache, value_cache),
                    block_scales,
                    slots,
                    lengths,
                    out=gathered[: len(lengths) * top_k],
                    block_tables=local_tables[: len(lengths)],
                )
                slots = local_tables[: len(lengths)]
            if core == "fa4":
                flash(q[:, None], out[:, None], slots, lengths, num_splits=0)
                return
            trtllm_batch_decode_with_kv_cache(
                q,
                (keys, values),
                workspace,
                slots,
                lengths,
                top_k,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                out=out,
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counters,
                sparse_top_k=top_k,
            )

        # Each decode token is `split` core requests. The token core splits a
        # token's heads to fit its Q64 tile, only while the split grid has at
        # most one request per SM and fits the table.
        split = self.requests_per_token if self.decode_core == "token" else 1
        if decode_tokens * split > min(
            num_compute_units(query.device.index), max_tokens
        ):
            split = 1
        tokens_per_launch = min(max_tokens, _CORE_MAX_ROWS) // split
        if self.nvfp4_kv:
            tokens_per_launch = min(tokens_per_launch, nvfp4_decode_requests // split)
        for start in range(0, decode_tokens, tokens_per_launch):
            stop = min(start + tokens_per_launch, decode_tokens)
            num_rows = (stop - start) * split
            token_sparse_kv_indices(
                self.topk_indices_buffer[start:stop],
                indexer.token_requests[start:stop],
                core_table,
                block_tables=block_tables,
                seq_lens=counts,
                requests_per_token=split,
            )
            slots = block_tables[:num_rows]
            if self.decode_core == "fa4":
                slots = slots[:, 0]
            per_token(self.decode_core, slice(start, stop), slots, counts[:num_rows])
        if prefill is not None:
            tokens, unions = slice(decode_tokens, num_tokens), prefill.unions
            sizes = self.valid_counts_buffer[: len(unions)]
            if prefill.core == "union":
                flash(
                    query[tokens].view(-1, self.num_heads, self.head_size),
                    output[tokens].view(-1, self.num_heads, self.head_size),
                    unions,
                    sizes,
                    cu_seqlens_q=prefill.batch_starts,
                    max_seqlen_q=prefill.group,
                    mask_mod=sdsa_mask_mod,
                    aux_tensors=[prefill.mask],
                )
            else:  # each one-token group's union is its token's slots
                chunk = nvfp4_prefill_requests if self.nvfp4_kv else _CORE_MAX_ROWS
                for start in range(0, len(unions), chunk):
                    part = slice(start, start + chunk)
                    slots, first = unions[part], decode_tokens + start
                    if prefill.core == "token":  # as the K and the V list
                        slots = block_tables[: len(slots)]
                        slots.copy_(unions[part, None, :top_k])
                    tokens = slice(first, first + len(slots))
                    per_token(prefill.core, tokens, slots, sizes[part])
        return output[:num_tokens]
