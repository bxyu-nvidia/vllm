# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SDSA must resolve selected logical positions through the core cache group."""

from types import SimpleNamespace

import pytest
import torch

from vllm.config import VllmConfig, set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.v1.attention.backends import sdsa
from vllm.v1.worker.workspace import WorkspaceManager


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="SDSA requires SM10x",
)
@pytest.mark.parametrize("ragged", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@torch.inference_mode()
def test_decode_uses_core_pages_with_graph_replay(monkeypatch, ragged, dtype):
    torch.manual_seed(17)
    rows, heads, dim, top_k = 3, 4, 256, 512
    config = VllmConfig()
    workspace = WorkspaceManager(torch.device("cuda"))
    monkeypatch.setattr(sdsa, "current_workspace_manager", lambda: workspace)
    # Separate indexer and core groups can have entirely unrelated physical IDs.
    core_table = torch.tensor([[2, 3, 4], [5, 6, 7]], device="cuda", dtype=torch.int32)
    request_indices = torch.tensor([0, 0, 1], device="cuda")
    logical = torch.full((rows, top_k), -1, device="cuda", dtype=torch.int32)
    lengths = [129, 128, 63]
    for row, length in enumerate(lengths):
        logical[row, :length] = torch.arange(length, device="cuda")
    counts = torch.empty(rows, device="cuda", dtype=torch.int32)
    pool = torch.randn(8, 1, 64, 2 * dim, device="cuda").to(dtype)
    # A wrong indexer-table lookup hits the poisoned pages.
    pool[:2].fill_(float("nan"))
    query = torch.randn(rows, heads, dim, device="cuda").to(dtype)
    output = torch.empty(rows, heads, dim, device="cuda", dtype=torch.bfloat16)
    empty = torch.empty(0, device="cuda", dtype=torch.int32)
    indexer = sdsa.SdsaIndexerMetadata(
        num_actual_tokens=rows,
        block_table=torch.zeros(rows, 3, device="cuda", dtype=torch.int32),
        num_decodes=rows,
        decode_rows=1,
        decode_request_indices=request_indices if ragged else None,
        query_slots=torch.arange(rows, device="cuda"),
        token_requests=torch.arange(rows, device="cuda", dtype=torch.int32),
        dense_lens=None,
        fused_lens=None,
        fused_ends=empty,
        sample_offsets=empty,
        prefill=None,
    )
    metadata = sdsa.SdsaPagesMetadata(
        num_actual_tokens=rows,
        block_table=core_table if ragged else core_table[request_indices],
    )
    layer = SimpleNamespace(_q_scale_float=1.0, _k_scale_float=1.0, _v_scale_float=1.0)
    with set_current_vllm_config(config):
        impl = sdsa.SdsaAttentionImpl(
            heads,
            dim,
            dim**-0.5,
            1,
            None,
            None,
            "fp8" if dtype == torch.float8_e4m3fn else "auto",
            topk_indices_buffer=logical,
            valid_counts_buffer=counts,
            indexer_name="indexer",
        )

        def run():
            with set_forward_context({"indexer": indexer}, config):
                impl.forward(layer, query, query, query, pool, metadata, output)

        def check():
            expected = []
            for row, length in enumerate(lengths):
                positions = torch.arange(length, device="cuda")
                pages = core_table[request_indices[row], positions // 64].long()
                kv = pool.float()[pages, 0, positions % 64]
                scores = query[row].float() @ kv[:, :dim].T * dim**-0.5
                expected.append(scores.softmax(-1) @ kv[:, dim:])
            torch.testing.assert_close(
                output.float(),
                torch.stack(expected),
                rtol=0.04,
                atol=0.03 if dtype == torch.float8_e4m3fn else 0.008,
            )

        run()
        check()
        workspace.lock()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        query.copy_(-query.float())
        request_indices.copy_(torch.tensor([1, 0, 1], device="cuda"))
        if not ragged:
            metadata.block_table.copy_(core_table[request_indices])
        output.fill_(float("nan"))
        graph.replay()
        check()
