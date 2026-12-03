# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Accepted GDP history must survive rejection, ring flushes and prefix snapshots."""

from functools import partial
from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.mamba.ops.gdp_replayssm import (
    gdp_replayssm_decode,
    gdp_replayssm_materialize,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import _ReplaySSMGroupContext


def reference(state, q, k, v, a, b, A_log, bias):
    outputs, states = [], []
    for t in range(q.shape[0]):
        state = (
            state
            * (-A_log.exp() * torch.nn.functional.softplus(a[t].float() + bias)).exp()[
                :, None, None
            ]
        )
        for j in range(k.shape[1]):
            key = k[t, j].float()
            key *= (key.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
            error = v[t, j].float() - (state * key[:, None]).sum(-1)
            state = (
                state
                + (b[t, j].float().sigmoid()[:, None] * error)[:, :, None]
                * key[:, None]
            )
        query = q[t].float()
        query *= (query.square().sum(-1, keepdim=True) + 1e-6).rsqrt() * q.shape[
            -1
        ] ** -0.5
        outputs.append((state * query[:, None]).sum(-1))
        states.append(state.clone())
    return torch.stack(outputs), states


@pytest.mark.parametrize("householder", [1, 2, 4])
@pytest.mark.parametrize("capture", [False, True])
@pytest.mark.parametrize("cache_mode", ["none", "align"])
@pytest.mark.parametrize("vd,window", [(64, 4), (128, 16)])
@torch.inference_mode()
def test_acceptance_replay_and_prefix_materialization(
    householder, capture, cache_mode, vd, window
):
    torch.manual_seed(19)
    device, dtype = "cuda", torch.bfloat16
    heads, kd, width = 2, 128, 3
    blocks, physical = 24, window + width
    state = torch.randn(blocks, heads, vd, kd, device=device) * 0.1
    rings = (
        torch.zeros(
            blocks, heads, physical, householder, kd, device=device, dtype=dtype
        ),
        torch.zeros(
            blocks, heads, physical, householder, vd, device=device, dtype=dtype
        ),
        torch.zeros(blocks, heads, physical, device=device),
        torch.zeros(blocks, heads, physical, householder, device=device),
    )
    starts = torch.zeros(blocks, device=device, dtype=torch.int32)
    committed = torch.zeros_like(starts)
    # Stable live slots 20/21; prefix destinations occupy earlier block columns.
    table = torch.tensor(
        [list(range(1, 11)) + [20], list(range(11, 20)) + [22, 21]],
        device=device,
        dtype=torch.int32,
    )
    mixer = SimpleNamespace(
        kv_cache=(torch.zeros(blocks, 1, device=device), state),
        replayssm_cache=rings,
        _replayssm_ring_start=starts,
        _replayssm_prev_num_accepted=committed,
        replayssm_kind="gdp",
        replayssm_buffer_len=window,
        materialize_replayssm=partial(gdp_replayssm_materialize, state, rings),
    )
    group = _ReplaySSMGroupContext.create([mixer], table, cache_mode, 8, 2)
    slots = torch.tensor([20, 21, 0], device=device, dtype=torch.int32)
    cu = torch.tensor([0, 3, 5, 8], device=device, dtype=torch.int32)
    q = torch.randn(8, heads, kd, device=device, dtype=dtype)
    k = torch.randn(8, householder, heads, kd, device=device, dtype=dtype)
    v = torch.randn(8, householder, heads, vd, device=device, dtype=dtype)
    a = torch.randn(8, heads, device=device, dtype=dtype)
    b = torch.randn(8, householder, heads, device=device, dtype=dtype)
    A_log, bias = torch.randn(heads, device=device), torch.randn(heads, device=device)
    output = torch.zeros(8, heads, vd, device=device, dtype=dtype)

    def forward():
        gdp_replayssm_decode(
            state,
            rings,
            starts,
            committed,
            q,
            k,
            v,
            a,
            b,
            A_log,
            bias,
            slots,
            cu,
            output,
            window,
        )

    forward()  # compile without changing canonical state/cursors
    graph = torch.cuda.CUDAGraph()
    if capture:
        with torch.cuda.graph(graph):
            forward()
    expected = [state[20].clone(), state[21].clone()]
    computed = torch.tensor([6, 4], device=device, dtype=torch.int32)
    null = state[0].clone()
    for step in range(14):
        for tensor in (q, k, v, a, b):
            tensor.normal_()
        old_starts, old_committed = starts.clone(), committed.clone()
        if capture:
            graph.replay()
        else:
            forward()
        torch.testing.assert_close(starts, old_starts)
        torch.testing.assert_close(committed, old_committed)
        accepted = [1 + step % 3, 1 + step % 2]
        snapshots = []
        for row, (begin, end) in enumerate([(0, 3), (3, 5)]):
            ref, histories = reference(
                expected[row],
                q[begin:end],
                k[begin:end],
                v[begin:end],
                a[begin:end],
                b[begin:end],
                A_log,
                bias,
            )
            torch.testing.assert_close(
                output[begin:end].float(), ref, atol=0.002, rtol=0.008
            )
            before = int(computed[row])
            boundary = (before + accepted[row]) // 8 * 8
            if boundary > before:
                snapshots.append(
                    (
                        int(table[row, boundary // 8 - 1]),
                        histories[boundary - before - 1],
                    )
                )
            expected[row] = histories[accepted[row] - 1]
        group.postprocess(
            idx_mapping=None,
            query_metadata=cu[:3],
            query_metadata_is_cumulative=True,
            num_computed_tokens=computed,
            num_computed_is_post_step=False,
            num_accepted_tokens=torch.tensor(
                accepted, device=device, dtype=torch.int32
            ),
            is_prefilling=torch.zeros(2, device=device, dtype=torch.bool),
            live_cols=torch.full((2,), 10, device=device, dtype=torch.int32),
            num_reqs=2,
        )
        group.materialize() if cache_mode == "align" else None
        if cache_mode == "align":
            for slot, ref in snapshots:
                torch.testing.assert_close(state[slot], ref, atol=3e-5, rtol=3e-4)
                assert starts[slot] == committed[slot] == 0
        # Inspect the latest accepted state without modifying the live replay.
        gdp_replayssm_materialize(
            state,
            rings,
            slots[:2],
            torch.tensor([22, 23], device=device, dtype=torch.int32),
            starts[slots[:2]],
            committed[slots[:2]],
        )
        torch.testing.assert_close(
            state[22:24], torch.stack(expected), atol=3e-5, rtol=3e-4
        )
        torch.testing.assert_close(state[0], null, atol=0, rtol=0)
        assert torch.count_nonzero(output[5:]) == 0
        assert all(torch.count_nonzero(ring[0]) == 0 for ring in rings)
        computed += torch.tensor(accepted, device=device, dtype=torch.int32)
