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


@pytest.mark.parametrize("householder", [1, 2, 3, 4])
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


@pytest.mark.parametrize("length", [1, 2, 3, 17])
@torch.inference_mode()
def test_hidden_replay_prefill_context_survives_checkpoint_import(length):
    """Short chunks shift context safely; a transferred checkpoint bootstraps a ring."""
    from vllm.model_executor.layers.mamba.ops.gdp_hidden_replayssm import (
        store_hidden_prefill_context,
        sync_hidden_context,
    )

    d, pool = 5632, 5
    context = torch.randn(pool, 3, d, device="cuda", dtype=torch.bfloat16)
    initial = context.clone()
    hidden = torch.randn(length * 2, d, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, length, length * 2], device="cuda", dtype=torch.int32)
    has_initial = torch.tensor([True, False], device="cuda")
    checkpoint = SimpleNamespace(
        checkpoint_offsets=torch.tensor([length, 0], device="cuda", dtype=torch.int32),
        state_indices=torch.tensor([3, 0], device="cuda", dtype=torch.int32),
    )
    store_hidden_prefill_context(hidden, context, slots, cu, has_initial, checkpoint)
    expected = torch.cat((initial[1], hidden[:length]))[-3:]
    torch.testing.assert_close(context[1], expected, rtol=0, atol=0)
    torch.testing.assert_close(context[3], expected, rtol=0, atol=0)
    torch.testing.assert_close(
        context[2],
        torch.cat((torch.zeros_like(initial[2]), hidden[length:]))[-3:],
        rtol=0,
        atol=0,
    )
    ring = torch.full((pool, 27, d), float("nan"), device="cuda", dtype=torch.bfloat16)
    starts = torch.zeros(pool, device="cuda", dtype=torch.int32)
    counts = torch.zeros_like(starts)
    imported = slots[:1]
    context[1].copy_(context[3])  # Only canonical tensors survive PD transfer.
    sync_hidden_context(context, ring, imported, starts, counts, cu, 16, 0)
    torch.testing.assert_close(ring[1, -3:], expected, rtol=0, atol=0)


@torch.inference_mode()
def test_hidden_replay_context_addresses_beyond_int32():
    """Padded physical pages must not wrap context or ring addresses at 2**31."""
    from vllm.model_executor.layers.mamba.ops.gdp_hidden_replayssm import (
        store_hidden_prefill_context,
        sync_hidden_context,
    )

    d, pool, stride = 64, 2051, 1 << 20
    elements = (pool - 1) * stride + 8192
    if torch.cuda.mem_get_info()[0] < 2 * elements + (512 << 20):
        pytest.skip("Requires 4.1 GiB for a sparse, padded state pool")
    backing = torch.empty(elements, device="cuda", dtype=torch.bfloat16)
    context = backing.as_strided((pool, 3, d), (stride, d, 1))
    ring = backing.as_strided((pool, 27, d), (stride, d, 1), 4096)
    slot, destination = pool - 2, pool - 1
    context[slot].normal_()
    initial = context[slot].clone()
    hidden = torch.randn(2, d, device="cuda", dtype=torch.bfloat16)
    slots = torch.tensor([slot], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    checkpoint = SimpleNamespace(
        checkpoint_offsets=torch.tensor([2], device="cuda", dtype=torch.int32),
        state_indices=torch.tensor([destination], device="cuda", dtype=torch.int32),
    )
    store_hidden_prefill_context(
        hidden, context, slots, cu, torch.tensor([True], device="cuda"), checkpoint
    )
    expected = torch.cat((initial, hidden))[-3:]
    torch.testing.assert_close(context[slot], expected, rtol=0, atol=0)
    torch.testing.assert_close(context[destination], expected, rtol=0, atol=0)
    starts = torch.zeros(pool, device="cuda", dtype=torch.int32)
    counts = torch.zeros_like(starts)
    for mode in (0, 3):
        ring[slot].fill_(float("nan"))
        sync_hidden_context(context, ring, slots, starts, counts, cu, 16, mode)
        torch.testing.assert_close(ring[slot, -3:], expected, rtol=0, atol=0)
    counts[slot] = 16
    ring[slot, 13:16].normal_()
    expected = ring[slot, 13:16].clone()
    sync_hidden_context(context, ring, slots, starts, counts, cu, 16, 1)
    torch.testing.assert_close(context[slot], expected, rtol=0, atol=0)
    expected = ring[slot, -3:].clone()
    sync_hidden_context(context, ring, slots, None, counts[:1], None, 16, 2)
    torch.testing.assert_close(context[slot], expected, rtol=0, atol=0)


@pytest.mark.parametrize("capture", [False, True])
@torch.inference_mode()
def test_hidden_mixer_decode_rejection_and_canonical_transfer(capture):
    """Exercise the actual vLLM convolution/dispatch and native FI replay together."""
    import math

    import torch.nn.functional as F
    from flashinfer.mamba import allocate_checkpointing_gdp_scratch

    from vllm.model_executor.models.nemotron4 import Nemotron4GDPMixer

    torch.manual_seed(47)
    h, n, d, pool, width, window = 2, 3, 64, 4, 8, 16
    channels = n * h * 192 + h * 128
    bf = {"device": "cuda", "dtype": torch.bfloat16}
    weight = (
        torch.randn(h * 64 + channels + (n + 1) * h, d, device="cuda") / math.sqrt(d)
    ).bfloat16()
    conv_weight = (torch.randn(channels, 1, 4, device="cuda") * 0.3).bfloat16()
    conv = torch.zeros(pool, channels, 10, **bf)
    state = torch.zeros(pool, h, 64, 128, device="cuda")
    context = torch.zeros(pool, 3, d, **bf)
    ring = torch.zeros(pool, 27, d, **bf)
    starts = torch.zeros(pool, device="cuda", dtype=torch.int32)
    counts = torch.zeros_like(starts)
    alog = torch.full((h,), -3.0, device="cuda")
    bias = torch.full((h,), -1.0, device="cuda")
    slots = torch.tensor([1], device="cuda", dtype=torch.int32)
    cu = torch.tensor([0, width], device="cuda", dtype=torch.int32)
    prior_accepted = torch.ones(1, device="cuda", dtype=torch.int32)
    scratch = allocate_checkpointing_gdp_scratch(
        1, d, h, n, window, device=state.device
    )
    mixer = SimpleNamespace(
        kv_cache=(conv, state, context),
        replayssm_cache=(ring,),
        _replayssm_ring_start=starts,
        _replayssm_prev_num_accepted=counts,
        use_hidden_replayssm=True,
        num_spec=7,
        activation="silu",
        num_heads=h,
        num_groups=h,
        num_householder=n,
        head_dim=64,
        key_head_dim=128,
        value_dim=h * 64,
        key_dim=h * 128,
        replayssm_buffer_len=window,
        A_log=alog,
        dt_bias=bias,
        g_clamp_value=20.0,
        in_proj=SimpleNamespace(weight=weight),
        conv1d=SimpleNamespace(weight=conv_weight),
        _hidden_replay_scratch=lambda batch: scratch,
    )
    mixer._split_heads = partial(Nemotron4GDPMixer._split_heads, mixer)
    metadata = SimpleNamespace(
        num_decode_tokens=8,
        num_decodes=1,
        num_prefills=0,
        replayssm_state_indices_d=slots,
        query_start_loc_d=cu,
        num_accepted_tokens=prior_accepted,
    )
    hidden = torch.empty(width, d, **bf)
    mixed = torch.empty(width, channels, **bf)
    a = torch.empty(width, h, **bf)
    b = torch.empty(width, n * h, **bf)
    output = torch.empty(width, h, 64, **bf)

    def run():
        Nemotron4GDPMixer._forward_replayssm(
            mixer, metadata, mixed, b, a, output, hidden
        )

    hidden.zero_()
    mixed.zero_()
    a.zero_()
    b.zero_()
    run()
    graph = None
    if capture:
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
    conv.zero_()
    state.zero_()
    context.zero_()
    ring.zero_()
    expected_state = state[1].clone()
    accepted_context = context[1].clone()
    start = count = 0
    for step in range(64):
        hidden.normal_()
        projected = F.linear(hidden, weight)
        mixed.copy_(projected[:, h * 64 : h * 64 + channels])
        b.copy_(projected[:, -(n + 1) * h : -h])
        a.copy_(projected[:, -h:])
        raw = F.linear(torch.cat((accepted_context, hidden)), weight)[
            :, h * 64 : h * 64 + channels
        ]
        cv = F.silu(
            F.conv1d(raw.T[None].float(), conv_weight.float(), groups=channels)
        )[0].T.bfloat16()
        vv, kk, qq = mixer._split_heads(cv, l2norm_qk=False)
        expected, states = reference(
            expected_state, qq, kk, vv, a, b.reshape(width, n, h), alog, bias
        )
        if graph is None:
            run()
        else:
            graph.replay()
        torch.testing.assert_close(output.float(), expected, atol=3e-4, rtol=0.025)
        accepted = [1, 8, 3, 7, 2, 5][step % 6]
        expected_state = states[accepted - 1]
        accepted_context = torch.cat((accepted_context, hidden[:accepted]))[-3:].clone()
        if count + width > window:
            start = (start + count) % 27
            count = accepted
        else:
            count += accepted
        starts[1] = start
        counts[1] = count
        prior_accepted.fill_(accepted)
        if step in (15, 31, 47):
            dst = torch.tensor([2], device="cuda", dtype=torch.int32)
            Nemotron4GDPMixer.materialize_replayssm(
                mixer, slots, dst, starts[1:2].clone(), counts[1:2].clone()
            )
            torch.testing.assert_close(state[2], expected_state, atol=2e-4, rtol=0.03)
            torch.testing.assert_close(context[2], accepted_context, atol=0, rtol=0)
            # Simulate fresh decode receiving canonical tensors, no replay ring.
            state[1].copy_(state[2])
            context[1].copy_(context[2])
            ring[1].fill_(float("nan"))
            raw_context = F.linear(accepted_context, weight)[
                :, h * 64 : h * 64 + channels
            ]
            conv[1, :, :3].copy_(raw_context.T)
            starts[1] = 0
            counts[1] = 0
            start = count = 0
            prior_accepted.fill_(1)


@pytest.mark.parametrize("hidden_replay", [False, True])
@torch.inference_mode()
def test_materialization_preserves_inactive_slots_after_batch_shrinks(hidden_replay):
    """A previous batch's prefix plan must not overwrite a later slot owner."""
    from flashinfer.mamba import allocate_checkpointing_gdp_scratch

    from vllm.model_executor.models.nemotron4 import Nemotron4GDPMixer

    h, n, d, pool, window, width = 2, 3, 64, 8, 16, 8
    device = "cuda"
    state = torch.randn(pool, h, 64, 128, device=device)
    starts = torch.zeros(pool, device=device, dtype=torch.int32)
    counts = torch.zeros_like(starts)
    bf = dict(device=device, dtype=torch.bfloat16)
    if hidden_replay:
        channels = n * h * 192 + h * 128
        rings = (torch.zeros(pool, window + width + 3, d, **bf),)
        context = torch.randn(pool, 3, d, **bf)
        scratch = allocate_checkpointing_gdp_scratch(
            2, d, h, n, window, device=torch.device(device)
        )
        mixer = SimpleNamespace(
            kv_cache=(torch.zeros(pool, 1, **bf), state, context),
            in_proj=SimpleNamespace(
                weight=torch.randn(h * 64 + channels + (n + 1) * h, d, **bf)
            ),
            conv1d=SimpleNamespace(weight=torch.randn(channels, 1, 4, **bf)),
            A_log=torch.zeros(h, device=device),
            dt_bias=torch.zeros(h, device=device),
            num_householder=n,
            g_clamp_value=20.0,
            _hidden_replay_scratch=lambda batch: tuple(x[:batch] for x in scratch),
        )
    else:
        rings = (
            torch.zeros(pool, h, window + width, n, 128, **bf),
            torch.zeros(pool, h, window + width, n, 64, **bf),
            torch.ones(pool, h, window + width, device=device),
            torch.zeros(pool, h, window + width, n, device=device),
        )
        mixer = SimpleNamespace(kv_cache=(torch.zeros(pool, 1, **bf), state))
    mixer.replayssm_cache = rings
    mixer._replayssm_ring_start = starts
    mixer._replayssm_prev_num_accepted = counts
    mixer.use_hidden_replayssm = hidden_replay
    mixer.replayssm_kind = "gdp"
    mixer.replayssm_buffer_len = window
    mixer.materialize_replayssm = partial(
        Nemotron4GDPMixer.materialize_replayssm, mixer
    )
    table = torch.tensor([[1, 2, 3], [4, 5, 6]], device=device, dtype=torch.int32)
    group = _ReplaySSMGroupContext.create([mixer], table, "align", 64, 2)
    # Simulate a previous two-row batch with a valid pending row-1 checkpoint.
    # The next batch has one row; slot 5 can now belong to a different request.
    group.src_slots[0, 1] = 4
    group.dst_slots[0, 1] = 5
    group.plan_ring_start[1] = 0
    group.plan_flush_count[1] = 0
    original = [tensor[5].clone() for tensor in (*mixer.kv_cache, *rings)]
    ints = lambda values: torch.tensor(values, device=device, dtype=torch.int32)
    for batch in (1, 0):
        group.postprocess(
            idx_mapping=None,
            query_metadata=ints([0, width]),
            query_metadata_is_cumulative=True,
            num_computed_tokens=ints([10]),
            num_computed_is_post_step=False,
            num_accepted_tokens=ints([1]),
            is_prefilling=torch.tensor([False], device=device),
            live_cols=ints([0]),
            num_reqs=batch,
        )
        group.materialize()
        for tensor, before in zip((*mixer.kv_cache, *rings), original):
            torch.testing.assert_close(tensor[5], before, rtol=0, atol=0)


@pytest.mark.parametrize("heads", [1, 10, 40])
@pytest.mark.parametrize("householder", [1, 2, 3, 4])
@pytest.mark.parametrize("tokens,padding", [(0, 0), (1, 160), (33, 0), (129, 160)])
@pytest.mark.parametrize("capture", [False, True])
@torch.inference_mode()
def test_prefill_packing_matches_existing_normalizer(
    heads, householder, tokens, padding, capture
):
    from vllm.model_executor.layers.mamba.ops.gdp_replayssm import (
        gdp_replayssm_prefill_inputs,
    )
    from vllm.third_party.flash_linear_attention.ops.l2norm import (
        USE_DEFAULT_FLA_NORM,
        l2norm_fwd,
    )

    if USE_DEFAULT_FLA_NORM:
        pytest.skip("Packing is disabled when using the alternate FLA normalizer")
    torch.manual_seed(91)
    h, n = heads, householder
    width = n * h * 64 + (n + 1) * h * 128
    mixed = torch.randn(tokens, width + padding, dtype=torch.bfloat16, device="cuda")
    mixed = mixed[:, :width]
    actual = gdp_replayssm_prefill_inputs(mixed, h, n)
    assert [x.shape for x in actual] == [
        (tokens, n, h, 64),
        (tokens, n, h, 128),
        (tokens, h, 128),
    ]
    assert all(x.is_contiguous() for x in actual)
    if not tokens:
        return
    graph = None
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = gdp_replayssm_prefill_inputs(mixed, h, n)
    for _ in range(2):
        mixed.normal_()
        mixed[0].zero_()
        if tokens > 2:
            mixed[1].mul_(1e-12)
            mixed[2].mul_(64)
        before = mixed.clone()
        if graph is None:
            actual = gdp_replayssm_prefill_inputs(mixed, h, n)
        else:
            graph.replay()
        v, k, q = mixed.split([n * h * 64, n * h * 128, h * 128], dim=-1)
        expected = (
            v.contiguous().view(tokens, n, h, 64),
            l2norm_fwd(k.contiguous().view(tokens, n, h, 128)),
            l2norm_fwd(q.contiguous().view(tokens, h, 128)),
        )
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
        torch.testing.assert_close(mixed, before, rtol=0, atol=0)
