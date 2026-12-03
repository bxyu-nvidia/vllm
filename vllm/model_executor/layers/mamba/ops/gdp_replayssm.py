# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GDP replay over a canonical FP32 state and bounded per-token input history."""

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


@triton.jit
def _delta(state, key, value, beta):
    key *= tl.rsqrt(tl.sum(key * key, 0) + 1e-6)
    error = value - tl.sum(state * key[None, :], 1)
    return state + (beta * error)[:, None] * key[None, :]


@triton.jit
def _replay(
    state,
    K,
    V,
    G,
    B,
    slot,
    head,
    start,
    count,
    vi,
    ki,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
):
    for step in range(count):
        ring = (start + step) % R
        state *= tl.load(G + slot * GS + head * R + ring)
        for hh in tl.static_range(N):
            key = tl.load(
                K + slot * KS + ((head * R + ring) * N + hh) * KD + ki,
                ki < KD,
                0,
            ).to(tl.float32)
            value = tl.load(
                V + slot * VS + ((head * R + ring) * N + hh) * VD + vi,
                vi < VD,
                0,
            ).to(tl.float32)
            beta = tl.load(B + slot * BS + (head * R + ring) * N + hh)
            state = _delta(state, key, value, beta)
    return state


@triton.jit
def _decode(
    S,
    K,
    V,
    G,
    B,
    starts,
    committed,
    Q,
    keys,
    values,
    a,
    b,
    A_log,
    dt_bias,
    slots,
    cu,
    output,
    SS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
    WINDOW: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NULL: tl.constexpr,
):
    row, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(slots + row).to(tl.int64)
    begin, end = tl.load(cu + row), tl.load(cu + row + 1)
    if slot == NULL or begin == end:
        return
    vi, ki = tile * BV + tl.arange(0, BV), tl.arange(0, BK)
    state_ptr = S + slot * SS + head * VD * KD + vi[:, None] * KD + ki[None, :]
    mask = (vi[:, None] < VD) & (ki[None, :] < KD)
    state = tl.load(state_ptr, mask, 0).to(tl.float32)
    start, count = tl.load(starts + slot), tl.load(committed + slot)
    state = _replay(
        state,
        K,
        V,
        G,
        B,
        slot,
        head,
        start,
        count,
        vi,
        ki,
        KS,
        VS,
        GS,
        BS,
        H,
        R,
        N,
        KD,
        VD,
    )
    if count + end - begin > WINDOW:
        # Only the accepted history becomes canonical. This window is tentative.
        tl.store(state_ptr, state, mask)
    write_start = (start + count) % R
    decay_scale = tl.exp(tl.load(A_log + head))
    bias = tl.load(dt_bias + head)
    for token in range(begin, end):
        ring = (write_start + token - begin) % R
        x = tl.load(a + token * H + head).to(tl.float32) + bias
        softplus = tl.where(x > 20, x, tl.log(1.0 + tl.exp(x)))
        decay = tl.exp(-decay_scale * softplus)
        state *= decay
        if tile == 0:
            tl.store(G + slot * GS + head * R + ring, decay)
        for hh in tl.static_range(N):
            key = tl.load(
                keys + ((token * N + hh) * H + head) * KD + ki, ki < KD, 0
            ).to(tl.float32)
            value = tl.load(
                values + ((token * N + hh) * H + head) * VD + vi, vi < VD, 0
            ).to(tl.float32)
            beta = tl.sigmoid(tl.load(b + (token * N + hh) * H + head).to(tl.float32))
            state = _delta(state, key, value, beta)
            if tile == 0:
                tl.store(
                    K + slot * KS + ((head * R + ring) * N + hh) * KD + ki, key, ki < KD
                )
                tl.store(B + slot * BS + (head * R + ring) * N + hh, beta)
            tl.store(
                V + slot * VS + ((head * R + ring) * N + hh) * VD + vi, value, vi < VD
            )
        query = tl.load(Q + (token * H + head) * KD + ki, ki < KD, 0).to(tl.float32)
        query *= tl.rsqrt(tl.sum(query * query, 0) + 1e-6) * KD**-0.5
        result = tl.sum(state * query[None, :], 1)
        tl.store(output + (token * H + head) * VD + vi, result, vi < VD)


@triton.jit
def _materialize(
    S,
    K,
    V,
    G,
    B,
    src,
    dst,
    starts,
    counts,
    SS: tl.constexpr,
    KS: tl.constexpr,
    VS: tl.constexpr,
    GS: tl.constexpr,
    BS: tl.constexpr,
    H: tl.constexpr,
    R: tl.constexpr,
    N: tl.constexpr,
    KD: tl.constexpr,
    VD: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NULL: tl.constexpr,
):
    row, head, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    count = tl.load(counts + row)
    source, dest = tl.load(src + row).to(tl.int64), tl.load(dst + row).to(tl.int64)
    if count < 0 or source == NULL or dest == NULL:
        return
    vi, ki = tile * BV + tl.arange(0, BV), tl.arange(0, BK)
    offsets = head * VD * KD + vi[:, None] * KD + ki[None, :]
    mask = (vi[:, None] < VD) & (ki[None, :] < KD)
    state = tl.load(S + source * SS + offsets, mask, 0).to(tl.float32)
    start = tl.load(starts + row)
    state = _replay(
        state,
        K,
        V,
        G,
        B,
        source,
        head,
        start,
        count,
        vi,
        ki,
        KS,
        VS,
        GS,
        BS,
        H,
        R,
        N,
        KD,
        VD,
    )
    tl.store(S + dest * SS + offsets, state, mask)


def _layout(state, rings):
    k, v, g, beta = rings
    _, heads, value_dim, key_dim = state.shape
    return dict(
        SS=state.stride(0),
        KS=k.stride(0),
        VS=v.stride(0),
        GS=g.stride(0),
        BS=beta.stride(0),
        H=heads,
        R=k.shape[2],
        N=k.shape[3],
        KD=key_dim,
        VD=value_dim,
        BK=triton.next_power_of_2(key_dim),
        BV=16,
        NULL=NULL_BLOCK_ID,
    )


def gdp_replayssm_decode(
    state: torch.Tensor,
    rings: tuple[torch.Tensor, ...],
    ring_start: torch.Tensor,
    num_committed: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    slots: torch.Tensor,
    query_start_loc: torch.Tensor,
    output: torch.Tensor,
    logical_window: int,
) -> None:
    """Verify ragged windows without publishing rejected state or mutating cursors."""
    layout = _layout(state, rings)
    _decode[(slots.numel(), layout["H"], triton.cdiv(layout["VD"], 16))](
        state,
        *rings,
        ring_start,
        num_committed,
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        a.contiguous(),
        b.contiguous(),
        A_log,
        dt_bias,
        slots,
        query_start_loc,
        output,
        WINDOW=logical_window,
        **layout,
        num_warps=4,
        enable_fp_fusion=False,
    )


def gdp_replayssm_materialize(
    state: torch.Tensor,
    rings: tuple[torch.Tensor, ...],
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    ring_start: torch.Tensor,
    flush_count: torch.Tensor,
) -> None:
    """Materialize an accepted prefix; negative counts and null slots are no-ops."""
    layout = _layout(state, rings)
    _materialize[(flush_count.numel(), layout["H"], triton.cdiv(layout["VD"], 16))](
        state,
        *rings,
        src_slots,
        dst_slots,
        ring_start,
        flush_count,
        **layout,
        num_warps=4,
        enable_fp_fusion=False,
    )
