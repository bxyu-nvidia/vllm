# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Checkpoint context bookkeeping for FlashInfer's hidden-input GDP replay.

The three inputs preceding the canonical SSM state belong to the transferable
KV page. The live ring belongs to the runner. Keep these aligned when importing
a checkpoint, flushing accepted history, and publishing a prefix checkpoint.
"""

from vllm.triton_utils import tl, triton


@triton.jit
def _context_ring_kernel(
    context,
    ring,
    slots,
    starts,
    counts,
    cu,
    history_slots,
    MAPPED: tl.constexpr,
    CS: tl.constexpr,
    RS: tl.constexpr,
    D: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    MODE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    # Padded state pages can place a slot beyond 2**31 elements.
    slot = tl.load(slots + row).to(tl.int64)
    if slot <= 0:
        return
    history = tl.load(history_slots + slot).to(tl.int64) if MAPPED else slot
    if history < 0:
        return
    if MODE == 2 or MODE == 3:
        valid = True if MODE == 3 else tl.load(counts + row) >= 0
        pos = R - 3
    else:
        count = tl.load(counts + slot)
        start = tl.load(starts + slot)
        if MODE == 0:
            valid = count == 0
            pos = start - 3
        else:
            query = tl.load(cu + row + 1) - tl.load(cu + row)
            valid = (query > 0) & (count + query > W)
            pos = start + count - 3
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    c = tl.arange(0, 4)
    mask = valid & (c[:, None] < 3) & (d[None, :] < D)
    cp = context + slot * CS + c[:, None] * D + d[None, :]
    rp = ring + history * RS + ((pos + c[:, None] + R) % R) * D + d[None, :]
    if MODE == 0 or MODE == 3:
        x = tl.load(cp, mask, 0)
        tl.store(rp, x, mask)
    else:
        x = tl.load(rp, mask, 0)
        tl.store(cp, x, mask)


def sync_hidden_context(
    context, ring, slots, starts, counts, cu, window, mode, history_slots=None
):
    """Mode 0: import; 1: flush; 2: materialized prefix; 3: prefill seed."""
    if slots.numel():
        _context_ring_kernel[(slots.numel(), triton.cdiv(context.size(2), 256))](
            context,
            ring,
            slots,
            starts,
            counts,
            cu,
            history_slots,
            history_slots is not None,
            context.stride(0),
            ring.stride(0),
            context.size(2),
            ring.size(1),
            window,
            mode,
            256,
        )


@triton.jit
def _prefill_context_kernel(
    hidden,
    context,
    slots,
    cu,
    has_initial,
    offsets,
    destinations,
    HS: tl.constexpr,
    CS: tl.constexpr,
    D: tl.constexpr,
    CHECKPOINT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    src = tl.load(slots + row).to(tl.int64)
    begin = tl.load(cu + row)
    end = tl.load(cu + row + 1)
    if CHECKPOINT:
        length = tl.load(offsets + row)
        dst = tl.load(destinations + row).to(tl.int64)
    else:
        length = end - begin
        dst = src
    if (src <= 0) | (dst <= 0) | (length <= 0):
        return
    initial = tl.load(has_initial + row)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    c = tl.arange(0, 4)
    pos = length - 3 + c[:, None]
    mask = (c[:, None] < 3) & (d[None, :] < D)
    new = tl.load(hidden + (begin + pos) * HS + d[None, :], mask & (pos >= 0), 0)
    old = tl.load(
        context + src * CS + (pos + 3) * D + d[None, :], mask & (pos < 0) & initial, 0
    )
    # Load all three positions before the in-place shift for a short chunk.
    tl.store(
        context + dst * CS + c[:, None] * D + d[None, :],
        tl.where(pos >= 0, new, old),
        mask,
    )


def store_hidden_prefill_context(
    hidden, context, slots, cu, has_initial, checkpoint=None
):
    grid = (slots.numel(), triton.cdiv(context.size(2), 256))
    if checkpoint is not None:
        _prefill_context_kernel[grid](
            hidden,
            context,
            slots,
            cu,
            has_initial,
            checkpoint.checkpoint_offsets,
            checkpoint.state_indices,
            hidden.stride(0),
            context.stride(0),
            context.size(2),
            True,
            256,
        )
    _prefill_context_kernel[grid](
        hidden,
        context,
        slots,
        cu,
        has_initial,
        None,
        None,
        hidden.stride(0),
        context.stride(0),
        context.size(2),
        False,
        256,
    )
