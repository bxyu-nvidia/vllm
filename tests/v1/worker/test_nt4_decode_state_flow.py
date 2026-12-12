# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU decode transactions with dummy NT4 tensors and prescribed MTP7 acceptance.

Runs the production GDP metadata, mixer, ReplaySSM kernel bodies and V2 acceptance
postprocessing. Only convolution and sparse-attention arithmetic are CPU doubles.
An independent serial oracle sees accepted tokens only. This checks state ownership
and rollback, not GPU code generation, CUDA graphs, eviction/re-prefill or NIXL.
"""

import ast
import inspect
import itertools
import textwrap
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F

from tests.v1.attention.utils import BatchSpec, create_common_attn_metadata
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.layers.mamba.ops import gdp_replayssm, ssu_dispatch
from vllm.model_executor.models import nemotron4
from vllm.v1.attention.backends import sdsa
from vllm.v1.attention.backends.gdp_attn import GDPAttentionMetadataBuilder
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.worker.gpu.model_states import mamba_hybrid

pytestmark = pytest.mark.cpu_test

WIDTH, WINDOW, HEADS, HH, KD, VD = 8, 16, 2, 3, 4, 3
CHANNELS = HH * HEADS * (VD + KD) + HEADS * KD
PAGE, MAX_LEN = 64, 512


@dataclass
class _Pointer:
    tensor: torch.Tensor
    offset: int | torch.Tensor = 0

    def __add__(self, offset):
        return _Pointer(self.tensor, self.offset + offset)


class _EagerLanguage:
    """Only the Triton operations used by GDP replay and scalar commit kernels.

    Loads copy and masked accesses never index out of bounds. Kernels execute
    sequentially, so this cannot detect GPU races or compiler/precision bugs.
    """

    program: tuple[int, ...] = ()
    float32, int32, int64 = torch.float32, torch.int32, torch.int64
    arange, exp, log = (
        staticmethod(torch.arange),
        staticmethod(torch.exp),
        staticmethod(torch.log),
    )
    sigmoid, rsqrt = staticmethod(torch.sigmoid), staticmethod(torch.rsqrt)
    static_range = range = range

    def program_id(self, axis):
        return self.program[axis]

    @staticmethod
    def sum(value, axis):
        return value.sum(dim=axis)

    @staticmethod
    def where(condition, left, right):
        return torch.where(torch.as_tensor(condition, dtype=torch.bool), left, right)

    @staticmethod
    def maximum(left, right):
        return torch.maximum(torch.as_tensor(left), torch.as_tensor(right))

    @staticmethod
    def load(pointer, mask=True, other=0):
        offsets, mask = torch.broadcast_tensors(
            torch.as_tensor(pointer.offset, dtype=torch.int64),
            torch.as_tensor(mask, dtype=torch.bool),
        )
        result = torch.full(offsets.shape, other, dtype=pointer.tensor.dtype)
        result[mask] = pointer.tensor.view(-1)[offsets[mask]]
        return result

    @staticmethod
    def store(pointer, value, mask=True):
        offsets, values, mask = torch.broadcast_tensors(
            torch.as_tensor(pointer.offset, dtype=torch.int64),
            torch.as_tensor(value, dtype=pointer.tensor.dtype),
            torch.as_tensor(mask, dtype=torch.bool),
        )
        pointer.tensor.view(-1)[offsets[mask]] = values[mask]


class _ValueAssignments(ast.NodeTransformer):
    def visit_AugAssign(self, node):
        # Triton values have SSA semantics; torch's +=/*= would instead mutate
        # aliases (notably normalizing a key that must be stored raw for replay).
        assert isinstance(node.target, ast.Name)
        return ast.copy_location(
            ast.Assign(
                targets=[node.target],
                value=ast.BinOp(
                    left=ast.Name(id=node.target.id, ctx=ast.Load()),
                    op=node.op,
                    right=node.value,
                ),
            ),
            node,
        )


def _eager_body(kernel, language):
    function = getattr(kernel, "fn", kernel)
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    definition = tree.body[0]
    assert isinstance(definition, ast.FunctionDef)
    definition.decorator_list = []
    tree = ast.fix_missing_locations(_ValueAssignments().visit(tree))
    namespace = dict(function.__globals__, tl=language)
    # Kernel annotations are Triton types, not relevant to eager execution.
    tree.body.insert(0, ast.ImportFrom("__future__", [ast.alias("annotations")], 0))
    exec(
        compile(ast.fix_missing_locations(tree), inspect.getfile(function), "exec"),
        namespace,
    )
    return namespace[function.__name__]


class _EagerKernel:
    def __init__(self, function, language):
        self.function, self.language = function, language

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            kwargs.pop("num_warps", None)
            kwargs.pop("enable_fp_fusion", None)
            args = [
                _Pointer(arg) if isinstance(arg, torch.Tensor) else arg for arg in args
            ]
            kwargs = {
                key: _Pointer(value) if isinstance(value, torch.Tensor) else value
                for key, value in kwargs.items()
            }
            for program in itertools.product(*(range(n) for n in grid)):
                self.language.program = program
                self.function(*args, **kwargs)

        return launch


@pytest.fixture
def eager_replay(monkeypatch):
    language = _EagerLanguage()
    # Patch helpers first so the copied kernel globals resolve their eager bodies.
    for module, name in (
        (gdp_replayssm, "_delta"),
        (gdp_replayssm, "_replay"),
        (ssu_dispatch, "mamba_state_copy_boundary"),
    ):
        monkeypatch.setattr(module, name, _eager_body(getattr(module, name), language))
    for module, name in (
        (gdp_replayssm, "_decode"),
        (gdp_replayssm, "_materialize"),
        (ssu_dispatch, "_postprocess_replayssm_kernel"),
        (mamba_hybrid, "_scatter_num_accepted_kernel"),
    ):
        monkeypatch.setattr(
            module,
            name,
            _EagerKernel(_eager_body(getattr(module, name), language), language),
        )
    monkeypatch.setattr(
        gdp_replayssm.triton,
        "next_power_of_2",
        lambda n: 1 << (n - 1).bit_length(),
        raising=False,
    )
    monkeypatch.setattr(nemotron4, "causal_conv1d_update", _convolution)
    monkeypatch.setattr(nemotron4, "is_conv_state_dim_first", lambda: True)
    monkeypatch.setattr(sdsa.nm4_switches, "HOST2", False)
    # Exercise both dense and fused selector metadata in one batch.
    monkeypatch.setattr(
        sdsa, "SDSA_CONFIG", replace(sdsa.SDSA_CONFIG, decode_fused=(128, MAX_LEN))
    )


def _convolution(
    x,
    state,
    weight,
    bias,
    activation,
    *,
    conv_state_indices,
    num_accepted_tokens,
    query_start_loc,
    max_query_len,
    out,
):
    """CPU double for the convolution's speculative scratch-buffer ABI."""
    assert bias is None and activation == "silu"
    assert state.shape[-1] == 3 + max_query_len - 1
    for row, slot in enumerate(conv_state_indices.tolist()):
        if slot == 0:
            continue
        begin, end = query_start_loc[row : row + 2].tolist()
        offset = 0 if num_accepted_tokens is None else int(num_accepted_tokens[row]) - 1
        history = state[slot, :, offset : offset + 3].T.clone()
        sequence = torch.cat((history, x[begin:end]))
        for token in range(end - begin):
            out[begin + token] = F.silu(
                (sequence[token : token + 4].T * weight).sum(-1)
            )
        state[slot].copy_(sequence[1:].T)
    return out


def _mixer(width=WIDTH):
    state = torch.randn(5, HEADS, VD, KD) * 0.1
    # Keep initial histories and weights identical across verification widths.
    conv = torch.randn(5, CHANNELS, 3 + WIDTH - 1)[..., : 3 + width - 1].contiguous()
    rings = (
        torch.full((5, HEADS, WINDOW + width, HH, KD), float("nan")),
        torch.full((5, HEADS, WINDOW + width, HH, VD), float("nan")),
        torch.full((5, HEADS, WINDOW + width), float("nan")),
        torch.full((5, HEADS, WINDOW + width, HH), float("nan")),
    )
    mixer = SimpleNamespace(
        num_heads=HEADS,
        num_groups=HEADS,
        num_householder=HH,
        head_dim=VD,
        key_head_dim=KD,
        value_dim=HEADS * VD,
        key_dim=HEADS * KD,
        num_spec=width - 1,
        activation="silu",
        replayssm_kind="gdp",
        use_hidden_replayssm=False,
        replayssm_commit_first_token=False,
        conv1d=SimpleNamespace(weight=torch.randn(CHANNELS, 1, 4) * 0.2),
        kv_cache=(conv, state),
        replayssm_cache=rings,
        _replayssm_ring_start=torch.zeros(5, dtype=torch.int32),
        _replayssm_prev_num_accepted=torch.zeros(5, dtype=torch.int32),
        replayssm_buffer_len=WINDOW,
        A_log=torch.tensor([-2.0, -1.5]),
        dt_bias=torch.tensor([-0.5, 0.5]),
        materialize_replayssm=partial(
            gdp_replayssm.gdp_replayssm_materialize, state, rings
        ),
    )
    mixer._split_heads = partial(nemotron4.Nemotron4GDPMixer._split_heads, mixer)
    return mixer


def _builders(mixer):
    config = SimpleNamespace(
        num_speculative_tokens=mixer.num_spec,
        speculative_config=(
            SimpleNamespace(
                num_speculative_tokens=mixer.num_spec, parallel_drafting=False
            )
            if mixer.num_spec
            else None
        ),
        use_flashinfer_replayssm=True,
        cache_config=SimpleNamespace(
            use_replayssm=True, replayssm_buffer_len=WINDOW, mamba_cache_mode="none"
        ),
        compilation_config=SimpleNamespace(
            max_cudagraph_capture_size=None, cudagraph_mode=CUDAGraphMode.NONE
        ),
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        model_config=SimpleNamespace(
            max_model_len=MAX_LEN, get_num_attention_heads=lambda _: HEADS
        ),
    )
    spec = MambaSpec(
        block_size=128,
        shapes=tuple(t.shape[1:] for t in mixer.kv_cache),
        dtypes=(torch.float32, torch.float32),
        mamba_cache_mode="none",
    )
    args = (spec, ["dummy"], config, torch.device("cpu"))
    return (
        GDPAttentionMetadataBuilder(*args),
        sdsa.SdsaIndexerMetadataBuilder(*args),
        sdsa.SdsaPagesMetadataBuilder(*args),
    )


def _serial(history, state, x, a, b, mixer):
    """Independent per-token oracle, with no ring/cursor/speculation knowledge."""
    sequence = torch.cat((history, x))
    convolved = F.silu(
        F.conv1d(sequence.T[None], mixer.conv1d.weight, groups=CHANNELS)[0].T
    )
    # Deliberately do not reuse the production split or GDP reference helper.
    v, k, q = convolved.split((HH * HEADS * VD, HH * HEADS * KD, HEADS * KD), dim=-1)
    v, k, q = (
        v.reshape(-1, HH, HEADS, VD),
        k.reshape(-1, HH, HEADS, KD),
        q.reshape(-1, HEADS, KD),
    )
    states, outputs = [], []
    for token in range(len(x)):
        decay = torch.exp(-mixer.A_log.exp() * F.softplus(a[token] + mixer.dt_bias))
        state = state * decay[:, None, None]
        for hh in range(HH):
            key = (
                k[token, hh]
                / (k[token, hh].square().sum(-1, keepdim=True) + 1e-6).sqrt()
            )
            prediction = torch.einsum("hvk,hk->hv", state, key)
            error = (v[token, hh] - prediction) * b[token, hh].sigmoid()[:, None]
            state = state + torch.einsum("hv,hk->hvk", error, key)
        query = q[token] / (q[token].square().sum(-1, keepdim=True) + 1e-6).sqrt()
        outputs.append(torch.einsum("hvk,hk->hv", state, query) * KD**-0.5)
        states.append(state.clone())
    return torch.stack(outputs), states


def _read_pages(pool, table, positions):
    return pool[table[positions // PAGE].long(), positions % PAGE]


def _write_pages(pool, table, positions, values):
    pool[table[positions // PAGE].long(), positions % PAGE] = values


def _sparse_attention(query, keys, values):
    scores = (keys @ query).relu()
    selected = scores.topk(min(8, len(keys))).indices
    weights = (values[selected, 0] @ query / query.numel() ** 0.5).softmax(0)
    return selected, weights @ values[selected, 1]


@pytest.mark.parametrize("accepted_drafts", range(WIDTH))
def test_mtp7_decode_state_matches_serial_accepted_tokens(
    eager_replay, accepted_drafts
):
    """Accept 0..7 drafts; rejected suffixes cannot affect subsequent decoding."""
    schedule = [accepted_drafts, 7, 0, 6, 1, 5, 2, 4, 3] * 2
    _run_decode_windows([(n, WIDTH - 1 - n) for n in schedule])


def test_zero_accepted_drafts_matches_non_speculative_decode(eager_replay):
    """Reject all seven drafts repeatedly, including across replay flush/wrap."""
    schedule = [(0, 0)] * (4 * WINDOW)
    speculative = _run_decode_windows(schedule)
    non_speculative = _run_decode_windows(schedule, width=1)
    torch.testing.assert_close(speculative, non_speculative, atol=2e-6, rtol=2e-5)


@torch.inference_mode()
def _run_decode_windows(schedule, *, width=WIDTH):
    torch.manual_seed(107)
    mixer = _mixer(width)
    gdp_builder, indexer_builder, core_builder = _builders(mixer)
    slots = torch.tensor([3, 1], dtype=torch.int32)
    table = slots[:, None].clone()
    group = ssu_dispatch._ReplaySSMGroupContext.create([mixer], table, "none", 128, 2)
    worker = object.__new__(mamba_hybrid.MambaHybridModelState)
    worker._align_mode, worker._use_flashinfer_replayssm = False, True
    worker.recoverssm = None
    worker.num_accepted_tokens_gpu = torch.ones(2, dtype=torch.int32)
    worker._is_prefilling_gpu = worker._is_prefill_tail_gpu = torch.zeros(
        2, dtype=torch.bool
    )
    worker._mamba_ctx = SimpleNamespace(
        is_initialized=True, replayssm=ssu_dispatch.ReplaySSMModelContext([group])
    )
    histories = [mixer.kv_cache[0][slot, :, :3].T.clone() for slot in slots]
    states = [mixer.kv_cache[1][slot].clone() for slot in slots]
    lengths = torch.tensor([61, 125], dtype=torch.int32)
    # Disjoint indexer/core physical maps expose accidental table reuse.
    pages = MAX_LEN // PAGE
    index_tables = torch.arange(1, 2 * pages + 1).reshape(2, pages).int()
    core_tables = index_tables.flip((0, 1)).clone()
    index_pool = torch.full((2 * pages + 1, PAGE, HEADS * VD), float("nan"))
    core_pool = torch.full((2 * pages + 1, PAGE, 2, HEADS * VD), float("nan"))
    reference_keys, reference_kv = [], []
    for request, length in enumerate(lengths.tolist()):
        keys = torch.randn(length, HEADS * VD) * 0.1
        kv = torch.randn(length, 2, HEADS * VD) * 0.1
        reference_keys.append(keys)
        reference_kv.append(kv)
        _write_pages(index_pool, index_tables[request], torch.arange(length), keys)
        _write_pages(core_pool, core_tables[request], torch.arange(length), kv)
    null_state = tuple(t[0].clone() for t in (*mixer.kv_cache, *mixer.replayssm_cache))
    saw_flush = saw_wrap = saw_rejected_overwrite = False
    snapshots = []
    inputs = torch.Generator().manual_seed(108)
    for step, drafts in enumerate(schedule):
        assert all(0 <= n < width for n in drafts)
        order = torch.tensor([1, 0] if step % 2 else [0, 1])
        table.copy_(slots[order, None])
        before_lengths = lengths.clone()
        common = create_common_attn_metadata(
            BatchSpec((lengths[order] + width).tolist(), [width, width]),
            PAGE,
            torch.device("cpu"),
        ).replace(is_prefilling=torch.zeros(2, dtype=torch.bool))
        metadata = gdp_builder.build(
            0,
            common.replace(block_table_tensor=table),
            num_accepted_tokens=(
                worker.num_accepted_tokens_gpu[order] if mixer.num_spec else None
            ),
        )
        indexer = indexer_builder.build(
            0, common.replace(block_table_tensor=index_tables[order])
        )
        core = core_builder.build(
            0, common.replace(block_table_tensor=core_tables[order])
        )
        assert metadata.num_prefills == 0 and metadata.num_decode_tokens == 2 * width
        assert indexer.num_decodes == 2 and indexer.decode_rows == width
        if not mixer.num_spec:
            assert metadata.num_accepted_tokens is None
        # Generate the same target inputs in both runs; only MTP sees the suffix.
        x, a, b = (
            torch.randn(2, WIDTH, *shape, generator=inputs)[:, :width]
            .reshape(2 * width, *shape)
            .contiguous()
            for shape in ((CHANNELS,), (HEADS,), (HH, HEADS))
        )
        output = torch.full((2 * width, HEADS, VD), float("nan"))
        starts, counts = (
            mixer._replayssm_ring_start.clone(),
            mixer._replayssm_prev_num_accepted.clone(),
        )
        nemotron4.Nemotron4GDPMixer._forward_replayssm(mixer, metadata, x, b, a, output)
        # Forward may flush canonical state, but must not commit speculative tokens.
        torch.testing.assert_close(mixer._replayssm_ring_start, starts)
        torch.testing.assert_close(mixer._replayssm_prev_num_accepted, counts)
        # Even zero accepted drafts processes one target input and samples one
        # replacement token: the engine's accepted-position count is drafts + 1.
        accepts = torch.tensor(drafts, dtype=torch.int32) + 1
        request_snapshots = [None, None]
        for row, request in enumerate(order.tolist()):
            span = slice(row * width, (row + 1) * width)
            expected, state_steps = _serial(
                histories[request], states[request], x[span], a[span], b[span], mixer
            )
            torch.testing.assert_close(output[span], expected, atol=2e-6, rtol=2e-5)
            n, old_len = int(accepts[row]), int(before_lengths[request])
            slot = int(slots[request])
            if counts[slot] + width > WINDOW:
                saw_flush = True
                torch.testing.assert_close(
                    mixer.kv_cache[1][slot], states[request], atol=2e-6, rtol=2e-5
                )
            full_history = torch.cat((histories[request], x[span]))
            histories[request] = full_history[n : n + 3].clone()
            states[request] = state_steps[n - 1]
            torch.testing.assert_close(
                mixer.kv_cache[0][slot, :, n - 1 : n + 2].T, histories[request]
            )
            keys = output[span].flatten(1)
            kv = torch.stack((keys * 0.7, keys + x[span, : HEADS * VD]), dim=1)
            expected_keys = expected.flatten(1)
            expected_kv = torch.stack(
                (expected_keys * 0.7, expected_keys + x[span, : HEADS * VD]), dim=1
            )
            positions = torch.arange(old_len, old_len + width)
            if step and worker.num_accepted_tokens_gpu[request] < width:
                assert torch.isfinite(
                    _read_pages(index_pool, indexer.block_table[row], positions[:1])
                ).all()
                saw_rejected_overwrite = True
            _write_pages(index_pool, indexer.block_table[row], positions, keys)
            _write_pages(core_pool, core.block_table[row], positions, kv)
            all_keys = torch.cat((reference_keys[request], expected_keys))
            all_kv = torch.cat((reference_kv[request], expected_kv))
            attention_outputs = []
            for token in range(width):
                if indexer.fused_lens[row] > 0:
                    end = int(indexer.fused_ends.reshape(-1, 128)[row, token])
                else:
                    end = int(indexer.dense_lens[row]) - width + token + 1
                assert end == old_len + token + 1
                assert indexer.token_requests[row * width + token] == row
                visible = torch.arange(end)
                actual_keys = _read_pages(index_pool, indexer.block_table[row], visible)
                actual_kv = _read_pages(core_pool, core.block_table[row], visible)
                torch.testing.assert_close(
                    actual_keys, all_keys[:end], atol=2e-6, rtol=2e-5
                )
                torch.testing.assert_close(
                    actual_kv, all_kv[:end], atol=2e-6, rtol=2e-5
                )
                selected, attended = _sparse_attention(
                    expected_keys[token], actual_keys, actual_kv
                )
                ref_selected, ref_attended = _sparse_attention(
                    expected_keys[token], all_keys[:end], all_kv[:end]
                )
                torch.testing.assert_close(selected, ref_selected)
                torch.testing.assert_close(attended, ref_attended, atol=2e-6, rtol=2e-5)
                attention_outputs.append(attended)
            reference_keys[request], reference_kv[request] = (
                all_keys[: old_len + n],
                all_kv[: old_len + n],
            )
            lengths[request] += n
            valid_positions = torch.arange(int(lengths[request]))
            request_snapshots[request] = (
                mixer.kv_cache[0][slot, :, n - 1 : n + 2].clone(),
                output[span][:n].clone(),
                torch.stack(attention_outputs[:n]),
                _read_pages(
                    index_pool, indexer.block_table[row], valid_positions
                ).clone(),
                _read_pages(core_pool, core.block_table[row], valid_positions).clone(),
            )
        worker._replayssm_query_start_loc = common.query_start_loc
        worker.postprocess_state(order.int(), accepts, lengths)
        torch.testing.assert_close(worker.num_accepted_tokens_gpu[order], accepts)
        assert worker._replayssm_query_start_loc is None
        saw_wrap |= bool((mixer._replayssm_ring_start[slots] < starts[slots]).any())
        # Materialize into separate probe slots without disturbing the live ring.
        mixer.materialize_replayssm(
            slots,
            torch.tensor([2, 4], dtype=torch.int32),
            mixer._replayssm_ring_start[slots],
            mixer._replayssm_prev_num_accepted[slots],
        )
        torch.testing.assert_close(
            mixer.kv_cache[1][[2, 4]], torch.stack(states), atol=2e-6, rtol=2e-5
        )
        snapshots.append(
            (lengths.clone(), mixer.kv_cache[1][[2, 4]].clone(), request_snapshots)
        )
        for tensor, saved in zip((*mixer.kv_cache, *mixer.replayssm_cache), null_state):
            torch.testing.assert_close(tensor[0], saved, equal_nan=True)
    assert saw_flush and saw_wrap
    if width > 1:
        assert saw_rejected_overwrite
    return snapshots
