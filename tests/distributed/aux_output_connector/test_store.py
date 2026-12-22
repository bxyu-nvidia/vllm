# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from contextlib import nullcontext
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    AuxOutputSchedulerConnector,
    AuxRequestOutput,
    PackedBlockHashes,
)
from vllm.distributed.aux_output_connector.mooncake_store import (
    MooncakeBlockObjectStore,
)
from vllm.distributed.aux_output_connector.routed_experts import (
    RoutedExpertsBuffer,
    materialize_routed_experts,
    publish_routed_experts,
    routed_experts_keys,
)
from vllm.distributed.aux_output_connector.store import (
    BackgroundBlockObjectStore,
    BlockObject,
    BlockObjectStore,
    BlockObjectStoreError,
)
from vllm.distributed.aux_output_connector.worker import (
    AuxOutputWorkerConnector,
)
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
)
from vllm.v1.core.sched.output import CachedRequestData, SchedulerOutput
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.worker.gpu import async_utils
from vllm.v1.worker.gpu.sample.output import SamplerOutput

pytestmark = pytest.mark.cpu_test

_SHAPE = (3, 2)
_DTYPE = np.dtype("uint8")
_BLOCK_SIZE = 4


def test_background_store_publishes_without_blocking_caller():
    started = threading.Event()
    release = threading.Event()
    underlying = Mock()

    def put(*_args, **_kwargs):
        started.set()
        release.wait()

    underlying.put.side_effect = put
    store = BackgroundBlockObjectStore(underlying, max_pending_batches=1)

    store.put([BlockObject("key", b"value")])
    assert started.wait(timeout=1)
    release.set()
    store.close()

    underlying.close.assert_called_once_with()


def _make_connector():
    return AuxOutputSchedulerConnector()


@dataclass
class _Execution:
    request_id: str
    token_start: int
    num_tokens: int
    emit_start: int
    block_hashes: list[bytes] | PackedBlockHashes


@dataclass
class _WorkerStep:
    metadata: AuxOutputConnectorMetadata
    executions: list[_Execution]


@dataclass
class _SchedulerRequest:
    request_id: str
    block_hashes: list[bytes]
    num_tokens: int
    num_output_tokens: int = 1
    num_computed_tokens: int = 0
    num_in_flight_tokens: int = 0
    finished: bool = False
    use_capture_handoff: bool = False
    sampling_params: SimpleNamespace = field(
        default_factory=lambda: SimpleNamespace(routed_experts_prompt_start=0)
    )

    @property
    def num_prompt_tokens(self) -> int:
        return self.num_tokens - self.num_output_tokens

    def is_finished(self) -> bool:
        return self.finished


def _request_metadata(
    request_id: str,
    token_start: int,
    num_tokens: int,
    emit_start: int,
    block_hashes,
) -> _Execution:
    return _Execution(request_id, token_start, num_tokens, emit_start, block_hashes)


def _metadata(
    generation: int,
    requests: list[_Execution],
    finished_requests: dict[str, list[bytes] | PackedBlockHashes],
    hash_updates: dict[str, list[bytes] | PackedBlockHashes] | None = None,
) -> _WorkerStep:
    block_hashes = {
        request.request_id: request.block_hashes
        for request in requests
        if request.block_hashes
    }
    if hash_updates:
        block_hashes.update(
            (request_id, hashes)
            for request_id, hashes in hash_updates.items()
            if hashes
        )
    block_hashes.update(
        (request_id, hashes)
        for request_id, hashes in finished_requests.items()
        if hashes
    )
    return _WorkerStep(
        AuxOutputConnectorMetadata(
            generation,
            {request.request_id: request.emit_start for request in requests},
            block_hashes,
            tuple(finished_requests),
        ),
        requests,
    )


def _execution_ranges(metadata, request_ids):
    by_request = {request.request_id: request for request in metadata.executions}
    token_starts = tuple(
        by_request[request_id].token_start for request_id in request_ids
    )
    num_tokens = tuple(by_request[request_id].num_tokens for request_id in request_ids)
    return token_starts, num_tokens


def _begin_step(worker: AuxOutputWorkerConnector, step: _WorkerStep) -> None:
    worker.begin_step(step.metadata)


def _make_worker(
    max_num_seqs: int,
    max_num_batched_tokens: int | None = None,
    max_concurrent_batches: int = 2,
    max_store_blocks: int | None = None,
    capture_handoff: bool = False,
) -> AuxOutputWorkerConnector:
    object_nbytes = _BLOCK_SIZE * int(np.prod(_SHAPE))
    store = _make_store(
        max_bytes=(
            1 << 20 if max_store_blocks is None else max_store_blocks * object_nbytes
        ),
        object_nbytes=object_nbytes,
    )
    worker = object.__new__(AuxOutputWorkerConnector)
    worker._store = store
    worker._buffer = RoutedExpertsBuffer(
        _DTYPE,
        _SHAPE,
        _BLOCK_SIZE,
        max_num_seqs,
        max_num_batched_tokens or max_num_seqs * _BLOCK_SIZE,
        max_concurrent_batches,
    )
    worker._requests = {}
    worker._generation = 0
    worker._shared_store = None
    worker._use_capture_handoff = capture_handoff
    worker._is_output_rank = True
    if capture_handoff:
        store.close()
        worker._store = None
        worker._buffer = None
    worker._step_metadata = None
    worker._pending_outputs = []
    worker._lock = threading.Lock()
    worker._max_concurrent_batches = max_concurrent_batches
    return worker


def test_worker_rejects_metadata_generation_rollback():
    worker = _make_worker(1)
    _begin_step(worker, _metadata(1, [], {}))

    with pytest.raises(AssertionError, match="generation moved backwards"):
        _begin_step(worker, _metadata(0, [], {}))

    worker.close()


def test_worker_rejects_run_and_finish_in_one_step():
    worker = _make_worker(1)
    request = _request_metadata("request", 0, 1, 0, [])
    metadata = _metadata(
        0,
        [request],
        {"request": []},
    )

    with pytest.raises(AssertionError, match="cannot run and finish"):
        _begin_step(worker, metadata)

    worker.close()


def _input_batch(request_ids, token_starts, query_start_loc):
    return SimpleNamespace(
        req_ids=request_ids,
        num_computed_tokens_np=token_starts,
        query_start_loc_np=query_start_loc,
    )


def test_non_output_rank_skips_capture_snapshot():
    worker = object.__new__(AuxOutputWorkerConnector)
    worker._store = None
    worker._buffer = None
    worker._capturer = Mock()
    worker._step_metadata = Mock()
    worker._is_output_rank = False
    assert worker.prepare_output(_input_batch([], np.array([]), np.array([]))) is None
    worker._capturer.snapshot_routing_data.assert_not_called()


def test_worker_skips_aux_outputs_for_internal_warmup_step():
    worker = _make_worker(1)
    worker._capturer = Mock()

    worker.begin_step(None)

    assert worker.prepare_output(_input_batch([], np.array([]), np.array([]))) is None
    worker._capturer.snapshot_routing_data.assert_not_called()
    worker.close()


def test_next_step_does_not_consume_pending_output(monkeypatch):
    """begin_step must not wait for or consume an unconsumed step output."""
    event = Mock()
    monkeypatch.setattr(torch.cuda, "Event", lambda **kwargs: event)
    monkeypatch.setattr(async_utils, "stream", lambda *args: nullcontext())
    worker = _make_worker(1)
    worker.begin_step(
        _metadata(0, [_request_metadata("request", 0, 1, 0, [])], {}).metadata
    )
    rows = torch.ones((1, *_SHAPE), dtype=torch.uint8)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = rows
    process_output = Mock(wraps=worker.process_output)
    monkeypatch.setattr(worker, "process_output", process_output)
    pending = worker.prepare_output(
        _input_batch(["request"], np.array([0]), np.array([0, 1]))
    )
    assert pending is not None
    output = async_utils.AsyncOutput(
        ModelRunnerOutput(["request"], {"request": 0}),
        SamplerOutput(
            torch.tensor([[7]]), None, None, None, num_rejected=torch.tensor([0])
        ),
        torch.tensor([1]),
        Mock(),
        Mock(),
        check_ep_fault=False,
        pending_aux_output=pending,
    )
    event.record.assert_called_once()
    assert worker._pending_outputs == [pending]

    worker.begin_step(_metadata(0, [], {}).metadata)
    process_output.assert_not_called()
    assert worker._pending_outputs == [pending]

    result = output.get_output()

    assert result.sampled_token_ids == [[7]]
    np.testing.assert_array_equal(
        result.aux_output_connector_output["request"].rows, rows.numpy()
    )
    process_output.assert_called_once()
    assert worker._pending_outputs == []
    worker.close()


@pytest.mark.parametrize("capture_handoff", [False, True])
@pytest.mark.parametrize("num_pending", [1, 2])
def test_finished_request_teardown_waits_for_pending_output(
    num_pending, capture_handoff
):
    """Terminal cleanup waits for every outstanding output, not just the first."""
    worker = _make_worker(1, capture_handoff=capture_handoff)
    rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, *_SHAPE)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    pending_outputs = []
    for i in range(num_pending):
        request = _request_metadata("request", 4 * i, 4, 4 * i, [bytes([i]) * 4])
        worker.begin_step(_metadata(0, [request], {}).metadata)
        pending = worker.prepare_output(
            _input_batch(["request"], np.array([4 * i]), np.array([0, 4]))
        )
        assert pending is not None
        pending.enqueue_cpu_copy(np.array([1]), np.array([0]))
        pending_outputs.append(pending)

    # The next step finishes the request while its output is unconsumed.
    worker.begin_step(_metadata(0, [], {"request": []}).metadata)
    assert "request" in worker._requests

    for i, pending in enumerate(pending_outputs):
        output = worker.process_output(pending)
        np.testing.assert_array_equal(output["request"].rows, rows)
        if i + 1 < num_pending:
            assert "request" in worker._requests
            if not capture_handoff:
                assert worker._store._references
    assert "request" not in worker._requests
    # The finished request's store keys must be released after commit.
    if not capture_handoff:
        assert not worker._store._references
    worker.close()


def test_pending_outputs_bounded_by_max_concurrent_batches():
    worker = _make_worker(1, max_concurrent_batches=2)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.side_effect = lambda num_rows: torch.zeros(
        (num_rows, *_SHAPE), dtype=torch.uint8
    )
    metadata = _metadata(0, [_request_metadata("request", 0, 1, 0, [])], {}).metadata
    batch = _input_batch(["request"], np.array([0]), np.array([0, 1]))
    for _ in range(2):
        worker.begin_step(metadata)
        assert worker.prepare_output(batch) is not None

    worker.begin_step(metadata)
    with pytest.raises(AssertionError, match="not consumed in order"):
        worker.prepare_output(batch)

    worker.close()


def test_worker_rejects_invalid_rejected_token_count():
    worker = _make_worker(1)
    metadata = _metadata(
        0,
        [_request_metadata("request", 0, 1, 0, [])],
        {},
    )
    with pytest.raises(AssertionError, match="rejected-token count is invalid"):
        _process_output(
            worker,
            metadata,
            np.zeros((1, *_SHAPE), dtype=_DTYPE),
            ["request"],
            np.array([-1]),
            token_starts=(0,),
            num_tokens=(1,),
        )
    assert worker._pending_outputs == []

    worker.close()


def _process_output(
    worker,
    step,
    rows,
    request_ids,
    num_rejected,
    num_sampled=None,
    *,
    token_starts=None,
    num_tokens=None,
    query_start_loc=None,
):
    if num_sampled is None:
        num_sampled = np.ones(len(request_ids), dtype=np.int32)
    if token_starts is None or num_tokens is None:
        assert isinstance(step, _WorkerStep)
        token_starts, num_tokens = _execution_ranges(step, request_ids)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    metadata = step.metadata if isinstance(step, _WorkerStep) else step
    worker.begin_step(metadata)
    if query_start_loc is None:
        query_start_loc = np.concatenate(
            (np.zeros(1, dtype=np.int32), np.cumsum(num_tokens, dtype=np.int32))
        )
    pending = worker.prepare_output(
        _input_batch(request_ids, np.asarray(token_starts), query_start_loc)
    )
    assert pending is not None
    pending.enqueue_cpu_copy(num_sampled, num_rejected)
    return worker.process_output(pending)


def test_worker_ignores_cudagraph_query_padding():
    worker = _make_worker(2)
    logical = np.arange(2 * 3 * 2, dtype=np.uint8).reshape(2, 3, 2)
    metadata = _metadata(
        0,
        [
            _request_metadata("first", 0, 1, 0, []),
            _request_metadata("second", 0, 1, 0, []),
        ],
        {},
    )

    output = _process_output(
        worker,
        metadata,
        logical,
        ["first", "second"],
        np.zeros(2, dtype=np.int32),
        query_start_loc=np.array([0, 1, 2, 2], dtype=np.int32),
    )

    np.testing.assert_array_equal(output["first"].rows, logical[:1])
    np.testing.assert_array_equal(output["second"].rows, logical[1:])
    worker.close()


def test_mtp_mixed_acceptance_keeps_only_target_routes() -> None:
    """Five drafts per request, rejection rollback, batch reorder and graph padding.

    Model math is omitted: this exercises the real snapshot, acceptance filtering,
    request cursors and block buffering using identifiable target-route rows.
    """
    worker = _make_worker(3, max_num_batched_tokens=24)
    capturer = RoutedExpertsCapturer.__new__(RoutedExpertsCapturer)
    capturer.device_buffer = torch.empty((24, *_SHAPE), dtype=torch.int32)
    capturer.output_dtype = torch.uint8
    worker._capturer = capturer
    logical = {
        name: np.arange(12 * 6, dtype=np.uint8).reshape(12, *_SHAPE) + i * 75
        for i, name in enumerate(("none", "some", "all"))
    }
    cursors = dict.fromkeys(logical, 0)
    emitted: dict[str, list[np.ndarray]] = {name: [] for name in logical}
    try:
        for step, (names, accepted) in enumerate(
            [(["none", "some", "all"], [0, 2, 5]), (["all", "none", "some"], [0, 5, 2])]
        ):
            # Rejected positions, graph padding and the subsequent draft forward
            # use poison values absent from the accepted target rows.
            capturer.device_buffer.fill_(250)
            expected = {}
            for index, (name, count) in enumerate(zip(names, accepted)):
                start = cursors[name]
                rows = logical[name][start : start + count + 1]
                capturer.device_buffer[index * 6 : index * 6 + len(rows)] = (
                    torch.from_numpy(rows)
                )
                expected[name] = rows.copy()
            metadata = _metadata(
                0,
                [
                    _request_metadata(name, step * 6, 6, cursors[name], [])
                    for name in names
                ],
                {},
            )
            worker.begin_step(metadata.metadata)
            pending = worker.prepare_output(
                _input_batch(names, np.full(3, step * 6), np.array([0, 6, 12, 18, 24]))
            )
            assert pending is not None
            # The target snapshot must remain stable across another forward.
            capturer.device_buffer.fill_(251)
            pending.enqueue_cpu_copy(np.array(accepted) + 1, 5 - np.array(accepted))
            output = pending.process_output()
            assert set(output) == set(names)
            for name in names:
                assert output[name].token_start == cursors[name]
                np.testing.assert_array_equal(output[name].rows, expected[name])
                emitted[name].append(output[name].rows.copy())
                cursors[name] += len(expected[name])
                assert worker._requests[name].capture_cursor == cursors[name]
        for name in logical:
            np.testing.assert_array_equal(
                np.concatenate(emitted[name]), logical[name][: cursors[name]]
            )
    finally:
        worker.close()


def test_worker_rejects_scheduler_emit_cursor_ahead():
    worker = _make_worker(1)
    _begin_step(
        worker,
        _metadata(
            0,
            [_request_metadata("request", 0, 1, 0, [])],
            {},
        ),
    )

    with pytest.raises(AssertionError, match="Scheduler emit cursor moved ahead"):
        _begin_step(
            worker,
            _metadata(
                0,
                [_request_metadata("request", 1, 1, 1, [])],
                {},
            ),
        )

    worker.close()


@pytest.mark.parametrize(
    "routing",
    [
        np.zeros((1, _SHAPE[0], _SHAPE[1] + 1), dtype=_DTYPE),
        np.zeros((1, *_SHAPE), dtype=np.int32),
    ],
    ids=["shape", "dtype"],
)
def test_worker_rejects_mismatched_capture_profile(routing):
    worker = _make_worker(1)
    metadata = _metadata(
        0,
        [_request_metadata("request", 0, 1, 0, [])],
        {},
    )

    with pytest.raises(AssertionError, match="capture profile changed"):
        _process_output(
            worker,
            metadata,
            routing,
            ["request"],
            np.array([0]),
        )
    worker.close()


@pytest.mark.parametrize(
    ("initial_start", "initial_rows", "invalid_start"),
    [
        (4, [4, 5, 6], 6),
        (0, [0], 2),
        (None, [], 3),
    ],
    ids=["overlap", "gap", "unaligned-initial-capture"],
)
def test_logical_buffer_rejects_noncontiguous_capture(
    initial_start, initial_rows, invalid_start
):
    buffer = RoutedExpertsBuffer(np.dtype("uint8"), (1,), 4, 1, 4, 1)
    if initial_start is not None:
        rows = np.asarray(initial_rows, dtype=np.uint8).reshape(-1, 1)
        assert buffer.capture("request", initial_start, rows) == []

    with pytest.raises(AssertionError, match="not contiguous"):
        buffer.capture(
            "request", invalid_start, np.array([[invalid_start]], dtype=np.uint8)
        )


def test_logical_buffer_captures_one_row_per_decode_step():
    buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, 1, 8, 2)
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=_DTYPE).reshape(_BLOCK_SIZE, 3, 2)

    completed = []
    for step in range(_BLOCK_SIZE):
        completed += buffer.capture("request", step, logical[step : step + 1])

    assert len(completed) == 1
    np.testing.assert_array_equal(completed[0][1], logical)


def test_logical_buffer_copies_borrowed_block_when_retained():
    buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, 1, 4, 2)
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=_DTYPE).reshape(_BLOCK_SIZE, *_SHAPE)

    expected = logical.copy()
    completed = buffer.capture("request", 0, logical)
    retained = buffer.retain_block(completed[0][1])
    logical[:] = 0

    assert not np.shares_memory(retained, logical)
    np.testing.assert_array_equal(retained, expected)
    buffer.release_block(retained)


def _make_store(
    *,
    max_bytes: int = 1 << 20,
    object_nbytes: int = 4,
):
    return BlockObjectStore(
        max_bytes=max_bytes,
        object_nbytes=object_nbytes,
    )


def test_publish_routed_experts_publishes_full_blocks():
    store = _make_store(object_nbytes=_BLOCK_SIZE * int(np.prod(_SHAPE)))
    buffer = RoutedExpertsBuffer(_DTYPE, _SHAPE, _BLOCK_SIZE, 1, 8, 2)
    logical = np.arange(8 * 3 * 2, dtype=np.uint8).reshape(8, 3, 2)
    hashes = [b"a" * 32, b"b" * 32]
    keys = routed_experts_keys(hashes, "0")
    blocks = buffer.capture("request", 0, logical)
    publish_routed_experts(
        store,
        batches=[(keys, blocks)],
        block_size=_BLOCK_SIZE,
    )
    expected = logical.copy()
    logical[:] = 0

    np.testing.assert_array_equal(
        materialize_routed_experts(
            store,
            keys,
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        expected,
    )
    store.close()


def test_worker_data_plane_publishes_blocks_and_reuses_prefix():
    worker = _make_worker(2)

    hashes = [b"a" * 32, b"b" * 32, b"c" * 32]
    logical = np.arange(10 * 3 * 2, dtype=np.uint8).reshape(10, 3, 2)
    first = _metadata(
        generation=0,
        requests=[_request_metadata("first", 0, 8, 0, hashes)],
        finished_requests={},
    )
    output = _process_output(worker, first, logical[:8], ["first"], np.array([0]))
    assert output is not None
    np.testing.assert_array_equal(output["first"].rows, logical[:8])

    second = _metadata(
        generation=0,
        requests=[_request_metadata("second", 8, 2, 0, hashes)],
        finished_requests={"first": []},
    )
    output = _process_output(worker, second, logical[8:], ["second"], np.array([0]))
    assert output is not None
    np.testing.assert_array_equal(output["second"].rows, logical)
    worker.close()


@pytest.mark.parametrize("reuse_worker", [True, False], ids=["local", "remote"])
def test_prefix_routes_are_available_only_on_the_worker_that_computed_them(
    reuse_worker: bool,
) -> None:
    """Identical KV hashes do not move auxiliary rows to a different engine."""
    producer = _make_worker(1)
    consumer = producer if reuse_worker else _make_worker(1)
    hashes = [b"a" * 32, b"b" * 32]
    rows = np.arange(9 * np.prod(_SHAPE), dtype=_DTYPE).reshape(9, *_SHAPE)
    try:
        produced = _process_output(
            producer,
            _metadata(0, [_request_metadata("producer", 0, 8, 0, hashes)], {}),
            rows[:8],
            ["producer"],
            np.array([0]),
        )
        np.testing.assert_array_equal(produced["producer"].rows, rows[:8])
        _begin_step(producer, _metadata(0, [], {"producer": []}))

        # KV reuse skips the first eight tokens, but this request still needs
        # their routes. Only model execution is mocked by _process_output.
        expected = (
            nullcontext()
            if reuse_worker
            else pytest.raises(BlockObjectStoreError, match="does not exist")
        )
        with expected:
            output = _process_output(
                consumer,
                _metadata(0, [_request_metadata("consumer", 8, 1, 0, hashes)], {}),
                rows[8:],
                ["consumer"],
                np.array([0]),
            )
            np.testing.assert_array_equal(output["consumer"].rows, rows)
    finally:
        if consumer is not producer:
            consumer.close()
        producer.close()


@pytest.mark.parametrize("boundary", [4, 5, 7, 8])
@pytest.mark.parametrize("capture_handoff", [False, True])
def test_pd_handoff_returns_suffix_without_caching_incomplete_blocks(
    boundary: int,
    capture_handoff: bool,
) -> None:
    """Only the capture handoff supports a cold, sub-block decode start."""
    producer = _make_worker(1)
    consumer = _make_worker(1, capture_handoff=capture_handoff)
    hashes = [b"a" * 32, b"b" * 32]
    rows = np.arange(9 * np.prod(_SHAPE), dtype=_DTYPE).reshape(9, *_SHAPE)
    try:
        _process_output(
            producer,
            _metadata(0, [_request_metadata("prefill", 0, 9, 0, hashes)], {}),
            rows,
            ["prefill"],
            np.array([0]),
        )
        _begin_step(producer, _metadata(0, [], {"prefill": []}))
        expected = (
            pytest.raises(AssertionError, match="capture is not contiguous")
            if boundary % _BLOCK_SIZE and not capture_handoff
            else nullcontext()
        )
        with expected:
            output = _process_output(
                consumer,
                _metadata(
                    0,
                    [
                        _request_metadata(
                            "decode", boundary, 9 - boundary, boundary, hashes
                        )
                    ],
                    {},
                ),
                rows[boundary:],
                ["decode"],
                np.array([0]),
            )
            assert output["decode"].token_start == boundary
            np.testing.assert_array_equal(output["decode"].rows, rows[boundary:])
            if capture_handoff:
                assert consumer._store is None
                assert not consumer._requests["decode"].handoff_rows
                assert not consumer._requests["decode"].aux_output_keys
    finally:
        producer.close()
        consumer.close()


def test_worker_matches_kv_eviction_order_after_requests_finish():
    worker = _make_worker(2, max_store_blocks=3)
    hashes = [bytes([value]) * 32 for value in range(5)]
    blocks = [
        np.full((_BLOCK_SIZE, *_SHAPE), value, dtype=_DTYPE) for value in range(5)
    ]

    def publish_and_finish(request_id, block_indexes):
        rows = np.concatenate([blocks[index] for index in block_indexes])
        step = _metadata(
            0,
            [
                _request_metadata(
                    request_id,
                    0,
                    len(rows),
                    0,
                    [hashes[index] for index in block_indexes],
                )
            ],
            {},
        )
        _process_output(worker, step, rows, [request_id], np.array([0]))
        _begin_step(worker, _metadata(0, [], {request_id: []}))

    publish_and_finish("s", [0])
    publish_and_finish("ab", [1, 2])
    publish_and_finish("c", [3])
    publish_and_finish("d", [4])

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([hashes[1], hashes[3], hashes[4]], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        np.concatenate([blocks[1], blocks[3], blocks[4]]),
    )
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([hashes[2]], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        )
    worker.close()


@pytest.mark.parametrize("capture_handoff", [False, True])
def test_worker_rejects_unbacked_capture_gap(capture_handoff):
    worker = _make_worker(1, capture_handoff=capture_handoff)
    logical = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 1, 0, [])],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:1],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    second = _metadata(
        0,
        [_request_metadata("request", 2, 1, 0, [])],
        {},
    )

    with pytest.raises(AssertionError, match="unbacked token gap"):
        _process_output(
            worker,
            second,
            logical[2:3],
            ["request"],
            np.array([0]),
            np.zeros(1, dtype=np.int32),
        )
    worker.close()


@pytest.mark.parametrize("capture_handoff", [False, True])
def test_worker_replays_rejected_speculative_gap(capture_handoff):
    worker = _make_worker(1, capture_handoff=capture_handoff)
    logical = np.arange(5 * 3 * 2, dtype=np.uint8).reshape(5, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 5, 0, [])],
        {},
    )
    first_output = _process_output(
        worker, first, logical[:5], ["request"], np.array([4])
    )

    queued = _metadata(
        0,
        [_request_metadata("request", 5, 4, 0, [])],
        {},
    )
    queued_output = _process_output(
        worker,
        queued,
        logical[1:],
        ["request"],
        np.array([3]),
    )

    rolled_back = _metadata(
        0,
        [_request_metadata("request", 6, 3, 0, [b"a" * 32])],
        {},
    )

    rolled_back_output = _process_output(
        worker,
        rolled_back,
        logical[2:],
        ["request"],
        np.array([0]),
    )

    np.testing.assert_array_equal(first_output["request"].rows, logical[:1])
    assert queued_output["request"].token_start == 1
    np.testing.assert_array_equal(
        queued_output["request"].rows,
        logical[1:2],
    )
    np.testing.assert_array_equal(
        rolled_back_output["request"].rows,
        logical[2:],
    )
    assert worker._requests["request"].capture_cursor == len(logical)
    worker.close()


@pytest.mark.parametrize("capture_handoff", [False, True])
def test_worker_rejects_overlapping_capture_rows(capture_handoff):
    worker = _make_worker(1, capture_handoff=capture_handoff)
    logical = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 3, 0, [])],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:3],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    stale_overlap = logical[2:].copy()
    stale_overlap[0] += 100
    second = _metadata(
        0,
        [_request_metadata("request", 2, 2, 0, [b"a" * 32])],
        {},
    )
    with pytest.raises(AssertionError, match="capture moved backwards"):
        _process_output(
            worker,
            second,
            stale_overlap,
            ["request"],
            np.array([0]),
        )
    worker.close()


def test_worker_publishes_entire_batch_before_materializing_prefix():
    worker = _make_worker(2)
    hashes = [b"a" * 32, b"b" * 32]
    logical = np.arange(8 * 3 * 2, dtype=np.uint8).reshape(8, 3, 2)
    metadata = _metadata(
        generation=0,
        requests=[
            _request_metadata("consumer", 4, 4, 0, hashes),
            _request_metadata("producer", 0, 4, 0, hashes),
        ],
        finished_requests={},
    )

    output = _process_output(
        worker,
        metadata,
        np.concatenate((logical[4:], logical[:4])),
        ["consumer", "producer"],
        np.array([0, 0]),
    )

    assert output is not None
    np.testing.assert_array_equal(output["consumer"].rows, logical)
    np.testing.assert_array_equal(output["producer"].rows, logical[:4])
    worker.close()


def test_worker_defers_full_block_until_kv_hash_arrives():
    worker = _make_worker(1)
    logical = np.arange(5 * 3 * 2, dtype=np.uint8).reshape(5, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 4, 0, [])],
        {},
    )

    output = _process_output(
        worker,
        first,
        logical[:4],
        ["request"],
        np.array([0]),
    )

    assert output is not None
    np.testing.assert_array_equal(output["request"].rows, logical[:4])
    assert worker._requests["request"].pending_blocks[0][0] == 0

    block_hash = b"a" * 32
    second = _metadata(
        0,
        [_request_metadata("request", 4, 1, 4, [block_hash])],
        {},
    )
    output = _process_output(worker, second, logical[4:], ["request"], np.array([0]))

    assert output is not None
    np.testing.assert_array_equal(output["request"].rows, logical[4:])
    assert not worker._requests["request"].pending_blocks
    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[:4],
    )
    worker.close()


def test_worker_releases_newly_keyed_blocks_before_capture():
    worker = _make_worker(1, max_num_batched_tokens=16)
    connector = _make_connector()
    block_hashes = [b"a" * 32]
    request = _scheduler_request("request", block_hashes, num_tokens=100)
    logical = np.arange(52 * 3 * 2, dtype=np.uint8).reshape(52, 3, 2)

    for token_start, num_tokens in [(0, 4), (4, 16), (20, 16)]:
        request.num_computed_tokens = token_start
        metadata = connector.build_connector_meta(
            _step_output([request.request_id], [token_start], [num_tokens]),
            {request.request_id: request},
        )
        _process_output(
            worker,
            metadata,
            logical[token_start : token_start + num_tokens],
            [request.request_id],
            np.array([0]),
            token_starts=(token_start,),
            num_tokens=(num_tokens,),
        )

    block_hashes.extend(bytes([value]) * 32 for value in range(1, 5))
    request.num_computed_tokens = 36
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [36], [16]),
        {request.request_id: request},
    )
    _process_output(
        worker,
        metadata,
        logical[36:52],
        [request.request_id],
        np.array([0]),
        token_starts=(36,),
        num_tokens=(16,),
    )

    state = worker._requests[request.request_id]
    assert [start for start, _ in state.pending_blocks] == [
        20,
        24,
        28,
        32,
        36,
        40,
        44,
        48,
    ]
    worker.close()


def test_worker_publishes_pending_block_without_forward():
    worker = _make_worker(1)
    _begin_step(
        worker,
        _metadata(
            0,
            [_request_metadata("request", 0, 1, 0, [])],
            {},
        ),
    )
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(_BLOCK_SIZE, 3, 2)
    assert worker._buffer is not None
    worker._requests["request"].pending_blocks = [
        (0, worker._buffer.retain_block(logical))
    ]
    block_hash = b"a" * 32

    _begin_step(worker, _metadata(0, [], {}, {"request": [block_hash]}))

    assert not worker._requests["request"].pending_blocks
    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical,
    )
    worker.close()


def test_worker_releases_unscheduled_request_blocks_before_capture():
    worker = _make_worker(2, 20, max_concurrent_batches=1)
    logical = np.arange(48 * 3 * 2, dtype=np.uint8).reshape(48, 3, 2)
    prompt_hashes = [b"a" * 32, b"b" * 32]
    prompt = _metadata(
        0,
        [
            _request_metadata("first", 0, 4, 0, prompt_hashes[:1]),
            _request_metadata("second", 0, 4, 0, prompt_hashes[1:]),
        ],
        {},
    )
    _process_output(
        worker,
        prompt,
        logical[:8],
        ["first", "second"],
        np.zeros(2),
        np.zeros(2, dtype=np.int32),
    )

    first_decode = _metadata(
        0,
        [_request_metadata("first", 4, 20, 0, [])],
        {},
    )
    _process_output(
        worker,
        first_decode,
        logical[8:28],
        ["first"],
        np.zeros(1),
        np.zeros(1, dtype=np.int32),
    )
    assert len(worker._requests["first"].pending_blocks) == 5

    first_hashes = [bytes([value]) * 32 for value in range(2, 7)]
    second_decode = _metadata(
        0,
        [_request_metadata("second", 4, 20, 0, [])],
        {},
        {"first": first_hashes},
    )
    _process_output(
        worker,
        second_decode,
        logical[28:48],
        ["second"],
        np.zeros(1),
        np.zeros(1, dtype=np.int32),
    )

    assert not worker._requests["first"].pending_blocks
    assert len(worker._requests["second"].pending_blocks) == 5
    worker.close()


def test_worker_does_not_rematerialize_emitted_rows():
    worker = _make_worker(1)
    hashes = [b"a" * 32, b"b" * 32]
    logical = np.arange(8 * 3 * 2, dtype=np.uint8).reshape(8, 3, 2)

    first = _metadata(
        0,
        [_request_metadata("request", 0, 4, 0, hashes)],
        {},
    )
    output = _process_output(worker, first, logical[:4], ["request"], np.array([0]))
    assert output is not None

    assert worker._store is not None
    worker._store.get_concatenated = Mock(wraps=worker._store.get_concatenated)
    second = _metadata(
        0,
        # Async scheduling may build this before the scheduler consumes first.
        [_request_metadata("request", 4, 4, 0, [])],
        {},
    )
    output = _process_output(worker, second, logical[4:], ["request"], np.array([0]))

    assert output is not None
    np.testing.assert_array_equal(output["request"].rows, logical[4:])
    worker._store.get_concatenated.assert_not_called()
    worker.close()


def test_worker_resumes_from_scheduler_emit_boundary():
    worker = _make_worker(1)
    logical = np.arange(5 * 3 * 2, dtype=np.uint8).reshape(5, 3, 2)
    resumed = _metadata(
        0,
        [_request_metadata("request", 4, 1, 4, [b"a" * 32])],
        {},
    )

    output = _process_output(worker, resumed, logical[4:], ["request"], np.array([0]))

    assert output["request"].token_start == 4
    np.testing.assert_array_equal(output["request"].rows, logical[4:])
    assert worker._requests["request"].emit_cursor == 5
    worker.close()


def test_worker_emits_mid_block_chunked_prefill():
    worker = _make_worker(1)
    logical = np.arange(3 * 3 * 2, dtype=np.uint8).reshape(3, 3, 2)

    first = _metadata(
        0,
        [_request_metadata("request", 0, 2, 0, [])],
        {},
    )
    output = _process_output(
        worker,
        first,
        logical[:2],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    assert output is not None and not output

    second = _metadata(
        0,
        [_request_metadata("request", 2, 1, 0, [])],
        {},
    )
    output = _process_output(worker, second, logical[2:], ["request"], np.array([0]))

    np.testing.assert_array_equal(output["request"].rows, logical)
    worker.close()


def test_worker_emits_published_block_and_mid_block_tail():
    worker = _make_worker(1)
    logical = np.arange(7 * 3 * 2, dtype=np.uint8).reshape(7, 3, 2)

    first = _metadata(
        0,
        [_request_metadata("request", 0, 6, 0, [b"a" * 32])],
        {},
    )
    output = _process_output(
        worker,
        first,
        logical[:6],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    assert output is not None and not output

    second = _metadata(
        0,
        [_request_metadata("request", 6, 1, 0, [])],
        {},
    )
    output = _process_output(worker, second, logical[6:], ["request"], np.array([0]))

    np.testing.assert_array_equal(output["request"].rows, logical)
    worker.close()


def test_worker_output_does_not_alias_released_tail_buffer():
    worker = _make_worker(1)
    logical = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    first = _metadata(
        0,
        [_request_metadata("request", 0, 2, 0, [b"a" * 32])],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:2],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )
    second = _metadata(
        0,
        [_request_metadata("request", 2, 2, 0, [])],
        {},
    )

    output = _process_output(worker, second, logical[2:], ["request"], np.array([0]))
    emitted = output["request"].rows
    expected = logical.copy()

    replacement = np.full_like(logical, 99)
    reuse = _metadata(
        0,
        [_request_metadata("reuse", 0, 4, 0, [b"b" * 32])],
        {},
    )
    _process_output(
        worker,
        reuse,
        replacement,
        ["reuse"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
    )

    np.testing.assert_array_equal(emitted, expected)
    worker.close()


def test_worker_merges_block_hash_deltas():
    worker = _make_worker(1)
    _begin_step(
        worker,
        _metadata(
            0,
            [_request_metadata("request", 0, 1, 0, [b"a" * 32, b"b" * 32])],
            {},
        ),
    )
    _begin_step(
        worker,
        _metadata(
            0,
            [
                _request_metadata(
                    "request",
                    1,
                    1,
                    0,
                    [b"c" * 32],
                )
            ],
            {},
        ),
    )

    assert worker._requests["request"].aux_output_keys == [
        "vllm-artifact/0/" + (b"a" * 32).hex(),
        "vllm-artifact/0/" + (b"b" * 32).hex(),
        "vllm-artifact/0/" + (b"c" * 32).hex(),
    ]
    worker.close()


def test_worker_finish_publishes_keyed_block_and_discards_request_state():
    worker = _make_worker(1)
    logical = np.arange(2 * _BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(
        2 * _BLOCK_SIZE, 3, 2
    )
    running = _metadata(
        0,
        [_request_metadata("request", 0, len(logical), 0, [])],
        {},
    )
    _process_output(
        worker,
        running,
        logical,
        ["request"],
        np.array([0]),
        np.array([0]),
    )
    block_hash = b"a" * 32

    _begin_step(
        worker,
        _metadata(
            0,
            [],
            {"request": [block_hash]},
        ),
    )

    assert "request" not in worker._requests
    assert worker._buffer is not None
    assert "request" not in worker._buffer._requests
    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[:_BLOCK_SIZE],
    )
    worker.close()


def test_worker_fails_when_cached_aux_output_is_missing():
    worker = _make_worker(1)
    worker._generation = 0
    metadata = _metadata(
        0,
        [
            _request_metadata(
                "request",
                8,
                1,
                0,
                [b"a" * 32, b"b" * 32],
            )
        ],
        {},
    )

    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        _process_output(
            worker,
            metadata,
            np.zeros((1, *_SHAPE), dtype=_DTYPE),
            ["request"],
            np.array([0]),
        )
    worker.close()


def test_store_rejects_oversized_batch_without_partial_write():
    store = _make_store(max_bytes=6, object_nbytes=3)
    store.put([BlockObject("retained", b"rrr")])

    with pytest.raises(BlockObjectStoreError, match="cannot retain"):
        store.put(
            [
                BlockObject("first", b"111"),
                BlockObject("second", b"222"),
                BlockObject("third", b"333"),
            ]
        )

    assert store.get_concatenated(["retained"]) == b"rrr"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["first"])
    store.close()


def test_store_lru_and_immutable_put():
    store = _make_store(max_bytes=8)
    store.put([BlockObject("first", b"1111"), BlockObject("second", b"2222")])
    assert store.get_concatenated(["first"]) == b"1111"

    store.put([BlockObject("first", b"1111"), BlockObject("third", b"3333")])

    assert store.get_concatenated(["first", "third"]) == b"11113333"
    with pytest.raises(BlockObjectStoreError, match="Increase aux_output_config"):
        store.get_concatenated(["second"])
    store.close()


def test_store_does_not_evict_referenced_aux_outputs():
    store = _make_store(max_bytes=8)
    store.put([BlockObject("first", b"1111"), BlockObject("second", b"2222")])
    store.put([], retain_keys=["first"])
    store.put([], retain_keys=["first"], release_keys=["first"])

    store.put([BlockObject("third", b"3333")])

    assert store.get_concatenated(["first", "third"]) == b"11113333"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["second"])
    store.put([], release_keys=["first"])
    store.close()


def test_store_terminal_put_preserves_tail_first_eviction_order():
    store = _make_store(max_bytes=8)
    keys = ["first", "second", "third"]
    store.put(
        [BlockObject("first", b"1111"), BlockObject("second", b"2222")],
        retain_keys=keys,
    )

    store.put(
        [BlockObject("third", b"3333")],
        release_keys=reversed(keys),
    )

    assert store.get_concatenated(keys[:2]) == b"11112222"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["third"])
    store.close()


def test_store_terminal_put_orders_survivors_for_later_eviction():
    store = _make_store(max_bytes=12)
    keys = ["first", "second", "third"]
    store.put(
        [BlockObject("first", b"1111"), BlockObject("second", b"2222")],
        retain_keys=keys,
    )

    store.put(
        [BlockObject("third", b"3333")],
        release_keys=reversed(keys),
    )
    store.put([BlockObject("fourth", b"4444")])

    assert store.get_concatenated(["first", "second", "fourth"]) == b"111122224444"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["third"])
    store.close()


def test_store_terminal_put_keeps_a_shared_incoming_key():
    store = _make_store(max_bytes=8)
    keys = ["first", "second", "third"]
    store.put(
        [BlockObject("first", b"1111"), BlockObject("second", b"2222")],
        retain_keys=(*keys, "third"),
    )

    store.put(
        [BlockObject("third", b"3333")],
        release_keys=reversed(keys),
    )

    assert store.get_concatenated(["first", "third"]) == b"11113333"
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        store.get_concatenated(["second"])
    store.put([], release_keys=["third"])
    store.close()


def test_store_rejects_access_after_close():
    store = _make_store(max_bytes=8)
    store.close()

    with pytest.raises(RuntimeError, match="closed"):
        store.put([BlockObject("first", b"1111")])
    with pytest.raises(RuntimeError, match="closed"):
        store.get_concatenated(["first"])


def test_store_reuses_evicted_slot_without_moving_live_objects():
    store = _make_store(max_bytes=12)
    store.put(
        [
            BlockObject("first", b"1111"),
            BlockObject("second", b"2222"),
            BlockObject("third", b"3333"),
        ]
    )
    assert store.get_concatenated(["second"]) == b"2222"
    store.put([BlockObject("fourth", b"4444")])

    assert store.get_concatenated(["second", "third", "fourth"]) == b"222233334444"
    store.close()


def _scheduler_request(
    request_id: str,
    block_hashes: list[bytes],
    *,
    num_tokens: int = 10,
    num_output_tokens: int = 1,
    prompt_start: int = 0,
):
    return _SchedulerRequest(
        request_id=request_id,
        block_hashes=block_hashes,
        num_tokens=num_tokens,
        num_output_tokens=num_output_tokens,
        num_computed_tokens=num_tokens,
        sampling_params=SimpleNamespace(routed_experts_prompt_start=prompt_start),
    )


def _step_output(
    request_ids: list[str], token_starts: list[int], token_counts: list[int]
) -> SchedulerOutput:
    output = SchedulerOutput.make_empty()
    output.scheduled_cached_reqs = CachedRequestData(
        req_ids=request_ids,
        resumed_req_ids=set(),
        new_token_ids=[[] for _ in request_ids],
        all_token_ids={},
        new_block_ids=[None for _ in request_ids],
        num_computed_tokens=token_starts,
        num_output_tokens=[0 for _ in request_ids],
    )
    output.num_scheduled_tokens = dict(zip(request_ids, token_counts, strict=True))
    output.total_num_scheduled_tokens = sum(token_counts)
    return output


def test_scheduler_connector_builds_worker_metadata_and_forwards_output():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=5)
    request.num_computed_tokens = 0
    scheduler_output = _step_output([request.request_id], [0], [4])

    metadata = connector.build_connector_meta(
        scheduler_output, {request.request_id: request}
    )

    assert metadata.generation == 0
    assert metadata.requests == {request.request_id: 4}
    assert list(metadata.block_hashes[request.request_id]) == [b"a" * 32]

    routing = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    output = {"request": AuxRequestOutput(0, routing)}
    request.num_computed_tokens = 4
    np.testing.assert_array_equal(connector.take_output(request, output), routing)


def test_scheduler_starts_worker_output_at_requested_prompt_token():
    connector = _make_connector()
    request = _scheduler_request(
        "request",
        [b"a" * 32],
        num_tokens=4,
        num_output_tokens=0,
        prompt_start=2,
    )

    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )

    assert metadata.requests == {request.request_id: 2}

    # A P/D prefiller cuts its prompt short of the last token, which can pass
    # the requested start; the rows then start at the end of the cut prompt.
    connector = _make_connector()
    request = _scheduler_request(
        "cut", [b"a" * 32], num_tokens=3, num_output_tokens=0, prompt_start=4
    )
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [3]),
        {request.request_id: request},
    )
    assert metadata.requests == {request.request_id: 3}


def test_scheduler_connector_preserves_request_finish_order():
    connector = _make_connector()
    first = _scheduler_request("first", [b"a" * 32])
    second = _scheduler_request("second", [b"b" * 32])
    connector.build_connector_meta(
        _step_output([first.request_id, second.request_id], [0, 0], [0, 0]),
        {first.request_id: first, second.request_id: second},
    )
    connector.request_finished(second)
    connector.request_finished(first)

    metadata = connector.build_connector_meta(_step_output([], [], []), {})

    assert metadata.finished_requests == (second.request_id, first.request_id)
    assert not metadata.block_hashes


def test_worker_preemption_terminal_keeps_inflight_hashes_for_publish():
    worker = _make_worker(1)
    block_hashes = [b"a" * 32, b"b" * 32]
    logical = np.arange(2 * _BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(
        2 * _BLOCK_SIZE, 3, 2
    )
    first = _metadata(
        0,
        [
            _request_metadata(
                "request",
                0,
                _BLOCK_SIZE,
                0,
                block_hashes[:1],
            )
        ],
        {},
    )
    _process_output(
        worker,
        first,
        logical[:_BLOCK_SIZE],
        ["request"],
        np.array([0]),
    )
    inflight = _metadata(
        0,
        [
            _request_metadata(
                "request",
                _BLOCK_SIZE,
                _BLOCK_SIZE,
                0,
                block_hashes[1:],
            )
        ],
        {},
    )
    _process_output(
        worker,
        inflight,
        logical[_BLOCK_SIZE:],
        ["request"],
        np.array([0]),
        np.zeros(1, dtype=np.int32),
        token_starts=(_BLOCK_SIZE,),
        num_tokens=(_BLOCK_SIZE,),
    )
    _begin_step(
        worker,
        _metadata(
            0,
            [],
            {"request": []},
        ),
    )

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys(block_hashes[:1], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[:_BLOCK_SIZE],
    )
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys(block_hashes[1:], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical[_BLOCK_SIZE:],
    )
    worker.close()


def test_worker_releases_terminal_pins_before_same_step_publish():
    worker = _make_worker(2, max_store_blocks=1)
    victim_hash = b"a" * 32
    producer_hash = b"b" * 32
    victim_rows = np.zeros((_BLOCK_SIZE, *_SHAPE), dtype=_DTYPE)
    producer_rows = np.ones((_BLOCK_SIZE, *_SHAPE), dtype=_DTYPE)
    running = _metadata(
        0,
        [
            _request_metadata("victim", 0, _BLOCK_SIZE, 0, [victim_hash]),
            _request_metadata("producer", 0, _BLOCK_SIZE, 0, []),
        ],
        {},
    )
    _process_output(
        worker,
        running,
        np.concatenate((victim_rows, producer_rows)),
        ["victim", "producer"],
        np.zeros(2, dtype=np.int32),
        np.zeros(2, dtype=np.int32),
    )

    _begin_step(
        worker,
        _metadata(
            0,
            [],
            {"victim": []},
            {"producer": [producer_hash]},
        ),
    )

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([producer_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        producer_rows,
    )
    with pytest.raises(BlockObjectStoreError, match="does not exist"):
        worker._store.get_concatenated(routed_experts_keys([victim_hash], "0"))
    worker.close()


def test_terminal_request_publishes_hash_discovered_after_last_schedule():
    connector = _make_connector()
    worker = _make_worker(1)
    block_hashes: list[bytes] = []
    request = _scheduler_request("request", block_hashes, num_tokens=5)
    request.num_computed_tokens = 0
    metadata = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    logical = np.arange(_BLOCK_SIZE * 3 * 2, dtype=np.uint8).reshape(_BLOCK_SIZE, 3, 2)

    _process_output(
        worker,
        metadata,
        logical,
        [request.request_id],
        np.array([0]),
        token_starts=(0,),
        num_tokens=(_BLOCK_SIZE,),
    )
    assert worker._requests[request.request_id].pending_blocks

    block_hash = b"a" * 32
    block_hashes.append(block_hash)
    request.num_computed_tokens = _BLOCK_SIZE
    connector.request_finished(request)
    cleanup = connector.build_connector_meta(_step_output([], [], []), {})
    worker.begin_step(cleanup)

    assert worker._store is not None
    np.testing.assert_array_equal(
        materialize_routed_experts(
            worker._store,
            routed_experts_keys([block_hash], "0"),
            shape_per_token=_SHAPE,
            dtype=_DTYPE,
        ),
        logical,
    )
    worker.close()


def test_scheduler_connector_recreates_preempted_request_state():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=5)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    connector.request_finished(request)
    cleanup = connector.build_connector_meta(
        _step_output([], [], []),
        {request.request_id: request},
    )
    assert request.request_id in cleanup.finished_requests
    assert request.request_id not in cleanup.block_hashes

    resumed = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    assert list(resumed.block_hashes[request.request_id]) == [b"a" * 32]


def test_scheduler_consumes_ordered_stale_aux_outputs():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=6)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    first_rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2)
    second_rows = np.arange(4 * 3 * 2, dtype=np.uint8).reshape(4, 3, 2) + 40
    first = {"request": AuxRequestOutput(0, first_rows)}
    second = {"request": AuxRequestOutput(4, second_rows)}
    connector.request_finished(request)

    request.num_tokens = 5
    np.testing.assert_array_equal(connector.take_output(request, first), first_rows)
    request.num_tokens = 6
    np.testing.assert_array_equal(
        connector.take_output(request, second), second_rows[:1]
    )


def test_scheduler_rejects_stale_output_without_aux_outputs():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=1)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [1]),
        {request.request_id: request},
    )

    with pytest.raises(
        AssertionError, match="auxiliary output worker output is missing"
    ):
        connector.take_output(
            request,
            {},
        )


def test_scheduler_rejects_missing_accepted_aux_output_rows():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=2)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [1]),
        {request.request_id: request},
    )
    output = {
        "request": AuxRequestOutput(
            0,
            np.empty((0, *_SHAPE), dtype=_DTYPE),
        )
    }

    with pytest.raises(AssertionError, match="invalid token range"):
        connector.take_output(request, output)


def test_scheduler_rejects_aux_output_past_finished_request():
    connector = _make_connector()
    request = _scheduler_request("request", [], num_tokens=1)
    request.finished = True
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [1]),
        {request.request_id: request},
    )
    output = {
        "request": AuxRequestOutput(
            1,
            np.empty((0, *_SHAPE), dtype=_DTYPE),
        )
    }

    with pytest.raises(
        AssertionError, match="finished auxiliary output output has no accepted"
    ):
        connector.take_output(request, output)


@pytest.mark.parametrize("chunk_size", [2, 4])
@pytest.mark.parametrize("max_tokens", [1, 2])
def test_prompt_end_offset_through_worker_and_scheduler(chunk_size, max_tokens):
    """Omit prompt R3 without losing the empty first output or later decode rows."""
    connector = _make_connector()
    worker = _make_worker(1)
    request = _scheduler_request(
        "request", [b"a" * 32], num_tokens=4, num_output_tokens=0, prompt_start=4
    )
    rows = np.arange(5 * 3 * 2, dtype=_DTYPE).reshape(5, *_SHAPE)
    try:
        for start in range(0, 4, chunk_size):
            metadata = connector.build_connector_meta(
                _step_output([request.request_id], [start], [chunk_size]),
                {request.request_id: request},
            )
            output = _process_output(
                worker,
                metadata,
                rows[start : start + chunk_size],
                [request.request_id],
                np.array([0]),
                num_sampled=np.array([int(start + chunk_size == 4)]),
                token_starts=(start,),
                num_tokens=(chunk_size,),
            )
            if start + chunk_size < 4:
                assert output == {}
        request.num_tokens = 5
        request.num_output_tokens = 1
        request.finished = max_tokens == 1
        result = connector.take_output(request, output)
        np.testing.assert_array_equal(result, rows[:0])

        if max_tokens == 2:
            metadata = connector.build_connector_meta(
                _step_output([request.request_id], [4], [1]),
                {request.request_id: request},
            )
            output = _process_output(
                worker,
                metadata,
                rows[4:],
                [request.request_id],
                np.array([0]),
                token_starts=(4,),
                num_tokens=(1,),
            )
            request.num_tokens = 6
            request.finished = True
            np.testing.assert_array_equal(
                connector.take_output(request, output), rows[4:]
            )
    finally:
        worker.close()


def test_scheduler_connector_sends_each_block_hash_once():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32, b"b" * 32], num_tokens=12)
    scheduler_output = _step_output([request.request_id], [0], [4])

    first = connector.build_connector_meta(
        scheduler_output, {request.request_id: request}
    )
    request.block_hashes.append(b"c" * 32)
    second = connector.build_connector_meta(
        _step_output([request.request_id], [4], [4]),
        {request.request_id: request},
    )
    third = connector.build_connector_meta(
        _step_output([request.request_id], [8], [4]),
        {request.request_id: request},
    )

    assert list(first.block_hashes[request.request_id]) == [b"a" * 32, b"b" * 32]
    assert list(second.block_hashes[request.request_id]) == [b"c" * 32]
    assert request.request_id not in third.block_hashes


def test_scheduler_connector_sends_unscheduled_hash_update():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=4)
    connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )

    request.block_hashes.append(b"b" * 32)
    request.num_tokens = 9
    request.num_computed_tokens = 8
    metadata = connector.build_connector_meta(
        _step_output([], [], []),
        {request.request_id: request},
    )

    assert not metadata.requests
    assert list(metadata.block_hashes[request.request_id]) == [b"b" * 32]


def test_scheduler_connector_reset_derives_emit_start_from_request():
    connector = _make_connector()
    request = _scheduler_request("request", [b"a" * 32], num_tokens=5)
    request.num_computed_tokens = 0
    before_reset = connector.build_connector_meta(
        _step_output([request.request_id], [0], [4]),
        {request.request_id: request},
    )
    assert list(before_reset.block_hashes[request.request_id]) == [b"a" * 32]

    connector.reset()
    empty = connector.build_connector_meta(
        _step_output([], [], []),
        {request.request_id: request},
    )
    assert not empty.block_hashes
    request.num_computed_tokens = 4
    scheduler_output = _step_output([request.request_id], [4], [1])
    metadata = connector.build_connector_meta(
        scheduler_output, {request.request_id: request}
    )

    assert metadata.generation == 1
    assert metadata.requests[request.request_id] == 4
    assert list(metadata.block_hashes[request.request_id]) == [b"a" * 32]


def _make_shared_route_store(data, *, num_blocks=2):
    client = Mock()

    def put_batch(keys, values, _config):
        data.update(zip(keys, values, strict=True))
        return 0

    client.put_batch.side_effect = put_batch
    client.get_batch.side_effect = lambda keys: [data.get(key, b"") for key in keys]
    return MooncakeBlockObjectStore(
        client=client,
        replicate_config=None,
        namespace="model-v1",
        max_bytes=2 * num_blocks,
        object_nbytes=2,
    )


def test_shared_routes_restore_after_local_eviction_in_requested_order():
    data: dict[str, bytes] = {}
    producer = _make_shared_route_store(data)
    consumer = _make_shared_route_store(data)
    try:
        producer.put([BlockObject("a", b"aa"), BlockObject("b", b"bb")])
        producer.put([BlockObject("c", b"cc")])
        assert consumer.get_concatenated(["b", "a", "b"]) == b"bbaabb"
        consumer.client.get_batch.assert_called_once_with(["b", "a"])
        assert consumer.get_concatenated(["a"]) == b"aa"
        assert consumer.client.get_batch.call_count == 1
    finally:
        producer.close()
        consumer.close()


def test_route_prefetch_pins_until_request_finishes_or_is_cancelled():
    data = {"a": b"aa", "b": b"bb"}
    store = _make_shared_route_store(data)
    try:
        store.reserve_prefetch("request")
        store.prefetch("request", ["a", "b"])
        data.clear()  # Remote eviction cannot invalidate an admitted KV load.
        with pytest.raises(BlockObjectStoreError, match="cannot retain"):
            store.put([BlockObject("c", b"cc")])
        assert store.get_concatenated(["a", "b"]) == b"aabb"
        store.release_prefetches(["request"])
        store.put([BlockObject("c", b"cc")])
        store.reserve_prefetch("cancelled")
        store.release_prefetches(["cancelled"])
        with pytest.raises(BlockObjectStoreError, match="cancelled"):
            store.prefetch("cancelled", ["b"])
    finally:
        store.close()


@pytest.mark.parametrize("payload", [b"", b"x", b"oversized", None])
def test_route_prefetch_rejects_missing_or_malformed_blocks_without_pin_leak(payload):
    store = _make_shared_route_store({"a": payload}, num_blocks=1)
    try:
        store.reserve_prefetch("request")
        with pytest.raises(
            BlockObjectStoreError, match="missing or have an invalid size"
        ):
            store.prefetch("request", ["a"])
        store.put([BlockObject("a", b"aa")])
        store.put([BlockObject("b", b"bb")])  # Failed load left no pinned slot.
        assert store.get_concatenated(["b"]) == b"bb"
    finally:
        store.close()


def test_route_publication_failure_preserves_local_capture():
    store = _make_shared_route_store({})
    store.client.put_batch.side_effect = None
    store.client.put_batch.return_value = -1
    try:
        store.put([BlockObject("a", b"aa")])
        assert store.get_concatenated(["a"]) == b"aa"
    finally:
        store.close()


def test_worker_local_reset_preserves_shared_mooncake_namespace(monkeypatch):
    from vllm.distributed.aux_output_connector import worker as worker_module

    data: dict[str, bytes] = {}
    remote = _make_shared_route_store(data)
    kv_worker = SimpleNamespace(
        store=remote.client, store_replicate_config=None, aux_cache_prefix="deployment"
    )
    monkeypatch.setattr(worker_module, "_get_mooncake_worker", lambda: kv_worker)
    monkeypatch.setattr(
        worker_module, "get_tp_group", lambda: SimpleNamespace(is_first_rank=True)
    )
    monkeypatch.setattr(
        worker_module,
        "RoutedExpertsCapturer",
        lambda **kwargs: SimpleNamespace(
            shape_per_token=_SHAPE, output_dtype_name="uint8"
        ),
    )
    monkeypatch.setattr(
        worker_module, "bind_routed_experts_capturer", lambda *args: None
    )
    monkeypatch.setattr(
        worker_module,
        "resolve_kv_cache_block_sizes",
        lambda *args: (_BLOCK_SIZE, _BLOCK_SIZE),
    )
    config = SimpleNamespace(
        model_config=SimpleNamespace(
            model="r3-model",
            revision="checkpoint-1",
            dtype="bfloat16",
            quantization=None,
        ),
        aux_output_config=SimpleNamespace(max_bytes=1 << 20, use_capture_handoff=False),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=1),
        max_concurrent_batches=2,
    )
    workers = []
    try:
        for _ in range(2):
            workers.append(
                AuxOutputWorkerConnector(
                    vllm_config=config,
                    model=torch.nn.Identity(),
                    kv_cache_config=SimpleNamespace(num_blocks=8),
                )
            )
        producer, consumer = workers
        hashes = [b"a" * 32, b"b" * 32]
        rows = np.arange(9 * np.prod(_SHAPE), dtype=_DTYPE).reshape(9, *_SHAPE)
        _process_output(
            producer,
            _metadata(0, [_request_metadata("p", 0, 8, 0, hashes)], {}),
            rows[:8],
            ["p"],
            np.array([0]),
        )
        # Waiting on the existing writer guarantees publication in this test;
        # production lookup only advertises routes after publication completes.
        producer._store.get_concatenated(producer._shared_store.keys(hashes))
        restored = _process_output(
            consumer,
            _metadata(0, [_request_metadata("c", 8, 1, 0, hashes)], {}),
            rows[8:],
            ["c"],
            np.array([0]),
        )
        np.testing.assert_array_equal(restored["c"].rows, rows)
        assert kv_worker.aux_store is consumer._shared_store
        assert kv_worker.aux_store_writer is consumer._store
        old_keys = consumer._shared_store.keys(hashes)
        consumer.begin_step(_metadata(1, [], {}).metadata)
        assert consumer._shared_store.keys(hashes) == old_keys
        assert all(key in data for key in old_keys)
        # A different local reset count must still resolve the producer's KV
        # and its matching routes; local copies were discarded by the reset.
        assert not consumer._shared_store._lru
        assert consumer._store.get_concatenated(old_keys) == rows[:8].tobytes()
        consumer.drain()
        data.clear()  # The coordinated hard reset clears the shared KV/store.
        consumer.clear_cached_outputs()
        with pytest.raises(BlockObjectStoreError, match="missing"):
            consumer._store.get_concatenated(old_keys)
        # A delayed request release after invalidation must remain valid.
        consumer.begin_step(_metadata(2, [], {}).metadata)
    finally:
        for worker in workers:
            worker.close()
        remote.close()


@pytest.mark.parametrize("first_sample", [False, True])
def test_capture_handoff_accumulates_partial_block_across_steps(first_sample):
    worker = _make_worker(1, capture_handoff=True)
    hashes = [bytes([i]) * 32 for i in range(4)]
    rows = np.arange(15 * np.prod(_SHAPE), dtype=_DTYPE).reshape(15, *_SHAPE)
    emitted = []
    cursor = 5
    try:
        for start, end, sample, rejected in [
            (5, 6, first_sample, 0),
            (6, 12, False, 0),
            (12, 15, True, 1),
        ]:
            output = _process_output(
                worker,
                _metadata(
                    0,
                    [_request_metadata("decode", start, end - start, cursor, hashes)],
                    {},
                ),
                rows[start:end],
                ["decode"],
                np.array([rejected]),
                np.array([int(sample)]),
            )
            if sample:
                assert output["decode"].token_start == cursor
                emitted.append(output["decode"].rows)
                cursor += len(emitted[-1])
            else:
                assert output == {}
        np.testing.assert_array_equal(np.concatenate(emitted), rows[5:14])
        assert not worker._requests["decode"].handoff_rows
        assert not worker._requests["decode"].aux_output_keys
        assert worker._store is None and worker._buffer is None
        _begin_step(worker, _metadata(0, [], {"decode": []}))
        assert not worker._requests
    finally:
        worker.close()


def test_background_store_drain_is_a_publication_barrier():
    from concurrent.futures import ThreadPoolExecutor

    started, release = threading.Event(), threading.Event()
    underlying = Mock()

    def put(*args, **kwargs):
        started.set()
        assert release.wait(5)

    underlying.put.side_effect = put
    store = BackgroundBlockObjectStore(underlying, max_pending_batches=1)
    pool = ThreadPoolExecutor(1)
    try:
        store.put([BlockObject("key", b"payload")])
        assert started.wait(5)
        drain = pool.submit(store.drain)
        assert not drain.done()
        underlying.clear.assert_not_called()
        release.set()
        drain.result(5)
        store.clear()
        underlying.clear.assert_called_once_with()
    finally:
        release.set()
        store.close()
        pool.shutdown()


def test_route_cache_reset_preserves_delayed_release_and_replaces_payload():
    store = _make_shared_route_store({})
    try:
        store.put([BlockObject("a", b"aa")], retain_keys=["a"])
        store.reserve_prefetch("r")
        store.prefetch("r", ["a"])
        store.clear()
        assert not store._prefetches
        assert not store._lru
        # The request's metadata release follows the scheduler generation bump.
        store.put([], release_keys=["a"])
        assert not store._references
        store.put([BlockObject("a", b"bb")])
        assert store.get_concatenated(["a"]) == b"bb"
    finally:
        store.close()


@pytest.mark.parametrize("is_output_rank", [False, True])
def test_capture_handoff_does_not_allocate_kv_sized_route_storage(
    monkeypatch, is_output_rank
):
    from vllm.distributed.aux_output_connector import worker as module

    monkeypatch.setattr(
        module, "get_tp_group", lambda: SimpleNamespace(is_first_rank=is_output_rank)
    )
    monkeypatch.setattr(module, "bind_routed_experts_capturer", lambda *args: None)
    capturer = Mock()
    monkeypatch.setattr(module, "RoutedExpertsCapturer", lambda **kwargs: capturer)

    def unexpected(*args, **kwargs):
        pytest.fail("capture handoff must not create or connect a route cache")

    for name in ("_get_mooncake_worker", "BlockObjectStore", "RoutedExpertsBuffer"):
        monkeypatch.setattr(module, name, unexpected)
    worker = AuxOutputWorkerConnector(
        vllm_config=SimpleNamespace(
            aux_output_config=SimpleNamespace(use_capture_handoff=True, max_bytes=None),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=16, max_num_seqs=2),
            max_concurrent_batches=2,
        ),
        model=torch.nn.Identity(),
        kv_cache_config=SimpleNamespace(num_blocks=1_000_000),
    )
    assert worker._store is None and worker._buffer is None
    assert worker._shared_store is None
    worker.clear_cached_outputs()
    worker.close()


@pytest.mark.parametrize("computed_start", [6, 10, 14])
def test_capture_handoff_reuses_only_the_recorded_parent(computed_start):
    worker = _make_worker(1, capture_handoff=True)
    # Tokens before 10 already have routes in TQ. Recomputed parent rows are
    # discarded; skipping any of the new suffix is an error, not a -1 fallback.
    rows = np.arange(18, dtype=np.uint16).reshape((3, *_SHAPE)) + 40000
    rows = np.tile(rows, (4, 1, 1))
    try:
        with (
            pytest.raises(RuntimeError, match="missing or overlapping routes")
            if computed_start > 10
            else nullcontext()
        ):
            output = _process_output(
                worker,
                _metadata(
                    0, [_request_metadata("r", computed_start, len(rows), 10, [])], {}
                ),
                rows,
                ["r"],
                np.array([0]),
            )["r"]
            assert output.token_start == 10
            np.testing.assert_array_equal(output.rows, rows[10 - computed_start :])
            assert output.rows.dtype == np.uint16
            assert not worker._requests["r"].handoff_rows
        assert not worker._requests["r"].aux_output_keys
        _begin_step(worker, _metadata(0, [], {"r": []}))
        assert not worker._requests
    finally:
        worker.close()


@pytest.mark.parametrize("handoff", [False, True])
@pytest.mark.parametrize("captured", [False, True])
@pytest.mark.parametrize(
    "phase,previous,remote,expected",
    [
        ("prefill", 0, 0, 0),
        ("prefill", 33, 0, 32),
        ("decode", 33, 48, 48),
        ("decode", 33, 16, 32),
    ],
)
def test_capture_preprocessing_limits_cache_reuse_to_recorded_routes(
    handoff, captured, phase, previous, remote, expected
):
    from vllm import SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.core import EngineCore

    core = object.__new__(EngineCore)
    core.vllm_config = SimpleNamespace(
        aux_output_config=SimpleNamespace(use_capture_handoff=handoff)
    )
    core.capture_runtime = object()
    core.mm_receiver_cache = None
    core.request_block_hasher = None
    context = dict(
        version=1,
        admission={"prev_len": previous},
        weight_version=0,
        phase=phase,
        top_logprobs=0,
        routed_experts=True,
        prefill_key="prefill" if phase == "decode" else None,
    )
    request = EngineCoreRequest(
        request_id="r",
        external_req_id="r",
        prompt_token_ids=list(range(65)),
        mm_features=None,
        pooling_params=None,
        arrival_time=0,
        lora_request=None,
        cache_salt=None,
        data_parallel_rank=None,
        sampling_params=SamplingParams(
            max_tokens=1,
            routed_experts_prompt_start=expected,
            extra_args={
                "nemo_rl_capture": context,
                "kv_transfer_params": {
                    "do_remote_prefill": phase == "decode",
                    "do_remote_decode": phase == "prefill",
                    "remote_num_tokens": remote,
                },
            },
        ),
    )
    if not captured:
        del request.sampling_params.extra_args["nemo_rl_capture"]
    prepared, _ = core.preprocess_add_request(request)
    assert prepared.max_cache_hit_length == (expected if handoff and captured else None)
    assert prepared.use_capture_handoff == (handoff and captured)


@pytest.mark.parametrize("finish", ["cancel", "reset", "close"])
def test_capture_handoff_discards_unemitted_prefill_on_teardown(finish):
    worker = _make_worker(1, capture_handoff=True)
    rows = np.ones((5, *_SHAPE), dtype=_DTYPE)
    try:
        output = _process_output(
            worker,
            _metadata(0, [_request_metadata("r", 0, 5, 0, [])], {}),
            rows,
            ["r"],
            np.array([0]),
            np.array([0]),
        )
        assert not output and worker._requests["r"].handoff_rows
        if finish == "cancel":
            _begin_step(worker, _metadata(0, [], {"r": []}))
        elif finish == "reset":
            _begin_step(worker, _metadata(1, [], {}))
        else:
            worker.close()
        assert not worker._requests
    finally:
        worker.close()


def test_capture_handoff_metadata_has_no_reusable_block_hashes():
    connector = AuxOutputSchedulerConnector(use_capture_handoff=True)
    request = _SchedulerRequest("r", [b"a" * 32], 5, use_capture_handoff=True)
    scheduled = SimpleNamespace(num_scheduled_tokens={"r": 1})
    metadata = connector.build_connector_meta(scheduled, {"r": request})
    assert metadata.requests == {"r": 4}
    assert not metadata.block_hashes
    request.block_hashes.append(b"b" * 32)
    # Hash-only updates must also be omitted for an unscheduled request.
    scheduled.num_scheduled_tokens = {}
    assert not connector.build_connector_meta(scheduled, {"r": request}).block_hashes
    connector.request_finished(request)
    metadata = connector.build_connector_meta(scheduled, {})
    assert metadata.finished_requests == ("r",)
    assert not metadata.block_hashes


@pytest.mark.parametrize("emit_start", [2, 48], ids=["prefill", "decode"])
@pytest.mark.parametrize("reverse", [False, True])
def test_capture_handoff_mixed_batch_preserves_route_offsets(emit_start, reverse):
    """An uncaptured cache hit between captured requests must not shift MTP rows."""
    connector = AuxOutputSchedulerConnector(use_capture_handoff=True)
    worker = _make_worker(3, capture_handoff=True)
    requests = {
        name: _SchedulerRequest(
            name,
            [],
            emit_start + 3,
            num_output_tokens=0,
            use_capture_handoff=name != "plain",
            sampling_params=SimpleNamespace(routed_experts_prompt_start=emit_start),
        )
        for name in ("first", "plain", "last")
    }
    names = list(requests)
    if reverse:
        names.reverse()
    scheduled = SimpleNamespace(num_scheduled_tokens=dict(zip(names, [3, 6, 2])))
    metadata = connector.build_connector_meta(scheduled, requests)
    assert metadata.requests == {name: emit_start for name in names if name != "plain"}
    rows = np.arange(16 * 6, dtype=np.uint8).reshape(16, *_SHAPE)
    try:
        output = _process_output(
            worker,
            metadata,
            rows,
            names,
            np.array([1, 5, 0]),
            np.array([2, 1, 2]),
            token_starts=[emit_start, 1000, emit_start],
            num_tokens=[3, 6, 2],
            query_start_loc=np.array([0, 3, 9, 11, 16]),
        )
        assert set(output) == {names[0], names[2]}
        assert "plain" not in worker._requests
        for name, expected in ((names[0], rows[:2]), (names[2], rows[9:11])):
            requests[name].num_tokens = emit_start + 3
            requests[name].num_output_tokens = 2
            np.testing.assert_array_equal(
                connector.take_output(requests[name], output), expected
            )
        assert connector.take_output(requests["plain"], None) is None
        # Missing output for a captured request is still an error.
        with pytest.raises(AssertionError, match="worker output is missing"):
            connector.take_output(requests[names[0]], {})
        for request in requests.values():
            connector.request_finished(request)
        metadata = connector.build_connector_meta(
            SimpleNamespace(num_scheduled_tokens={}), {}
        )
        assert set(metadata.finished_requests) == {names[0], names[2]}
        worker.begin_step(metadata)
        assert not worker._requests
    finally:
        worker.close()


def test_capture_handoff_skips_uncaptured_only_snapshot():
    connector = AuxOutputSchedulerConnector(use_capture_handoff=True)
    request = _SchedulerRequest("plain", [], 1001)
    metadata = connector.build_connector_meta(
        SimpleNamespace(num_scheduled_tokens={"plain": 1}), {"plain": request}
    )
    assert not metadata.requests
    worker = _make_worker(1, capture_handoff=True)
    worker._capturer = Mock()
    try:
        worker.begin_step(metadata)
        assert (
            worker.prepare_output(
                _input_batch(["plain"], np.array([1000]), np.array([0, 1]))
            )
            is None
        )
        worker._capturer.snapshot_routing_data.assert_not_called()
        assert connector.take_output(request, None) is None
        assert not worker._requests
    finally:
        worker.close()


def test_capture_handoff_mixed_batch_cancel_waits_for_pending_output():
    worker = _make_worker(2, capture_handoff=True)
    rows = np.arange(5 * 6, dtype=np.uint8).reshape(5, *_SHAPE)
    worker._capturer = Mock()
    worker._capturer.snapshot_routing_data.return_value = torch.from_numpy(rows)
    try:
        worker.begin_step(AuxOutputConnectorMetadata(0, {"captured": 4}, {}, ()))
        pending = worker.prepare_output(
            _input_batch(
                ["plain", "captured"], np.array([1000, 4]), np.array([0, 2, 5])
            )
        )
        assert pending is not None
        pending.enqueue_cpu_copy(np.array([1, 0]), np.array([0, 0]))
        worker.begin_step(AuxOutputConnectorMetadata(0, {}, {}, ("captured",)))
        assert worker._requests["captured"].pending_outputs == 1
        assert pending.process_output() == {}
        assert not worker._requests
        assert not worker._pending_outputs
    finally:
        worker.close()
