# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker-side auxiliary-output data plane."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from threading import Lock
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from vllm.config import VllmConfig
from vllm.distributed.aux_output_connector.connector import (
    AuxOutputConnectorMetadata,
    AuxRequestOutput,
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
    BlockObjectStore,
)
from vllm.distributed.parallel_state import get_tp_group
from vllm.model_executor.layers.fused_moe.routed_experts_capturer import (
    RoutedExpertsCapturer,
    bind_routed_experts_capturer,
)
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        MooncakeStoreWorker,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch


@dataclass
class _WorkerRequestState:
    aux_output_keys: list[str] = field(default_factory=list)
    pending_blocks: list[tuple[int, np.ndarray]] = field(default_factory=list)
    # Capture handoff owns only rows not yet delivered to the adapter.
    handoff_rows: list[AuxRequestOutput] = field(default_factory=list)
    capture_cursor: int | None = None
    scheduled_cursor: int = 0
    emit_cursor: int = 0
    pending_outputs: int = 0
    # Terminal event received; teardown waits for in-flight step outputs.
    finished: bool = False


@dataclass
class PendingAuxOutput:
    """Own one step's R3 snapshot until its asynchronous copy is consumed."""

    connector: AuxOutputWorkerConnector
    request_ids: list[str]
    # Snapshot membership: later steps may change metadata before this is consumed.
    tracked_request_ids: frozenset[str]
    token_starts: np.ndarray
    query_start_loc: np.ndarray
    # GPU snapshot taken on the main stream.
    routed_experts_gpu: torch.Tensor
    # Filled by enqueue_cpu_copy on the output copy stream.
    routed_experts: np.ndarray | None = None
    num_sampled: np.ndarray | None = None
    num_rejected: np.ndarray | None = None

    def enqueue_cpu_copy(
        self, num_sampled: np.ndarray, num_rejected: np.ndarray
    ) -> None:
        """Enqueue asynchronous D2H copies; call on the output copy stream."""
        self.num_sampled = num_sampled
        self.num_rejected = num_rejected
        self.routed_experts = self.routed_experts_gpu.to(
            "cpu", non_blocking=True
        ).numpy()

    def process_output(self) -> dict[str, AuxRequestOutput]:
        return self.connector.process_output(self)


class AuxOutputWorkerConnector:
    """Own capture, request tails, and backend resources on the output worker."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        model: torch.nn.Module,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        max_num_batched_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        capturer = RoutedExpertsCapturer(
            max_num_batched_tokens=max_num_batched_tokens, vllm_config=vllm_config
        )
        bind_routed_experts_capturer(model, capturer)
        self._capturer = capturer
        self._use_capture_handoff = vllm_config.aux_output_config.use_capture_handoff
        self._store: BackgroundBlockObjectStore | None = None
        self._buffer: RoutedExpertsBuffer | None = None
        self._requests: dict[str, _WorkerRequestState] = {}
        self._generation = 0
        self._shared_store: MooncakeBlockObjectStore | None = None
        self._step_metadata: AuxOutputConnectorMetadata | None = None
        # Steps whose asynchronous copy has not been consumed yet. The engine
        # consumes step outputs in order, so at most max_concurrent_batches
        # are outstanding; guarded by _lock against the output thread.
        self._pending_outputs: list[PendingAuxOutput] = []
        self._lock = Lock()
        self._max_concurrent_batches = vllm_config.max_concurrent_batches
        # Every TP rank participates in capture collectives, but only the
        # executor output rank owns the auxiliary output data plane.
        self._is_output_rank = get_tp_group().is_first_rank
        if not self._is_output_rank or self._use_capture_handoff:
            # RL assembles prior-turn routes from TQ lineage. Do not allocate
            # a KV-sized arena or register a shared route cache for this path.
            return

        shape_per_token = self._capturer.shape_per_token
        dtype: np.dtype[Any] = np.dtype(self._capturer.output_dtype_name)
        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        hashes_per_kv_block = scheduler_block_size // hash_block_size
        block_nbytes = hash_block_size * int(np.prod(shape_per_token)) * dtype.itemsize
        max_bytes = vllm_config.aux_output_config.max_bytes
        if max_bytes is None:
            max_bytes = kv_cache_config.num_blocks * hashes_per_kv_block * block_nbytes
        store: BlockObjectStore
        mooncake_worker = _get_mooncake_worker()
        if mooncake_worker is not None:
            from vllm.config.utils import hash_factors

            model_config = vllm_config.model_config
            namespace = hash_factors(
                {
                    "format": "routed-experts-v1",
                    "model": model_config.model,
                    "revision": model_config.revision,
                    "dtype": str(model_config.dtype),
                    "quantization": model_config.quantization,
                    "shape": shape_per_token,
                    "route_dtype": dtype.name,
                    "hash_block_size": hash_block_size,
                    "cache_prefix": mooncake_worker.aux_cache_prefix,
                }
            )
            store = MooncakeBlockObjectStore(
                client=mooncake_worker.store,
                replicate_config=mooncake_worker.store_replicate_config,
                namespace=namespace,
                max_bytes=max_bytes,
                object_nbytes=block_nbytes,
            )
            self._shared_store = store
            mooncake_worker.aux_store = store
        else:
            store = BlockObjectStore(max_bytes=max_bytes, object_nbytes=block_nbytes)
        self._store = BackgroundBlockObjectStore(
            store,
            max_pending_batches=2 * vllm_config.scheduler_config.max_num_seqs,
        )
        if mooncake_worker is not None:
            mooncake_worker.aux_store_writer = self._store
        self._buffer = RoutedExpertsBuffer(
            dtype,
            shape_per_token,
            hash_block_size,
            vllm_config.scheduler_config.max_num_seqs,
            max_num_batched_tokens,
            vllm_config.max_concurrent_batches,
        )

    def prepare_output(self, input_batch: InputBatch) -> PendingAuxOutput | None:
        """Snapshot one step's R3 tensor for asynchronous CPU transfer."""
        if not self._is_output_rank or self._step_metadata is None:
            return None

        request_ids = list(input_batch.req_ids)
        tracked_request_ids = frozenset(
            request_id
            for request_id in request_ids
            if not self._use_capture_handoff
            or request_id in self._step_metadata.requests
        )
        if not tracked_request_ids:
            return None
        # Keep full batch offsets, including uncaptured requests and MTP rows.
        query_start_loc = input_batch.query_start_loc_np[: len(request_ids) + 1]
        num_rows = int(query_start_loc[-1])
        pending_output = PendingAuxOutput(
            connector=self,
            request_ids=request_ids,
            tracked_request_ids=tracked_request_ids,
            token_starts=input_batch.num_computed_tokens_np,
            query_start_loc=query_start_loc,
            routed_experts_gpu=self._capturer.snapshot_routing_data(num_rows),
        )
        with self._lock:
            assert len(self._pending_outputs) < self._max_concurrent_batches, (
                "auxiliary output step outputs are not consumed in order"
            )
            self._pending_outputs.append(pending_output)
            for request_id in pending_output.request_ids:
                if request_id in pending_output.tracked_request_ids:
                    self._requests[request_id].pending_outputs += 1
        return pending_output

    def process_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        """Commit one consumed R3 snapshot and build request outputs.

        Request teardown deferred by begin_step is completed here once no
        in-flight step covers the request.
        """
        with self._lock:
            teardown = []
            release_keys: list[str] = []
            try:
                outputs = self._commit_output(pending)
            finally:
                self._pending_outputs.remove(pending)
                for request_id in pending.request_ids:
                    if request_id not in pending.tracked_request_ids:
                        continue
                    state = self._requests[request_id]
                    state.pending_outputs -= 1
                    if state.pending_outputs == 0 and state.finished:
                        teardown.append(request_id)
                        release_keys.extend(reversed(state.aux_output_keys))
            if teardown:
                if not self._use_capture_handoff:
                    self._publish_blocks([], release_keys=release_keys)
                self._teardown(teardown)
            return outputs

    def _commit_output(self, pending: PendingAuxOutput) -> dict[str, AuxRequestOutput]:
        buffer = self._buffer
        store = self._store
        if not self._use_capture_handoff:
            assert buffer is not None and store is not None

        routed_experts = pending.routed_experts
        num_sampled = pending.num_sampled
        num_rejected = pending.num_rejected
        assert (
            routed_experts is not None
            and num_sampled is not None
            and num_rejected is not None
        ), "auxiliary output CPU copy was not enqueued"

        # Publish the whole batch before materializing any consumer output.
        materialize_outputs: list[tuple[str, int, int]] = []
        block_batches = []
        outputs: dict[str, AuxRequestOutput] = {}

        # Use the ModelRunner's actual batch boundaries rather than rebuilding them.
        for request_id, token_start, start, end, sampled, rejected in zip(
            pending.request_ids,
            pending.token_starts,
            pending.query_start_loc[:-1],
            pending.query_start_loc[1:],
            num_sampled,
            num_rejected,
            strict=True,
        ):
            if request_id not in pending.tracked_request_ids:
                continue
            request_num_tokens = end - start
            assert request_num_tokens > 0, (
                "auxiliary output request token count must be positive"
            )
            state = self._requests[request_id]

            # Capture precedes speculative acceptance, so discard the rejected
            # suffix. Batch boundaries still span the full executed range.
            rejected = int(rejected)
            assert 0 <= rejected <= request_num_tokens, (
                "auxiliary output rejected-token count is invalid"
            )
            rows = routed_experts[start : end - rejected]

            capture_start = token_start
            capture_cursor = state.capture_cursor
            if capture_cursor is None:
                capture_cursor = capture_start

            assert capture_start >= capture_cursor, (
                "auxiliary output capture moved backwards"
            )
            if capture_start > capture_cursor:
                # Reattach after an optimistically scheduled suffix was rejected.
                assert capture_cursor < state.scheduled_cursor, (
                    "auxiliary output capture has an unbacked token gap"
                )
                capture_start = capture_cursor

            emit_start = state.emit_cursor
            token_end = capture_start + len(rows)
            state.capture_cursor = token_end
            state.scheduled_cursor = token_start + request_num_tokens
            if self._use_capture_handoff:
                start = max(emit_start, capture_start)
                if start < token_end:
                    state.handoff_rows.append(
                        AuxRequestOutput(start, rows[start - capture_start :].copy())
                    )
                if sampled > 0 and emit_start <= token_end:
                    outputs[request_id] = self._take_handoff_rows(
                        state, token_end, rows
                    )
                continue
            # Complete blocks without keys remain pending until a hash update.
            completed = self._capture_rows(request_id, state, capture_start, rows)
            block_batches.append((state, completed))

            if sampled > 0 and emit_start <= token_end:
                if emit_start >= capture_start:
                    outputs[request_id] = AuxRequestOutput(
                        emit_start, rows[emit_start - capture_start :]
                    )
                    state.emit_cursor = token_end
                else:
                    materialize_outputs.append((request_id, emit_start, token_end))

        if self._use_capture_handoff:
            return outputs
        assert buffer is not None
        # A consumer may reuse a block produced earlier in the same batch.
        self._publish_blocks(block_batches)

        for request_id, emit_start, token_end in materialize_outputs:
            state = self._requests[request_id]
            outputs[request_id] = AuxRequestOutput(
                emit_start, self._read_rows(request_id, emit_start, token_end)
            )
            state.emit_cursor = token_end
        return outputs

    @staticmethod
    def _take_handoff_rows(
        state: _WorkerRequestState, token_end: int, template: np.ndarray
    ) -> AuxRequestOutput:
        """Deliver new rows; training obtains the omitted parent prefix from TQ."""
        cursor = state.emit_cursor
        parts = []
        for chunk in state.handoff_rows:
            if cursor != chunk.token_start:
                raise RuntimeError(
                    "capture handoff has missing or overlapping routes at tokens "
                    f"{cursor}:{chunk.token_start}; only the TQ-owned prefix may "
                    "be omitted, never substituted with trainer routing"
                )
            parts.append(chunk.rows)
            cursor = chunk.token_start + len(chunk.rows)
        assert cursor == token_end, "capture handoff has no computed suffix"
        rows = (
            (parts[0] if len(parts) == 1 else np.concatenate(parts))
            if parts
            else template[:0].copy()
        )
        output = AuxRequestOutput(state.emit_cursor, rows)
        state.handoff_rows.clear()
        state.emit_cursor = token_end
        return output

    def _capture_rows(
        self,
        request_id: str,
        state: _WorkerRequestState,
        token_start: int,
        rows: np.ndarray,
    ) -> list[tuple[int, np.ndarray]]:
        buffer = self._buffer
        assert buffer is not None
        return buffer.capture(request_id, token_start, rows)

    def _read_rows(
        self, request_id: str, token_start: int, token_end: int
    ) -> np.ndarray:
        buffer, store = self._buffer, self._store
        assert buffer is not None and store is not None
        state = self._requests[request_id]
        block_size = buffer.block_size
        emit_start = token_start
        stored_end = (
            min(token_end // block_size, len(state.aux_output_keys)) * block_size
        )
        if emit_start < stored_end:
            first_block = emit_start // block_size
            stored = materialize_routed_experts(
                store,
                state.aux_output_keys[first_block : stored_end // block_size],
                shape_per_token=buffer.shape_per_token,
                dtype=buffer.dtype,
            )
            local_start = emit_start % block_size
            rows = stored[local_start : local_start + stored_end - emit_start]
            if stored_end < token_end:
                rows = np.concatenate(
                    (rows, buffer.read(request_id, stored_end, token_end))
                )
        else:
            rows = buffer.read(request_id, emit_start, token_end)
        return rows

    def _publish_blocks(
        self,
        batches: list[tuple[_WorkerRequestState, list[tuple[int, np.ndarray]]]],
        retain_keys: Sequence[str] = (),
        release_keys: Sequence[str] = (),
    ) -> None:
        store = self._store
        buffer = self._buffer
        assert store is not None and buffer is not None
        ready_batches = []
        for state, completed in batches:
            blocks = state.pending_blocks + completed
            keyed_end = len(state.aux_output_keys) * buffer.block_size
            ready = [(start, rows) for start, rows in blocks if start < keyed_end]
            state.pending_blocks = [
                (start, buffer.retain_block(rows))
                for start, rows in blocks
                if start >= keyed_end
            ]
            if ready:
                ready_batches.append((state.aux_output_keys, ready))
        if ready_batches or retain_keys or release_keys:
            publish_routed_experts(
                store,
                batches=ready_batches,
                block_size=buffer.block_size,
                retain_keys=retain_keys,
                release_keys=release_keys,
            )
        for _, blocks in ready_batches:
            for _, rows in blocks:
                buffer.release_block(rows)

    def _teardown(self, request_ids: Iterable[str]) -> None:
        """Drop finished requests' temporary state after publishing key releases."""
        buffer = self._buffer
        for request_id in request_ids:
            state = self._requests.pop(request_id)
            if buffer is not None:
                for _, rows in state.pending_blocks:
                    buffer.release_block(rows)
                buffer.discard(request_id)

    def drain(self) -> None:
        """Require consumed GPU snapshots and completed route publication."""
        with self._lock:
            if self._pending_outputs:
                raise RuntimeError("cannot refit with auxiliary output in flight")
            if self._store is not None:
                self._store.drain()

    def clear_cached_outputs(self) -> None:
        """Clear routes alongside KV, preserving releases until the next step."""
        self.drain()
        if self._store is not None:
            self._store.clear()

    def begin_step(self, metadata: AuxOutputConnectorMetadata | None) -> None:
        """Apply one scheduler step's request and block-hash updates.

        While an unconsumed step covers a finished request, its teardown is
        deferred to that step's process_output.
        """
        self._step_metadata = metadata
        if not self._is_output_rank or metadata is None:
            return
        assert not metadata.requests.keys() & metadata.finished_requests, (
            "auxiliary output request cannot run and finish in one step"
        )
        assert metadata.generation >= self._generation, (
            "auxiliary output metadata generation moved backwards"
        )
        with self._lock:
            release_keys: list[str] = []
            if metadata.generation > self._generation:
                # A generation change follows a prefix-cache reset, which the
                # scheduler only performs once all model output is consumed.
                assert not self._pending_outputs, (
                    "auxiliary output generation changed with output in flight"
                )
                release_keys.extend(
                    key
                    for state in self._requests.values()
                    for key in reversed(state.aux_output_keys)
                )
                if self._buffer is not None:
                    self._buffer.reset()
                self._requests.clear()
                self._generation = metadata.generation
                if self._shared_store is not None:
                    assert self._store is not None
                    self._store.drain()
                    self._shared_store.clear()
            for request_id, emit_start in metadata.requests.items():
                state = self._requests.setdefault(
                    request_id, _WorkerRequestState(emit_cursor=emit_start)
                )
                if state.pending_outputs == 0:
                    # In-flight steps leave the worker cursor behind the
                    # scheduler's optimistic view; only check settled requests.
                    assert emit_start <= state.emit_cursor, (
                        "auxiliary output Scheduler emit cursor moved ahead"
                    )
            block_batches: list[
                tuple[_WorkerRequestState, list[tuple[int, np.ndarray]]]
            ] = []
            retained_keys: list[str] = []
            hashes = {} if self._use_capture_handoff else metadata.block_hashes
            for request_id, block_hashes in hashes.items():
                state = self._requests[request_id]
                keys = (
                    self._shared_store.keys(list(block_hashes))
                    if self._shared_store is not None
                    else routed_experts_keys(block_hashes, str(self._generation))
                )
                state.aux_output_keys.extend(keys)
                retained_keys.extend(keys)
                block_batches.append((state, []))
            finished_now: list[str] = []
            for request_id in metadata.finished_requests:
                state = self._requests[request_id]
                state.finished = True
                if state.pending_outputs:
                    continue
                finished_now.append(request_id)
                release_keys.extend(reversed(state.aux_output_keys))
            if not self._use_capture_handoff:
                self._publish_blocks(block_batches, retained_keys, release_keys)
            self._teardown(finished_now)

    def close(self) -> None:
        with self._lock:
            self._pending_outputs.clear()
            self._requests.clear()
            if self._store is not None:
                try:
                    self._store.close()
                finally:
                    self._store = None


def _get_mooncake_worker() -> MooncakeStoreWorker | None:
    from vllm.distributed.kv_transfer.kv_transfer_state import (
        get_kv_transfer_group,
        has_kv_transfer_group,
    )

    if not has_kv_transfer_group():
        return None
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import (
        MooncakeStoreConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )

    pending = [get_kv_transfer_group()]
    workers = []
    while pending:
        connector = pending.pop()
        if isinstance(connector, MultiConnector):
            pending.extend(connector.sub_connectors)
        elif isinstance(connector, MooncakeStoreConnector):
            workers.append(connector.connector_worker)
    if len(workers) > 1:
        raise ValueError(
            "Expert-route storage requires a single MooncakeStoreConnector"
        )
    return workers[0] if workers else None


def get_aux_output_connector(
    model: torch.nn.Module, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> AuxOutputWorkerConnector:
    return AuxOutputWorkerConnector(
        model=model,
        kv_cache_config=kv_cache_config,
        vllm_config=vllm_config,
    )
