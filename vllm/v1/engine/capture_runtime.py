# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional engine-local capture I/O, isolated from the GPU scheduling loop."""

import asyncio
import threading
import uuid
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any, Protocol

import msgspec

from vllm.logger import init_logger
from vllm.utils.import_utils import resolve_obj_by_qualname

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreOutput, EngineCoreRequest

logger = init_logger(__name__)


class CaptureAdapter(Protocol):
    """RL owns the staging schema; vLLM supplies native request/output objects."""

    async def prepare(self, request: "EngineCoreRequest") -> None: ...

    def observe(self, output: "EngineCoreOutput") -> None: ...

    async def finalize(
        self, request_id: str, served_tokens: int, prefill_key: str | None
    ) -> dict[str, Any]: ...

    def finish(self, request_id: str) -> None: ...

    def discard(self, request_id: str) -> None: ...

    async def suspend(self) -> None: ...

    async def drain(self, *, release_transients: bool = False) -> None: ...

    async def close(self) -> None: ...

    def render_metrics(self) -> str: ...


class EngineCapture:
    """Run asynchronous storage work without blocking input or output sockets."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.adapter: CaptureAdapter | None = None
        self.pending: dict[str, asyncio.Task] = {}
        self.failure: BaseException | None = None
        self.writes: dict[str, asyncio.Task] = {}
        self.results: dict[str, asyncio.Task] = {}
        self.result_url: str | None = None
        self._metadata: dict[str, dict[str, Any]] = {}
        self._closed_admission = False
        self._defer_admission = False
        self._parked: dict[str, Callable[[], None]] = {}
        self._drained = False
        self._suspended = False
        self._barrier_pending = False
        self._barrier_task: asyncio.Task | None = None
        self._admission_lock = threading.Lock()
        self._preparing: set[str] = set()
        self._active: set[str] = set()
        self.thread = threading.Thread(
            target=self._run, name="engine-capture", daemon=True
        )
        self.thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def configure(self, factory: str, config: dict[str, Any]) -> Future:
        """Load the operator-selected adapter once, via the engine utility API."""

        async def configure() -> bool:
            if self.adapter is not None:
                raise RuntimeError("engine capture is already configured")
            self.adapter = await resolve_obj_by_qualname(factory)(config)
            self.result_url = config.get("result_url")
            return True

        return asyncio.run_coroutine_threadsafe(configure(), self.loop)

    def render_metrics(self) -> str:
        """Read thread-safe counters even when capture work is stalled or failed."""
        if self.adapter is None:
            raise RuntimeError("engine capture must be configured before scraping")
        return self.adapter.render_metrics()

    def _adapter(self) -> CaptureAdapter:
        if self.failure is not None:
            raise RuntimeError("engine capture failed") from self.failure
        if self.adapter is None:
            raise RuntimeError("engine capture must be configured before requests")
        return self.adapter

    def prepare(
        self,
        request: "EngineCoreRequest",
        ready: Callable[[], None],
        failed: Callable[[], None],
    ) -> None:
        async def prepare() -> None:
            scheduled = False
            try:
                context = request.capture_context
                assert context is not None
                await self._adapter().prepare(request)
                # Serialize ADD publication with input-thread ABORT admission.
                # Otherwise a slow lookup could enqueue ADD after its ABORT.
                with self._admission_lock:
                    if request.request_id in self._preparing:
                        self._metadata[request.request_id] = {
                            "request_id": request.request_id,
                            "prompt_tokens": len(request.prompt_token_ids or []),
                            "phase": context.phase,
                            "prefill_key": context.prefill_key,
                        }
                        if self.result_url is not None:
                            # Match Gym's admission schema in the pending receipt.
                            identity_field = (
                                "capture_key"
                                if "capture_key" in context.admission
                                else "rollout_id"
                            )
                            self._metadata[request.request_id].update(
                                {
                                    identity_field: context.admission[identity_field],
                                    "model_call_id": context.admission["model_call_id"],
                                }
                            )
                        ready()
                        scheduled = True
                    else:
                        self._adapter().discard(request.request_id)
            except asyncio.CancelledError:
                if self.adapter is not None:
                    self.adapter.discard(request.request_id)
            except Exception:
                if self.adapter is not None:
                    self.adapter.discard(request.request_id)
                # Preserve the active exception for the engine's error reporter.
                failed()
            finally:
                with self._admission_lock:
                    self._preparing.discard(request.request_id)
                    if not scheduled:
                        self._active.discard(request.request_id)
                        self._metadata.pop(request.request_id, None)
                self.pending.pop(request.request_id, None)

        def start() -> None:
            with self._admission_lock:
                if request.request_id not in self._preparing:
                    self._active.discard(request.request_id)
                    return
            self.pending[request.request_id] = self.loop.create_task(prepare())

        with self._admission_lock:
            if self._closed_admission and not self._defer_admission:
                raise RuntimeError("engine capture is paused")
            if request.request_id in self._active or request.request_id in self._parked:
                raise ValueError("duplicate capture request")
            if self._closed_admission:
                if self._defer_admission and self.failure is None:
                    # A P/D handoff can arrive after the receiving pool pauses.
                    # Retain its original context without reading its fragment
                    # or admitting GPU work until the fleet resumes.
                    self._parked[request.request_id] = start
                    return
                raise RuntimeError("engine capture is paused")
            self._active.add(request.request_id)
            self._preparing.add(request.request_id)
            # Publish preparation before a concurrent suspension closes admission.
            self.loop.call_soon_threadsafe(start)

    def abort_pending(self, request_ids: list[str]) -> None:
        """Cancel unscheduled lookups; retain generated data for stop trimming."""
        with self._admission_lock:
            self._preparing.difference_update(request_ids)
            for request_id in request_ids:
                self._parked.pop(request_id, None)

        def abort() -> None:
            for request_id in request_ids:
                if task := self.pending.get(request_id):
                    task.cancel()

        self.loop.call_soon_threadsafe(abort)

    def wire_output(
        self, output: "EngineCoreOutput", engine_index: int
    ) -> "EngineCoreOutput":
        """Keep training arrays in Python; send only text tokens and coordination."""
        with self._admission_lock:
            metadata = self._metadata.get(output.request_id)
            if metadata is None:
                return output
            metadata = {**metadata, "engine_index": engine_index}
        return msgspec.structs.replace(
            output,
            new_logprobs=None,
            routed_experts=None,
            kv_transfer_params={
                **(output.kv_transfer_params or {}),
                "__nemo_rl_capture": metadata,
            },
        )

    def observe(self, output: "EngineCoreOutput") -> None:
        self.observe_batch([output])

    def observe_batch(self, outputs: list["EngineCoreOutput"]) -> None:
        """Enqueue one callback per engine batch, before finish/finalize callbacks."""
        with self._admission_lock:
            captured = tuple(
                item for item in outputs if item.request_id in self._active
            )
        if not captured:
            return

        # Keep our own container: the socket thread replaces entries in outputs
        # with wire copies. The original objects own the training arrays.
        def observe() -> None:
            for output in captured:
                try:
                    self._adapter().observe(output)
                except Exception as error:
                    self.failure = error
                    logger.exception(
                        "Engine capture output failed: %s", output.request_id
                    )
                    return

        self.loop.call_soon_threadsafe(observe)

    def finalize(
        self, request_id: str, served_tokens: int, prefill_key: str | None
    ) -> Future:
        """Start finalization after the frontend supplies its final served length."""

        async def write() -> dict[str, Any]:
            try:
                result = await self._adapter().finalize(
                    request_id, served_tokens, prefill_key
                )
                if result.get("disposition") == "capture_failed":
                    raise RuntimeError("engine capture storage rejected the row")
                with self._admission_lock:
                    self._active.discard(request_id)
                    self._metadata.pop(request_id, None)
                return result
            except Exception as error:
                self.failure = error
                logger.exception(
                    "Background capture finalization failed: %s", request_id
                )
                raise
            finally:
                self.writes.pop(request_id, None)

        async def finalize() -> dict[str, Any]:
            if request_id in self.writes:
                raise ValueError("capture finalization already pending")
            self._adapter()
            metadata = self._metadata.get(request_id, {})
            task = self.loop.create_task(write())
            self.writes[request_id] = task
            if self.result_url is not None and metadata["phase"] == "decode":
                ticket = uuid.uuid4().hex
                self.results[ticket] = task
                # Observe background failures even if no consumer ever resolves
                # the handle; the task remains available for retrying readers.
                task.add_done_callback(
                    lambda done: None if done.cancelled() else done.exception()
                )
                identity_field = (
                    "capture_key" if "capture_key" in metadata else "rollout_id"
                )
                return {
                    "disposition": "pending",
                    identity_field: metadata[identity_field],
                    "model_call_id": metadata["model_call_id"],
                    "resolve_url": f"{self.result_url}/{ticket}",
                }
            return await asyncio.shield(task)

        return asyncio.run_coroutine_threadsafe(finalize(), self.loop)

    def resolve_result(self, ticket: str) -> Future:
        """Wait for one capture without transferring cancellation to its write."""

        async def resolve() -> dict[str, Any]:
            return await asyncio.shield(self.results[ticket])

        return asyncio.run_coroutine_threadsafe(resolve(), self.loop)

    def release_result(self, ticket: str) -> Future:
        """Forget acknowledged metadata after Gym has durably recorded it."""

        async def release() -> bool:
            task = self.results.get(ticket)
            if task is not None:
                if not task.done():
                    raise ValueError("cannot release a pending capture")
                del self.results[ticket]
            return True

        return asyncio.run_coroutine_threadsafe(release(), self.loop)

    def finish(self, request_id: str) -> None:
        # Called after the scheduler abort and all previously queued outputs.
        def finish() -> None:
            try:
                self._adapter().finish(request_id)
            except Exception as error:
                self.failure = error
                logger.exception("Could not finish engine capture: %s", request_id)

        self.loop.call_soon_threadsafe(finish)

    def drain(self, *, release_transients: bool = False) -> Future:
        """Drain storage and actor cleanup before refit.

        Reclaim P/D fragments only after every engine has drained: another
        engine may still need a fragment to complete its background write.
        Completed receipts and training records survive both barriers.
        """
        return self._quiesce(
            preserve_calls=False, release_transients=release_transients
        )

    def pause_admission(self) -> None:
        """Park new preparations before a keep-pause stops GPU scheduling."""
        if self.failure is not None:
            raise RuntimeError("cannot pause failed capture") from self.failure
        with self._admission_lock:
            if self._closed_admission and not self._defer_admission:
                raise RuntimeError("capture admission is already closed for a barrier")
            self._closed_admission = self._defer_admission = True

    def suspend(self) -> Future:
        """Settle queued work while retaining unfinished calls and handoffs.

        The caller must first pause GPU execution and fence the output queue.
        Capture callbacks preceding that fence run before this barrier. No
        finish/finalize is synthesized; owned partial outputs survive resume.
        """
        return self._quiesce(preserve_calls=True)

    def _quiesce(
        self, *, preserve_calls: bool, release_transients: bool = False
    ) -> Future:
        with self._admission_lock:
            if self._barrier_pending:
                raise RuntimeError("capture barrier is already pending")
            self._closed_admission = True
            self._drained = self._suspended = False
            self._barrier_pending = True

        async def quiesce() -> bool:
            self._barrier_task = asyncio.current_task()
            try:
                for tasks in (self.pending, self.writes):
                    await asyncio.gather(
                        *(asyncio.shield(task) for task in list(tasks.values()))
                    )
                adapter = self._adapter()
                if preserve_calls:
                    await adapter.suspend()
                else:
                    with self._admission_lock:
                        if self._active or self._parked:
                            count = len(self._active) + len(self._parked)
                            raise RuntimeError(
                                f"cannot refit with {count} unfinalized captures"
                            )
                    await adapter.drain(release_transients=release_transients)
                # An output callback may have failed while awaiting I/O.
                self._adapter()
                with self._admission_lock:
                    self._drained = not preserve_calls
                    self._suspended = preserve_calls
                return True
            except (Exception, asyncio.CancelledError) as error:
                self.failure = error
                raise
            finally:
                self._barrier_task = None
                with self._admission_lock:
                    self._barrier_pending = False

        return asyncio.run_coroutine_threadsafe(quiesce(), self.loop)

    def resume(self) -> None:
        if self.failure is not None:
            raise RuntimeError("cannot resume failed capture") from self.failure
        with self._admission_lock:
            if self._barrier_pending or (
                not self._suspended
                and (self._active or (self._closed_admission and not self._drained))
            ):
                raise RuntimeError("cannot resume undrained capture")
            self._closed_admission = self._defer_admission = False
            self._drained = self._suspended = False
            for request_id, start in self._parked.items():
                self._active.add(request_id)
                self._preparing.add(request_id)
                self.loop.call_soon_threadsafe(start)
            self._parked.clear()

    def discard(self, request_id: str) -> Future:
        with self._admission_lock:
            self._parked.pop(request_id, None)
            self._preparing.discard(request_id)

        async def discard() -> None:
            if task := self.pending.get(request_id):
                task.cancel()
                await task
            # Cleanup must remain possible after an output-validation failure.
            if self.adapter is not None:
                self.adapter.discard(request_id)
            with self._admission_lock:
                self._active.discard(request_id)
                self._metadata.pop(request_id, None)

        return asyncio.run_coroutine_threadsafe(discard(), self.loop)

    def close(self) -> None:
        with self._admission_lock:
            self._parked.clear()

        async def close() -> None:
            tasks = list(self.pending.values()) + list(self.writes.values())
            if self._barrier_task is not None:
                tasks.append(self._barrier_task)
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if self.adapter is not None:
                await self.adapter.close()

        try:
            asyncio.run_coroutine_threadsafe(close(), self.loop).result(timeout=10)
        except Exception:
            # Storage teardown must not prevent executor/GPU cleanup.
            logger.exception("Engine capture shutdown failed")
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=10)
