# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-shot diagnostics for blocked multiprocessing worker RPCs."""

import faulthandler
import logging
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tempfile import _TemporaryFileWrapper

logger = logging.getLogger(__name__)
_PROC = Path("/proc")
_CGROUP = Path("/sys/fs/cgroup")
_READ_LIMIT = 16 * 1024
_REPORT_LIMIT = 512 * 1024
_LOG_LIMIT = 64 * 1024
_MAX_THREADS = 256
_MODEL_METHODS = frozenset(
    ("execute_model", "sample_tokens", "execute_dummy_batch", "take_draft_token_ids")
)


class RpcStallWatchdog:
    """Observe actual RPC waits, including enqueue, without changing deadlines.

    Only model execution is watched: model loading/refit and idle/non-consumed
    futures must not spend the one-shot diagnostic budget. One sleeping thread
    serves all calls; no per-call timer threads or periodic filesystem reads.
    """

    def __init__(self, timeout: float, dump: Callable[[str, str, float], None]) -> None:
        self._timeout = timeout
        self._dump = dump
        self._condition = threading.Condition()
        self._pending: dict[object, tuple[str, str, float]] = {}
        self._stopped = False
        self._thread = threading.Thread(
            target=self._run, name="WorkerStallWatchdog", daemon=True
        )
        self._thread.start()

    @contextmanager
    def watch(self, method: object, phase: str) -> Iterator[None]:
        token = object()
        enabled = False
        if isinstance(method, str) and method in _MODEL_METHODS:
            with self._condition:
                enabled = not self._stopped
                if enabled:
                    self._pending[token] = (method, phase, time.monotonic())
                    self._condition.notify()
        try:
            yield
        finally:
            if enabled:
                with self._condition:
                    self._pending.pop(token, None)
                    self._condition.notify()

    def close(self) -> None:
        with self._condition:
            self._stopped = True
            self._pending.clear()
            self._condition.notify()

    def _run(self) -> None:
        with self._condition:
            while not self._stopped:
                if not self._pending:
                    self._condition.wait()
                    continue
                method, phase, started = min(
                    self._pending.values(), key=lambda item: item[2]
                )
                elapsed = time.monotonic() - started
                if elapsed < self._timeout:
                    self._condition.wait(self._timeout - elapsed)
                    continue
                self._stopped = True
                self._pending.clear()
                break
            else:
                return
        try:
            self._dump(method, phase, elapsed)
        except Exception:
            # Diagnostics cannot replace the RPC result or its original error.
            logger.exception("[worker-stall] Diagnostic collection failed")


def register_worker_traceback() -> "_TemporaryFileWrapper[bytes] | None":
    """Install a C-level handler that can dump even while the worker holds the GIL.

    Keep the returned file alive until worker shutdown. The READY handshake
    advertises its path; the parent never signals a worker without this opt-in.
    """
    if not hasattr(signal, "SIGUSR2"):
        return None
    if signal.getsignal(signal.SIGUSR2) != signal.SIG_DFL:
        logger.warning("[worker-stall] SIGUSR2 already owned; stack dump disabled")
        return None
    output = None
    try:
        output = tempfile.NamedTemporaryFile(  # noqa: SIM115 - held for worker lifetime
            prefix=f"vllm-worker-{os.getpid()}-",
            suffix=".trace",
            dir="/tmp",
            delete=False,
        )
        faulthandler.register(signal.SIGUSR2, file=output, all_threads=True)
        return output
    except (OSError, RuntimeError, ValueError):
        if output is not None:
            output.close()
            Path(output.name).unlink(missing_ok=True)
        logger.exception("[worker-stall] Could not register worker stack dump")
        return None


def close_worker_traceback(output: "_TemporaryFileWrapper[bytes] | None") -> None:
    if output is None:
        return
    # A parent may already have decided to signal us. Ignore late signals rather
    # than restoring their default (fatal) action during normal shutdown.
    faulthandler.unregister(signal.SIGUSR2)
    signal.signal(signal.SIGUSR2, signal.SIG_IGN)
    output.close()
    try:
        path = Path(output.name)
        if path.stat().st_size == 0:
            path.unlink()
    except OSError:
        pass


def _read(path: Path, limit: int = _READ_LIMIT) -> str:
    try:
        with path.open("rb") as source:
            data = source.read(limit + 1)
        return data[:limit].decode(errors="replace").strip() + (
            "\n[truncated]" if len(data) > limit else ""
        )
    except OSError as exc:
        return f"unavailable: {exc}"


def _snapshot(pid: int, *, threads: bool) -> str:
    root = _PROC / str(pid)
    sections = []
    for name in ("status", "io", "stat", "schedstat", "cgroup"):
        sections.append(f"{root / name}:\n{_read(root / name)}")
    for line in _read(root / "cgroup").splitlines():
        if line.startswith("0::"):
            relative = Path(line[3:].lstrip("/"))
            if ".." not in relative.parts:
                cgroup = _CGROUP / relative
                for name in (
                    "io.pressure",
                    "cpu.pressure",
                    "memory.pressure",
                    "io.stat",
                    "io.max",
                    "memory.current",
                    "memory.max",
                    "memory.events",
                ):
                    sections.append(f"{cgroup / name}:\n{_read(cgroup / name)}")
    if threads:
        try:
            tasks = sorted((root / "task").iterdir(), key=lambda path: int(path.name))
            for task in tasks[:_MAX_THREADS]:
                state = next(
                    (
                        line
                        for line in _read(task / "status").splitlines()
                        if line.startswith("State:")
                    ),
                    "State: unavailable",
                )
                sections.append(
                    f"tid={task.name} name={_read(task / 'comm')} {state} "
                    f"wchan={_read(task / 'wchan')}\n{_read(task / 'stack')}"
                )
            if len(tasks) > _MAX_THREADS:
                sections.append(f"[threads truncated: {_MAX_THREADS}/{len(tasks)}]")
        except OSError as exc:
            sections.append(f"threads unavailable: {exc}")
    return "\n".join(sections)


def _system_snapshot() -> str:
    names = ("pressure/io", "pressure/cpu", "pressure/memory", "meminfo", "diskstats")
    return "\n".join(f"{_PROC / name}:\n{_read(_PROC / name)}" for name in names)


def _persist_dump(paths: list[str], directory: str) -> None:
    # A separate interpreter bounds ordinary I/O stalls without importing vLLM
    # or touching CUDA. This runs in a daemon thread: even an uninterruptible
    # filesystem syscall cannot hold the inference or diagnostic logging path.
    script = """
import os, shutil, sys
from pathlib import Path
destination = Path(sys.argv[1])
destination.mkdir(parents=True, exist_ok=True)
for source in sys.argv[2:]:
    target = destination / Path(source).name
    partial = target.with_name(target.name + '.partial')
    shutil.copyfile(source, partial)
    os.replace(partial, target)
"""
    destination = str(Path(directory) / socket.gethostname())
    for attempt in range(3):
        try:
            subprocess.run(
                [sys.executable, "-c", script, destination, *paths],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=True,
            )
            logger.warning("[worker-stall] Persisted full dump to %s", destination)
            return
        except (OSError, subprocess.SubprocessError) as exc:
            logger.warning(
                "[worker-stall] Persistent copy attempt %d/3 to %s failed: %s; "
                "local files remain at %s",
                attempt + 1,
                destination,
                exc,
                paths,
            )
            if attempt < 2:
                time.sleep(5)


def dump_worker_stall(
    workers: dict[int, tuple[int, str | None]],
    method: str,
    phase: str,
    elapsed: float,
    *,
    persistent_dir: str | None,
) -> None:
    """Signal registered local children and persist evidence before logging.

    Two snapshots expose progress in I/O counters and pressure totals. Only
    procfs/cgroupfs and /tmp are read; no traversals of model/cache directories,
    debugger attachment, CUDA calls, or extra worker RPCs are performed.
    """
    with tempfile.NamedTemporaryFile(
        prefix=f"vllm-worker-stall-{os.getpid()}-",
        suffix=".log",
        dir="/tmp",
        delete=False,
    ) as report:
        remaining = _REPORT_LIMIT

        def write(text: str) -> None:
            nonlocal remaining
            data = (text + "\n").encode(errors="replace")
            if len(data) > remaining:
                data = data[: max(0, remaining - 32)] + b"\n[report truncated]\n"
            if remaining > 0:
                report.write(data[:remaining])
                report.flush()
                remaining -= min(len(data), remaining)

        header = (
            f"[worker-stall] host={socket.gethostname()} engine_pid={os.getpid()} "
            f"method={method} phase={phase} waited_s={elapsed:.3f} "
            f"utc={datetime.now(UTC).isoformat()} local_workers={list(workers)}"
        )
        write(header)
        live = {}
        for pid, (rank, trace) in workers.items():
            status = _read(_PROC / str(pid) / "status")
            parent = next(
                (line for line in status.splitlines() if line.startswith("PPid:")), ""
            )
            if parent.split()[1:] != [str(os.getpid())]:
                write(f"rank={rank} pid={pid}: not a live local child; skipping")
                continue
            live[pid] = (rank, trace)
            write(f"rank={rank} pid={pid} traceback_file={trace}")
            if trace is not None:
                try:
                    os.kill(pid, signal.SIGUSR2)
                except OSError as exc:
                    write(f"pid={pid}: stack signal failed: {exc}")
        write(f"snapshot=1 monotonic_s={time.monotonic():.6f}\n{_system_snapshot()}")
        for pid in live:
            write(_snapshot(pid, threads=True))
        time.sleep(1.0)
        stack_sections = []
        for pid, (rank, trace) in live.items():
            section = f"Python threads rank={rank} pid={pid}:\n" + (
                _read(Path(trace), _LOG_LIMIT) if trace else "handler unavailable"
            )
            write(section)
            stack_sections.append(section)
        write(f"snapshot=2 monotonic_s={time.monotonic():.6f}\n{_system_snapshot()}")
        for pid in live:
            write(_snapshot(pid, threads=False))
        path = Path(report.name)
    if persistent_dir:
        paths = [str(path), *(trace for _, trace in live.values() if trace)]
        threading.Thread(
            target=_persist_dump,
            args=(paths, persistent_dir),
            name="WorkerStallPersist",
            daemon=True,
        ).start()
    stacks = "\n".join(stack_sections)
    logger.warning(
        "[worker-stall] One-shot dump saved to %s (node-local); "
        "persistent directory=%s; RPC timeout unchanged. "
        "%s\nPython stack excerpt:\n%s\nLinux snapshot excerpt:\n%s",
        path,
        persistent_dir,
        header,
        stacks[: _LOG_LIMIT // 2],
        _read(path, _LOG_LIMIT // 2),
    )
