# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Worker stalls remain diagnosable without GPUs or a responsive worker GIL."""

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from vllm.v1.executor import worker_stall as diagnostics


def test_watchdog_dumps_once_without_replacing_rpc_timeout():
    dumped = threading.Event()
    calls = []

    def dump(*args):
        calls.append(args)
        dumped.set()

    watchdog = diagnostics.RpcStallWatchdog(0.05, dump)
    error = TimeoutError("original RPC timeout")
    try:
        with (
            pytest.raises(TimeoutError) as caught,
            watchdog.watch("sample_tokens", "response"),
        ):
            assert dumped.wait(2)
            raise error
        assert caught.value is error
        with watchdog.watch("execute_model", "enqueue"):
            time.sleep(0.1)
        assert len(calls) == 1
        assert calls[0][:2] == ("sample_tokens", "response")
        assert calls[0][2] >= 0.05
    finally:
        watchdog.close()


def test_idle_refit_and_completed_waits_do_not_trigger_dump():
    dumped = threading.Event()
    watchdog = diagnostics.RpcStallWatchdog(0.1, lambda *args: dumped.set())
    try:
        # A future can be left unconsumed, or an engine paused, for a long time.
        assert not dumped.wait(0.15)
        with watchdog.watch("update_weights", "response"):
            assert not dumped.wait(0.15)
        for _ in range(20):
            with watchdog.watch("sample_tokens", "response"):
                pass
        assert not dumped.wait(0.15)
        with watchdog.watch("execute_model", "enqueue"):
            assert dumped.wait(2)
    finally:
        watchdog.close()


def test_close_cancels_pending_diagnostic():
    dumped = threading.Event()
    watchdog = diagnostics.RpcStallWatchdog(0.1, lambda *args: dumped.set())
    with watchdog.watch("sample_tokens", "response"):
        watchdog.close()
        assert not dumped.wait(0.2)


def test_diagnostic_failure_does_not_fail_rpc(caplog):
    entered = threading.Event()

    def fail(*args):
        entered.set()
        raise OSError("diagnostic disk unavailable")

    watchdog = diagnostics.RpcStallWatchdog(0.05, fail)
    with watchdog.watch("sample_tokens", "response"):
        assert entered.wait(2)
    watchdog._thread.join(timeout=2)
    assert "Diagnostic collection failed" in caplog.text


@pytest.fixture
def proc_tree(tmp_path, monkeypatch):
    proc = tmp_path / "proc"
    cgroup = tmp_path / "cgroup"
    proc.mkdir()
    cgroup.mkdir()
    (proc / "pressure").mkdir()
    (proc / "pressure/io").write_text("some avg10=25.00 total=12345\n")
    (proc / "meminfo").write_text("Dirty: 1234 kB\nWriteback: 567 kB\n")
    (proc / "diskstats").write_text("259 0 nvme0n1 counters\n")
    for pid in (123, 124, 125):
        root = proc / str(pid)
        root.mkdir()
        parent = os.getpid() if pid != 125 else -1
        (root / "status").write_text(f"PPid:\t{parent}\nState:\tD (disk sleep)\n")
        (root / "io").write_text("read_bytes: 1024\nwrite_bytes: 4096\n")
        (root / "cgroup").write_text("0::/slurm/job\n")
        task = root / "task" / str(pid)
        task.mkdir(parents=True)
        (task / "status").write_text("State:\tD (disk sleep)\n")
        (task / "comm").write_text("worker\n")
        (task / "wchan").write_text("io_schedule\n")
        # Missing kernel stack permission/file must not prevent other evidence.
    group = cgroup / "slurm/job"
    group.mkdir(parents=True)
    (group / "io.pressure").write_text("some avg10=50.00 total=34567\n")
    monkeypatch.setattr(diagnostics, "_PROC", proc)
    monkeypatch.setattr(diagnostics, "_CGROUP", cgroup)
    original = diagnostics.tempfile.NamedTemporaryFile
    monkeypatch.setattr(
        diagnostics.tempfile,
        "NamedTemporaryFile",
        lambda **kw: original(**{**kw, "dir": tmp_path}),
    )
    return proc


def test_dump_persists_stacks_and_io_evidence_for_registered_children_only(
    proc_tree, tmp_path, monkeypatch, caplog
):
    trace = tmp_path / "worker.trace"
    trace.write_text("")
    signals = []

    def signal_worker(pid, sig):
        signals.append((pid, sig))
        trace.write_text("Thread: blocked_in_cuda_synchronize\n")

    monkeypatch.setattr(diagnostics.os, "kill", signal_worker)
    destination = tmp_path / "shared logs"
    diagnostics.dump_worker_stall(
        {123: (3, str(trace)), 124: (4, None), 125: (5, str(trace))},
        "sample_tokens",
        "response",
        60.0,
        persistent_dir=str(destination),
    )
    assert signals == [(123, signal.SIGUSR2)]
    host_dir = destination / diagnostics.socket.gethostname()
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline and not (host_dir / trace.name).exists():
        time.sleep(0.01)
    report = next(host_dir.glob("*.log")).read_text()
    assert "blocked_in_cuda_synchronize" in report
    assert "pid=125: not a live local child" in report
    assert "State:\tD (disk sleep) wchan=io_schedule" in report
    assert "read_bytes: 1024" in report
    assert "Dirty: 1234" in report and "Writeback: 567" in report
    assert "some avg10=50.00" in report
    assert "snapshot=1" in report and "snapshot=2" in report
    assert "unavailable:" in report
    assert (host_dir / trace.name).read_text() == trace.read_text()
    assert "blocked_in_cuda_synchronize" in caplog.text


def test_slow_persistent_copy_does_not_block_diagnostic_logging(
    proc_tree, tmp_path, monkeypatch, caplog
):
    copying = threading.Event()
    release = threading.Event()

    def blocked_copy(*args):
        copying.set()
        release.wait(5)

    monkeypatch.setattr(diagnostics, "_persist_dump", blocked_copy)
    try:
        diagnostics.dump_worker_stall(
            {123: (0, None)},
            "execute_model",
            "response",
            60,
            persistent_dir=str(tmp_path / "shared"),
        )
        assert copying.wait(2)
        assert not release.is_set()
        assert "One-shot dump saved" in caplog.text
    finally:
        release.set()


def test_persistent_copy_retries_with_a_timeout(tmp_path, monkeypatch, caplog):
    calls = []

    def timeout(command, **kwargs):
        calls.append(kwargs)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(diagnostics.subprocess, "run", timeout)
    monkeypatch.setattr(diagnostics.time, "sleep", lambda seconds: None)
    diagnostics._persist_dump([str(tmp_path / "dump.log")], str(tmp_path / "shared"))
    assert len(calls) == 3
    assert all(call["timeout"] == 10 for call in calls)
    assert "Persistent copy attempt 3/3" in caplog.text


@pytest.mark.skipif(not hasattr(signal, "SIGUSR2"), reason="requires POSIX signals")
def test_real_worker_stack_dump_works_while_native_call_holds_gil():
    # Import only the real diagnostic module, avoiding model/GPU initialization.
    script = """
import ctypes, importlib.util, sys
spec = importlib.util.spec_from_file_location('worker_stall', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
def hold_gil_for_test():
    output = module.register_worker_traceback()
    assert output is not None
    print(output.name, flush=True)
    library = ctypes.PyDLL(None)
    while True:
        library.sleep(30)
hold_gil_for_test()
"""
    child = subprocess.Popen(
        [sys.executable, "-c", script, diagnostics.__file__],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    trace = None
    try:
        assert child.stdout is not None
        trace = Path(child.stdout.readline().strip())
        assert trace.is_file()
        time.sleep(0.05)  # Let the child enter its native call holding the GIL.
        child.send_signal(signal.SIGUSR2)
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline and trace.stat().st_size == 0:
            time.sleep(0.01)
        assert "hold_gil_for_test" in trace.read_text()
        assert child.poll() is None
    finally:
        child.kill()
        child.communicate(timeout=5)
        if trace is not None and trace.is_file():
            trace.unlink()
