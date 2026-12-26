"""``kill_all`` waits for its host processes side by side, not one grace window after the other."""
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from hermes_constants import get_hermes_home
from terminal_backends.process_registry import ProcessRegistry, ProcessSession

_IGNORES_SIGTERM = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('up', flush=True); time.sleep(60)"


def _session(registry, sid, **fields):
    session = ProcessSession(id=sid, command=sid, task_id="t", owner_task_id="t", **fields)
    registry._running[sid] = session
    return session


@pytest.fixture
def registry():
    return ProcessRegistry()


def _together(registry, monkeypatch, count):
    """Replace ``kill_process`` by one that returns only once *count* kills are under way."""
    barrier, seen = threading.Barrier(count), []

    def kill(session_id, **options):
        seen.append(session_id)
        barrier.wait(10)
        return {"status": "killed"}

    monkeypatch.setattr(registry, "kill_process", kill)
    return seen


def test_host_processes_are_killed_side_by_side(registry, monkeypatch):
    for n in range(4):
        _session(registry, f"p{n}")
    seen = _together(registry, monkeypatch, 4)
    assert registry.kill_all() == 4
    assert sorted(seen) == ["p0", "p1", "p2", "p3"]


def test_a_failing_kill_does_not_spare_the_others(registry, monkeypatch):
    killed = []

    def kill(session_id, **options):
        if session_id == "bad":
            raise OSError("boom")
        killed.append(session_id)
        return {"status": "killed"}

    for sid in ("a", "bad", "b"):
        _session(registry, sid)
    monkeypatch.setattr(registry, "kill_process", kill)
    assert registry.kill_all() == 2
    assert sorted(killed) == ["a", "b"]


def test_each_kill_sees_the_callers_context(registry, monkeypatch):
    import contextvars
    scope = contextvars.ContextVar("scope", default=None)
    seen = []
    for n in range(3):
        _session(registry, f"p{n}")
    monkeypatch.setattr(registry, "kill_process", lambda sid, **o: seen.append(scope.get()) or {"status": "killed"})
    token = scope.set("coder")
    try:
        registry.kill_all()
    finally:
        scope.reset(token)
    assert seen == ["coder"] * 3


def test_a_sweep_that_can_start_no_thread_still_kills_everything(registry, monkeypatch):
    def refuse(self, *a, **k):
        raise RuntimeError("cannot schedule new futures after interpreter shutdown")

    killed = []
    for n in range(3):
        _session(registry, f"p{n}")
    monkeypatch.setattr(ThreadPoolExecutor, "submit", refuse)
    monkeypatch.setattr(registry, "kill_process", lambda sid, **o: killed.append(sid) or {"status": "killed"})
    assert registry.kill_all() == 3
    assert sorted(killed) == ["p0", "p1", "p2"]


def test_sandbox_kills_run_one_after_the_other(registry, monkeypatch):
    active, most = [], []

    def kill(session_id, **options):
        active.append(session_id)
        most.append(len(active))
        active.remove(session_id)
        return {"status": "killed", "thread": threading.get_ident()}

    for n in range(3):
        _session(registry, f"s{n}", env_ref=object())
    for n in range(2):
        _session(registry, f"p{n}")
    threads = {}
    monkeypatch.setattr(registry, "kill_process",
                        lambda sid, **o: threads.setdefault(sid, threading.get_ident()) and kill(sid))
    assert registry.kill_all() == 5
    assert {threads[f"s{n}"] for n in range(3)} == {threading.get_ident()}


@pytest.mark.platforms("posix")
def test_stubborn_processes_are_gone_and_leave_no_checkpoint_entry(registry, monkeypatch):
    monkeypatch.setattr(ProcessRegistry, "_daemon_term_grace_seconds", staticmethod(lambda: 0.2))
    procs = []
    try:
        for n in range(4):
            proc = subprocess.Popen([sys.executable, "-c", _IGNORES_SIGTERM], stdout=subprocess.PIPE)
            procs.append(proc)
            assert proc.stdout.readline().strip() == b"up"
            _session(registry, f"p{n}", process=proc, pid=proc.pid)
        registry._write_checkpoint()
        assert registry.kill_all() == 4
        assert all(proc.wait(5) is not None for proc in procs)
        assert not registry._running
        assert json.loads((get_hermes_home() / "processes.json").read_text(encoding="utf-8")) == []
    finally:
        for proc in procs:
            proc.kill()
            proc.wait(5)
