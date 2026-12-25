"""The "dispatcher stuck" warning: silent while every ready card waits for a known,
healthy reason, loud when one of them really fails to start.

Both drive the real loop (embedded gateway watcher and ``hermes kanban daemon``)
over a real board; only the worker spawn is faked.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import threading
import time
from pathlib import Path

import pytest

from gateway import kanban_watchers as kw
from gateway.run import GatewayRunner
from gateway.systemd_scope import RestartSafeScopeUnavailable
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_ops
from hermes_cli.config import load_config

TICKS = 8  # two past the six-tick health window
ADVICE = "venv, PATH, credentials"


@pytest.fixture
def home(tmp_path, monkeypatch):
    path = tmp_path / ".hermes"
    path.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(kbd, "_profile_exists_fn", lambda: lambda _name: True)
    monkeypatch.setattr(kbd, "_default_spawn", lambda task, workspace, board=None: os.getpid())
    (path / "config.yaml").write_text("kanban:\n  max_in_progress_per_profile: 1\n", encoding="utf-8")
    kb.init_db()
    return path


def _configure(home, text):
    (home / "config.yaml").write_text("kanban:\n" + text, encoding="utf-8")


def _busy(board=None):
    """One running card for profile ``a`` and one ready card waiting behind it."""
    with contextlib.closing(kbc.connect(board=board)) as conn:
        running = kb.create_task(conn, title="running", assignee="a")
        claimed = kb.claim_task(conn, running)
        kbd._set_worker_pid(conn, running, os.getpid(), run_id=claimed.current_run_id,
                            claim_lock=claimed.claim_lock)
        return kb.create_task(conn, title="waits", assignee="a")


def _ready(assignee="b", board=None, **kwargs):
    with contextlib.closing(kbc.connect(board=board)) as conn:
        return kb.create_task(conn, title="next", assignee=assignee, **kwargs)


def _failing_spawn(monkeypatch, exc):
    def spawn(task, workspace, board=None):
        raise exc

    monkeypatch.setattr(kbd, "_default_spawn", spawn)


def _gateway(monkeypatch, caplog, capsys):
    """Run the embedded watcher for ``TICKS`` ticks; returns its warnings."""
    seen = {"ticks": 0}
    real_sleep = asyncio.sleep
    monkeypatch.setattr(kw.asyncio, "sleep", lambda _s: real_sleep(0))
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._running = True
    runner._kanban_dispatcher_boot = lambda: (load_config, kb, load_config().get("kanban", {}))
    runner._release_kanban_dispatcher_lock = lambda: None

    async def _count(_interval):
        seen["ticks"] += 1
        runner._running = seen["ticks"] < TICKS

    runner._sleep_between_ticks = _count
    monkeypatch.setattr(kw, "_resolve_auto_decompose_settings", lambda _lc: (False, 0))
    caplog.clear()
    caplog.set_level(logging.WARNING)
    asyncio.run(runner._kanban_dispatcher_watcher())
    assert seen["ticks"] == TICKS
    return [r.getMessage() for r in caplog.records if r.name.startswith("gateway.") and "kanban dispatcher" in r.getMessage()]


def _daemon(monkeypatch, caplog, capsys):
    """Run ``hermes kanban daemon --force`` for ``TICKS`` ticks; returns its warnings."""
    real_run = kbd.run_daemon

    def bounded(*, on_tick, **kwargs):
        stop = threading.Event()
        ticks = []

        def counted(res):
            on_tick(res)
            ticks.append(res)
            if len(ticks) >= TICKS:
                stop.set()

        kwargs["interval"] = 0
        real_run(on_tick=counted, stop_event=stop, **kwargs)

    monkeypatch.setattr(kbd, "run_daemon", bounded)
    capsys.readouterr()
    assert kanban_ops._cmd_daemon(argparse.Namespace(force=True, interval=0, max=None)) == 0
    return [line for line in capsys.readouterr().err.splitlines() if "WARN" in line]


@pytest.fixture(params=[_gateway, _daemon], ids=["gateway", "daemon"])
def warnings_after_ticks(request, monkeypatch, caplog, capsys):
    return lambda: request.param(monkeypatch, caplog, capsys)


def test_waiting_for_a_busy_profile_is_not_stuck(home, warnings_after_ticks):
    _busy()
    assert warnings_after_ticks() == []


@pytest.mark.parametrize("cap", ["max_in_progress", "max_spawn"])
def test_waiting_for_a_free_worker_slot_is_not_stuck(home, warnings_after_ticks, cap):
    _busy()
    _configure(home, f"  {cap}: 1\n")
    _ready()
    assert warnings_after_ticks() == []


def test_waiting_out_a_quota_cooldown_is_not_stuck(home, warnings_after_ticks, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    tid = _ready()
    with contextlib.closing(kbc.connect()) as conn:
        kb.claim_task(conn, tid)
        conn.execute("UPDATE task_runs SET outcome='rate_limited', status='rate_limited', ended_at=? "
                     "WHERE task_id=?", (int(time.time()), tid))
        conn.execute("UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, "
                     "claim_expires=NULL WHERE id=?", (tid,))
        conn.commit()
    assert warnings_after_ticks() == []


def test_critical_memory_pressure_has_its_own_warning(home, warnings_after_ticks, monkeypatch):
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "critical")
    _ready()
    assert warnings_after_ticks() == []


def test_a_card_that_fails_to_start_is_reported_beside_a_busy_one(home, warnings_after_ticks, monkeypatch):
    """Default breaker: the card is parked on its second attempt, long before six ticks."""
    _busy()
    broken = _ready()
    _failing_spawn(monkeypatch, RuntimeError("hermes: command not found"))
    [warning] = warnings_after_ticks()
    assert broken in warning and ADVICE in warning


def test_a_card_that_keeps_failing_to_start_is_stuck(home, warnings_after_ticks, monkeypatch):
    _busy()
    _ready(max_retries=100)
    _failing_spawn(monkeypatch, RuntimeError("hermes: command not found"))
    [warning] = warnings_after_ticks()
    assert "stuck" in warning and "spawn_failed=1" in warning and ADVICE in warning


def test_a_host_that_cannot_place_workers_is_stuck_without_path_advice(home, warnings_after_ticks, monkeypatch):
    _busy()
    _ready()
    _failing_spawn(monkeypatch, RestartSafeScopeUnavailable("no user manager"))
    warnings = [w for w in warnings_after_ticks() if "stuck" in w]
    assert len(warnings) == 1
    assert "infrastructure_cooldown=1" in warnings[0] and "profile_busy=1" in warnings[0]
    assert ADVICE not in warnings[0]


def test_nothing_held_and_nothing_spawned_warns_as_before(home, warnings_after_ticks, monkeypatch):
    _ready()
    monkeypatch.setattr(kb, "claim_task", lambda *a, **k: None)
    [warning] = warnings_after_ticks()
    assert "stuck" in warning and "held back" not in warning and ADVICE in warning


def test_a_pull_request_hold_warns_by_name_without_path_advice(home, warnings_after_ticks):
    _busy()
    tid = _ready()
    with contextlib.closing(kbc.connect()) as conn:
        kb.add_comment(conn, tid, "w", "opened https://github.com/o/r/pull/1")
    [warning] = warnings_after_ticks()
    assert "active_pr=1" in warning and ADVICE not in warning


def test_a_lock_held_elsewhere_for_the_whole_window_warns(home, warnings_after_ticks, monkeypatch):
    _ready()

    @contextlib.contextmanager
    def held(_path):
        yield False

    monkeypatch.setattr(kbc, "_dispatch_tick_lock", held)
    [warning] = warnings_after_ticks()
    assert "skipped_locked=1" in warning and ADVICE not in warning


def test_the_daemon_still_reports_a_card_nobody_is_assigned_to(home, monkeypatch, caplog, capsys):
    _busy()
    _ready(assignee=None)
    [warning] = _daemon(monkeypatch, caplog, capsys)
    assert "unassigned=1" in warning and ADVICE not in warning


def test_one_full_board_does_not_excuse_a_broken_card_on_another(home, monkeypatch, caplog, capsys):
    """``max_spawn`` is per board, so only that board's cards wait for it."""
    _configure(home, "  max_spawn: 1\n")
    _busy()
    kb.create_board("other")
    _ready(board="other", max_retries=100)
    _failing_spawn(monkeypatch, RuntimeError("hermes: command not found"))
    [warning] = _gateway(monkeypatch, caplog, capsys)
    assert "spawn_failed=1" in warning
