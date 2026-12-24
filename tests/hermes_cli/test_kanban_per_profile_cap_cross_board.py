"""Regression tests for the cross-board per-profile admission cap (#21582 follow-up).

``kanban.max_in_progress_per_profile`` bounds how many workers one profile may
hold in flight. The host-level ``max_in_progress`` cap already counts running
tasks on EVERY board (``count_running_tasks_other_boards``), but the per-profile
query in ``_dispatch_once_locked`` was board-local: with cap=1 one assignee got
one task PER BOARD across N boards. ``count_running_tasks_per_profile_other_boards``
plus the merge in ``_dispatch_once_locked`` close that leak so the per-profile
cap holds across the host, exactly like ``max_in_progress``.

These tests pin the cross-board behaviour and guard the adjacent contracts
(single-board dispatch, host cap) against regression.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _fake_spawn_factory(spawns: list):
    def fake_spawn(task, workspace, board=None):
        spawns.append(task.id)
        return 42
    return fake_spawn


def test_per_profile_cap_counts_running_work_on_other_boards(
    kanban_home, all_assignees_spawnable,
):
    """The per-profile cap holds across boards (the leak this fix closes).

    cap=1 and 'alice' already runs on the 'second' board, so the default board's
    tick must refuse her ready task rather than grant a second concurrent worker.
    Before the fix the board-local query saw 0 running on the default board and
    spawned — one task PER BOARD across N boards.
    """
    kb.create_board("second")

    with kbc.connect(board="second") as conn:
        tid = kb.create_task(conn, title="busy-on-second", assignee="alice")
        assert kb.claim_task(conn, tid) is not None

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=1,
        )

    # alice is at the cap from the other board -> nothing spawns here.
    assert not spawns
    assert not res.spawned
    # Deferred as per-profile capped (retry later), not silently dropped.
    assert [c[1] for c in res.skipped_per_profile_capped] == ["alice"]


def test_per_profile_cap_still_dispatches_when_other_board_idle(
    kanban_home, all_assignees_spawnable,
):
    """Control: an idle other board does not block dispatch.

    Guards against an over-broad fix that would refuse every dispatch just
    because a second board exists.
    """
    kb.create_board("second")  # exists, nothing running on it

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="only-task", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns),
            max_in_progress_per_profile=1,
        )

    assert len(spawns) == 1
    assert len(res.spawned) == 1
    assert not res.skipped_per_profile_capped


def test_host_cap_still_counts_other_boards(kanban_home, all_assignees_spawnable):
    """The host-level max_in_progress cap is unchanged by the per-profile fix.

    Two running on 'second' exhaust a host budget of 2 -> nothing spawns on the
    default board. Mirrors the existing host-cap contract (OOF-30 P1b).
    """
    kb.create_board("second")

    with kbc.connect(board="second") as conn:
        for title in ("busy-1", "busy-2"):
            tid = kb.create_task(conn, title=title, assignee="alice")
            assert kb.claim_task(conn, tid) is not None

    spawns: list = []
    with kbc.connect() as conn:
        kb.create_task(conn, title="wants-to-run", assignee="alice")
        res = kbd.dispatch_once(
            conn, spawn_fn=_fake_spawn_factory(spawns), max_in_progress=2,
        )

    assert not spawns
    assert not res.spawned


def _running_on(board: str, assignee: str) -> None:
    kb.create_board(board)
    with kbc.connect(board=board) as conn:
        tid = kb.create_task(conn, title=f"busy-on-{board}", assignee=assignee)
        assert kb.claim_task(conn, tid) is not None


@pytest.mark.parametrize("error", [OSError, RuntimeError, ValueError])
def test_per_profile_count_fails_open_when_boards_cannot_be_listed(
    kanban_home, monkeypatch, error,
):
    def boom(**_kwargs):
        raise error("unreadable")

    monkeypatch.setattr(kb, "list_boards", boom)

    assert kbd.count_running_tasks_per_profile_other_boards() == {}


@pytest.mark.parametrize("error", [OSError, RuntimeError, ValueError])
def test_per_profile_count_survives_unresolvable_current_board(
    kanban_home, monkeypatch, error,
):
    """With no current path to exclude, every listed board is still counted."""
    _running_on("second", "alice")
    real_path = kb.kanban_db_path

    def path_for(board=None):
        if board is None:
            raise error("unresolvable")
        return real_path(board=board)

    monkeypatch.setattr(kb, "kanban_db_path", path_for)

    assert kbd.count_running_tasks_per_profile_other_boards() == {"alice": 1}


def test_per_profile_count_skips_a_broken_board_and_counts_the_rest(
    kanban_home, monkeypatch,
):
    """A board whose open fails, with any error type, must not hide the others."""
    _running_on("aaa-broken", "alice")
    _running_on("second", "alice")
    real_connect = kbc.connect

    def connect(*args, board=None, **kwargs):
        if board == "aaa-broken":
            raise KeyError("unexpected migration failure")
        return real_connect(*args, board=board, **kwargs)

    monkeypatch.setattr(kbc, "connect", connect)

    assert kbd.count_running_tasks_per_profile_other_boards() == {"alice": 1}
