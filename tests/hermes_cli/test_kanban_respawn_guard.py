"""The respawn guard's ``blocker_auth`` evidence (``hermes_cli.kanban_db_respawn_guard``).

A quota/auth ``tasks.last_failure_error`` stamp left by an older run must not park a card a newer
run superseded (#119070; live write-up shimpeiws/hermes-setup#545), and clearing the stamp stays
the operator's retry. Cooldown order, the ``crashed`` exclusion and the curated pattern live in
``test_kanban_db.py``.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_graph as kbg
from hermes_cli.kanban_dispatch_health import describe_suppression


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _seed_ended_run(conn, tid, *, outcome, error=None, ended_at=5_000_000):
    """Claim ``tid`` and close its run with ``outcome``/``error``; the caller
    then resets the task row."""
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome=?, status='failed', ended_at=?, error=? WHERE id=?",
        (outcome, ended_at, error, run_id),
    )


def test_respawn_guard_ignores_stale_stamp_after_later_run(kanban_home):
    """A quota/auth ``last_failure_error`` left by an OLDER failure must not
    park the card once a later run ended without that diagnosis.

    The stamp is written only on failures and cleared only on success, an
    unblock, a manual reclaim, ``assign_task`` to another profile or a board transfer, so a run that ends
    ``blocked`` (observation timeout) or ``review_requested`` leaves the stale
    quota string behind.
    Judging the stamp instead of the latest run's own ``error`` parked ready
    cards forever — observed live in shimpeiws/hermes-setup#545 and the same
    wedge as upstream #119070 in the review lane.
    """
    with kbc.connect() as conn:
        stale_stamp = "pid 1 exited rate-limited (quota wall) — requeued"

        # Latest run ended ``blocked`` with no error text: the quota stamp is
        # stale and the card must be allowed to respawn.
        timed_out = kb.create_task(conn, title="timed out", assignee="a")
        _seed_ended_run(conn, timed_out, outcome="blocked")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, timed_out),
        )

        # Same stale stamp on the review lane after a ``review_requested``
        # run — the #119070 wedge.
        handed_off = kb.create_task(conn, title="handed off", assignee="a")
        _seed_ended_run(conn, handed_off, outcome="review_requested")
        conn.execute(
            "UPDATE tasks SET status='review', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, handed_off),
        )

        conn.commit()

        assert kbd.check_respawn_guard(conn, timed_out) is None
        assert kbd.check_respawn_guard(conn, handed_off, lane="review") is None


def test_respawn_guard_cleared_stamp_lets_operator_retry(kanban_home):
    """``unblock_task`` NULLs ``last_failure_error`` — the operator's "retry".

    A card blocked by a quota/auth ``gave_up`` run must respawn after a real
    unblock even though the run's recorded ``error`` still matches the blocker
    pattern: otherwise the cleared stamp buys nothing and the card re-parks on
    the next tick with no CLI escape left.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="auth gave up", assignee="a")
        _seed_ended_run(
            conn, tid, outcome="gave_up", error="provider authentication failed",
        )
        conn.execute(
            "UPDATE tasks SET status='blocked', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "consecutive_failures=2, last_failure_error=? WHERE id=?",
            ("provider authentication failed", tid),
        )
        conn.commit()

        # Guarded while still blocked-fresh: fresh auth evidence, stamp set.
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"

        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize(
    "change, expected",
    [
        ("none", "rate_limit_cooldown"),
        ("other_profile", None),
        ("other_model", None),
        ("other_provider", None),
        # The recovery flow of set_model_override: set while running, then retry.
        ("other_model_while_running", None),
        ("same_model_again", "rate_limit_cooldown"),
        ("there_and_back", "rate_limit_cooldown"),
        ("unknown_history", "rate_limit_cooldown"),
    ],
)
def test_rate_limit_cooldown_belongs_to_the_lane_that_hit_the_wall(kanban_home, monkeypatch, change, expected):
    """A card moved to another profile or model starts on the next tick; the
    quota wall it hit says nothing about the new lane."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="lane", assignee="a", model_override="m1", provider_override="p1")
        kb.claim_task(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        if change == "other_model_while_running":
            kb.set_model_override(conn, tid, "m2", "p2")
        conn.execute("UPDATE task_runs SET outcome='rate_limited', status='rate_limited', ended_at=? WHERE id=?",
                     (int(time.time()), run_id))
        conn.execute("UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, claim_expires=NULL, "
                     "last_failure_error='exited rate-limited (quota wall)' WHERE id=?", (tid,))
        if change == "unknown_history":
            conn.execute("DELETE FROM task_events WHERE task_id=?", (tid,))
        conn.commit()
        if change == "other_profile":
            kb.assign_task(conn, tid, "b")
        elif change in ("other_model", "there_and_back"):
            kb.set_model_override(conn, tid, "m2", "p2")
        elif change == "other_provider":
            kb.set_model_override(conn, tid, "m1", "p2")
        if change in ("same_model_again", "there_and_back"):
            kb.set_model_override(conn, tid, "m1", "p1")
        assert kbd.check_respawn_guard(conn, tid) == expected


def test_a_decomposed_child_moved_to_another_model_starts(kanban_home, monkeypatch):
    """Decompose writes its own ``created`` event: it must record the inherited lane too."""
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    with kbc.connect() as conn:
        root = kb.create_task(conn, title="root", triage=True, model_override="m1", provider_override="p1")
        [tid] = kbg.decompose_triage_task(conn, root, root_assignee="a",
                                          children=[{"title": "child", "assignee": "a"}])
        kb.claim_task(conn, tid)
        conn.execute("UPDATE task_runs SET outcome='rate_limited', status='rate_limited', ended_at=? "
                     "WHERE task_id=?", (int(time.time()), tid))
        conn.execute("UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, claim_expires=NULL "
                     "WHERE id=?", (tid,))
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        kb.set_model_override(conn, tid, "m2", "p2")
        assert kbd.check_respawn_guard(conn, tid) is None


def test_describe_suppression_names_a_busy_profile():
    """Work waiting for a profile at its cap must not look like a broken one."""
    res = kbd.DispatchResult(skipped_per_profile_capped=[("t_1", "a", 1), ("t_2", "a", 1)])
    assert describe_suppression([None, res]) == "profile_busy=2"
