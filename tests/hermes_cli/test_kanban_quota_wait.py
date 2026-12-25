"""A rate-limited card waits for the provider's own reset time, not a fixed 5 minutes.

The worker books ``retry_after`` (whole seconds, from a quota AuthError that named one) on its
``worker_result``; the dispatcher stamps ``retry_until`` into the closed run's metadata; the
respawn guard holds the card until then, capped at ``DEFAULT_RATE_LIMIT_RETRY_CAP_SECONDS``.
Without a usable time the fixed cooldown applies as before.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_respawn_guard as kbg
from hermes_cli.auth import AuthError
from hermes_cli.auth_constants import CODEX_RATE_LIMITED_CODE

COOLDOWN = 300
CAP = 7 * 24 * 3600  # the 7-day cap, written out so the file imports on the base too


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", str(COOLDOWN))
    kb.init_db()
    return home


def _rate_limited_card(conn, *, ended_at, metadata=None, title="quota"):
    """A card whose latest run ended ``rate_limited`` at ``ended_at`` with ``metadata``."""
    tid = kb.create_task(conn, title=title, assignee="a", model_override="m1", provider_override="p1")
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome='rate_limited', status='rate_limited', ended_at=?, metadata=? WHERE id=?",
        (ended_at, json.dumps(metadata) if metadata is not None else None, run_id),
    )
    conn.execute(
        "UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, claim_expires=NULL, "
        "last_failure_error='exited rate-limited (quota wall)' WHERE id=?",
        (tid,),
    )
    conn.commit()
    return tid


def test_provider_reset_time_holds_the_card_until_it_passes(kanban_home):
    """The run names a reset an hour after it ended: the card waits, well past the 5-minute cooldown."""
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - 1000, metadata={"retry_until": now + 2600})
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        conn.execute("UPDATE task_runs SET ended_at=?, metadata=? WHERE task_id=?",
                     (now - 4000, json.dumps({"retry_until": now - 400}), tid))
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid) is None


@pytest.mark.parametrize("ended_ago", [10, 400])
def test_no_time_given_keeps_the_fixed_cooldown(kanban_home, ended_ago):
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - ended_ago, metadata={"pid": 1})
        expected = "rate_limit_cooldown" if ended_ago < COOLDOWN else None
        assert kbd.check_respawn_guard(conn, tid) == expected


@pytest.mark.parametrize("bad", [-5, 0, "soon", True, None, float("nan"), float("inf")])
def test_unusable_time_keeps_the_fixed_cooldown(kanban_home, bad):
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - 10, metadata={"retry_until": bad})
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        assert kbg.rate_limit_hold_until(conn, tid) is None
        conn.execute("UPDATE task_runs SET ended_at=? WHERE task_id=?", (now - 400, tid))
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid) is None


def test_card_moved_to_another_model_starts_at_once(kanban_home):
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - 10, metadata={"retry_until": now + 3600})
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        kb.set_model_override(conn, tid, "m2", "p2")
        assert kbd.check_respawn_guard(conn, tid) is None


def test_reset_time_past_the_cap_is_capped(kanban_home):
    """A reset beyond the 7-day cap holds only up to the cap, then the card is judged again."""
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - (CAP - 100),
                                 metadata={"retry_until": now + 30 * 24 * 3600})
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        assert kbg.rate_limit_hold_until(conn, tid) == now - (CAP - 100) + CAP
        conn.execute("UPDATE task_runs SET ended_at=? WHERE task_id=?", (now - CAP - 10, tid))
        conn.commit()
        assert kbd.check_respawn_guard(conn, tid) is None


def test_manual_unblock_starts_a_card_held_by_a_provider_time(kanban_home):
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - 10, metadata={"retry_until": now + 3600})
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        assert not kb.unblock_task(conn, tid)  # a held card is ``ready``: there is nothing to unblock yet
        assert kb.block_task(conn, tid, reason="start it now", kind="needs_input")
        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


def test_guard_event_shows_the_end_and_is_not_repeated_each_tick(kanban_home):
    now = int(time.time())
    with kbc.connect() as conn:
        until = now + 3600
        tid = _rate_limited_card(conn, ended_at=now - 10, metadata={"retry_until": until})
        kbg.record_respawn_guard_event(conn, tid, "rate_limit_cooldown")
        kbg.record_respawn_guard_event(conn, tid, "rate_limit_cooldown")
        events = [json.loads(r["payload"]) for r in conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='respawn_guarded'", (tid,))]
        assert events == [{"reason": "rate_limit_cooldown", "until": until,
                           "until_iso": events[0]["until_iso"]}]
        from datetime import datetime
        assert datetime.fromisoformat(events[0]["until_iso"]).timestamp() == until


def test_worker_books_only_a_usable_provider_retry_time():
    from hermes_cli.turn_exit import credential_retry_after
    codex = AuthError("Codex provider quota exhausted (429); retry after 113689s.",
                      provider="openai-codex", code=CODEX_RATE_LIMITED_CODE, retry_after=113689)
    assert credential_retry_after(codex) == 113689
    assert credential_retry_after(AuthError("quota", code=CODEX_RATE_LIMITED_CODE)) is None
    assert credential_retry_after(AuthError("quota", code=CODEX_RATE_LIMITED_CODE, retry_after=-3)) is None
    assert credential_retry_after(AuthError("auth", code="other", retry_after=60)) is None
    assert credential_retry_after(RuntimeError("no hint")) is None
    assert credential_retry_after(AuthError("quota", code=CODEX_RATE_LIMITED_CODE, retry_after=12.2)) == 13


def _refused_start(conn, monkeypatch, error, *, refused_ago=0):
    """A claimed card whose worker booked ``error`` through the real start-failure path and died."""
    from gateway import session_kanban
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    tid = kb.create_task(conn, title="quota", assignee="a", model_override="m1", provider_override="p1")
    task = kb.claim_task(conn, tid)
    context = {"db": str(kb.kanban_db_path()), "task_id": tid, "run_id": task.current_run_id,
               "claim_lock": task.claim_lock}
    with kb.write_txn(conn):
        kb._append_event(conn, tid, "worker_bound", {"pid": os.getpid(), "claim_lock": task.claim_lock},
                         run_id=task.current_run_id)
    session_kanban.record_start_failure({"policy": {"kanban_json": json.dumps(context)}}, error)
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET worker_pid=?, started_at=? WHERE id=?",
                     (2**22 + 7, int(time.time()) - 9999, tid))
        conn.execute("UPDATE task_events SET created_at=created_at-? WHERE task_id=? AND kind='worker_result'",
                     (refused_ago, tid))
    kbd.detect_crashed_workers(conn)
    return tid


def _codex_wall(seconds):
    return AuthError("quota", provider="openai-codex", code=CODEX_RATE_LIMITED_CODE, retry_after=seconds)


@pytest.mark.parametrize("refused_ago", [0, 1800])
def test_refused_start_holds_only_its_own_card_until_the_named_time(kanban_home, monkeypatch, refused_ago):
    """Refusal -> worker_result -> dead-worker sweep -> closed run -> guard, read by a new connection.
    The end counts from the refusal, also when the sweep comes late (gateway was down)."""
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _refused_start(conn, monkeypatch, _codex_wall(7200), refused_ago=refused_ago)
        other = kb.create_task(conn, title="same worker", assignee="a")
    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "ready"
        until = kbg.rate_limit_hold_until(conn, tid)
        assert until is not None and abs(until - (now - refused_ago + 7200)) <= 30
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        assert kbd.check_respawn_guard(conn, other) is None
        monkeypatch.setattr(kbg.time, "time", lambda: until - 1)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(kbg.time, "time", lambda: until)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_disabled_cooldown_also_disables_the_provider_time(kanban_home, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - 10, metadata={"retry_until": now + 3600})
        assert kbd.check_respawn_guard(conn, tid) is None


def test_short_provider_time_never_undercuts_the_fixed_cooldown(kanban_home):
    """The fixed cooldown also spaces the tries the consecutive-rate-limit hold counts."""
    now = int(time.time())
    with kbc.connect() as conn:
        tid = _rate_limited_card(conn, ended_at=now - 60, metadata={"retry_until": now - 30})
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        assert kbg.rate_limit_hold_until(conn, tid) == now - 60 + COOLDOWN


@pytest.mark.parametrize("reason, resets_in, expected", [
    ("rate_limit", 3360, 3360), ("billing", 3360, 3360), ("rate_limit", -5, None), ("rate_limit", None, None),
    ("rate_limit", float("nan"), None), ("rate_limit", float("inf"), None), ("auth", 3360, None),
])
def test_turn_that_ends_on_a_quota_wall_books_the_reset_it_names(kanban_home, monkeypatch, reason, resets_in, expected):
    """A 429 inside a run (Claude) comes back as a failed result, not as an AuthError."""
    from types import SimpleNamespace
    from gateway import session_kanban
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="quota", assignee="a")
        task = kb.claim_task(conn, tid)
        # The binding ``bind_worker_context`` writes before a managed worker runs its turns:
        # ``_record_worker_result`` books only for the run's bound worker (pid + claim lock),
        # so a turn that ends on a quota wall is only recorded once this event exists.
        with kb.write_txn(conn):
            kb._append_event(conn, tid, "worker_bound", {"pid": os.getpid(), "claim_lock": task.claim_lock},
                             run_id=task.current_run_id)
    context = {"db": str(kb.kanban_db_path()), "task_id": tid, "run_id": task.current_run_id,
               "claim_lock": task.claim_lock}
    result = {"failed": True, "failure_reason": reason, "final_response": "limit",
              "failure_resets_at": None if resets_in is None else time.time() + resets_in}
    monkeypatch.setattr(session_kanban, "_run_task_turns", lambda *_a: result)
    session_kanban.run_worker_turns(SimpleNamespace(), {"policy": {"kanban_json": json.dumps(context)}}, [])
    with kbc.connect() as conn:
        booked = json.loads(conn.execute(
            "SELECT payload FROM task_events WHERE task_id=? AND kind='worker_result'", (tid,)).fetchone()["payload"])
    if expected is None:
        assert "retry_after" not in booked
    else:
        assert abs(booked["retry_after"] - expected) <= 5
