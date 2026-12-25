"""A rate-limited card waits for the provider's own reset time, not a fixed 5 minutes.

The worker books ``retry_after`` (whole seconds, from a quota AuthError that named one) on its
``worker_result``; the dispatcher stamps ``retry_until`` into the closed run's metadata; the
respawn guard holds the card until then, capped at ``DEFAULT_RATE_LIMIT_RETRY_CAP_SECONDS``.
Without a usable time the fixed cooldown applies as before.
"""

from __future__ import annotations

import json
import math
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
        kb._append_event(conn, tid, "unblocked", {})
        conn.commit()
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
