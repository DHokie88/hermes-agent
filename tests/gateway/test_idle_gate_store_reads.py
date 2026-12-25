"""An idle profile's store is read again only once its files moved (``gateway.run_idle_gates``).

A multiplex gateway asks every served profile's store three questions, every 2 to 5 s: a pending handoff,
an active loop, an active heartbeat? With nothing going on that was about one read a second per profile,
for the life of the process. The contract here has two sides: an unchanged idle store costs no read, and
work another process writes is seen by the very next probe.
"""
from __future__ import annotations

import os
import sqlite3
import time

import pytest

from gateway import run_idle_gates as gates
from hermes_cli.goals import manager as goals
from persistence.sqlite._state.readpool import read_pool_stats
from persistence_assembly import open_persistence, profile_scope

GATES = {
    "handoff": (gates.profile_has_pending_handoff, False),
    "loop": (gates.profile_has_active_loop, False),
    "heartbeat": (gates.profile_active_heartbeat_ids, set()),
}
WORK = {
    "handoff": ("INSERT INTO sessions (id, source, started_at, handoff_state, handoff_platform) "
                "VALUES ('s1', 'cli', 1.0, 'pending', 'telegram')", True),
    "loop": ("INSERT INTO state_meta (key, value) VALUES ('loop:s1', 'not json')", True),
    "heartbeat": ("INSERT INTO state_meta (key, value) VALUES ('heartbeat:s1', 'not json')", None),
}


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "profiles" / "quiet"
    home.mkdir(parents=True)
    store = open_persistence(profile_scope(home=home))
    monkeypatch.setattr(goals, "_DB_CACHE", {str(home): store})
    monkeypatch.setattr(gates, "_idle_seen", {}, raising=False)
    store.state_meta.set("unrelated", "x")  # the store file and its WAL exist
    _settle(home)
    yield home
    store.close()


def _files(home):
    return [p for p in (home / "state.db", home / "state.db-wal") if p.exists()]


def _settle(home, age_s: float = 60.0) -> None:
    """Age the store's files past the window in which a same-tick write could hide behind their mtime."""
    then = time.time() - age_s
    for path in _files(home):
        os.utime(path, (then, then))


def _reads(home) -> int:
    return sum(s["reads"] + s["writer_reads"] for path, s in read_pool_stats().items() if str(home) in str(path))


def _write_elsewhere(home, sql: str) -> None:
    """Commit through a connection the gateway does not own, as the CLI's process does."""
    conn = sqlite3.connect(home / "state.db", timeout=10)
    try:
        conn.execute(sql)
        conn.commit()
    finally:
        conn.close()


@pytest.mark.parametrize("name", GATES)
def test_an_unchanged_idle_store_is_not_read_again(home, name):
    gate, idle = GATES[name]
    assert gate(home) == idle
    before = _reads(home)
    assert [gate(home) for _ in range(20)] == [idle] * 20
    assert _reads(home) == before


@pytest.mark.parametrize("name", GATES)
def test_work_another_process_writes_is_seen_by_the_next_probe(home, name):
    gate, idle = GATES[name]
    sql, busy = WORK[name]
    assert gate(home) == gate(home) == idle
    _write_elsewhere(home, sql)
    assert gate(home) == busy
    # Only an idle answer is remembered: a store with work is read every time, however old its files are.
    _settle(home)
    before = _reads(home)
    assert gate(home) == gate(home) == busy
    assert _reads(home) >= before + 2


def test_one_gate_does_not_answer_for_another(home):
    assert gates.profile_has_active_loop(home) is False
    before = _reads(home)
    assert gates.profile_has_pending_handoff(home) is False
    assert _reads(home) == before + 1


def test_a_store_written_a_moment_ago_is_read_every_time(home):
    """Timestamps are coarse: a commit in the tick of the read leaves the mtime as it was."""
    assert gates.profile_has_pending_handoff(home) is False
    _write_elsewhere(home, "INSERT INTO state_meta (key, value) VALUES ('other', 'y')")
    before = _reads(home)
    for _ in range(3):
        assert gates.profile_has_pending_handoff(home) is False
    assert _reads(home) == before + 3


def test_a_change_the_file_times_do_not_show_is_still_found(home, monkeypatch):
    """The bound on what the file times can hide: a commit written before the stat and published after it."""
    now = [1000.0]
    monkeypatch.setattr(gates.time, "monotonic", lambda: now[0])
    assert gates.profile_has_pending_handoff(home) is False
    stamps = {p: p.stat() for p in _files(home)}
    # Same size and mtime as before: rewrite the row in the WAL, then put the old signature back.
    _write_elsewhere(home, WORK["handoff"][0])
    monkeypatch.setattr(gates, "store_signature",
                        lambda _home: tuple((p.name, st.st_mtime_ns, st.st_size) for p, st in stamps.items()))
    assert gates.profile_has_pending_handoff(home) is False  # nothing to see yet
    now[0] += gates.IDLE_RECHECK_S
    assert gates.profile_has_pending_handoff(home) is True


@pytest.mark.parametrize("name", GATES)
def test_a_failing_read_is_not_remembered_as_idle(home, name, monkeypatch):
    gate, idle = GATES[name]
    with monkeypatch.context() as patch:
        patch.setattr(gates, "_profile_session_db_probe", lambda _home: None)
        assert gate(home) == gate(home) == WORK[name][1]  # unknown keeps the full sweep
    before = _reads(home)
    assert gate(home) == idle
    assert _reads(home) == before + 1
