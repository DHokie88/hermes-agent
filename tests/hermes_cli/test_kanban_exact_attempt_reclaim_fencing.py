"""Exact-attempt reclaim fencing: a stale or unproven decision never releases a successor.

Regression surface for t_09969a29 (PO ``t_ccd50c7b`` AUTHORIZE, base ``bfc3c81c`` / v1.0.6).
The operator/dashboard reclaim and the worker claim-extension heartbeat previously acted on
``claim_lock`` (a ``host:pid`` that is constant across runs on one host) with no attempt
identity and no survival/owner fence, so:

* an operator reclaim could release a claim while the earlier worker was still alive, or
  while an owner admission was still in flight, or against a *successor* run;
* ``reassign --reclaim`` assigned anyway when the reclaim had refused;
* a stale run-N worker could extend the TTL of successor run N+1.

These tests drive the ACTUAL callers (``reclaim_task`` / ``reassign_task`` /
``heartbeat_claim``) through hermetic fixtures and pin the fail-closed contract: a decision
releases ONLY on affirmative proof the exact earlier attempt is over. Known PID reuse and
confirmed death are distinguished from an unreadable identity and an uncertain owner. There
is no force/override path. Disposable HOME/board/process fixtures only — no live board.
"""

from __future__ import annotations

import os
import time

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_owner_recovery


@pytest.fixture
def board(tmp_path, monkeypatch):
    """Explicit-path board (never the default home resolution) + zero crash grace."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    conn = kbc.connect(tmp_path / "kanban.db")
    try:
        yield conn
    finally:
        conn.close()


def _host() -> str:
    return kb._claimer_id().split(":", 1)[0]


def _absent_pid(base: int = 3_500_000) -> int:
    """A pid that provably does not exist on this host (same helper shape as
    test_kanban_owner_receipt_reclaim) — a confirmed-dead worker with NO subprocess spawn, so
    the test never trips the live-system subprocess guard."""
    import psutil
    pid = base
    while psutil.pid_exists(pid):
        pid += 1
    return pid


def _claimed(conn, tid: str, *, pid: int, fingerprint):
    """Create + claim a task (host-local lock, run opened) and record the worker pid."""
    created = kb.create_task(conn, title=f"job-{tid}", assignee="worker")
    assert created is not None
    task_id = created if isinstance(created, str) else created.id
    assert kb.claim_task(conn, task_id) is not None
    kbd._set_worker_pid(conn, task_id, pid)
    # Force the spawn fingerprint we want to test with.
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET worker_started_at = ? WHERE id = ?", (fingerprint, task_id))
    conn.commit()
    return task_id


def _run_id(conn, task_id: str):
    row = conn.execute("SELECT current_run_id FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return int(row["current_run_id"]) if row and row["current_run_id"] else None


def _state(conn, task_id: str):
    row = conn.execute(
        "SELECT status, claim_lock, worker_pid, current_run_id FROM tasks WHERE id = ?",
        (task_id,)).fetchone()
    return dict(row) if row else None


# --- the earlier attempt survived / is unreadable: reclaim must FAIL CLOSED ----------------

def test_reclaim_refuses_surviving_unreadable_identity_worker(board):
    """A live host-local worker under an UNVERIFIED fingerprint is an unreadable identity we
    refused to signal: death is unproven, so the reclaim holds the claim and signals nothing."""
    conn = board
    killed = []
    tid = _claimed(conn, "t_survivor", pid=os.getpid(),
                   fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    sig = lambda pid, s: killed.append((pid, s))
    assert kb.reclaim_task(conn, tid, reason="operator", signal_fn=sig) is False
    assert killed == []  # never signalled an unreadable identity
    st = _state(conn, tid)
    assert st["status"] == "running" and st["claim_lock"] is not None  # claim held


def test_reclaim_refuses_signalled_but_still_alive_worker(board):
    """A worker that was signalled and is STILL alive (survived termination) must not be
    released: releasing would spawn a duplicate beside it."""
    conn = board
    # A live pid whose fingerprint matches => _worker_alive True; a no-op signal_fn means the
    # "kill" never actually kills, so the worker survives the termination attempt.
    from gateway.status import get_process_start_time
    fp = get_process_start_time(os.getpid())
    tid = _claimed(conn, "t_alive", pid=os.getpid(), fingerprint=fp)
    assert kb._worker_alive(os.getpid(), fp) is True
    assert kb.reclaim_task(conn, tid, reason="operator", signal_fn=lambda pid, s: None) is False
    st = _state(conn, tid)
    assert st["status"] == "running" and st["claim_lock"] is not None


def test_reclaim_releases_confirmed_dead_worker(board):
    """Positive control: a worker that is provably gone (dead pid) IS reclaimed — the fences
    must not break the legitimate dead-worker path."""
    conn = board
    dead_pid = _absent_pid()
    tid = _claimed(conn, "t_dead", pid=dead_pid,
                   fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    killed = []
    assert kb.reclaim_task(conn, tid, reason="operator",
                           signal_fn=lambda pid, s: killed.append((pid, s))) is True
    assert killed == []  # dead worker: nothing to signal
    st = _state(conn, tid)
    assert st["status"] in ("ready", "review", "blocked") and st["claim_lock"] is None


# --- generation binding: a stale decision must not touch a successor -----------------------

def test_reclaim_refuses_stale_generation_without_releasing_successor(board):
    """``expected_run_id`` naming a different run than the task's current one is refused and
    leaves the current (successor) run's claim untouched."""
    conn = board
    tid = _claimed(conn, "t_gen", pid=os.getpid(), fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    current = _run_id(conn, tid)
    assert current is not None
    # A dead worker so the ONLY reason to refuse is the generation mismatch, not survival.
    dead_pid = _absent_pid()
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ?",
                     (dead_pid, kbd.UNVERIFIED_WORKER_FINGERPRINT, tid))
    conn.commit()
    before = _state(conn, tid)
    # Stale generation: refuse, do not release.
    assert kb.reclaim_task(conn, tid, reason="stale", expected_run_id=current + 999) is False
    after = _state(conn, tid)
    assert (after["status"], after["claim_lock"], after["current_run_id"]) == \
           (before["status"], before["claim_lock"], before["current_run_id"])
    # The matching generation proceeds (dead worker, no fence) — proves the mismatch, not a
    # blanket refusal, is what blocked the stale call.
    assert kb.reclaim_task(conn, tid, reason="current", expected_run_id=current) is True


# --- uncertain owner outcome: the owner gate is consulted and fails closed ------------------

def test_reclaim_refuses_when_owner_gate_blocks(board, monkeypatch):
    """An unresolved owner admission (``owner_reclaim_blocked`` True) makes the reclaim refuse
    before any signal: no affirmative proof the attempt ended. The gate's own correctness is
    covered by test_kanban_owner_receipt_reclaim; this pins that reclaim_task CONSULTS it."""
    conn = board
    tid = _claimed(conn, "t_owner", pid=os.getpid(), fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    killed = []
    monkeypatch.setattr(kanban_owner_recovery, "owner_reclaim_blocked", lambda *a, **k: True)
    assert kb.reclaim_task(conn, tid, reason="operator",
                           signal_fn=lambda pid, s: killed.append((pid, s))) is False
    assert killed == []
    st = _state(conn, tid)
    assert st["status"] == "running" and st["claim_lock"] is not None


# --- reassign honours a refused reclaim instead of assigning anyway -------------------------

def test_reassign_does_not_assign_over_a_refused_reclaim(board):
    """reclaim_first on a task whose earlier attempt is unproven (surviving unreadable worker)
    must NOT reassign: assigning over a live claim would duplicate the attempt."""
    conn = board
    tid = _claimed(conn, "t_reassign_refused", pid=os.getpid(),
                   fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    assert kb.reassign_task(conn, tid, "other-profile", reclaim_first=True) is False
    # The assignee was NOT changed and the claim is still held.
    row = conn.execute("SELECT assignee, status, claim_lock FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert row["assignee"] == "worker"
    assert row["status"] == "running" and row["claim_lock"] is not None


def test_reassign_proceeds_when_there_was_nothing_to_reclaim(board):
    """A task that was never running (nothing to reclaim) is NOT a refusal: reclaim_first falls
    through and the reassign succeeds."""
    conn = board
    created = kb.create_task(conn, title="idle", assignee="worker")
    tid = created if isinstance(created, str) else created.id
    assert kb.reassign_task(conn, tid, "other-profile", reclaim_first=True) is True
    row = conn.execute("SELECT assignee, status FROM tasks WHERE id = ?", (tid,)).fetchone()
    assert row["assignee"] == "other-profile"


# --- worker heartbeat is bound to the caller's run ------------------------------------------

def test_heartbeat_claim_stale_generation_does_not_extend(board):
    """A claim extension naming a run other than the task's current one is refused and leaves
    ``claim_expires`` untouched; the matching generation extends it."""
    conn = board
    tid = _claimed(conn, "t_hb", pid=os.getpid(), fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    current = _run_id(conn, tid)
    lock = kb._claimer_id()
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?",
                     (int(time.time()) + 30, tid))
    conn.commit()
    base_expires = conn.execute(
        "SELECT claim_expires FROM tasks WHERE id = ?", (tid,)).fetchone()["claim_expires"]
    # Mismatched generation: refuse, do not extend.
    assert kb.heartbeat_claim(conn, tid, claimer=lock, expected_run_id=current + 999) is False
    assert conn.execute(
        "SELECT claim_expires FROM tasks WHERE id = ?", (tid,)).fetchone()["claim_expires"] == base_expires
    # Matching generation: extend.
    assert kb.heartbeat_claim(conn, tid, claimer=lock, expected_run_id=current) is True
    assert conn.execute(
        "SELECT claim_expires FROM tasks WHERE id = ?", (tid,)).fetchone()["claim_expires"] > base_expires


def test_heartbeat_claim_unbound_still_extends_current_run(board):
    """``expected_run_id=None`` (operator/unbound path) keeps the historical behaviour: it
    extends the current run's claim via claim_lock alone."""
    conn = board
    tid = _claimed(conn, "t_hb_unbound", pid=os.getpid(),
                   fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    lock = kb._claimer_id()
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET claim_expires = ? WHERE id = ?",
                     (int(time.time()) + 30, tid))
    conn.commit()
    base_expires = conn.execute(
        "SELECT claim_expires FROM tasks WHERE id = ?", (tid,)).fetchone()["claim_expires"]
    assert kb.heartbeat_claim(conn, tid, claimer=lock) is True
    assert conn.execute(
        "SELECT claim_expires FROM tasks WHERE id = ?", (tid,)).fetchone()["claim_expires"] > base_expires