"""Dashboard HTTP-boundary regressions: requested-run generation on reclaim/reassign.

Regression surface for t_924a4363 (PO renewed disposition on sole acceptance t_57be33ff
#1517, priority 1: carry the requested-run generation end-to-end through the dashboard
single/bulk reclaim-reassign; stale requests fail closed). Predecessor 2717078 fenced the
db layer (``reclaim_task``/``reassign_task`` ``expected_run_id``) but the dashboard bodies
carried no generation and had no HTTP-layer test — a stale dashboard decision on a
superseded run view could still act on the task's CURRENT run.

These drive the ACTUAL endpoint callables over the HTTP boundary: fastapi/starlette
TestClient for the matrix, plus one real uvicorn server on a loopback ephemeral port for
the wire-level contract (concurrent stale-vs-current requests included). Disposable
HERMES_HOME/board fixtures only: no live board, no real signals (dead-worker fixtures use
provably absent pids; the surviving-worker fixture uses an UNVERIFIED fingerprint, which
the fence refuses to signal), no live writes. There is no force/override path.
"""

from __future__ import annotations

import importlib.util
import os
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from tests.waiting import wait_until

RECLAIM = "/api/plugins/kanban/tasks/{tid}/reclaim"
REASSIGN = "/api/plugins/kanban/tasks/{tid}/reassign"
BULK = "/api/plugins/kanban/tasks/bulk"


def _load_plugin_router():
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "hermes_kanban_dashboard_reclaim_fencing_test", plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.router


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty board (same shape as the dashboard tests)."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


@pytest.fixture
def app(kanban_home):
    application = FastAPI()
    application.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")
    return application


@pytest.fixture
def client(app):
    return TestClient(app)


# --- fixtures/ helpers ------------------------------------------------------------------------

def _absent_pid(base: int = 3_700_000) -> int:
    """A pid that provably does not exist on this host (confirmed-dead worker fixture)."""
    import psutil
    pid = base
    while psutil.pid_exists(pid):
        pid += 1
    return pid


def _conn():
    return kbc.connect()


def _run_id(conn, tid):
    row = conn.execute(
        "SELECT current_run_id FROM tasks WHERE id = ?", (tid,)).fetchone()
    return int(row["current_run_id"]) if row and row["current_run_id"] else None


def _task_row(tid):
    conn = _conn()
    try:
        return dict(conn.execute(
            "SELECT status, claim_lock, assignee, current_run_id, worker_pid "
            "FROM tasks WHERE id = ?", (tid,)).fetchone())
    finally:
        conn.close()


def _running_with_pid(title: str, pid: int, *, fingerprint=None):
    """Create + claim a task through the real claim path under ``pid``.

    Returns ``(task_id, run_id)``. ``fingerprint`` overrides the spawn fingerprint (the
    UNVERIFIED marker is how a live-unreadable worker is modelled: the fence refuses to
    signal it, so no real signal can ever be attempted).
    """
    conn = _conn()
    try:
        created = kb.create_task(conn, title=title, assignee="worker")
        tid = created if isinstance(created, str) else created.id
        assert kb.claim_task(conn, tid) is not None
        kbd._set_worker_pid(conn, tid, pid)
        if fingerprint is not None:
            with kb.write_txn(conn):
                conn.execute("UPDATE tasks SET worker_started_at = ? WHERE id = ?",
                             (fingerprint, tid))
                conn.execute("UPDATE task_runs SET worker_started_at = ? WHERE id = ?",
                             (fingerprint, _run_id(conn, tid)))
            conn.commit()
        return tid, _run_id(conn, tid)
    finally:
        conn.close()


def _running_with_dead_worker(title: str):
    """A confirmed-dead worker under the task: returns ``(task_id, run_id, dead_pid)``."""
    dead = _absent_pid()
    tid, run_id = _running_with_pid(title, dead)
    return tid, run_id, dead


def _claim_successor(tid: str) -> int:
    """Claim a successor run over the just-released task; return its run id.

    The caller has already released the earlier run through the endpoint under test, so
    the task sits at its retry status with no claim — ``claim_task`` is the real
    admission path a successor takes. Returns the superseded/current generation pair's
    CURRENT member; the stale request names the run captured BEFORE the release.
    """
    conn = _conn()
    try:
        assert kb.claim_task(conn, tid) is not None
        kbd._set_worker_pid(conn, tid, _absent_pid())
        run_n1 = _run_id(conn, tid)
        assert run_n1 is not None
        return run_n1
    finally:
        conn.close()


# --- single reclaim: confirmed-death control, stale refusal, unbound contract ------------------

def test_reclaim_confirmed_dead_success_control(client):
    """Positive control at the HTTP boundary: a generation-bound reclaim over a
    confirmed-dead worker succeeds and releases the claim."""
    tid, run_id, _dead = _running_with_dead_worker("dead-control")
    r = client.post(RECLAIM.format(tid=tid),
                    json={"reason": "control", "expected_run_id": run_id})
    assert r.status_code == 200, r.text
    assert r.json() == {"ok": True, "task_id": tid}
    row = _task_row(tid)
    assert row["status"] in ("ready", "review", "blocked") and row["claim_lock"] is None


def test_reclaim_stale_generation_409s_and_leaves_successor_intact(client):
    """The PO gap: a stale dashboard decision on a superseded run view must NOT act on the
    task's current run. 409, successor claim untouched; the current generation proceeds —
    proving the 409 is the generation fence, not a blanket refusal."""
    tid, run_n, _dead = _running_with_dead_worker("stale-gen")
    r = client.post(RECLAIM.format(tid=tid),
                    json={"reason": "first", "expected_run_id": run_n})
    assert r.status_code == 200, r.text
    run_n1 = _claim_successor(tid)

    r = client.post(RECLAIM.format(tid=tid),
                    json={"reason": "stale", "expected_run_id": run_n})
    assert r.status_code == 409, r.text
    row = _task_row(tid)
    assert row["status"] == "running" and row["claim_lock"] is not None
    assert row["current_run_id"] == run_n1

    r = client.post(RECLAIM.format(tid=tid),
                    json={"reason": "current", "expected_run_id": run_n1})
    assert r.status_code == 200, r.text
    assert _task_row(tid)["claim_lock"] is None


def test_reclaim_unbound_request_dead_worker_releases(client):
    """Omitted ``expected_run_id`` keeps the unbound contract (backward compatible): the
    db-layer survival/owner fences still gate; a confirmed-dead worker releases."""
    tid, _run_id, _dead = _running_with_dead_worker("unbound")
    r = client.post(RECLAIM.format(tid=tid), json={"reason": "unbound"})
    assert r.status_code == 200, r.text
    assert _task_row(tid)["claim_lock"] is None


def test_reclaim_unbound_live_unreadable_worker_409s(client):
    """Fail closed at the HTTP boundary: a LIVE worker under an UNVERIFIED fingerprint is
    an unreadable identity — death unproven — so an unbound reclaim 409s and holds the
    claim. The UNVERIFIED fence refuses to signal, so no real signal is attempted."""
    tid, _run_id = _running_with_pid(
        "survivor", os.getpid(), fingerprint=kbd.UNVERIFIED_WORKER_FINGERPRINT)
    r = client.post(RECLAIM.format(tid=tid), json={"reason": "x"})
    assert r.status_code == 409, r.text
    row = _task_row(tid)
    assert row["status"] == "running" and row["claim_lock"] is not None  # claim held


# --- single reassign: stale refusal, confirmed-death control ------------------------------------

def test_reassign_stale_generation_409s_and_leaves_successor_intact(client):
    tid, run_n, _dead = _running_with_dead_worker("reassign-stale")
    r = client.post(RECLAIM.format(tid=tid),
                    json={"reason": "first", "expected_run_id": run_n})
    assert r.status_code == 200, r.text
    run_n1 = _claim_successor(tid)

    r = client.post(REASSIGN.format(tid=tid),
                    json={"profile": "other", "reclaim_first": True,
                          "expected_run_id": run_n})
    assert r.status_code == 409, r.text
    row = _task_row(tid)
    assert row["assignee"] == "worker"  # not reassigned over the successor
    assert row["status"] == "running" and row["claim_lock"] is not None
    assert row["current_run_id"] == run_n1


def test_reassign_reclaim_first_confirmed_dead_reassigns(client):
    tid, run_id, _dead = _running_with_dead_worker("reassign-ok")
    r = client.post(REASSIGN.format(tid=tid),
                    json={"profile": "other", "reclaim_first": True,
                          "expected_run_id": run_id})
    assert r.status_code == 200, r.text
    assert r.json()["assignee"] == "other"
    row = _task_row(tid)
    assert row["assignee"] == "other" and row["claim_lock"] is None


# --- bulk reclaim-reassign: per-id generation map ------------------------------------------------

def test_bulk_reclaim_first_mixed_generations(client):
    """A stale ``expected_run_ids`` entry refuses THAT task's reclaim-reassign (per-id
    refusal recorded in the results); the current entry proceeds. Siblings are independent."""
    a, run_a, _dead = _running_with_dead_worker("bulk-a")
    b, run_b, _dead = _running_with_dead_worker("bulk-b")
    r = client.post(BULK, json={
        "ids": [a, b], "assignee": "new", "reclaim_first": True,
        "expected_run_ids": {a: run_a + 999, b: run_b}})
    assert r.status_code == 200, r.text
    results = {e["id"]: e for e in r.json()["results"]}
    assert results[a]["ok"] is False  # stale entry refused for that task only
    assert results[b]["ok"] is True   # current entry proceeds
    ra, rb = _task_row(a), _task_row(b)
    assert ra["assignee"] == "worker" and ra["status"] == "running"
    assert ra["claim_lock"] is not None  # the stale refusal left the claim held
    assert rb["assignee"] == "new" and rb["claim_lock"] is None


def test_bulk_reclaim_first_unbound_still_works(client):
    """No generation map: the unbound bulk contract is unchanged (fences still gate)."""
    a, _r1, _d1 = _running_with_dead_worker("bulk-u1")
    b, _r2, _d2 = _running_with_dead_worker("bulk-u2")
    r = client.post(BULK, json={"ids": [a, b], "assignee": "new", "reclaim_first": True})
    assert r.status_code == 200, r.text
    assert all(e["ok"] for e in r.json()["results"])
    for tid in (a, b):
        row = _task_row(tid)
        assert row["assignee"] == "new" and row["claim_lock"] is None


# --- PO #1577 R1: backend-enforced no-run precondition on a CARRIED map -------------------------
# The S5 race at the HTTP boundary: a task claimed after the UI snapshot is absent from the
# snapshot-built ``expected_run_ids`` map. Before R1 the backend released its post-snapshot run
# unbound; R1 refuses per-item when a carried map omits a currently-running task.

def test_bulk_reclaim_first_carried_map_omitting_running_task_refuses_per_item(client):
    """A carried ``expected_run_ids`` map that omits a currently-running task must refuse THAT
    task per-item (fail closed) instead of releasing its run unbound. The omitted running task
    keeps its claim, status, generation and assignee; the sibling bound to a current generation
    proceeds (sibling independence)."""
    raced, run_raced, _d = _running_with_dead_worker("r1-raced")
    sibling, run_sib, _d2 = _running_with_dead_worker("r1-sib")
    r = client.post(BULK, json={
        "ids": [raced, sibling], "assignee": "new", "reclaim_first": True,
        "expected_run_ids": {sibling: run_sib}})  # raced omitted, as a stale snapshot would
    assert r.status_code == 200, r.text
    results = {e["id"]: e for e in r.json()["results"]}
    assert results[raced]["ok"] is False
    assert "run generation" in results[raced]["error"], results[raced]["error"]
    assert results[sibling]["ok"] is True
    row_raced, row_sib = _task_row(raced), _task_row(sibling)
    assert row_raced["status"] == "running" and row_raced["claim_lock"] is not None
    assert row_raced["current_run_id"] == run_raced  # the post-snapshot run is intact
    assert row_raced["assignee"] == "worker"  # NOT reassigned by the stale decision
    assert row_sib["assignee"] == "new" and row_sib["claim_lock"] is None


def test_bulk_reclaim_first_carried_empty_map_running_task_refuses(client):
    """A carried but EMPTY map is still a generation-bound declaration: a running task absent
    from it is refused per-item, not released unbound."""
    tid, _run, _d = _running_with_dead_worker("r1-empty")
    r = client.post(BULK, json={
        "ids": [tid], "assignee": "new", "reclaim_first": True, "expected_run_ids": {}})
    assert r.status_code == 200, r.text
    results = {e["id"]: e for e in r.json()["results"]}
    assert results[tid]["ok"] is False
    row = _task_row(tid)
    assert row["status"] == "running" and row["claim_lock"] is not None
    assert row["assignee"] == "worker"


def test_bulk_reclaim_first_carried_map_nonrunning_omitted_still_assigns(client):
    """R1 must not over-refuse: a task with nothing to reclaim (never running) that is omitted
    from a carried map still falls through to the assign — its reclaim half is a no-op."""
    run_tid, run_r, _d = _running_with_dead_worker("r1-run")
    idle = client.post("/api/plugins/kanban/tasks",
                       json={"title": "r1-idle", "assignee": "worker"}).json()["task"]["id"]
    r = client.post(BULK, json={
        "ids": [run_tid, idle], "assignee": "new", "reclaim_first": True,
        "expected_run_ids": {run_tid: run_r}})  # idle omitted (never running)
    assert r.status_code == 200, r.text
    results = {e["id"]: e for e in r.json()["results"]}
    assert results[run_tid]["ok"] is True
    assert results[idle]["ok"] is True
    assert _task_row(idle)["assignee"] == "new"


def test_bulk_reclaim_first_field_absent_legacy_unbound_preserved(client):
    """R1 contract boundary: when ``expected_run_ids`` is ENTIRELY ABSENT the legacy unbound
    non-UI contract is preserved — a running task is released by the shared fences (a
    confirmed-dead worker releases), not refused for a missing generation."""
    tid, _run, _d = _running_with_dead_worker("r1-absent")
    body = {"ids": [tid], "assignee": "new", "reclaim_first": True}
    r = client.post(BULK, json=body)
    assert r.status_code == 200, r.text
    assert "expected_run_ids" not in body  # the field is genuinely absent from the request
    results = {e["id"]: e for e in r.json()["results"]}
    assert results[tid]["ok"] is True
    row = _task_row(tid)
    assert row["claim_lock"] is None and row["assignee"] == "new"


def test_bulk_assignee_refusal_names_its_cause_and_keeps_the_other_ops(client):
    """Each refused assignee path reports its own cause, holds the claim, and does not stop
    the rest of the patch: the priority in the same request still lands on every task."""
    stale, run_stale, _d = _running_with_dead_worker("cause-stale")
    omitted, _run, _d2 = _running_with_dead_worker("cause-omitted")
    plain, _run3, _d3 = _running_with_dead_worker("cause-plain")
    bound = client.post(BULK, json={
        "ids": [stale, omitted], "assignee": "new", "reclaim_first": True, "priority": 7,
        "expected_run_ids": {stale: run_stale + 999}})
    unreclaimed = client.post(BULK, json={"ids": [plain], "assignee": "new", "priority": 7})
    results = {e["id"]: e for r in (bound, unreclaimed) for e in r.json()["results"]}
    assert "stale expected_run_ids entry" in results[stale]["error"]
    assert "carried no run generation" in results[omitted]["error"]
    assert "currently running" in results[plain]["error"]  # assign_task's own RuntimeError text
    for tid in (stale, omitted, plain):
        assert results[tid]["ok"] is False
        row = _task_row(tid)
        assert row["assignee"] == "worker" and row["claim_lock"] is not None
        conn = _conn()
        try:
            assert kb.get_task(conn, tid).priority == 7
        finally:
            conn.close()


# --- R5 TOCTOU: claim between guard check and assign (Critic t_b0994d2d shapes A/B) -----------

class _StubCursor:
    """Minimal cursor for the RaceConn guard intercept."""
    def __init__(self, row):
        self._row = row
    def fetchone(self):
        return self._row
    def fetchall(self):
        return [self._row] if self._row is not None else []
    def close(self):
        pass


class _RaceConn:
    """Request-side conn wrapper. The FIRST guard-shaped SELECT runs for real and
    its pre-claim row is materialised; then the race callback commits a real claim
    on a SECOND connection; only then is the pre-claim row returned to the guard.
    Every other statement is the real, unmodified path on the real connection.

    Used to reproduce the Critic t_b0994d2d TOCTOU shapes A/B deterministically:
    a claim commits strictly AFTER _task_has_reclaimable_claim returned False but
    BEFORE the assign/reclaim reads the row."""
    _GUARD_SQL = "SELECT status, claim_lock FROM tasks WHERE id = ?"

    def __init__(self, real, race=None):
        self._real = real
        self._race = race
        self._fired = False
        self.guard_reads = 0
        self.race_committed = False

    def execute(self, sql, params=()):
        if self._GUARD_SQL in sql and not self._fired:
            self._fired = True
            self.guard_reads += 1
            cur = self._real.execute(sql, params)
            row = cur.fetchone()
            cur.close()
            if self._race is not None:
                self._race()
                self.race_committed = True
            return _StubCursor(row)
        return self._real.execute(sql, params)

    def __getattr__(self, name):
        return getattr(self._real, name)


def _load_plugin_module():
    """Load the full plugin_api module (not just the router) for direct function access."""
    repo_root = Path(__file__).resolve().parents[2]
    plugin_file = repo_root / "plugins" / "kanban" / "dashboard" / "plugin_api.py"
    assert plugin_file.exists(), f"plugin file missing: {plugin_file}"
    spec = importlib.util.spec_from_file_location(
        "r5_toctou_plugin_test", plugin_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_bulk_r5_toctou_claim_between_guard_and_assign_refuses(kanban_home):
    """R5 TOCTOU interleaving: a claim that commits between the guard check
    (_task_has_reclaimable_claim) and the assign is caught by assign_task's atomic
    write_txn — the post-snapshot run is NOT released unbound.

    Exercises the actual new decision path (assign_task for carried-map omitted ids)
    rather than only the removed old hook (reassign_task with unbound reclaim).
    Discriminates original base RED (unbound reclaim releases the post-snapshot run)
    vs successor GREEN (assign_task catches the claim, refuses per-item).

    Critic t_b0994d2d shapes A/B reproduced deterministically with two DB connections."""
    mod = _load_plugin_module()

    # Create a task that is NOT running (the stale-snapshot shape).
    conn = _conn()
    try:
        created = kb.create_task(conn, title="r5-toctou", assignee="worker")
        tid = created if isinstance(created, str) else created.id
    finally:
        conn.close()

    # The race callback: claim the task on a SECOND connection (the real dispatcher path).
    bag: dict = {}

    def race_claim():
        c2 = _conn()
        try:
            assert kb.claim_task(c2, tid) is not None, "race claim failed"
            row = c2.execute(
                "SELECT current_run_id FROM tasks WHERE id = ?", (tid,)).fetchone()
            bag["raced_run"] = int(row["current_run_id"]) if row and row["current_run_id"] else None
        finally:
            c2.close()

    # Wire the RaceConn: the FIRST guard-shaped SELECT fires the race after returning
    # the pre-claim row, so the guard sees "not running" but the claim is committed
    # before assign_task reads the row.
    real = _conn()
    rc = _RaceConn(real, race=race_claim)
    payload = mod.BulkTaskBody(
        ids=[tid], assignee="reviewer", reclaim_first=True, expected_run_ids={})
    entry: dict = {"id": tid, "ok": True}
    try:
        mod._bulk_apply_one(rc, tid, payload, None, entry)
    finally:
        rc._real.close()

    # --- The TOCTOU race fired and the guard saw the pre-claim state ---
    assert rc.race_committed, "race did not fire"
    assert rc.guard_reads == 1, f"guard reads: {rc.guard_reads}"
    assert bag.get("raced_run") is not None, "race claim did not produce a run"

    # --- R5: the post-snapshot run is NOT released unbound ---
    # On the base (pre-R5), reassign_task(reclaim_first=True, expected_run_id=None)
    # would release the post-snapshot run unbound: entry.ok=True, claim released.
    # On the successor (post-R5), assign_task catches the claim in its write_txn:
    # entry.ok=False, claim held, post-snapshot run intact.
    assert entry["ok"] is False, (
        f"R5 violation: post-snapshot run was released unbound: {entry}")
    assert "became running" in entry.get("error", "") or \
           "run generation" in entry.get("error", ""), \
        f"unexpected error: {entry.get('error')}"

    # --- The post-snapshot run is intact ---
    row = _task_row(tid)
    assert row["status"] == "running", f"task should still be running: {row}"
    assert row["claim_lock"] is not None, f"claim should be held: {row}"
    assert row["assignee"] == "worker", f"assignee should be unchanged: {row}"
    assert row["current_run_id"] == bag["raced_run"], \
        f"post-snapshot run should be intact: {row} vs raced_run={bag['raced_run']}"

    # --- No 'reclaimed' event: the run was NOT released ---
    conn = _conn()
    try:
        events = [e["kind"] for e in conn.execute(
            "SELECT kind FROM task_events WHERE task_id = ? AND run_id = ? ORDER BY id",
            (tid, bag["raced_run"])).fetchall()]
    finally:
        conn.close()
    assert "reclaimed" not in events, f"run should NOT be reclaimed: {events}"


# --- concurrency at the boundary ------------------------------------------------------------------

def test_concurrent_stale_vs_current_reclaims(client, app):
    """Concurrent requests: stale-generation requests ALWAYS 409 — either the generation
    mismatch, or (if the current request released first) nothing left to reclaim. The
    current-generation request succeeds. Whatever order the threads land in, no stale
    request can act on the task."""
    tid, run_n, _dead = _running_with_dead_worker("race")
    r = client.post(RECLAIM.format(tid=tid),
                    json={"reason": "first", "expected_run_id": run_n})
    assert r.status_code == 200, r.text
    run_n1 = _claim_successor(tid)

    outcomes: dict = {}

    def fire(label: str, body: dict) -> None:
        with TestClient(app) as c:
            outcomes[label] = c.post(
                RECLAIM.format(tid=tid), json=body).status_code

    with ThreadPoolExecutor(max_workers=5) as pool:
        futures = [pool.submit(
            fire, f"stale-{i}", {"reason": "stale", "expected_run_id": run_n})
            for i in range(4)]
        futures.append(pool.submit(
            fire, "current", {"reason": "current", "expected_run_id": run_n1}))
        for f in futures:
            f.result(timeout=60)

    assert all(code == 409 for label, code in outcomes.items() if label.startswith("stale"))
    assert outcomes["current"] == 200
    row = _task_row(tid)
    assert row["claim_lock"] is None
    assert row["status"] in ("ready", "review", "blocked")


# --- the full HTTP boundary: a real server on a real socket ---------------------------------------

def test_reclaim_and_stale_over_real_http_socket(kanban_home):
    """A real uvicorn server on a loopback ephemeral port, real sockets and real HTTP —
    the generation contract over the wire (closes the prior review's stated limit: "no
    full HTTP-server boundary run")."""
    import httpx
    import uvicorn

    application = FastAPI()
    application.include_router(_load_plugin_router(), prefix="/api/plugins/kanban")

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    server = uvicorn.Server(uvicorn.Config(
        application, host="127.0.0.1", port=port,
        log_level="warning", lifespan="off"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{port}/api/plugins/kanban"

        def _answering() -> bool:
            try:
                with httpx.Client(timeout=2.0) as http:
                    return http.get(f"{base}/board").status_code == 200
            except httpx.TransportError:
                return False

        wait_until(_answering, timeout=30,
                   what="the dashboard to answer on the loopback socket")

        tid, run_n, _dead = _running_with_dead_worker("socket")
        with httpx.Client(timeout=15.0) as http:
            r = http.post(f"{base}/tasks/{tid}/reclaim",
                          json={"reason": "control", "expected_run_id": run_n})
            assert r.status_code == 200, r.text
            run_n1 = _claim_successor(tid)
            r = http.post(f"{base}/tasks/{tid}/reclaim",
                          json={"reason": "stale", "expected_run_id": run_n})
            assert r.status_code == 409, r.text
            row = _task_row(tid)
            assert row["status"] == "running" and row["claim_lock"] is not None
            r = http.post(f"{base}/tasks/{tid}/reassign",
                          json={"profile": "other", "reclaim_first": True,
                                "expected_run_id": run_n1})
            assert r.status_code == 200, r.text
            row = _task_row(tid)
            assert row["assignee"] == "other" and row["claim_lock"] is None
    finally:
        server.should_exit = True
        thread.join(timeout=15)
        assert not thread.is_alive(), "uvicorn server did not shut down"
