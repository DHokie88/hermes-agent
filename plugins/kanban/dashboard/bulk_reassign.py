"""Reclaim-then-reassign for one task of a bulk dashboard patch, bound to the run the client saw.

``plugin_api`` loads this by its full package path: the dashboard imports ``plugin_api.py`` from its
file, without a parent package, so a relative import has nothing to resolve against.
"""

from __future__ import annotations

import sqlite3
from typing import Mapping, Optional

from hermes_cli import kanban_db


def _task_has_reclaimable_claim(conn: sqlite3.Connection, task_id: str) -> bool:
    """Whether the task holds the state an unbound ``reclaim_first`` would release: ``reclaim_task``'s
    own "something to reclaim" test (``status == 'running'`` OR a non-NULL ``claim_lock``)."""
    row = conn.execute("SELECT status, claim_lock FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return row is not None and (row["status"] == "running" or row["claim_lock"] is not None)


def _assign_unseen_run(conn: sqlite3.Connection, task_id: str, assignee: Optional[str]) -> Optional[str]:
    """Assign a task the client's generation map omits, never releasing a run (PO #1577 R1, #1587 R5).

    The map is built from a board snapshot, so a task claimed after it is absent: reclaiming that task
    would destroy a run the operator never saw. Only ``assign_task`` is used here, because its write
    transaction also refuses (``RuntimeError``) a claim that commits after the check above it; an
    unbound ``reassign_task(reclaim_first=True)`` would release that claim.
    """
    if _task_has_reclaimable_claim(conn, task_id):
        return ("reclaim-reassign refused: this task is running but the request "
                "carried no run generation for it — refresh the board and "
                "re-select before reclaiming")
    try:
        return None if kanban_db.assign_task(conn, task_id, assignee) else "assign refused"
    except RuntimeError:
        return ("reclaim-reassign refused: this task became running after "
                "the board snapshot — refresh and re-select before "
                "reclaiming")


def reclaim_and_reassign(conn: sqlite3.Connection, task_id: str, assignee: Optional[str],
                         expected_run_ids: Optional[Mapping[str, int]]) -> Optional[str]:
    """Reassign one task, reclaiming its run first; returns the refusal message, ``None`` on success.

    ``expected_run_ids`` maps task id to the run the client rendered. A stale entry refuses this task
    instead of acting on its current run. A map without this task (an empty one too) never releases a
    run. ``None``, the field absent from the request, keeps the unbound contract of non-UI clients.
    """
    run_id = (expected_run_ids or {}).get(task_id)
    if expected_run_ids is not None and run_id is None:
        return _assign_unseen_run(conn, task_id, assignee)
    if kanban_db.reassign_task(conn, task_id, assignee, reclaim_first=True, expected_run_id=run_id):
        return None
    return ("reassign refused: the reclaim did not prove the earlier "
            "attempt over (stale expected_run_ids entry or a live claim)")
