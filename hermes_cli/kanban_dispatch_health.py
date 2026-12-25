"""Is the kanban dispatcher stuck? One decision for the gateway and the standalone daemon.

A tick is bad when nothing spawned and a ready/review card was left behind for a
reason that is not a normal wait. Waiting is decided per card, so a broken card
is not excused by a busy one beside it.

Silent: the assignee is at ``max_in_progress_per_profile``; the board is at
``max_spawn`` / ``max_in_progress``; a quota wall is cooling down (retried by
itself, and repeats trip their own limit); memory pressure is critical (warns on
its own every tick). Everything else counts, including a reason nothing records.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

from hermes_cli import kanban_db_dispatch as kbd

WINDOW = 6
"""Consecutive bad ticks before the "stuck" warning."""
REWARN_SECONDS = 300

_PROFILE_ADVICE = ("Check profile health (venv, PATH, credentials) and `hermes kanban list --status ready` / "
                   "`--status blocked`.")
_HOST_ADVICE = "The host could not place workers; see the 'spawn of ... deferred' log lines."
_GUARD_ADVICE = "These cards are held by a guard; `hermes kanban show <id>` says which and since when."
_ADVICE = {
    "spawn_failed": _PROFILE_ADVICE,
    "blocker_auth": _PROFILE_ADVICE,
    "unexplained": _PROFILE_ADVICE,
    "tick_failed": "The board's dispatch tick failed; see the error logged above.",
    "host_refused": _HOST_ADVICE,
    "infrastructure_cooldown": _HOST_ADVICE,
    "transport_cooldown": "A worker could not reach its model endpoint; check the network and the provider.",
    "skipped_locked": "Another process holds the board's dispatch lock; look for a second or hung dispatcher.",
    "unassigned": "Assign a profile to the unassigned cards.",
    "active_pr": _GUARD_ADVICE,
    "recent_success": _GUARD_ADVICE,
}


def pending_ids(conn: sqlite3.Connection) -> set[str]:
    """Cards of this board the dispatcher should be able to spawn."""
    ids = set(kbd.spawnable_ids(conn, "ready"))
    if kbd.review_dispatch_enabled():
        ids.update(kbd.spawnable_ids(conn, "review"))
    return ids


def describe_suppression(results: Iterable[Optional[kbd.DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, profile_busy=1, rate_limited=1, spawn_failed=1,
    memory_pressure=critical`` — counted per card, plus the tick-level holds.
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None

    def add(key: str, n: int) -> None:
        if n:
            counts[key] = counts.get(key, 0) + n

    for res in results:
        if res is None:
            continue
        for _task_id, reason in [*res.respawn_guarded, *res.spawn_failed]:
            add(reason, 1)
        add("profile_busy", len(res.skipped_per_profile_capped))
        add("rate_limited", len(res.rate_limited))
        add("skipped_locked", int(res.skipped_locked))
        add("at_capacity", int(res.at_capacity))
        add("unassigned", len(res.skipped_unassigned))
        pressure = res.memory_pressure or pressure
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    return ", ".join(parts)


def _blockers(res: Optional[kbd.DispatchResult], pending: set[str]) -> dict[str, str]:
    """``{task_id: reason}`` for the pending cards that are not just waiting their turn."""
    if res is None:
        return dict.fromkeys(pending, "tick_failed")
    if res.skipped_locked:
        return dict.fromkeys(pending, "skipped_locked")
    if res.at_capacity or res.memory_pressure == "critical":
        return {}
    waiting = {task_id for task_id, _who, _running in res.skipped_per_profile_capped}
    reasons = dict.fromkeys(res.skipped_unassigned, "unassigned")
    reasons.update(res.respawn_guarded)
    reasons.update(res.spawn_failed)
    return {task_id: reasons.get(task_id, "unexplained") for task_id in pending - waiting
            if reasons.get(task_id) != "rate_limit_cooldown"}


def _parked(results: Iterable[Optional[kbd.DispatchResult]]) -> list[str]:
    """Cards the breaker blocked this tick because they could not be started."""
    return [task_id for res in results if res is not None
            for task_id, _reason in res.spawn_failed if task_id in res.auto_blocked]


@dataclass
class DispatchHealth:
    """Streak of bad ticks of one dispatcher loop."""

    bad_ticks: int = 0
    last_warn_at: int = 0

    def reset(self) -> None:
        self.bad_ticks = 0

    def observe(self, boards: Sequence[tuple[Optional[kbd.DispatchResult], set[str]]], now: int) -> list[str]:
        """Account one tick, given ``(result, pending card ids)`` per board; returns the warnings due."""
        results = [res for res, _pending in boards]
        warnings = []
        # A parked card leaves the queue, usually long before the window is full: report it now.
        parked = _parked(results)
        if parked:
            warnings.append(
                f"kanban dispatcher: gave up starting {', '.join(parked)} and blocked it. "
                f"`hermes kanban show <id>` has the error. {_PROFILE_ADVICE}")
        blockers: dict[str, str] = {}
        for res, pending in boards:
            blockers.update(_blockers(res, pending))
        if not blockers or any(res is not None and res.spawned for res in results):
            self.bad_ticks = 0
            return warnings
        self.bad_ticks += 1
        if self.bad_ticks >= WINDOW and now - self.last_warn_at >= REWARN_SECONDS:
            held = describe_suppression(results)
            advice = dict.fromkeys(_ADVICE.get(reason, _PROFILE_ADVICE) for reason in sorted(blockers.values()))
            warnings.append(
                f"kanban dispatcher stuck: ready queue non-empty for {self.bad_ticks} consecutive ticks "
                f"but 0 workers spawned.{f' Last tick held back: {held}.' if held else ''} "
                f"Waiting: {', '.join(sorted(blockers)[:5])}. {' '.join(advice)}")
            self.last_warn_at = now
        return warnings
