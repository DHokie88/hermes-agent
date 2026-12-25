"""Respawn guard: the per-card decision whether a ready/review task may be
re-spawned on this tick.

Split out of ``hermes_cli.kanban_db_dispatch``; origin-resident helpers are
reached late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working. ``kanban_db_dispatch`` re-imports
:func:`check_respawn_guard` at the bottom of the module — callers and tests
keep reading/patching ``kanban_db_dispatch.check_respawn_guard``.
"""

from __future__ import annotations

import math
import re
import sqlite3
import time
from datetime import UTC, datetime
from typing import Any
from typing import Iterator
from typing import Optional

# Patterns in a failed run's recorded error that indicate a quota / auth
# blocker. These errors won't resolve by retrying immediately — auto-block
# instead. The auth family is a curated list, not an open `auth\w*` stem: that
# stem also matched ordinary English words like "author"/"authored"/
# "authoring"/"authoritative" in worker progress prose, parking a healthy card
# forever (#117009).
_RESPAWN_BLOCKER_RE = re.compile(
    r"\b(quota|rate[\s_\-]?limit|429|403|"
    r"auth|authenticat(?:e|es|ed|ing|ion)|authoriz(?:e|es|ed|ing|ation)|"
    r"authoris(?:e|es|ed|ing|ation)|authz|"
    r"unauthorized|forbidden|billing|subscription|"
    r"access[\s_]denied|permission[\s_]denied|"
    r"invalid[\s_]api[\s_]key)\b",
    re.IGNORECASE,
)

# Longest wait a provider's own reset time may hold a card. Seven days: the longest quota window
# in use is weekly, so a reset beyond it is a bad number. Past the cap the card is re-tried, and
# a still-walled run is judged again; a manual unblock is never held.
DEFAULT_RATE_LIMIT_RETRY_CAP_SECONDS = 7 * 24 * 3600

# Within this window a completed run counts as "recent proof"; don't re-spawn.
_RESPAWN_GUARD_SUCCESS_WINDOW = 3600  # 1 hour

# Within this window a GitHub PR URL in a comment blocks re-spawn.
_RESPAWN_GUARD_PR_WINDOW = 86400  # 24 hours

_RESPAWN_GUARD_PR_URL_RE = re.compile(
    r"https?://github\.com/[^/\s]+/[^/\s]+/pull/\d+",
    re.IGNORECASE,
)


def check_respawn_guard(
    conn: sqlite3.Connection, task_id: str, *, lane: str = "ready",
) -> Optional[str]:
    """Return a guard reason if ``task_id`` should NOT be re-spawned, else None.

    Called per ready/review row before any claim attempt. Priority order:
    ``"infrastructure_cooldown"`` (latest run is a ``spawn_failed`` the host
    refused — no restart-safe scope — within the cooldown; never counted),
    ``"rate_limit_cooldown"`` (latest run ``rate_limited`` within the cooldown;
    checked BEFORE ``blocker_auth`` because the run's own recorded error is
    quota-flavored and would otherwise park the task forever — that path never
    increments ``consecutive_failures``; lifted when the card has moved to another
    profile or model since that run was claimed), ``"blocker_auth"`` (the evidence
    picked by ``_blocker_evidence`` matches a quota/auth pattern while the
    task's ``last_failure_error`` stamp still stands — ``unblock_task``,
    ``complete_task`` or ``assign_task`` to a different profile NULLs the stamp, and a cleared
    stamp is the operator's "retry"; the breaker still trips eventually), then
    for the ready lane only ``"recent_success"`` (completed run within the window, unless
    a re-queue event arrived after it — a deliberate re-run) and ``"active_pr"``
    (PR URL in a recent comment; re-spawning risks a duplicate PR — unless a
    handoff event followed the comment: the named profile must work on that
    PR). The review lane skips the last two: they are the *inputs* to a review
    handoff. Stale / dead claim locks are NOT a guard reason — the reclaim
    passes own those.
    """
    row = conn.execute(
        "SELECT last_failure_error, assignee, model_override, provider_override FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()
    if row is None:
        return None

    now = int(time.time())

    # 1. Rate-limit cooldown — see docstring for why this precedes blocker_auth.
    #    LATEST run only: a newer crash/completion supersedes the rate-limit run.
    #    An infrastructure spawn refusal (#114720) shares the cooldown: the host
    #    condition is not the card's (its text may still say 403), so it retries
    #    forever, spaced, and reaches neither the breaker nor blocker_auth.
    rl_cooldown = _kb._resolve_rate_limit_cooldown_seconds()
    latest_run = conn.execute(
        "SELECT id, profile, outcome, ended_at, metadata, error FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY ended_at DESC, id DESC LIMIT 1",  # runs end on whole seconds: the later insert wins a tie
        (task_id,),
    ).fetchone()
    infrastructure = (latest_run is not None and latest_run["outcome"] == "spawn_failed"
                      and bool(_kb._json_dict(latest_run["metadata"]).get("infrastructure")))
    ended_at = _kb._to_epoch(latest_run["ended_at"]) if infrastructure else None
    if rl_cooldown > 0 and ended_at is not None and (now - ended_at) < rl_cooldown:
        return "infrastructure_cooldown"
    # Transport failure cooldown: a transport failure (endpoint unreachable) should
    # be spaced like a rate-limit wall, but with a shorter cooldown since transport
    # issues may resolve faster than quota windows. The failure breaker handles
    # persistent transport failures (counts toward consecutive_failures), but this
    # cooldown only prevents rapid re-spawning between dispatcher ticks.
    #
    # F2 (Critic t_d81754de probe3): the cooldown NEVER outranks a safety verdict.
    # Within the window it holds (``transport_cooldown``); once elapsed it FALLS
    # THROUGH to blocker_auth / recent_success / active_pr below — it must not
    # ``return None`` and re-spawn past them. The parent branch returned None
    # here, so after the cooldown a transport_failure run carrying quota/auth
    # blocker evidence (or a recent success / active PR) bypassed every safety
    # check. A transport cooldown spaces retries; it is not an allow.
    if latest_run is not None and latest_run["outcome"] == "transport_failure":
        transport_cooldown = 60  # 1 minute — shorter than rate-limit cooldown
        ended_at = _kb._to_epoch(latest_run["ended_at"])
        if ended_at is not None and (now - ended_at) < transport_cooldown:
            return "transport_cooldown"
        # Cooldown elapsed — fall through to the safety checks below (blocker_auth,
        # recent_success, active_pr). The failure breaker still trips after
        # failure_limit consecutive transport failures; the cooldown only spaced them.
    if latest_run is not None and latest_run["outcome"] == "rate_limited":
        # The provider's own reset time, when the run carries a usable one, replaces the fixed
        # cooldown (0 still means "next tick"). A block and unblock after the run starts the card at once.
        until = rate_limit_hold_until(conn, task_id, latest_run) if rl_cooldown > 0 else None
        if until is not None:
            if now < until and not _lane_changed_since(conn, task_id, latest_run, row) \
                    and not _unblocked_since(conn, task_id, latest_run["ended_at"]):
                return "rate_limit_cooldown"
            return None
        if rl_cooldown <= 0:
            # Cooldown disabled — respawn immediately, skipping blocker_auth so
            # the stamped rate-limit text doesn't re-trap the task.
            return None
        ended_at = _kb._to_epoch(latest_run["ended_at"])
        if ended_at is not None and (now - ended_at) < rl_cooldown \
                and not _lane_changed_since(conn, task_id, latest_run, row):
            return "rate_limit_cooldown"
        # Cooldown elapsed, or the card left the walled lane — return early so blocker_auth doesn't catch the
        # stamped rate-limit text; this path intentionally retries forever
        # (spaced by the cooldown) until quota returns or a real run supersedes it.
        return None

    # 2. Quota / auth blocker: retrying immediately will not help.  The text
    #    judged is normally the LATEST ended run's own ``error`` (fallbacks in
    #    ``_blocker_evidence``), not the task-level ``last_failure_error``:
    #    that stamp is only written on failures and cleared only on success,
    #    unblock, a manual reclaim, reassignment or a board transfer, so a later run ending ``blocked``/
    #    ``review_requested``/``changes_requested`` leaves a stale quota
    #    string parked over evidence that no longer holds it (#119070).  The
    #    stamp still gates the match (``_blocker_evidence`` returns None while
    #    it is NULL) because NULLing it is the operator's "retry"; without the
    #    gate, a cleared task would re-park on the same run's error with no CLI
    #    escape left.  A plain crash is different: its
    #    persisted error includes the worker's last captured output, which is
    #    context rather than a diagnosis and may contain benign commands such
    #    as ``claude auth status`` (#117097).
    err = _blocker_evidence(row["last_failure_error"], latest_run)
    latest_outcome = latest_run["outcome"] if latest_run is not None else None
    if err and latest_outcome != "crashed" and not infrastructure and _RESPAWN_BLOCKER_RE.search(err):
        return "blocker_auth"

    # Review-lane spawns stop here: a recent completed run and a fresh PR URL
    # are the canonical *inputs* to a review handoff, not duplicate-work signals.
    if lane == "review":
        return None

    # 3. Completed run within guard window. Exception: an explicit re-queue
    #    AFTER that success (done→ready drag, re-promotion, unblock, reclaim) is
    #    a deliberate "run it again" — otherwise a manual done→ready would sit
    #    silently held until the window elapses.
    success = max((t for t, _ in _rows_since(
        conn, "task_runs", task_id, now - _RESPAWN_GUARD_SUCCESS_WINDOW, "AND outcome = 'completed'")), default=None)
    if success is not None and not any(_rows_since(
            conn, "task_events", task_id, success, "AND kind IN ('status', 'promoted', 'unblocked', 'reclaimed')")):
        return "recent_success"

    # 4. GitHub PR URL in a recent comment — prior worker already opened a PR.
    #    Exception: a handoff AFTER the newest PR comment (operator reassign,
    #    reviewer changes_requested, review reopen) names the profile that must
    #    now work on THAT PR — a closer or the implementer finishing it, not a
    #    duplicate implementation (#111910). A crash/reclaim is not a handoff,
    #    so the worker that opened the PR is still not re-spawned against it.
    pr_times = [t for t, c in _rows_since(conn, "task_comments", task_id, now - _RESPAWN_GUARD_PR_WINDOW,
                                          cols=", body", unreadable=now)  # duplicate-PR risk: fail closed
                if _RESPAWN_GUARD_PR_URL_RE.search(_kb._lossy_text(c["body"]) or "")]
    if pr_times:
        # Strictly after: a same-second tie stays guarded (fail closed).
        if any(_is_handoff_event(e["kind"], e["payload"]) for _, e in _rows_since(
                conn, "task_events", task_id, max(pr_times),
                "AND kind IN ('assigned', 'changes_requested', 'review_reopened')", cols=", kind, payload", strict=True)):
            return None
        return "active_pr"

    return None


_GUARD_TIME_COLS = {"task_runs": "ended_at", "task_events": "created_at", "task_comments": "created_at"}


def rate_limit_hold_until(conn: sqlite3.Connection, task_id: str,
                          run: Optional[sqlite3.Row] = None) -> Optional[int]:
    """Epoch second until which a ``rate_limited`` run holds its card, else None.

    Only a usable ``retry_until`` in the run's metadata counts (a number after the run ended);
    None keeps the fixed rate-limit cooldown. The hold lasts at
    least the fixed cooldown and at most ``DEFAULT_RATE_LIMIT_RETRY_CAP_SECONDS`` after the run ended."""
    if run is None:
        run = conn.execute(
            "SELECT id, profile, outcome, ended_at, metadata, error FROM task_runs "
            "WHERE task_id = ? AND ended_at IS NOT NULL "
            "ORDER BY ended_at DESC, id DESC LIMIT 1",
            (task_id,),
        ).fetchone()
    if run is None or run["outcome"] != "rate_limited":
        return None
    ended_at = _kb._to_epoch(run["ended_at"])
    until = _kb._json_dict(run["metadata"]).get("retry_until")
    if ended_at is None or isinstance(until, bool) or not isinstance(until, (int, float)):
        return None
    if not math.isfinite(until) or until <= ended_at:
        return None
    # Never shorter than the fixed cooldown: it also spaces the tries the consecutive limit counts.
    return int(max(ended_at + _kb._resolve_rate_limit_cooldown_seconds(),
                   min(until, ended_at + DEFAULT_RATE_LIMIT_RETRY_CAP_SECONDS)))


def _unblocked_since(conn: sqlite3.Connection, task_id: str, ended_at: Any) -> bool:
    """True when an operator unblocked the card after its last run ended."""
    since = _kb._to_epoch(ended_at)
    if since is None:
        return False
    return conn.execute(
        "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'unblocked' AND created_at > ? LIMIT 1",
        (task_id, since),
    ).fetchone() is not None


def record_respawn_guard_event(conn: sqlite3.Connection, task_id: str, reason: str) -> bool:
    """Append the ``respawn_guarded`` event for a held card; False when the same hold is already
    the newest such event (one event per distinct hold, not one per dispatcher tick).

    A provider-timed rate-limit hold carries its ``until`` (epoch and ISO-8601)."""
    payload: dict[str, Any] = {"reason": reason}
    if reason == "rate_limit_cooldown":
        until = rate_limit_hold_until(conn, task_id)
        if until is not None:
            payload["until"] = until
            payload["until_iso"] = datetime.fromtimestamp(until, tz=UTC).isoformat()
    last = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'respawn_guarded' "
        "ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if reason == "rate_limit_cooldown" and last is not None and _kb._json_dict(last["payload"]) == payload:
        return False
    _kb._append_event(conn, task_id, "respawn_guarded", payload)
    return True


# Failing outcomes whose ``_record_task_failure`` path stamps ``last_failure_error`` together
# with closing the run: when such a run carries no text of its own, the stamp stands in for it.
_STAMPING_OUTCOMES = frozenset({"spawn_failed", "timed_out", "gave_up"})


def _blocker_evidence(stamp: Any, latest_run: Optional[sqlite3.Row]) -> Optional[str]:
    """Text that may still claim a quota/auth blocker, or None.

    None while the stamp is cleared (the operator's retry latch). Otherwise the latest ended run's
    own ``error``; the stamp stands in when there is no ended run at all (boards migrated from
    ``last_spawn_error``) or the latest run is a stamping failure that recorded no text."""
    if stamp is None:
        return None
    if latest_run is None:
        return _kb._lossy_text(stamp)
    if latest_run["error"] is not None:
        return _kb._lossy_text(latest_run["error"])
    return _kb._lossy_text(stamp) if latest_run["outcome"] in _STAMPING_OUTCOMES else None


def _lane_changed_since(conn: sqlite3.Connection, task_id: str, run: sqlite3.Row, task: sqlite3.Row) -> bool:
    """True when ``task`` would now run on another profile, model or provider than ``run`` did.

    The quota wall belongs to the lane that hit it, so an operator's move to another lane need not
    wait for it. Compared against the override in force when ``run`` was claimed: one set while the
    run was live only applies to the next dispatch. Unknown history stays guarded (fail closed)."""
    if run["profile"] and task["assignee"] and run["profile"] != task["assignee"]:
        return True
    event = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? AND kind IN ('created', 'model_override_set') "
        "AND id < (SELECT MIN(id) FROM task_events WHERE task_id = ? AND run_id = ? AND kind = 'claimed') "
        "ORDER BY id DESC LIMIT 1", (task_id, task_id, run["id"]),
    ).fetchone()
    data = _kb._json_or(event["payload"], {}) if event is not None else None
    keys = ("model_override", "provider_override") if event is not None and event["kind"] == "created" else (
        "model", "provider")
    if not isinstance(data, dict) or not all(k in data for k in keys):
        return False
    return tuple(data[k] or None for k in keys) != (
        task["model_override"] or None, task["provider_override"] or None)


def _rows_since(conn: sqlite3.Connection, table: str, task_id: str, since: int, where: str = "", *,
                cols: str = "", strict: bool = False, unreadable: Optional[int] = None) -> Iterator[tuple[int, Any]]:
    """``(epoch, row)`` for ``task_id``'s ``table`` rows timed at/after ``since`` (after, if ``strict``).
    SQLite sorts TEXT above every INTEGER, so the indexed range also returns every text stamp (written
    outside the mutators, #97455); those are decided on their parsed epoch. An unreadable time is
    dropped (never guards or lifts) unless the caller substitutes ``unreadable``."""
    col = _GUARD_TIME_COLS[table]
    sql = f"SELECT {col}{cols} FROM {table} WHERE task_id = ? {where} AND {col} {'>' if strict else '>='} ?"
    for row in conn.execute(sql, (task_id, since)):
        t = _kb._to_epoch(row[0])
        t = unreadable if t is None else t
        if t is not None and (t > since if strict else t >= since):
            yield t, row


def _is_handoff_event(kind: str, payload: Optional[str]) -> bool:
    """Only an ``assigned`` event that moves the card to a DIFFERENT profile is
    a handoff. A no-op re-assign (dev→dev via CLI/dashboard/``reassign
    --reclaim``), an unassign, or the dispatcher's own
    ``kanban.default_assignee`` write would otherwise lift ``active_pr`` for
    the very implementer that opened the PR. Events without ``from`` (written
    before it was recorded) are not trusted as handoffs — fail closed."""
    if kind != "assigned":
        return True
    data = _kb._json_or(payload, {})
    if not isinstance(data, dict) or data.get("source") == "kanban.default_assignee":
        return False
    to = data.get("assignee")
    return bool(to) and "from" in data and data["from"] != to


from hermes_cli import kanban_db as _kb
