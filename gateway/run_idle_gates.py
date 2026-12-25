"""Idle gates for the gateway's per-profile pollers (heartbeat restore, handoff watcher, loop wakeup).

Entering ``_profile_runtime_scope`` costs a config.yaml load, a ``.env`` parse, secret hydration and a
terminal-policy build; on a multiplex gateway the pollers paid that per profile per tick with nothing
to do. Each gate answers "does this profile's store hold work?" from the goals-cached store handle with
ONLY the HERMES_HOME contextvar installed. Every gate fails OPEN: an unavailable store, a failing
read or a corrupt row is "cannot prove emptiness", never "idle".

Each answer depends on the store's rows alone, so an "idle" one holds until the store's files move: the
next probe is then two stats instead of a read. The pollers keep their cadence, so work written by any
process is still found on the next tick. A busy or unknown answer is never remembered.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar

from tui_gateway.profile_roster_cache import store_signature

logger = logging.getLogger("gateway.run")

_T = TypeVar("_T")

# An idle answer is read afresh at least this often, whatever the file times say: they can miss a commit whose
# WAL frames were written before the stat and published after the read (an fsync or a suspend in between).
# Below the 60 s a CLI waits for its /handoff to be claimed.
IDLE_RECHECK_S = 30.0

# (gate, profile home) -> (store signature, monotonic time) of its last idle answer.
_idle_seen: dict[tuple[str, str], tuple[tuple, float]] = {}


def _idle_until_moved(gate: str, profile_home: Path, read: Callable[[], _T], idle: _T) -> _T:
    """``read()``'s answer, or *idle* without reading while the store has not moved since it last said so."""
    key = (gate, str(profile_home))
    # Taken before the read: a commit landing during it moves the next signature. None (no store yet, or
    # files too fresh to trust) always reads.
    signature = store_signature(profile_home)
    now = time.monotonic()
    seen = _idle_seen.get(key)
    if signature is not None and seen is not None and seen[0] == signature and now - seen[1] < IDLE_RECHECK_S:
        return idle
    answer = read()
    if signature is not None and answer == idle:
        _idle_seen[key] = (signature, now)
    else:
        _idle_seen.pop(key, None)
    return answer


def _profile_session_db_probe(profile_home: Path) -> Optional[Any]:
    """The goals-cached store handle for *profile_home*; None when unavailable."""
    from hermes_cli.goals.manager import _get_session_db
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override

    token = set_hermes_home_override(str(profile_home))
    try:
        return _get_session_db()
    except Exception:
        logger.debug("session-db probe failed for %s", profile_home, exc_info=True)
        return None
    finally:
        reset_hermes_home_override(token)


def _gate(gate: str, profile_home: Path, store_has_work: Callable[[Any], bool]) -> bool:
    def read() -> bool:
        db = _profile_session_db_probe(profile_home)
        if db is None:
            return True
        try:
            return store_has_work(db)
        except Exception:
            logger.debug("idle probe failed for %s; keeping the full sweep", profile_home, exc_info=True)
            return True

    return _idle_until_moved(gate, profile_home, read, False)


def profile_has_active_heartbeat(profile_home: Path) -> bool:
    from hermes_cli.heartbeat import store_has_active_heartbeat

    return _gate("has_heartbeat", profile_home, store_has_active_heartbeat)


def profile_active_heartbeat_ids(profile_home: Path) -> Optional[set[str]]:
    """Active heartbeat session IDs in *profile_home*; None when the store cannot prove them (fail open)."""
    from hermes_cli.heartbeat import store_active_heartbeat_ids

    def read() -> Optional[set[str]]:
        db = _profile_session_db_probe(profile_home)
        if db is None:
            return None
        try:
            return store_active_heartbeat_ids(db)
        except Exception:
            logger.debug("heartbeat id probe failed for %s; keeping the full sweep", profile_home, exc_info=True)
            return None

    return _idle_until_moved("heartbeat_ids", profile_home, read, set())


def profile_has_active_loop(profile_home: Path) -> bool:
    from hermes_cli.loops import store_has_active_loop

    return _gate("loop", profile_home, store_has_active_loop)


def profile_has_pending_handoff(profile_home: Path) -> bool:
    return _gate("handoff", profile_home, lambda store: store.coordination.has_pending_handoffs())


async def off_loop_gate(runner: object, probe: Callable[[], bool]) -> bool:
    """Run a sync gate through the runner's executor hop. Runners without one (bare test stand-ins
    for the handoff watcher) keep the historical always-enter behaviour."""
    offload = getattr(runner, "_run_in_executor_with_context", None)
    if not callable(offload):
        return True
    return bool(await offload(probe))
