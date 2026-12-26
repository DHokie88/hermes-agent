"""Queue the unit's relaunch from inside the unit, as a job the manager can still refuse.

A planned gateway restart (SIGUSR1 drain -> exit ``GATEWAY_SERVICE_RESTART_EXIT_CODE``) hands
relaunch ownership to systemd, which waits out the unit's ``RestartSec`` backoff — dead time with
every bot offline. The rejected restartgap design (review t_aa5dbcd4) skipped that wait with a
DETACHED helper that read the unit state after the old process exited and then ran
``reset-failed`` + ``start``: any ``systemctl stop`` completing between that state snapshot and
the start was silently undone, resurrecting a unit the operator had just stopped. A lock honored
only by Hermes commands cannot serialize a direct ``systemctl stop``, and no userspace
"inspect state, then start" sequence can: ``systemctl start`` on a dead unit is unconditional.

:func:`queue_planned_service_restart` removes the post-exit actor entirely. The gateway queues
``systemctl restart`` on its OWN unit before the final teardown (status flush, adapter and
background cleanup; about 0.2 s on a warm idle gateway, about 6.5 s when the restart lands
during start-up warm-up) that ends in exit 75, and
``--job-mode=fail`` makes the request conditional INSIDE the manager:

* a stop job still PENDING when the request lands makes the manager refuse it (experiment E3d:
  refused, unit inactive/dead, one instance) — the manual stop then suppresses the exit-75
  relaunch like any manual stop (E0/E3);
* a stop issued after a successful enqueue cancels the pending restart job (E3c: unit
  inactive/dead, one instance), or stops the replacement once it runs;
* a COMPLETED stop can never be raced from here: the requester is the exiting gateway itself,
  and a completed stop job means that process already exited — an exited process enqueues
  nothing. There is no state snapshot and no post-exit action to interleave with.

With nothing pending the job relaunches the unit at once instead of after ``RestartSec``
(E2/E3e/E10b: 0.03-0.04s vs a 5.1-5.2s baseline, exactly two instances — a replacement the
manager already started is never started a second time, and the pending auto-restart timer
no-ops on the active unit).

The restart job's stop phase TERMs the exiting process (E10a), so the final window sets SIGTERM
to ``SIG_IGN`` first: without that, every healthy planned restart would trip the shutdown
handler's forensics (WARNING context line + diagnostic subprocess). SIGTERM stays ignored until the
post-teardown backstop re-arms it. A stop landing meanwhile still wins by waiting for the exit
(E10b/E10c), bounded by ``TimeoutStopSec`` and the shutdown watchdog, as before.

Crash backoff, the exit-78 park and ``StartLimitIntervalSec=0`` are untouched: the queueing
happens only on the planned-restart exit path, never on a crash exit (E4 keeps its full
``RestartSec`` wait) and never on the 78 path (E5 parks). Every failure mode — no systemd,
missing unit, refusal, bus error, timeout — returns False and leaves the ``RestartSec`` wait,
the behaviour before this call existed.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

logger = logging.getLogger("gateway.run")

# Bound on the enqueue call in the final shutdown phase: the D-Bus request is normally <100ms,
# and the bound only matters when the manager is unreachable — a timeout falls back to the
# RestartSec wait like any other failure.
_ENQUEUE_TIMEOUT_S = 5.0


def systemd_unit_of_self(cgroup_text: str | None = None) -> tuple[str, bool] | None:
    """``(unit_name, is_user_scope)`` for the systemd SERVICE unit whose cgroup holds this
    process, or None when the process does not run inside one.

    The leaf of the cgroup path is the unit: a foreground, s6, launchd, Docker or
    cgroup-namespace placement ends in something else (``.scope``, ``/``, a container id) and is
    never restarted from here. The scope comes from the slice the unit lives in — ``user.slice``
    (or a ``user@`` manager) takes ``systemctl --user``, ``system.slice`` the system manager; a
    ``.service`` leaf anywhere else is not a placement this code recognises and is refused
    (fail-safe: the RestartSec wait stands).
    """
    if sys.platform != "linux":
        return None
    if cgroup_text is None:
        try:
            cgroup_text = Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
    system_match: tuple[str, bool] | None = None
    for line in cgroup_text.splitlines():
        # cgroup v2 "0::/path" or v1 "hierarchy:controllers:/path"
        parts = line.split(":", 2)
        if len(parts) != 3:
            continue
        path = parts[2].strip()
        leaf = path.rsplit("/", 1)[-1]
        if not leaf.endswith(".service"):
            continue
        if "/user.slice/" in path or "/user@" in path:
            return leaf, True
        if "/system.slice/" in path and system_match is None:
            system_match = (leaf, False)
    return system_match


def queue_planned_service_restart(
    *,
    cgroup_text: str | None = None,
    environ: Mapping[str, str] | None = None,
    run=subprocess.run,
) -> bool:
    """Queue a conditional restart job on this process's own systemd unit; True when queued.

    The planned service-restart exit path calls this before the final teardown (see the module
    docstring for why the request is what it is). Never raises: any refusal, failure or
    non-systemd context returns False, and the restart keeps its ``RestartSec`` wait.
    """
    env = os.environ if environ is None else environ
    # systemd stamps INVOCATION_ID on every service it spawns; without it (foreground, s6,
    # launchd, Docker, tests) there is no unit job queue to talk to.
    if sys.platform != "linux" or not env.get("INVOCATION_ID"):
        return False
    # A test session must never touch live services, even when it runs inside a systemd unit
    # (the same marker _stop_impl uses to skip the shutdown watchdog under pytest).
    if env.get("PYTEST_CURRENT_TEST"):
        return False
    # Children of a unit inherit INVOCATION_ID and its cgroup: only the process systemd itself
    # started (SYSTEMD_EXEC_PID) may restart the unit, or a gateway nested in another service
    # would restart that service.
    if env.get("SYSTEMD_EXEC_PID") != str(os.getpid()):
        return False
    unit = systemd_unit_of_self(cgroup_text)
    if unit is None:
        return False
    name, user_scope = unit
    # The restart job's stop phase TERMs us the moment it is queued (E10a). Ignore it until the
    # post-teardown backstop re-arms it: a stop landing meanwhile still wins by waiting for the
    # exit (E10b/E10c), bounded by TimeoutStopSec and the shutdown watchdog. Best-effort — a
    # disposition we cannot set only costs the forensics noise it was meant to suppress.
    try:
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
    except (OSError, ValueError):
        logger.debug("planned restart: could not ignore SIGTERM for the final window", exc_info=True)
    argv = ["systemctl"] + (["--user"] if user_scope else []) + [
        "--no-block", "--job-mode=fail", "restart", name,
    ]
    try:
        proc = run(argv, capture_output=True, text=True, timeout=_ENQUEUE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        logger.info(
            "planned restart: could not queue the restart job on %s; the RestartSec wait applies",
            name, exc_info=True,
        )
        return False
    if proc.returncode != 0:
        # The expected shape when an operator's stop (or any other job) is already queued: the
        # manager refuses, the stop wins, and the exit-75 relaunch is suppressed under it.
        logger.info(
            "planned restart: restart job refused by the manager (rc=%d: %s); the RestartSec "
            "wait applies",
            proc.returncode, (proc.stderr or "").strip()[:200],
        )
        return False
    logger.info(
        "planned restart: queued conditional restart job on %s — the relaunch skips the "
        "RestartSec wait", name,
    )
    return True