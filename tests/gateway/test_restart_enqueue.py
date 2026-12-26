"""The planned-restart RestartSec skip: a conditional restart job queued from inside the unit.

Regression for the rejected restartgap design (review t_aa5dbcd4): a detached helper that read
unit state after the old process exited and then ran ``reset-failed`` + ``start`` resurrected a
unit an operator had just stopped with a direct ``systemctl stop``. The shipped shape queues
``systemctl restart --job-mode=fail`` on the unit from inside the exiting gateway instead, so
the manager itself decides: a pending stop refuses the request, a later stop cancels it, and a
completed stop can never be raced because the requester is the process the stop just ended.

``FakeManager`` below models one unit's job queue using ONLY the semantics verified against
real systemd 259 with throwaway user units (kanban t_53915e83 probe harness, experiments
E0/E2/E3/E3b-E3e/E10 — see RESULT-restartgap2.md). The race tests drive the production argv
through it, so dropping ``--job-mode=fail`` from the implementation turns them red.
"""

import os
import subprocess
from unittest.mock import AsyncMock, patch

import pytest

from gateway import restart_enqueue
from gateway.restart import GATEWAY_SERVICE_RESTART_EXIT_CODE
from gateway.restart_enqueue import queue_planned_service_restart, systemd_unit_of_self
from tests.gateway.restart_test_helpers import make_restart_runner

USER_CGROUP = (
    "0::/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-gateway.service"
)
SYSTEM_CGROUP_V2 = "0::/system.slice/hermes-gateway.service"
SYSTEM_CGROUP_V1 = (
    "12:pids:/system.slice/hermes-gateway.service\n"
    "1:name=systemd:/system.slice/hermes-gateway.service"
)
SCOPE_CGROUP = "0::/user.slice/user-1000.slice/user@1000.service/app.slice/hermes-worker.scope"
BARE_SERVICE_CGROUP = "0::/hermes-gateway.service"  # .service leaf outside a known slice

SUPERVISED = {"INVOCATION_ID": "abc123", "SYSTEMD_EXEC_PID": str(os.getpid())}


def test_skips_for_a_child_of_the_units_main_process():
    def never(*_args, **_kwargs):
        raise AssertionError("a nested gateway must not restart the service hosting it")

    env = {**SUPERVISED, "SYSTEMD_EXEC_PID": str(os.getpid() + 1)}
    assert queue_planned_service_restart(cgroup_text=USER_CGROUP, environ=env, run=never) is False


class _FakeProc:
    def __init__(self, returncode=0, stderr=""):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = ""


class FakeManager:
    """One unit's systemd job queue, modelling ONLY the semantics the design relies on.

    * E3d — a ``restart`` with ``--job-mode=fail`` is REFUSED while any job is queued;
    * E3b — an UNCONDITIONAL ``restart`` replaces the pending stop job: the operator's stop
      is canceled ("Job ... canceled") and never completes;
    * E3c — a stop job cancels a pending restart job;
    * E2/E3e — a restart job with nothing pending relaunches the unit when the process exits;
    * E0/E3/E10c — a manual stop that completes suppresses restart-on-exit, whatever the code.
    """

    def __init__(self):
        self.calls: list[list[str]] = []
        self._pending: list[str] = []
        self.unit = "off"
        self.starts = 0

    def systemctl(self, argv, **_kwargs):
        self.calls.append(list(argv))
        tokens = [t for t in argv[1:] if t != "--user"]
        verb = next(t for t in tokens if not t.startswith("--"))
        conditional = any(t == "--job-mode=fail" for t in tokens)
        if verb == "restart":
            if self._pending and conditional:
                return _FakeProc(1, "Job for the unit already queued.")
            if not conditional and "stop" in self._pending:
                # E3b: the unconditional request cancels the operator's pending stop.
                self._pending.remove("stop")
            self._pending.append("restart")
            return _FakeProc(0)
        if verb == "stop":
            if "restart" in self._pending:
                self._pending.remove("restart")  # E3c: the stop cancels the pending restart
            self._pending.append("stop")
            return _FakeProc(0)
        raise AssertionError(f"unexpected verb {verb}")

    def operator_stop_pending(self):
        """An operator's ``systemctl stop`` is issued: its job is queued and its SIGTERM
        delivered, but the process has not exited yet."""
        if "restart" in self._pending:
            self._pending.remove("restart")  # E3c: the stop cancels the pending restart
        self._pending.append("stop")

    def gateway_exits_75(self):
        if "stop" in self._pending:
            # The stop job completes with the exit; a manual stop suppresses the relaunch.
            self._pending.remove("stop")
            self.unit = "off"
        elif "restart" in self._pending:
            self._pending.remove("restart")
            self.unit = "on"
            self.starts += 1
        else:
            self.unit = "off"  # no job: the RestartSec backoff would relaunch later


@pytest.fixture
def sigterm_recorder(monkeypatch):
    """Record (and never perform) the final-window SIGTERM disposition change, so these
    tests cannot alter the pytest process's own signal handling."""
    calls: list[tuple] = []

    class _Sig:
        SIGTERM = "SIGTERM"
        SIG_IGN = "SIG_IGN"

        @staticmethod
        def signal(sig, disposition):
            calls.append((sig, disposition))

    monkeypatch.setattr(restart_enqueue, "signal", _Sig)
    return calls


# ---------------------------------------------------------------------------
# Unit detection
# ---------------------------------------------------------------------------

def test_detects_user_scope_service_unit():
    assert systemd_unit_of_self(USER_CGROUP) == ("hermes-gateway.service", True)


def test_detects_system_scope_service_unit_v1_and_v2():
    assert systemd_unit_of_self(SYSTEM_CGROUP_V2) == ("hermes-gateway.service", False)
    assert systemd_unit_of_self(SYSTEM_CGROUP_V1) == ("hermes-gateway.service", False)


@pytest.mark.parametrize("cgroup_text", [SCOPE_CGROUP, "0::/", BARE_SERVICE_CGROUP, ""])
def test_refuses_anything_that_is_not_a_known_slice_service(cgroup_text):
    # A scope, a cgroup-namespace root, or a .service leaf outside user.slice/system.slice is
    # not a placement this code recognises: fail safe, never restart anything.
    assert systemd_unit_of_self(cgroup_text) is None


# ---------------------------------------------------------------------------
# Gates: never talk to a manager outside a real systemd-supervised gateway
# ---------------------------------------------------------------------------

def test_skips_without_systemd_supervision():
    def never(*_args, **_kwargs):
        raise AssertionError("must not run systemctl without INVOCATION_ID")

    assert queue_planned_service_restart(cgroup_text=USER_CGROUP, environ={}, run=never) is False


def test_skips_under_pytest_even_inside_a_unit():
    def never(*_args, **_kwargs):
        raise AssertionError("a test session must never touch live services")

    env = {**SUPERVISED, "PYTEST_CURRENT_TEST": "test_restart_enqueue.py::x (call)"}
    assert queue_planned_service_restart(cgroup_text=USER_CGROUP, environ=env, run=never) is False


def test_skips_when_not_inside_a_service_unit():
    def never(*_args, **_kwargs):
        raise AssertionError("must not run systemctl without a known unit")

    assert queue_planned_service_restart(cgroup_text=SCOPE_CGROUP, environ=SUPERVISED, run=never) is False


# ---------------------------------------------------------------------------
# The request itself: shape, ordering, bounded wait, best-effort
# ---------------------------------------------------------------------------

def test_user_scope_request_is_conditional_and_precedes_nothing_else(sigterm_recorder):
    seen: list[tuple] = []

    def run(argv, **kwargs):
        seen.append(("run", list(argv), kwargs))
        return _FakeProc(0)

    ok = queue_planned_service_restart(cgroup_text=USER_CGROUP, environ=SUPERVISED, run=run)
    assert ok is True
    assert seen == [(
        "run",
        ["systemctl", "--user", "--no-block", "--job-mode=fail", "restart", "hermes-gateway.service"],
        {"capture_output": True, "text": True, "timeout": restart_enqueue._ENQUEUE_TIMEOUT_S},
    )]
    # SIGTERM is ignored for the final window BEFORE the job is queued: the job's stop phase
    # TERMs the exiting process the moment it lands (E10a).
    assert sigterm_recorder == [("SIGTERM", "SIG_IGN")]


def test_system_scope_request_omits_user_flag(sigterm_recorder):
    seen: list[list[str]] = []

    def run(argv, **_kwargs):
        seen.append(list(argv))
        return _FakeProc(0)

    assert queue_planned_service_restart(cgroup_text=SYSTEM_CGROUP_V2, environ=SUPERVISED, run=run) is True
    assert seen == [["systemctl", "--no-block", "--job-mode=fail", "restart", "hermes-gateway.service"]]


def test_manager_refusal_is_best_effort(sigterm_recorder):
    assert queue_planned_service_restart(
        cgroup_text=USER_CGROUP, environ=SUPERVISED, run=lambda *_a, **_k: _FakeProc(1, "queued"),
    ) is False


@pytest.mark.parametrize("exc", [OSError("no bus"), subprocess.TimeoutExpired("systemctl", 5.0)])
def test_spawn_and_bus_failures_never_raise(sigterm_recorder, exc):
    def run(*_args, **_kwargs):
        raise exc

    assert queue_planned_service_restart(cgroup_text=USER_CGROUP, environ=SUPERVISED, run=run) is False


# ---------------------------------------------------------------------------
# Deterministic race regressions (the orderings review t_aa5dbcd4 rejected)
# ---------------------------------------------------------------------------

def test_stop_pending_when_queued_is_refused_and_the_unit_stays_off(sigterm_recorder):
    # The reviewer's shape: a stop is in flight around the restart decision. The manager
    # refuses the conditional request (E3d) and the stop keeps the unit off (E0/E3).
    manager = FakeManager()
    manager.operator_stop_pending()
    ok = queue_planned_service_restart(
        cgroup_text=USER_CGROUP, environ=SUPERVISED, run=manager.systemctl,
    )
    assert ok is False
    manager.gateway_exits_75()
    assert manager.unit == "off"
    assert manager.starts == 0


def test_stop_after_a_successful_enqueue_cancels_the_restart(sigterm_recorder):
    # E3c: the job was queued, then the operator stopped — the stop cancels the pending
    # restart, and the exit-75 under the manual stop relaunches nothing.
    manager = FakeManager()
    assert queue_planned_service_restart(
        cgroup_text=USER_CGROUP, environ=SUPERVISED, run=manager.systemctl,
    ) is True
    manager.operator_stop_pending()
    manager.gateway_exits_75()
    assert manager.unit == "off"
    assert manager.starts == 0


def test_clean_planned_restart_relaunches_exactly_once(sigterm_recorder):
    # E2/E3e: nothing pending — the job relaunches the unit, one replacement, no double start.
    manager = FakeManager()
    assert queue_planned_service_restart(
        cgroup_text=USER_CGROUP, environ=SUPERVISED, run=manager.systemctl,
    ) is True
    manager.gateway_exits_75()
    assert manager.unit == "on"
    assert manager.starts == 1


def test_unconditional_restart_would_undo_a_completed_stop(sigterm_recorder):
    # Why --job-mode=fail is load-bearing: the SAME manager without the conditional flag
    # accepts the restart over the pending stop and resurrects the unit (E3b) — the shape
    # that got restartgap.bundle rejected. The production request must stay conditional.
    manager = FakeManager()
    manager.operator_stop_pending()
    manager.systemctl(["systemctl", "--user", "--no-block", "restart", "hermes-gateway.service"])
    manager.gateway_exits_75()
    assert manager.unit == "on"  # the unconditional request won over the stop: the flaw
    assert manager.starts == 1


# ---------------------------------------------------------------------------
# Wiring: the planned service-restart exit path is the only caller
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_planned_service_exit_queues_the_conditional_restart_job(monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(
        restart_enqueue, "queue_planned_service_restart",
        lambda: calls.append(True) or True,
    )
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()
    runner._restart_requested = True
    runner._restart_via_service = True

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert runner._exit_code == GATEWAY_SERVICE_RESTART_EXIT_CODE
    assert calls == [True]


@pytest.mark.asyncio
async def test_plain_stop_never_queues_a_restart_job(monkeypatch):
    calls: list[bool] = []
    monkeypatch.setattr(
        restart_enqueue, "queue_planned_service_restart", lambda: calls.append(True),
    )
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert calls == []
    assert runner._exit_code is None


@pytest.mark.asyncio
async def test_detached_restart_never_queues_a_restart_job(monkeypatch):
    # The detached-helper plan owns its own relaunch; the systemd job queue is not involved.
    calls: list[bool] = []
    monkeypatch.setattr(
        restart_enqueue, "queue_planned_service_restart", lambda: calls.append(True),
    )
    runner, adapter = make_restart_runner()
    adapter.disconnect = AsyncMock()
    runner._restart_requested = True
    runner._restart_detached = True
    runner._restart_via_service = False

    with patch("gateway.status.remove_pid_file"), patch("gateway.status.publish_runtime_status"):
        await runner.stop()

    assert calls == []