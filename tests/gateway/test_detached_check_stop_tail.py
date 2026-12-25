"""A detached-worker hold check that wakes after the gateway stop has begun must read nothing.

The stop clears ``runner._draining`` again at the very end (run_shutdown._stop_persist_exit_state),
while the process still lives for seconds. A check that was asleep when the stop began used to see
"not stopping" on wake and read state.db after the store was closed (the late reopen warning, #94736).
"""
import time
from types import SimpleNamespace

import pytest

from gateway import session_detached_workers as detached
from persistence.workers.executions import DetachedHoldVerdict


def _authority(recheck):
    return SimpleNamespace(
        retiring=False,
        runner=SimpleNamespace(_draining=False),
        epoch=2,
        persistence=SimpleNamespace(worker_executions=SimpleNamespace(recheck_detached_hold=recheck)),
        detached_hold_slots={},
        _detached_hold_checks={},
        detached_resume_slots={},
    )


@pytest.mark.asyncio
async def test_a_hold_check_waking_after_the_stop_teardown_reads_nothing(monkeypatch):
    reads = []

    def recheck(**_):
        reads.append(1)
        return DetachedHoldVerdict(status='missing')

    authority = _authority(recheck)
    now = time.time()
    # First due time is first_detected_at + 0 = now + 5 s, so the check sleeps before it reads.
    hold = {'execution_id': 'admission-worker:a', 'admission_id': 'a', 'target_session_id': 'held-session',
            'pid': 4242, 'first_detected_at': now + 5, 'check_deadline_at': now + 30}

    async def the_stop_runs_during_the_sleep(_seconds):
        authority.runner._draining = True      # the stop begins (_stop_begin_teardown)
        authority.runner._stop_guard_entered = True  # set by disarm_after_teardown on a full stop
        authority.runner._draining = False     # cleared again at the end (_stop_persist_exit_state)

    monkeypatch.setattr(detached.asyncio, 'sleep', the_stop_runs_during_the_sleep)
    await detached._run_unverified_check_loop(authority, hold)
    assert reads == [], 'a check that woke after the stop began must not read the store'
