"""A graceful restart does not wait for a managed worker it can hand to the next gateway."""

import asyncio
import threading
from types import SimpleNamespace

import pytest

from gateway import session_runtime_workers
from gateway.restart_when_idle import cancel_update_pause, request_service_restart
from gateway.run_runtime import stop_managed_turns
from gateway.session_managed_worker import ManagedWorker, _pump
from tests.gateway.restart_test_helpers import make_restart_runner

_PID = 4242


@pytest.fixture
def scoped(monkeypatch):
    """The test's workers have no real ``hermes-worker-mw`` scope to be read."""
    monkeypatch.setattr(session_runtime_workers, '_in_worker_scope', lambda pid: True)


def _card(*, detachable=True, mid_turn=True):
    """A runner with a restart requested and one live card worker."""
    worker = ManagedWorker(SimpleNamespace(pid=_PID, stdin=SimpleNamespace(close=lambda: None)))
    worker.worker, worker.detachable, worker.mid_turn = (_PID, 'birth'), detachable, mid_turn
    live = SimpleNamespace(route='card', task=None, controls=SimpleNamespace(remote_responders={}),
                           event_stream=SimpleNamespace(execution={'execution_generation': 1}))
    runner, _ = make_restart_runner()
    runner.session_authority = SimpleNamespace(sessions={'s': live}, _managed_workers={'s': worker})
    runner._restart_requested, runner._restart_drain_timeout = True, 30.0
    return runner, worker, live


def _waited_for(runner):
    return runner._awaitable_work_count(), [unit['kind'] for unit in runner._describe_active_work()]


@pytest.mark.asyncio
async def test_restart_neither_waits_nor_drains_for_a_detachable_worker(scoped):
    runner, worker, _ = _card()

    assert _waited_for(runner) == (0, [])
    assert await asyncio.wait_for(runner._await_active_work_before_restart(), 2)
    _, timed_out = await asyncio.wait_for(runner._drain_active_agents(30.0), 2)
    assert not timed_out
    assert runner._active_work_count() == 1  # still live work to every other reader
    assert stop_managed_turns(runner, 'restart') == 1
    assert worker.handed_off and not worker.stop.is_set()


def _forced(runner, worker, live):
    runner._restart_force_event = asyncio.Event()
    runner._restart_force_event.set()


# What each case changes on an otherwise leavable worker, beyond the builder's arguments.
_SPOIL = {
    'open prompt': lambda runner, worker, live: live.controls.remote_responders.update(p=worker),
    'stopping': lambda runner, worker, live: worker.stop.set(),
    'no restart pending': lambda runner, worker, live: setattr(runner, '_restart_requested', False),
    'forced restart': _forced,
    'update pause': lambda runner, worker, live: setattr(runner, '_restart_holds_workers', True),
}


@pytest.mark.parametrize('why', [
    'not detachable', 'not yet ready', 'open prompt', 'stopping', 'no scope of its own',
    'no restart pending', 'forced restart', 'update pause'])
def test_restart_still_waits_for_a_worker_it_cannot_leave(why, monkeypatch):
    monkeypatch.setattr(session_runtime_workers, '_in_worker_scope', lambda pid: why != 'no scope of its own')
    runner, worker, live = _card(detachable=why != 'not detachable', mid_turn=why != 'not yet ready')
    _SPOIL.get(why, lambda *_: None)(runner, worker, live)

    assert _waited_for(runner) == (1, ['managed'])
    assert sum(runner._drain_work_counts()) == 1


def test_restart_waits_for_a_turn_whose_worker_is_still_being_spawned(scoped):
    runner, _, live = _card()
    runner.session_authority._managed_workers = {}
    live.task = SimpleNamespace(done=lambda: False)

    assert _waited_for(runner) == (1, ['session'])


@pytest.mark.asyncio
async def test_update_pause_holds_for_workers_until_it_is_cancelled(scoped):
    runner, _, _ = _card()
    runner._restart_requested = False

    assert request_service_restart(runner)
    assert _waited_for(runner)[0] == 1
    assert cancel_update_pause(runner)['cancelled']
    runner._restart_requested = True  # the next plain restart
    assert _waited_for(runner)[0] == 0


@pytest.mark.asyncio
async def test_a_worker_is_left_only_between_its_ready_and_result_frames(scoped):
    runner, worker, live = _card(mid_turn=False)
    frames = iter([{'type': 'ready', 'pid': _PID}, {'type': 'result', 'result': {'final_response': 'done'}}])
    seen = []

    async def next_frame(timeout, ack):
        seen.append(_waited_for(runner)[0])
        if (frame := next(frames, None)) is None:
            raise EOFError
        return frame

    worker.next_frame, worker.send = next_frame, lambda frame: None
    live.controls.snapshot = lambda *args: None
    authority = runner.session_authority
    authority.executing = {'s': 1}
    live.event_stream.lock = threading.Lock()

    with pytest.raises(EOFError):
        await _pump(authority, SimpleNamespace(session_id='s'), {'generation': 1}, worker, None, {'pid': _PID})
    assert seen == [1, 0, 1]
