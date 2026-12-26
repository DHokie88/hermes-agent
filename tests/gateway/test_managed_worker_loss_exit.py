"""Process-ending diagnostics must never change loss settlement or guess an exit."""
import asyncio
import errno
import logging
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import pytest

from agent.managed_worker import read_frame
from gateway import session_managed_worker as managed
from gateway.session_contract import SessionActor, SessionRef, Submission
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms('linux')

# Read bootstrap before ending, just as a real turn would.
CHILD = """import json, os, signal, sys, psutil
from hermes_cli.process_identity import worker_birth
me = psutil.Process()
sys.stdout.write(json.dumps({'type': 'hello', 'pid': me.pid, 'birth': worker_birth(me),
                             'ancestors': [p.pid for p in me.parents()[:3]]}) + '\\n')
sys.stdout.flush()
sys.stdin.buffer.readline()
if sys.argv[1] == 'term':
    os.kill(os.getpid(), signal.SIGTERM)
os._exit(int(sys.argv[1]))
"""


def _loss_lines(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith('Managed worker lost:')]


@pytest.mark.parametrize(('ending', 'said'), [
    ('0', 'exit code 0'), ('3', 'exit code 3'), ('term', 'signal SIGTERM'), ('unreadable', 'exit unknown'),
])
def test_lost_child_still_settles_unknown(tmp_path, monkeypatch, caplog, ending, said):
    from gateway.session_authority import LiveSession, SessionAuthority, admission_row
    from gateway.session_policy import build_policy
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, 's', 'test')
    runner = SimpleNamespace(_draining=False, _cached_agent_for=lambda route: None,
                             _adapter_for_source=lambda source: None)
    authority = SessionAuthority(runner, profile_id='owned', instance_id='i',
                                 epoch=db.runtime.begin_epoch(instance_id='i'),
                                 persistence=open_persistence(profile_scope(home=tmp_path)))
    authority.sessions['s'] = LiveSession(SimpleNamespace(platform=None, user_id='human', chat_id='c'), 'route')
    actor = SessionActor('human', 'owned', frozenset({'session:submit', 'session:control'}), 'cli')
    ref = SessionRef('owned', 's')
    monkeypatch.setattr(authority, '_schedule', lambda ref: None)

    def no_waitid(*args):
        raise OSError(errno.ENOSYS, 'waitid unavailable')

    if ending == 'unreadable':
        monkeypatch.setattr(os, 'waitid', no_waitid)

    class Child(subprocess.Popen):
        def __init__(self, args, **kw):
            super().__init__([sys.executable, '-c', CHILD, '3' if ending == 'unreadable' else ending], **kw)

    monkeypatch.setattr(managed.subprocess, 'Popen', Child)
    policy = build_policy({'cwd': str(tmp_path), 'model': 'm'}, {}, profile_terminal=False)

    async def scenario():
        await authority.submit(actor, Submission('turn', ref, {'text': 'go'}, 'queue'))
        row = admission_row(db.admissions.claim(epoch=authority.epoch, session_id='s'))
        authority._stamp_claim(ref, authority.sessions['s'], row)
        async with asyncio.timeout(40):
            with pytest.raises(managed.ManagedExecutionUnknown):
                await managed.execute_managed(authority, ref, row, policy)
        return row

    with caplog.at_level(logging.WARNING), db, authority.persistence:
        row = asyncio.run(scenario())
        assert db.admissions.get(admission_id=row['admission_id']).status == 'unknown'
        assert wait_until(lambda: _loss_lines(caplog)) == [f'Managed worker lost: EOFError, {said}']


@pytest.mark.parametrize(('case', 'said'), [
    ('double close', 'exit unknown'), ('observed then reaped', 'exit code 3'),
    ('externally reaped', 'exit unknown'), ('recycled pid', 'exit unknown'), ('re-adopted', 'exit unknown'),
])
def test_loss_log_uses_only_original_pre_cleanup_status(monkeypatch, caplog, case, said):
    import socket

    from agent import memory_provider
    from gateway.session_detached_workers import AdoptedProcess

    def child(code=3):
        return subprocess.Popen([sys.executable, '-c', f'import sys; sys.stdin.read(); sys.exit({code})'],
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, **managed.WORKER_POPEN)

    with child() as process, caplog.at_level(logging.WARNING):
        worker = managed.ManagedWorker(process)
        pid = process.pid
        deferred = []
        if case == 'double close':
            def defer(target, *, args=(), **kwargs):
                return SimpleNamespace(start=lambda: deferred.append(lambda: target(*args)))

            monkeypatch.setattr(memory_provider, 'spawn_context_thread', defer)
        elif case != 're-adopted':
            process.stdin.close()
            wait_until(lambda: os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))
            if case == 'observed then reaped':
                waitid = os.waitid

                def reap_after_observation(*args):
                    result = waitid(*args)
                    if result is not None:
                        assert os.waitpid(pid, 0) == (pid, 3 << 8)
                    return result

                monkeypatch.setattr(os, 'waitid', reap_after_observation)
            else:
                assert os.waitpid(pid, 0) == (pid, 3 << 8)
                assert process.poll() == 0  # synthetic success after someone else reaped exit 3

        def lose(active):
            with pytest.raises(EOFError):
                asyncio.run(managed._turn_lost(None, None, None, None, active, None, EOFError()))

        try:
            if case == 'recycled pid':
                # Model PID reuse at the numeric lookup seam, using another real exited child.
                with child(7) as other:
                    other.stdin.close()
                    wait_until(lambda: os.waitid(os.P_PID, other.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))
                    process.pid = other.pid
                    lose(worker)
            elif case == 're-adopted':
                sock, peer = socket.socketpair()
                with sock, peer:
                    adopted = AdoptedProcess(sock, {'pid': pid, 'birth': 0})
                    adopted.returncode = -1  # liveness placeholder, not a signal
                    with adopted.stdin, adopted.stdout:
                        lose(managed.ManagedWorker(adopted))
            else:
                lose(worker)
                if case == 'double close':
                    worker.close()
                    worker.close()
                    assert process.returncode == -signal.SIGTERM
                    for report in deferred:
                        report()
            assert wait_until(lambda: _loss_lines(caplog)) == [f'Managed worker lost: EOFError, {said}']
            if case == 'double close':
                assert len(deferred) == 1
        finally:
            process.pid = pid
            if case == 'observed then reaped':
                monkeypatch.setattr(os, 'waitid', waitid)
            worker.close()


def test_worker_wrapped_after_it_moved_its_pipes_still_reports():
    with subprocess.Popen([sys.executable, '-m', 'agent.managed_worker'], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, **managed.WORKER_POPEN) as process:
        assert read_frame(process.stdout)['type'] == 'hello'  # main() has moved fd 1 by now
        worker = managed.ManagedWorker(process)
        try:
            process.kill()
            wait_until(lambda: os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT))
            assert worker._process_end(freeze=True) == 'signal SIGKILL'
        finally:
            worker.close()


def test_spawn_and_teardown_leave_no_pidfds():
    def pidfds():
        return {name for name in os.listdir('/proc/self/fd')
                if os.path.islink(path := f'/proc/self/fd/{name}') and os.readlink(path) == 'anon_inode:[pidfd]'}

    before, total = pidfds(), len(os.listdir('/proc/self/fd'))
    for i in range(50):
        with subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, **managed.WORKER_POPEN) as process:
            worker = managed.ManagedWorker(process)
            try:
                assert len(pidfds()) == len(before) + 1
            finally:
                if i % 2:
                    worker.release()
                    process.wait(timeout=5)
                else:
                    worker.close()
    assert pidfds() == before
    assert len(os.listdir('/proc/self/fd')) == total
