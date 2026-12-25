"""A client_gone that lands after a profile's own teardown must not report a false stop failure.

Card t_be05866d requirement 2. When a profile is unserved, ``run_runtime`` retires its authority,
stops the profile's oneshots, marks it retired, then closes the store handle. A one-shot whose only
client dropped after that point still reaches ``_stop_orphaned_oneshot``, which reads the session
receipt through the now-closed handle. That read raises ``RuntimeError: persistence handle used
after close`` and surfaces as a ``client_gone stop failed`` warning with a traceback -- a failure
that is not one, because the teardown has already settled this profile's runs.
"""
import logging
from types import SimpleNamespace

import pytest

from gateway.session_controls import AuthorityConnection
from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local


def _connection(authority):
    """An AuthorityConnection over *authority* with a sink socket and an owner identity."""
    return AuthorityConnection(
        authority,
        SimpleNamespace(write=lambda frame: None),
        {'provider': 'local', 'user_id': 'native', 'profile_id': 'default',
         'instance_id': 'owner'},
    )


@pytest.mark.asyncio
async def test_a_late_client_gone_after_the_profile_teardown_does_not_traceback(
    tmp_path, monkeypatch, caplog
):
    _runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        # The profile's teardown retires the authority and then closes its store handle. The run
        # this client_gone refers to has already been settled by that teardown, so there is nothing
        # left to stop and no store to read.
        authority.retired = True
        authority.persistence.close()
        conn = AuthorityConnection(
            authority,
            SimpleNamespace(write=lambda frame: None),
            {'provider': 'local', 'user_id': 'native', 'profile_id': 'default',
             'instance_id': 'owner'},
        )
        with caplog.at_level(logging.WARNING, logger='gateway.session_controls'):
            await conn._stop_orphaned_oneshot(ref, None)
        # The closed-handle read must not be reported as a stop failure.
        assert 'client_gone stop failed' not in caplog.text
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_retained_ownership_still_stops_an_orphaned_oneshot(tmp_path, monkeypatch):
    """Review of t_be05866d (PM question 1): 'retiring' alone must not skip the stop. A retained
    ownership -- a worker outlived Stop, so the profile keeps its reservation and OPEN store
    (``unserve_profile_runtime``'s False / ``ProfileOwnershipRetained``) -- leaves the handle
    readable, and a late client_gone on an orphaned one-shot is the last backstop that stops the
    run. The entry guard keys off 'retired' (teardown settled, store closed), never 'retiring'.
    Red on the first fix (which returned on 'retiring' too); base behaves as here."""
    _runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        authority.retiring = True  # retained ownership: retiring, NOT retired, store open
        live = authority.sessions[ref.session_id]
        subscription = 'sub-backstop'
        live.subscribers[subscription] = _actor  # the orphaned one-shot's only client
        # A one-shot receipt and a running execution: the path the readable store walks to stop.
        monkeypatch.setattr(authority.persistence.bindings, 'receipt',
                            lambda session_id: SimpleNamespace(policy={'source': 'oneshot'}))
        monkeypatch.setattr(authority, '_handle',
                            lambda r: SimpleNamespace(execution_state='running', execution_generation=7))
        conn = _connection(authority)
        stopped = []

        async def record_interrupt(r, params):
            stopped.append((r.session_id, params))

        monkeypatch.setattr(conn, 'interrupt', record_interrupt)
        await conn._stop_orphaned_oneshot(ref, subscription)
        assert stopped == [(ref.session_id, {'execution_generation': 7})]
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)