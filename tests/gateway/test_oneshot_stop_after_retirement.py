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


@pytest.mark.asyncio
async def test_a_receipt_read_that_outruns_the_teardown_does_not_traceback(
    tmp_path, monkeypatch, caplog
):
    """Review of t_be05866d (PM question 2): the entry guard is a point-in-time check, so a
    client_gone that entered before the teardown began can still have its receipt read land
    after the handle closed. That race gets the entry guard's verdict -- the retired teardown
    settled the run -- instead of the incident's 'persistence handle used after close'
    traceback. Red on the first fix (no catch: the warning appears); green with the surgical
    catch."""
    _runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        def receipt_mid_teardown(session_id):
            # The teardown marks retired and closes the handle while the read is in flight.
            authority.retired = True
            authority.persistence.close()
            raise RuntimeError('persistence handle used after close')

        monkeypatch.setattr(authority.persistence.bindings, 'receipt', receipt_mid_teardown)
        conn = _connection(authority)
        with caplog.at_level(logging.WARNING, logger='gateway.session_controls'):
            await conn._stop_orphaned_oneshot(ref, None)
        assert 'client_gone stop failed' not in caplog.text
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_real_receipt_failure_is_still_logged(tmp_path, monkeypatch, caplog):
    """The catch is surgical: a RuntimeError on a LIVE handle (a real store failure) is re-raised
    and logged as before -- the fix removes the closed-handle traceback, not real failures.
    Green on base, on the first fix and here: it pins that the catch does not over-swallow."""
    _runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        def receipt_real_failure(session_id):
            raise RuntimeError('database disk image is malformed')

        monkeypatch.setattr(authority.persistence.bindings, 'receipt', receipt_real_failure)
        conn = _connection(authority)
        with caplog.at_level(logging.WARNING, logger='gateway.session_controls'):
            await conn._stop_orphaned_oneshot(ref, None)
        assert 'client_gone stop failed' in caplog.text
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)


@pytest.mark.asyncio
async def test_a_closed_handle_without_retirement_is_still_logged(tmp_path, monkeypatch, caplog):
    """The catch keys off BOTH the closed handle and 'retired': a handle closed outside a
    completed teardown (retired never set) is not 'nothing left to stop' -- the failure is
    re-raised and logged as before."""
    _runner, authority, ref, _actor = await _local(tmp_path, monkeypatch)
    try:
        def receipt_closed_not_retired(session_id):
            authority.persistence.close()  # closed WITHOUT retiring/retired
            raise RuntimeError('persistence handle used after close')

        monkeypatch.setattr(authority.persistence.bindings, 'receipt', receipt_closed_not_retired)
        conn = _connection(authority)
        with caplog.at_level(logging.WARNING, logger='gateway.session_controls'):
            await conn._stop_orphaned_oneshot(ref, None)
        assert 'client_gone stop failed' in caplog.text
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)