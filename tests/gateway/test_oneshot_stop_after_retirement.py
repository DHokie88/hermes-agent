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