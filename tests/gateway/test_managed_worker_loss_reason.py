"""The owner's loss log names why a card worker was lost: the card, the child's short reason,
and an owner's Stop instead of a bare EOFError.

Regression for the 25 December card runs: ``Managed worker lost: managed_worker_failed`` and
``Managed worker lost: EOFError`` said nothing — the real reason (a used-up Codex quota) stood
only in the profile's managed-worker.log, and a deliberate stop read as a transport error. The
child now sends a short detail on its error frame and the owner names an owner-requested Stop; a
worker killed from outside the gateway (a Kanban reclaim) keeps its transport error, because
the gateway was never told."""
import asyncio
import json
import logging
from types import SimpleNamespace

import pytest

from hermes_cli.auth_constants import AuthError, CODEX_RATE_LIMITED_CODE
from persistence.core.errors import AuthorityRefusal

QUOTA_MESSAGE = 'Codex provider quota exhausted (429); retry after 60s. Credentials are still valid.'


def _quota_error():
    """The real shape of the Codex quota wall (hermes_cli.auth_codex._codex_quota_exhausted_error)."""
    return AuthError(QUOTA_MESSAGE, provider='openai-codex', code=CODEX_RATE_LIMITED_CODE, retry_after=60)


def _ref():
    return SimpleNamespace(session_id='sess-1')


def _row():
    return {'admission_id': 'adm-1', 'generation': 1}


def _worker(stop_cause=None, stopped=False):
    worker = SimpleNamespace(stop=asyncio.Event(), stop_cause=stop_cause, handed_off=False)
    if stopped:
        worker.stop.set()
    return worker


def _card_policy(task_id='t_504e81a5'):
    return SimpleNamespace(kanban_json=json.dumps({'task_id': task_id, 'run_id': 7, 'claim_lock': 'x'}))


@pytest.mark.asyncio
async def test_the_loss_log_line_names_a_quota_wall_and_never_the_provider_message(caplog):
    """The worker's own reason rides its error frame to the owner's log (task t_504e81a5 test 1)."""
    from agent.managed_worker import loss_detail
    from gateway.session_managed_worker import _turn_lost
    policy = SimpleNamespace(kanban_json=None)  # a session that is not a card's
    exc = AuthorityRefusal('managed_worker_failed', detail=loss_detail(_quota_error()))
    with caplog.at_level(logging.WARNING):
        with pytest.raises(AuthorityRefusal):
            await _turn_lost(SimpleNamespace(), _ref(), _row(), policy, None, None, exc)
    text = caplog.text
    assert 'Managed worker lost: managed_worker_failed (AuthError rate_limit)' in text
    # The provider answer never reaches the log: no message text, no retry window, no status number.
    assert 'Codex provider quota' not in text and '429' not in text and '60' not in text


@pytest.mark.asyncio
async def test_an_owner_stop_is_named_instead_of_the_transport_error(caplog):
    """A stop the owner requested is named as such, not as the EOFError it produced (test 2)."""
    from gateway.session_managed_worker import _turn_lost
    policy = SimpleNamespace(kanban_json=None)
    worker = _worker(stop_cause='Profile stopping')
    with caplog.at_level(logging.WARNING):
        with pytest.raises(EOFError):
            await _turn_lost(SimpleNamespace(), _ref(), _row(), policy, worker, None, EOFError())
    text = caplog.text
    assert 'Managed worker lost: stopped on purpose (Profile stopping)' in text
    assert 'EOFError' not in text


def test_a_card_is_named_and_a_worker_dying_on_its_own_keeps_its_error():
    """No stop was requested: the transport error stands, and the card joins the line."""
    from gateway.session_managed_worker import _loss_summary
    text = _loss_summary(_card_policy(), _worker(), EOFError(), 'EOFError')
    assert text == 'EOFError card=t_504e81a5'
    # A user's Stop carries no label but is still named.
    user_stop = _loss_summary(SimpleNamespace(kanban_json=None), _worker(stopped=True), EOFError(), 'EOFError')
    assert user_stop == 'stopped on purpose'


def test_a_detail_that_is_not_a_class_and_fixed_token_is_dropped():
    """The log accepts nothing but an error class and one fixed token through the frame."""
    from gateway.session_managed_worker import _safe_loss_detail
    assert _safe_loss_detail('AuthError rate_limit') == 'AuthError rate_limit'
    assert _safe_loss_detail('ValueError') == 'ValueError'
    assert _safe_loss_detail(QUOTA_MESSAGE) is None  # a provider answer
    assert _safe_loss_detail('***') is None  # a credential shape
    assert _safe_loss_detail({'class': 'AuthError'}) is None  # not a string
    assert _safe_loss_detail(None) is None
