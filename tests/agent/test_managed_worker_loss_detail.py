"""The loss reason a managed worker sends its owner names the failure, never the message.

Regression for the 25 December card runs: five workers ended on a used-up Codex quota and
the owner's log said only ``managed_worker_failed`` — the real reason stood only in the
profile's managed-worker.log. The child now sends a short detail built from the error class
and Hermes' own classifier (``hermes_cli.turn_exit.credential_failure_flags``, the same one
``record_start_failure`` books the board exit with); a provider answer, a request body or a
credential in the message never leaves the child."""
from hermes_cli.auth_constants import AuthError, CODEX_RATE_LIMITED_CODE

QUOTA_MESSAGE = 'Codex provider quota exhausted (429); retry after 60s. Credentials are still valid.'


def _quota_error():
    """The real shape of the Codex quota wall (hermes_cli.auth_codex._codex_quota_exhausted_error)."""
    return AuthError(QUOTA_MESSAGE, provider='openai-codex', code=CODEX_RATE_LIMITED_CODE, retry_after=60)


def test_a_quota_wall_is_named_by_class_and_fixed_token():
    from agent.managed_worker import loss_detail
    detail = loss_detail(_quota_error())
    assert detail == 'AuthError rate_limit'
    # The message never rides along: no provider text, no retry window, no status number.
    assert 'Codex' not in detail and '429' not in detail and '60' not in detail


def test_a_wrapped_quota_wall_is_still_named():
    from agent.managed_worker import loss_detail
    wrapped = RuntimeError('agent construction failed')
    wrapped.__cause__ = _quota_error()
    assert loss_detail(wrapped) == 'RuntimeError rate_limit'


def test_a_relogin_wall_is_named_auth():
    from agent.managed_worker import loss_detail
    error = AuthError('re-authenticate to continue', provider='anthropic', relogin_required=True)
    assert loss_detail(error) == 'AuthError auth'
    assert 're-authenticate' not in loss_detail(error)


def test_an_unclassified_error_carries_only_its_class():
    from agent.managed_worker import loss_detail
    detail = loss_detail(ValueError('a request body or a key could ride here'))
    assert detail == 'ValueError'
    assert 'request body' not in detail and 'key' not in detail
