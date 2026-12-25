"""Review t_44c02fde: the owner's loss-detail filter admits only an error class plus one fixed token.

Red on the bundle head: a bare identifier (a credential-shaped string) and an identifier head
with a fixed token were admitted, so provider or credential text could reach errors.log.
"""
import pytest

from gateway.session_managed_worker import _safe_loss_detail


@pytest.mark.parametrize('detail', [
    'EOFError',
    'AuthError rate_limit',
    'AuthError auth',
    'ConnectionResetError',
])
def test_error_class_and_fixed_token_are_kept(detail):
    assert _safe_loss_detail(detail) == detail


@pytest.mark.parametrize('detail', [
    'sk_live_51H8zKeyAbCdEf',
    'sk_live_51H8zKeyAbCdEf rate_limit',
    'AuthError sk_live_51H8zKeyAbCdEf',
    'HTTP 429: rate limit, retry in 41m',
    'AuthError rate_limit extra',
    'AuthError Bearer_eyJhbGciOi',
    'EOFError  rate_limit',
    '',
    None,
    42,
    ['EOFError'],
])
def test_anything_else_is_dropped(detail):
    assert _safe_loss_detail(detail) is None
