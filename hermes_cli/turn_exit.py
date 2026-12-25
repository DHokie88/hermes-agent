"""Turn-result exit policy shared by CLI views and authority-owned workers.

Worker identity is supplied by the caller, not inferred from a daemon's environment.
"""

from typing import Optional

# Provider walls do not spend a Kanban task's retry budget.
TRANSIENT_PROVIDER_REASONS = frozenset({
    "rate_limit", "upstream_rate_limit", "billing", "overloaded", "server_error", "timeout",
})
# Transport/connectivity failures: the endpoint was unreachable or did not answer.
# These are NOT provider quota walls — they indicate the provider is down or the
# network path is broken. Separated from genuine rate-limit semantics so the
# dispatcher can count them toward the failure breaker (AC1: classify transport
# separately from genuine quota).
TRANSPORT_FAILURE_REASONS = frozenset({"timeout"})
# Genuine provider quota / rate-limit walls: the provider answered and said "slow
# down" or "out of credits". These do NOT count toward the failure breaker.
RATE_LIMIT_REASONS = TRANSIENT_PROVIDER_REASONS - TRANSPORT_FAILURE_REASONS
# These failures need an operator change; the dispatcher parks the task immediately.
TERMINAL_PROVIDER_REASONS = frozenset({
    "auth", "auth_permanent", "model_not_found", "ssl_cert_verification", "upstream_blocked",
})


def turn_exit_code(
    result, *, kanban_worker: bool, credentials_rate_limited: bool = False,
    credentials_terminal: bool = False,
    transient_reasons=TRANSIENT_PROVIDER_REASONS, terminal_reasons=TERMINAL_PROVIDER_REASONS,
) -> int:
    """Preserve completion, interruption and retryable/terminal provider outcomes."""
    if not isinstance(result, dict):
        if credentials_rate_limited and kanban_worker:
            from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
            return KANBAN_RATE_LIMIT_EXIT_CODE
        if credentials_terminal and kanban_worker:
            from hermes_cli.kanban_db import KANBAN_TERMINAL_PROVIDER_EXIT_CODE
            return KANBAN_TERMINAL_PROVIDER_EXIT_CODE
        return 1
    if result.get("interrupted"):
        return 130
    if not (result.get("failed") or result.get("partial") or result.get("completed") is False):
        return 0
    if kanban_worker:
        reason = result.get("failure_reason")
        # Transport failures (timeout) get their own exit code so the dispatcher
        # can count them toward the failure breaker instead of treating them as
        # quota walls that retry forever (AC1).
        if reason in TRANSPORT_FAILURE_REASONS:
            from hermes_cli.kanban_db import KANBAN_TRANSPORT_FAILURE_EXIT_CODE
            return KANBAN_TRANSPORT_FAILURE_EXIT_CODE
        if reason in transient_reasons:
            from hermes_cli.kanban_db import KANBAN_RATE_LIMIT_EXIT_CODE
            return KANBAN_RATE_LIMIT_EXIT_CODE
        if reason in terminal_reasons:
            from hermes_cli.kanban_db import KANBAN_TERMINAL_PROVIDER_EXIT_CODE
            return KANBAN_TERMINAL_PROVIDER_EXIT_CODE
    return 1


def credential_retry_after(exc) -> Optional[int]:
    """Whole seconds a quota AuthError's provider named (``retry after N s``), else None.

    Walks the cause chain like ``credential_failure_flags``; only a rate-limit AuthError with a
    finite positive hint counts."""
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    import math
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, AuthError):
            secs = exc.retry_after
            if (is_rate_limited_auth_error(exc) and isinstance(secs, (int, float))
                    and not isinstance(secs, bool) and math.isfinite(secs) and secs > 0):
                return math.ceil(secs)
            return None
        exc = exc.__cause__ or exc.__context__
    return None


def result_retry_after(result) -> Optional[int]:
    """Whole seconds until the reset a failed turn's result names (``failure_resets_at``), else None."""
    import math
    import time
    if not isinstance(result, dict) or result.get("failure_reason") not in RATE_LIMIT_REASONS:
        return None
    resets_at = result.get("failure_resets_at")
    if isinstance(resets_at, bool) or not isinstance(resets_at, (int, float)) or not math.isfinite(resets_at):
        return None
    return max(0, math.ceil(resets_at - time.time())) or None


def credential_failure_flags(exc) -> dict:
    """``turn_exit_code`` credential kwargs for an exception raised before any turn result exists.

    Same predicates as the one-shot CLI's ``_ensure_runtime_credentials``: a quota/rate-limit
    ``AuthError`` is transient, only an explicit re-authentication requirement is terminal. The
    cause chain is walked because agent construction wraps the resolver's error."""
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, AuthError):
            return {"credentials_rate_limited": is_rate_limited_auth_error(exc),
                    "credentials_terminal": bool(exc.relogin_required)}
        exc = exc.__cause__ or exc.__context__
    return {}
