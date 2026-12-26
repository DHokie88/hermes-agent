"""A board worker does not sleep in front of a quota wall its remaining waits cannot reach.

The worker holds one of the few dispatch slots. It ends after the first refusal and reports the
provider's reset time, which the board uses to start the card again. Any other session, and a
worker whose waits do reach the reset, retries as before.
"""

import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
from agent.retry_utils import RETRY_AFTER_CAP_S
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, write_hermes_home


def _run(tmp_path, monkeypatch, script, *, cap):
    from run_agent import AIAgent

    with FakeLLMServer(script) as srv:
        home = write_hermes_home(tmp_path / ".hermes", srv.base_url)
        config = home / "config.yaml"
        config.write_text(config.read_text().replace(
            "api_max_retries: 1", "api_max_retries: 3\n  auto_recovery_cycles: 0"))
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = AIAgent(model="fake-model", provider="custom", base_url=srv.base_url, api_key="fake-key",
                        quiet_mode=True, skip_context_files=True, skip_memory=True, enabled_toolsets=["memory"])
        with patch("agent.retry_utils.RETRY_AFTER_CAP_S", cap):
            result = agent.run_conversation("hello")
        return result, len(srv.requests)


@pytest.fixture(autouse=True)
def _no_inherited_card(monkeypatch):
    for name in ("HERMES_KANBAN_TASK", DELEGATED_CHILD_ENV_MARKER):
        monkeypatch.delenv(name, raising=False)


def test_worker_ends_after_the_first_refusal_and_names_the_reset(tmp_path, monkeypatch):
    from hermes_cli.turn_exit import result_retry_after

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_wall")
    result, calls = _run(tmp_path, monkeypatch, [Error(429, "slow down", retry_after=3600)] * 4, cap=0.01)
    assert calls == 1
    assert result["failed"] and result["failure_reason"] == "rate_limit"
    assert 3500 < result["failure_resets_at"] - time.time() <= 3600
    assert 3500 < result_retry_after(result) <= 3600  # what the board books


def test_worker_waits_when_the_reset_is_within_reach(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_wall")
    result, calls = _run(tmp_path, monkeypatch, [Error(429, "slow down", retry_after=1), Text("ok")], cap=2)
    assert result["final_response"] == "ok" and calls >= 2


def test_a_session_without_a_card_uses_all_attempts(tmp_path, monkeypatch):
    result, calls = _run(tmp_path, monkeypatch, [Error(429, "slow down", retry_after=3600)] * 4, cap=0.01)
    assert result["failed"] and calls == 3


@pytest.mark.parametrize("cooldown, waits_left, ends", [
    (2 * RETRY_AFTER_CAP_S, 2, False), (2 * RETRY_AFTER_CAP_S + 1, 2, True),
    (RETRY_AFTER_CAP_S + 1, 1, True), (None, 2, False),
])
def test_only_a_named_cooldown_past_every_remaining_wait_ends_the_run(monkeypatch, cooldown, waits_left, ends):
    from agent.turn_recovery import quota_wall_outlasts_card_run

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_wall")
    headers = {} if cooldown is None else {"retry-after": str(int(cooldown))}
    err = Exception("429")
    err.response = SimpleNamespace(headers=headers, status_code=429)
    assert quota_wall_outlasts_card_run(err, waits_left=waits_left) is ends


def test_a_delegated_child_of_a_worker_keeps_waiting(monkeypatch):
    from agent.turn_recovery import quota_wall_outlasts_card_run

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_wall")
    monkeypatch.setenv(DELEGATED_CHILD_ENV_MARKER, "1")
    err = Exception("429")
    err.response = SimpleNamespace(headers={"retry-after": "7200"}, status_code=429)
    assert quota_wall_outlasts_card_run(err, waits_left=2) is False
