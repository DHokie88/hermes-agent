"""An unattended Kanban worker is told what the approval gate refuses, and the advice it gets passes that gate."""

import json
from types import SimpleNamespace

import pytest

from agent.delegation_context import non_dispatcher_owned_context
from agent.kanban_refusals import refusal_lines
from agent.prompt_builder import KANBAN_GUIDANCE
from agent.system_prompt import _tool_guidance_block
from approval import gate
from gateway.session_finite import finite_turn_scope
from hermes_constants import get_hermes_home

TOOLS = {"kanban_show", "terminal", "write_file", "patch", "execute_code", "browser_exec"}


@pytest.fixture
def approvals(monkeypatch):
    """Writes the profile's ``approvals:`` block; without a call the shipped defaults hold."""
    for name in ("HERMES_SINGLE_QUERY_SESSION", "HERMES_EXEC_ASK", "HERMES_CRON_SESSION", "HERMES_INTERACTIVE", "TERMINAL_ENV"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_GATEWAY_SESSION", "1")  # every managed worker has it, card or chat
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    monkeypatch.setattr(gate, "_YOLO_MODE_FROZEN", False)
    monkeypatch.setattr(gate, "_permanent_approved", set())
    return lambda config: (get_hermes_home() / "config.yaml").write_text(json.dumps({"approvals": config}), encoding="utf-8")


@pytest.fixture
def card_turn(approvals):
    with finite_turn_scope(True, hermes_launched=True):
        yield approvals


def _guidance(names=TOOLS):
    # As a managed worker has it: the lifecycle text was fixed when the agent was built, before its turn was bound.
    return _tool_guidance_block(SimpleNamespace(valid_tool_names=set(names), _kanban_worker_guidance=KANBAN_GUIDANCE))


def test_worker_is_told_the_refused_kinds_in_three_lines(card_turn):
    added = _guidance().removeprefix(KANBAN_GUIDANCE)
    lines = added.strip().splitlines()
    assert len(lines) == 3 and all(line.startswith("- ") and len(line) < 240 for line in lines), lines
    for kind in ("python -c", "heredoc", "rm -r", "execute_code", "browser_exec"):
        assert kind in lines[0]
    assert "write_file" in lines[1]
    assert "temporary folders" in lines[2]


@pytest.mark.parametrize("config", [{"mode": "off"}, {"single_query_mode": "approve"}])
def test_no_lines_where_the_profile_lets_these_commands_run(card_turn, config):
    card_turn(config)
    assert _guidance() == KANBAN_GUIDANCE


def test_no_lines_in_a_run_a_person_can_answer(approvals):
    with finite_turn_scope(False):
        assert _guidance() == KANBAN_GUIDANCE


def test_no_lines_for_a_session_that_is_not_the_card_worker(card_turn):
    with non_dispatcher_owned_context():
        assert _tool_guidance_block(SimpleNamespace(valid_tool_names=TOOLS)) is None


def test_lines_name_only_what_this_run_would_meet(card_turn, monkeypatch):
    gate.approve_permanent("script execution via -e/-c flag")
    lines = refusal_lines({"terminal", "write_file"})
    assert "python -c" not in lines and "heredoc" in lines
    assert "execute_code" not in lines and "browser_exec" not in lines
    monkeypatch.setenv("TERMINAL_ENV", "modal")  # a sandbox: only browser_exec still runs on this host
    lines = refusal_lines(TOOLS)
    assert "`browser_exec`." in lines and "rm" not in lines and "`execute_code`" not in lines


@pytest.mark.parametrize("command", [
    "cd /work && .venv/bin/python -c 'import os; print(os.getcwd())'", "node -e 'console.log(1)'",
    "python3 - <<'PY'\nprint(1)\nPY", "bash <<'SH'\nls\nSH", "rm -rf build && mkdir build", "rm -f /work/tmp/probe.json",
])
def test_what_the_lines_warn_about_is_refused(card_turn, command):
    assert not gate.check_all_command_guards(command, "local")["approved"]


@pytest.mark.parametrize("command", [
    "python3 probe.py", "bash probe.sh", "cd /work && .venv/bin/python probes/probe.py --card t_1 > out.txt 2>&1",
    "mkdir -p build-2 && python3 probe.py build-2", "mktemp -d",
])
def test_what_the_lines_advise_passes_the_gate(card_turn, command):
    assert gate.check_all_command_guards(command, "local") == {"approved": True, "message": None}
