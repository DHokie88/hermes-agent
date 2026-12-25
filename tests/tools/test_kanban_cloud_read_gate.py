"""A dispatcher worker on a cloud provider (not local, openai-codex, anthropic) may read only its
own card and the results of its direct parents through kanban_show / kanban_attachments.
Chats and workers on trusted or local providers keep full read access."""
from __future__ import annotations

import json
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent import live_route
import tools.kanban_tools  # noqa: F401  -- registers kanban_show and kanban_attachments


@pytest.fixture
def board(monkeypatch, tmp_path):
    home = tmp_path / "home"
    hermes_home = home / ".hermes"
    hermes_home.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.setenv("HERMES_PROFILE", "test-worker")
    monkeypatch.delenv("HERMES_SESSION_ID", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)

    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    kb._INITIALIZED_PATHS.clear()
    kb.init_db()
    conn = kbc.connect()
    try:
        parent = kb.create_task(conn, title="parent card", assignee="other-profile", body="PARENT-BODY")
        kb.claim_task(conn, parent)
        kb.complete_task(conn, parent, summary="PARENT-RESULT")
        worker = kb.create_task(conn, title="worker card", assignee="test-worker")
        kb.link_tasks(conn, parent, worker)
        kb.claim_task(conn, worker)
        other = kb.create_task(conn, title="unrelated card", assignee="other-profile",
                               body="UNRELATED-SECRET")
        kb.add_attachment(conn, other, filename="x.txt", stored_path=str(hermes_home / "x.txt"))
    finally:
        conn.close()
    monkeypatch.setenv("HERMES_KANBAN_TASK", worker)
    return {"worker": worker, "parent": parent, "other": other}


def _provider(monkeypatch, provider, base_url=""):
    agent = SimpleNamespace(provider=provider, base_url=base_url)
    _provider_unknown(monkeypatch)
    live_route.publish_live_route(agent)
    return agent


def _provider_unknown(monkeypatch):
    monkeypatch.setattr(live_route, "_live_route", ContextVar("test_live_route", default=None))


def _show(board_ids, tid):
    from tools.registry import registry
    return registry.dispatch("kanban_show", {"task_id": tid})


def _attachments(tid):
    from tools.registry import registry
    return registry.dispatch("kanban_attachments", {"task_id": tid})


def _is_refused(raw) -> bool:
    text = raw if isinstance(raw, str) else json.dumps(raw)
    return "refused" in text and "cloud provider" in text


@pytest.mark.parametrize("provider, base", [
    ("openrouter", "https://openrouter.ai/api/v1"),
    ("deepseek", "https://api.deepseek.com/v1"),
    ("custom", "http://127.0.0.1:18084/v1"),  # loopback relay in front of a cloud service
    ("custom", "http://127.0.0.1:18083/v1"),
    ("custom", "http://localhost:18086/v1"),
    ("antigravity-subscription-directsdk", "agy://local"),  # marker URL of a cloud service
])
def test_cloud_worker_refused_for_unrelated_card(board, monkeypatch, provider, base):
    _provider(monkeypatch, provider, base)
    assert _is_refused(_show(board, board["other"]))
    assert _is_refused(_attachments(board["other"]))
    assert "UNRELATED-SECRET" not in json.dumps(_show(board, board["other"]))


def test_cloud_worker_reads_own_card(board, monkeypatch):
    _provider(monkeypatch, "openrouter", "https://openrouter.ai/api/v1")
    out = json.loads(_show(board, board["worker"]))
    assert out["task"]["id"] == board["worker"]
    assert json.loads(_attachments(board["worker"]))["ok"] is True


def test_cloud_worker_reads_direct_parent_summary_only(board, monkeypatch):
    _provider(monkeypatch, "openrouter", "https://openrouter.ai/api/v1")
    out = json.loads(_show(board, board["parent"]))
    assert out["latest_summary"] == "PARENT-RESULT"
    assert "comments" not in out and "events" not in out and "runs" not in out
    assert "PARENT-BODY" not in json.dumps(out)  # the parent's results, not the parent's card
    assert _is_refused(_attachments(board["parent"]))


@pytest.mark.parametrize("scope", ["non_dispatcher_owned_context", "delegated_child_context"])
def test_cron_job_or_helper_inside_a_cloud_worker_is_restricted(board, monkeypatch, scope):
    """A worker's ``cronjob(action="run")`` may name the kanban toolset; its text goes to the same cloud."""
    from agent import delegation_context
    _provider(monkeypatch, "openrouter", "https://openrouter.ai/api/v1")
    with getattr(delegation_context, scope)():
        assert _is_refused(_show(board, board["other"]))
        assert _is_refused(_attachments(board["other"]))


def test_codex_app_server_tool_process_keeps_full_read(board):
    """Under the codex_app_server runtime the tools run in this stdio subprocess, where no turn publishes."""
    import asyncio
    import os
    import sys

    pytest.importorskip("mcp")
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    root = Path(__file__).resolve().parents[2]
    params = StdioServerParameters(
        command=sys.executable, args=["-m", "agent.transports.hermes_tools_mcp_server"],
        env={**os.environ, "PYTHONPATH": str(root)}, cwd=str(root))

    async def show() -> str:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool("kanban_show", {"task_id": board["other"]})
                return "".join(getattr(part, "text", "") for part in result.content)

    text = asyncio.run(asyncio.wait_for(show(), 60))
    assert not _is_refused(text), text[:300]
    assert "UNRELATED-SECRET" in text


@pytest.mark.parametrize("provider, base", [
    ("anthropic", "https://api.anthropic.com"),
    ("openai-codex", "https://chatgpt.com/backend-api/codex"),
    ("lmstudio", "http://127.0.0.1:1234/v1"),
    ("ollama", "http://192.168.1.20:11434/v1"),
])
def test_trusted_or_local_worker_keeps_full_read(board, monkeypatch, provider, base):
    _provider(monkeypatch, provider, base)
    out = json.loads(_show(board, board["other"]))
    assert out["task"]["id"] == board["other"]
    assert json.loads(_attachments(board["other"]))["ok"] is True


def test_fallback_to_a_cloud_in_the_middle_of_the_run_is_restricted(board, monkeypatch):
    agent = _provider(monkeypatch, "openai-codex", "https://chatgpt.com/backend-api/codex")
    assert not _is_refused(_show(board, board["other"]))
    agent.provider, agent.base_url = "custom", "http://127.0.0.1:18083/v1"
    assert _is_refused(_show(board, board["other"]))


def test_own_card_of_a_cloud_worker_leaves_out_recent_work(board, monkeypatch):
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    conn = kbc.connect()
    try:
        old = kb.create_task(conn, title="older card", assignee="test-worker")
        kb.claim_task(conn, old)
        kb.complete_task(conn, old, summary="OLDER-CARD-TEXT")
    finally:
        conn.close()
    _provider(monkeypatch, "openai-codex")
    assert "OLDER-CARD-TEXT" in _show(board, board["worker"])
    _provider(monkeypatch, "openrouter", "https://openrouter.ai/api/v1")
    raw = _show(board, board["worker"])
    assert "OLDER-CARD-TEXT" not in raw and "PARENT-RESULT" in raw


CUSTOM = {"custom_providers": [{"name": "relay", "base_url": "http://127.0.0.1:18083/v1"},
                               {"name": "qwen4", "base_url": "http://127.0.0.1:8002/v1"}]}


@pytest.mark.parametrize("pin, model, fallbacks, whole_board", [
    (None, {"provider": "openai-codex"}, [], True),
    ("qwen4", {"provider": "openai-codex"}, [], True),
    ("relay", {"provider": "openai-codex"}, [], False),  # the pin decides, not the profile
    ("openrouter", {"provider": "openai-codex"}, [], False),
    (None, {"provider": "qwen4"}, [{"provider": "openai-codex", "model": "m"}], True),
    (None, {"provider": "qwen4"}, [{"provider": "relay", "model": "m"}], False),
    (None, {}, [], False),
])
def test_spawn_prompt_scope(board, pin, model, fallbacks, whole_board):
    from hermes_cli.kanban_read_scope import launch_reads_board
    assert launch_reads_board(pin, {**CUSTOM, "model": model, "fallback_providers": fallbacks}) is whole_board


@pytest.mark.parametrize("pin, older_text_in_prompt", [(None, True), ("openrouter", False)])
def test_start_prompt_of_a_claimed_card_follows_its_pin(board, monkeypatch, pin, older_text_in_prompt):
    """The gateway builds the spawn context; only the launch-policy assembly behind it is stubbed."""
    from dataclasses import dataclass

    from gateway import session_kanban
    from hermes_cli import kanban_db as kb
    from hermes_cli import kanban_db_connect as kbc
    from hermes_cli.profiles import resolve_profile_env

    @dataclass(frozen=True)
    class Policy:
        source: str = "cli"
        platform: str = "cli"
        toolsets: tuple = ()
        request_json: str = "{}"
        kanban_json: str = ""

    conn = kbc.connect()
    try:
        old = kb.create_task(conn, title="older card", assignee="default")
        kb.claim_task(conn, old)
        kb.complete_task(conn, old, summary="OLDER-CARD-TEXT")
        card = kb.create_task(conn, title="new card", assignee="default")
        if pin:
            conn.execute("UPDATE tasks SET provider_override=? WHERE id=?", (pin, card))
            conn.commit()
        task = kb.claim_task(conn, card)
    finally:
        conn.close()
    home = resolve_profile_env("default")
    connection = SimpleNamespace(
        native_owner=True, authority=SimpleNamespace(profile_id=home),
        actor=SimpleNamespace(capabilities={"session:create"}, profile_id=home))
    monkeypatch.setattr(session_kanban, "kanban_launch_policy", lambda *a, **kw: Policy())
    params = {"board": "default", "task_id": card, "run_id": task.current_run_id, "claim_lock": task.claim_lock}
    policy, _ = session_kanban.build_kanban_policy(connection, params, {"model": {"provider": "openai-codex"}})
    prompt = json.loads(policy.kanban_json)["context"]
    assert "new card" in prompt
    assert ("OLDER-CARD-TEXT" in prompt) is older_text_in_prompt


def test_unknown_provider_is_restricted(board, monkeypatch):
    _provider_unknown(monkeypatch)
    assert _is_refused(_show(board, board["other"]))
    assert json.loads(_show(board, board["worker"]))["task"]["id"] == board["worker"]


def test_chat_without_dispatcher_env_is_unchanged(board, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    _provider(monkeypatch, "openrouter", "https://openrouter.ai/api/v1")
    out = json.loads(_show(board, board["other"]))
    assert out["task"]["id"] == board["other"]
