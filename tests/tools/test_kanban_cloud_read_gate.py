"""A dispatcher worker on a cloud provider (not local, openai-codex, anthropic) may read only its
own card and the results of its direct parents through kanban_show / kanban_attachments.
Chats and workers on trusted or local providers keep full read access."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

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
        parent = kb.create_task(conn, title="parent card", assignee="other-profile")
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
    import hermes_cli.runtime_provider as rp

    def fake(**_kw):
        return {"provider": provider, "base_url": base_url}
    monkeypatch.setattr(rp, "resolve_runtime_provider", fake)


def _provider_raises(monkeypatch):
    import hermes_cli.runtime_provider as rp

    def fake(**_kw):
        raise RuntimeError("no provider configured")
    monkeypatch.setattr(rp, "resolve_runtime_provider", fake)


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
    assert _is_refused(_attachments(board["parent"]))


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


def test_unknown_provider_is_restricted(board, monkeypatch):
    _provider_raises(monkeypatch)
    assert _is_refused(_show(board, board["other"]))
    assert json.loads(_show(board, board["worker"]))["task"]["id"] == board["worker"]


def test_chat_without_dispatcher_env_is_unchanged(board, monkeypatch):
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    _provider(monkeypatch, "openrouter", "https://openrouter.ai/api/v1")
    out = json.loads(_show(board, board["other"]))
    assert out["task"]["id"] == board["other"]
