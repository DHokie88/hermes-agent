"""Idle exit and the kanban board: a due card holds only a gateway whose own dispatcher acts on it."""
import pytest

from gateway import run_idle_exit
from hermes_cli import kanban_db
from hermes_cli.kanban_db_connect import connect_closing


@pytest.fixture
def running_card(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_KANBAN_DISPATCH_IN_GATEWAY", raising=False)
    monkeypatch.setattr(kanban_db, "list_boards", lambda include_archived=False: [{"slug": "default"}])
    monkeypatch.setattr(kanban_db, "kanban_db_path", lambda board=None: home / "kanban.db")
    with connect_closing(home / "kanban.db") as conn:
        tid = kanban_db.create_task(conn, title="left behind", assignee="default")
        conn.execute("UPDATE tasks SET status = 'running' WHERE id = ?", (tid,))
        conn.commit()
    return home


def test_a_due_card_holds_the_gateway_that_dispatches_it(running_card):
    assert run_idle_exit._kanban_busy() == "kanban work on board default"


def test_a_due_card_does_not_hold_a_gateway_with_its_dispatcher_off_in_config(running_card):
    (running_card / "config.yaml").write_text("kanban:\n  dispatch_in_gateway: false\n", encoding="utf-8")
    assert run_idle_exit._kanban_busy() is None


def test_a_due_card_does_not_hold_a_gateway_with_its_dispatcher_off_in_the_environment(running_card, monkeypatch):
    monkeypatch.setenv("HERMES_KANBAN_DISPATCH_IN_GATEWAY", "off")
    assert run_idle_exit._kanban_busy() is None
