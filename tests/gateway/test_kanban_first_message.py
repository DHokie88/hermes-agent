"""A card worker's first message holds its card; its ``kanban_show`` marks what is still there unchanged."""
import json

import pytest

from agent.conversation_compression import _reset_read_dedup_caches
from agent.delegation_context import delegated_child_context
from gateway import session_kanban
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from hermes_cli.kanban_first_message import IN_FIRST_MESSAGE
from tools import kanban_tools

BODY = "CARD-BODY " + "b" * 200 + "\n\nLAST STEP"
COMMENT = "OLD-COMMENT " + "c" * 200
PARENT = "PARENT-RESULT " + "p" * 200


class _Agent:
    """Runs *turn* where the model would act on the first message."""

    session_id = "s1"

    def __init__(self, turn):
        self.turn = turn

    def run_conversation(self, message, conversation_history=None, turn_author=None):
        self.turn(message)
        return {"completed": True, "final_response": "done", "messages": []}


@pytest.fixture
def card(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr("agent.skill_commands.build_preloaded_skills_prompt", lambda *a, **k: ("", [], []))
    monkeypatch.setattr(kanban_tools, "_live_route_reads_board", lambda: True)
    kb.init_db()
    with connect_closing() as conn:
        parent = kb.create_task(conn, title="p", assignee="other")
        kb.claim_task(conn, parent)
        assert kb.complete_task(conn, parent, summary=PARENT)
        tid = kb.create_task(conn, title="c", body=BODY, assignee="default", parents=[parent])
        kb.add_comment(conn, tid, "ace", COMMENT)
        task = kb.claim_task(conn, tid)
        assert task is not None
        context = kb.build_worker_context(conn, tid)
    monkeypatch.setenv("HERMES_KANBAN_TASK", tid)

    def run(turn):
        session_kanban._run_task_turns(_Agent(turn), {"text": f"work kanban task {tid}"}, [], {
            "task_id": tid, "context": context, "goal_text": f"c\n\n{BODY}", "skills": [], "goal_mode": False})
    yield tid, run
    _reset_read_dedup_caches("s1")


def _show(**args):
    out = kanban_tools._handle_show(args)
    return out, json.loads(out)


def test_card_text_is_in_first_message_and_not_again_in_show(card):
    _tid, run = card

    def turn(message):
        out, shown = _show()
        for text in ("CARD-BODY", "LAST STEP", "OLD-COMMENT", "PARENT-RESULT"):
            assert (message + out).count(text) == 1, text
            assert text in message  # a worker that never calls kanban_show has the whole card
        assert shown["task"]["body"] == shown["comments"][0]["body"]
        assert shown["task"]["body"] in shown["worker_context"]  # the mark is explained
        assert "Parent task results" in shown["worker_context"]
    run(turn)


def test_show_returns_what_the_first_message_no_longer_holds(card):
    tid, run = card

    def turn(_message):
        with connect_closing() as conn, kb.write_txn(conn):
            conn.execute("UPDATE tasks SET body = ? WHERE id = ?", (BODY.removesuffix("\n\nLAST STEP"), tid))
        with connect_closing() as conn:
            kb.add_comment(conn, tid, "ace", "NEW-COMMENT " + BODY)
        _out, shown = _show()
        # Edited or added since: whole, also where the new text is a piece of the old one.
        assert shown["task"]["body"] == BODY.removesuffix("\n\nLAST STEP")
        assert shown["comments"][1]["body"] == "NEW-COMMENT " + BODY
        assert shown["comments"][0]["body"] != COMMENT

        with delegated_child_context():  # a subagent never saw the worker's first message
            assert _show(task_id=tid)[1]["comments"][0]["body"] == COMMENT

        _reset_read_dedup_caches("s1")  # the first message may have been summarized away
        out, shown = _show()
        assert shown["comments"][0]["body"] == COMMENT and "PARENT-RESULT" in out
        assert "first message" not in out
    run(turn)


def test_mark_line_present_when_a_text_is_marked(card):
    _tid, run = card

    def turn(message):
        _out, shown = _show()
        assert shown["task"]["body"] == IN_FIRST_MESSAGE  # the body was really marked
        assert f"Texts marked {IN_FIRST_MESSAGE}" in shown["worker_context"]
    run(turn)


def test_no_mark_line_when_nothing_is_marked(card):
    tid, run = card

    def turn(message):
        # Everything the first message held is changed since, so nothing may be marked.
        with connect_closing() as conn, kb.write_txn(conn):
            conn.execute("UPDATE tasks SET body = ? WHERE id = ?", (BODY + " EDITED", tid))
            conn.execute("UPDATE task_comments SET body = ? WHERE task_id = ?", (COMMENT + " EDITED", tid))
            conn.execute("UPDATE task_runs SET summary = 'CHANGED-SUMMARY'")
        _out, shown = _show()
        assert shown["task"]["body"] == BODY + " EDITED"  # the body came back whole, unmarked
        assert "Texts marked" not in shown["worker_context"]
    run(turn)
