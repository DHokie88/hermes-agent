"""A managed worker stores the loop guard's output on a result that finished ahead of an earlier call.

A worker's agent writes through ``RuntimeSessionStore``, the client of the gateway that owns the session file, and
holds only a reader beside it. A concurrent result that finishes ahead of an earlier call is stored at once and observed
by the guardrail when it joins the transcript, so the guard's warning or stub is a rewrite of a stored row.

Real: the concurrent executor, the guardrail, the worker store with its journal and the owner's receipt transaction on
a SQLite file. Faked: the RPC hop (the receipt transaction is called in-process), ``_invoke_tool`` and result spilling
(``_Batch``).
"""

import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.runtime_session_store import RuntimeSessionStore
from persistence_assembly import open_persistence_reader
from session_rules.turns import _DB_PERSISTED_MARKER
from tests.agent.test_parallel_tool_incremental_persistence import (
    _SAME, _Batch, _calls, _fresh_tool_rows, _live_tool_rows,
)
from tests.agent.test_tool_call_incremental_persistence import _make_agent
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tests.gateway.fixtures.storage_handles import storage_handle
from tests.waiting import wait_until
from tools.results import PERSISTED_OUTPUT_TAG, BudgetConfig

_FAILED = '{"error": "Path not found"}'


@pytest.fixture
def worker(tmp_path):
    """``start(calls)`` gives ``(agent, owner, messages)``: a worker's agent on session ``w`` that holds the turn, with
    the user row and the request for *calls* stored."""
    owner = storage_handle(tmp_path)
    seed_session(owner, "w", "kanban", model="test/model")
    scope = dict(epoch=owner.runtime.begin_epoch(instance_id="gateway"), execution_id="worker", session_id="w",
                 generation=0)
    owner.worker_executions.register(**scope, kind="compute", adoption_secret="private")
    store = RuntimeSessionStore(lambda _method, **params: owner.worker_executions.persist_operation(**params),
                                scope, tmp_path / "outbox", {})
    with open_persistence_reader(tmp_path / "state.db") as reader:
        def start(calls):
            agent = _make_agent(tmp_path / "agent-home")
            agent._session_db, agent.persistence, agent.session_id = store, reader, "w"
            agent._session_db_created, agent._persist_disabled = True, False
            assert store.try_acquire_session_turn_lease("w", "worker-turn")
            agent._active_session_turn_lease_holder = "worker-turn"
            messages = [{"role": "user", "content": "search them all"},
                        {"role": "assistant", "content": "", "tool_calls": [dict(c) for c in calls]}]
            assert agent._flush_messages_to_session_db(messages) is not False
            return agent, owner, messages
        yield start
    store._outbox_owner.close()


def _rows_while_a_runs(tmp_path, count):
    wait_until(lambda: len(_fresh_tool_rows(tmp_path, "w")) == count, what="the results that finished ahead durable")


def _write(owner, sql, *params):
    raw_holder(owner)._execute_write(lambda conn: conn.execute(sql, params))


def _refusal(caplog):
    (line,) = [r.getMessage() for r in caplog.records if "its row stays as saved" in r.getMessage()]
    return line


def test_a_warning_on_a_failure_that_finished_ahead_is_stored_and_sent(tmp_path, worker, caplog):
    # A runs; B and C failed ahead of it. In call order C is the third failure, the one the guard warns on.
    calls = _calls("A", "B", "C")
    for call in calls:
        call["function"]["arguments"] = json.dumps({"query": call["id"]})
    agent, _owner, messages = worker(calls)
    with caplog.at_level(logging.INFO), _Batch(agent, messages, calls=calls, result=lambda _cid: _FAILED) as batch:
        _rows_while_a_runs(tmp_path, 2)
        batch.finish()

    live = _live_tool_rows(messages)
    assert [call_id for call_id, _content in live] == ["call_A", "call_B", "call_C"]
    assert "[Tool loop warning: same_tool_failure_warning; count=3" in live[2][1]
    assert sorted(_fresh_tool_rows(tmp_path, "w")) == sorted(live)
    assert "its row stays as saved" not in caplog.text


def test_a_compaction_between_the_stored_row_and_the_rewrite_leaves_one_active_row(tmp_path, worker, caplog):
    # The review's untested path. B and C are stored ahead of A (moment one); the owner then compacts the session with
    # a watermark captured before they arrived, so they are the concurrent tail the compaction clones; only then the
    # guard's warning rewrites the stored rows (moment two). The rewrite must land on the compaction's clone: one
    # active row per call, equal to the live row -- never a second row, and never a refusal.
    calls = _calls("A", "B", "C")
    for call in calls:
        call["function"]["arguments"] = json.dumps({"query": call["id"]})
    agent, _owner, messages = worker(calls)
    watermark = agent._session_db.get_active_message_watermark("w")  # the user row and the request, nothing else yet
    with caplog.at_level(logging.INFO), _Batch(agent, messages, calls=calls, result=lambda _cid: _FAILED) as batch:
        _rows_while_a_runs(tmp_path, 2)
        # B and C finished above the watermark: the compaction archives their originals and clones them (one summary,
        # two clones), leaving the clones the rewrite's target.
        assert agent._session_db.archive_and_compact(
            "w", [{"role": "user", "content": "summary"}], watermark=watermark, held_for_cas=messages) == 3
        batch.finish()

    live = _live_tool_rows(messages)
    assert [call_id for call_id, _content in live] == ["call_A", "call_B", "call_C"]
    assert "[Tool loop warning: same_tool_failure_warning; count=3" in live[2][1]
    fresh = _fresh_tool_rows(tmp_path, "w")
    assert sorted(fresh) == sorted(live)  # every live row has exactly one active twin, equal to it
    assert sorted(call_id for call_id, _content in fresh) == ["call_A", "call_B", "call_C"]  # one active row per call
    assert "its row stays as saved" not in caplog.text


def test_a_stub_for_a_repeat_that_finished_ahead_is_stored_and_later_writes_continue(tmp_path, worker):
    calls = _calls("A", "B")
    agent, _owner, messages = worker(calls)
    with _Batch(agent, messages, calls=calls, result=lambda _cid: _SAME) as batch:
        _rows_while_a_runs(tmp_path, 1)
        batch.finish()

    live = _live_tool_rows(messages)
    assert "byte-identical" in live[1][1] and _SAME not in live[1][1]
    assert sorted(_fresh_tool_rows(tmp_path, "w")) == sorted(live)

    # The live row carries its new stored version: compaction, which refuses a row another writer changed, takes it.
    assert messages[-1][_DB_PERSISTED_MARKER]
    messages.append({"role": "assistant", "content": "done"})
    assert agent._flush_messages_to_session_db(messages) is True
    assert agent._session_db.archive_and_compact(
        "w", [{"role": "user", "content": "summary"}], held_for_cas=messages) == 1
    assert _fresh_tool_rows(tmp_path, "w") == []


def test_a_row_another_writer_changed_keeps_that_text_and_the_log_says_so(tmp_path, worker, caplog):
    calls = _calls("A", "B")
    agent, owner, messages = worker(calls)
    with caplog.at_level(logging.INFO), _Batch(agent, messages, calls=calls, result=lambda _cid: _SAME) as batch:
        _rows_while_a_runs(tmp_path, 1)
        _write(owner, "UPDATE messages SET content = 'REDACTED' WHERE tool_call_id = ?", "call_B")
        batch.finish()

    assert dict(_fresh_tool_rows(tmp_path, "w"))["call_B"] == "REDACTED"
    assert _SAME in dict(_live_tool_rows(messages))["call_B"]
    assert "another writer changed" in _refusal(caplog)
    messages.append({"role": "assistant", "content": "done"})  # the refusal does not stop later writes
    assert agent._flush_messages_to_session_db(messages) is True


def test_a_worker_whose_turn_was_taken_over_leaves_the_row_and_the_log_says_so(tmp_path, worker, caplog):
    calls = _calls("A", "B")
    agent, owner, messages = worker(calls)
    observe = agent._append_guardrail_observation

    def taken_over_before_the_rewrite(*args, tool_call_id="", **kwargs):
        if tool_call_id == "call_B":  # A and B are stored; B's rewrite is next
            _write(owner, "UPDATE session_turn_leases SET holder = 'someone-else'")
        return observe(*args, tool_call_id=tool_call_id, **kwargs)

    agent._append_guardrail_observation = taken_over_before_the_rewrite
    with caplog.at_level(logging.INFO), _Batch(agent, messages, calls=calls, result=lambda _cid: _SAME) as batch:
        _rows_while_a_runs(tmp_path, 1)
        batch.finish()

    live = _live_tool_rows(messages)
    assert _SAME in live[1][1]
    assert sorted(_fresh_tool_rows(tmp_path, "w")) == sorted(live)
    assert "lease" in _refusal(caplog)


def test_a_turn_budget_stub_leaves_the_full_text_in_the_workers_row(tmp_path, worker, caplog):
    # The gateway's own rewrite keeps the replaced text as an archived row; the worker's cannot, so the budget's stub,
    # whose full text is stored nowhere else in the session, is not written over it.
    calls = [SimpleNamespace(id=c["id"], type="function", function=SimpleNamespace(**c["function"]))
             for c in _calls("A", "B")]
    agent, _owner, messages = worker(_calls("A", "B"))
    budget = BudgetConfig(default_result_size=100_000, turn_budget=6_000, preview_size=64)
    bodies = {"call_A": "A" * 4_000, "call_B": "B" * 4_000}
    with (caplog.at_level(logging.INFO), patch("agent.tool_executor._budget_for_agent", return_value=budget),
          patch.object(agent, "_invoke_tool", side_effect=lambda _n, _a, _t, call_id, **_kw: bodies[call_id])):
        agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=calls), messages, "task-1")

    assert any(PERSISTED_OUTPUT_TAG in content for _call_id, content in _live_tool_rows(messages))
    assert all(bodies[call_id] in content for call_id, content in _fresh_tool_rows(tmp_path, "w"))
    assert "cannot keep the replaced text" in caplog.text
