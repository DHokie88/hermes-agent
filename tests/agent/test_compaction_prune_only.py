"""A compaction that pruning old tool results already settles calls no summary model.

Most of a tool-heavy session is old tool output, which the no-LLM prune shortens. When that alone brings the
request clearly below the trigger and the middle is small, the middle stays as it is: a summary would cost
minutes on a slow model, lose detail and often be longer than what it replaces. Anything else summarizes as
before, and the rewrite is never repeated for a sliver (each one breaks the prompt cache).
"""

import json
import os
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import prepared_compaction as pc
from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.model_metadata import estimate_messages_tokens_rough
from agent.prepared_compaction import PreparedCompaction
from persistence.conversation.messages import TranscriptRead, TranscriptView
from tests.fixtures.storage_read import conversation, transcript_rows
from tests.fixtures.storage_seed import seed_messages, seed_session
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

OVERHEAD = 15_000  # system prompt and tool schemas: in the request, never in the message list


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    return tmp_path


def _round(i, chars, say="reading"):
    cid = f"call_{i}"
    return [
        {"role": "assistant", "content": f"step {i}: {say}", "tool_calls": [{"id": cid, "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": f"f{i}.py"})}}]},
        {"role": "tool", "tool_call_id": cid, "content": f"file {i}\n" + f"{chr(97 + i % 26)} x1 " * (chars // 5)},
    ]


LARGE = "a long finding " * 3_000  # over 10% of the trigger on its own


def _session(rounds=28, middle_say="reading", middle_chars=300):
    """One running turn: a brief, a few small early rounds (round 1 is the middle), then large tool results."""
    msgs = [{"role": "user", "content": "audit the made-up module"}]
    for i in range(rounds):
        chars = 16_000 if i >= 4 else middle_chars if i == 1 else 300
        msgs += _round(i, chars, middle_say if i == 1 else "reading")
    return msgs


def _compressor(**kwargs):
    with patch("agent.context_compressor.get_model_context_length", return_value=131_072):
        c = ContextCompressor(model="test/model", quiet_mode=True, **kwargs)
        assert c.context_length == 131_072
    c._session_id = "s1"
    return c


def _request(msgs):
    return estimate_messages_tokens_rough(msgs) + OVERHEAD


def _summary_model():
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Goal\nAudit.\n## Progress\nRead files."
    return patch("agent.context_compressor.call_llm", return_value=response)


def _assert_pairs_whole(msgs):
    calls = [call["id"] for m in msgs for call in m.get("tool_calls") or ()]
    assert calls and calls == [m["tool_call_id"] for m in msgs if m["role"] == "tool"]


def test_large_tool_results_and_a_small_middle_commit_without_a_model_call(home):
    from run_agent import AIAgent

    msgs = _session()
    with patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}):
        db = storage_handle(home)
        seed_session(db, "s1", "cli", model="test/model")
        seed_messages(db, "s1", *msgs)
        agent = AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model", quiet_mode=True,
                        persistence=db, session_id="s1", skip_context_files=True, skip_memory=True)
    c = agent.context_compressor = _compressor()
    c.bind_session_state(agent._session_db, "s1", persistence=db)
    agent._compression_feasibility_checked = True
    agent.compression_in_place = True
    held = conversation(db, "s1")
    middle = slice(*c._plan_compaction_window(held)[2:])
    assert _request(held) >= c.threshold_tokens and middle.start < middle.stop
    with _summary_model() as model:
        out, _ = agent._compress_context(held, "sys", approx_tokens=_request(held), trigger="post_tool")

    assert model.call_count == 0
    assert _request(out) < c.threshold_tokens * 0.85
    assert len(out) == len(msgs)
    _assert_pairs_whole(out)
    assert [m["content"] for m in out[middle]] == [m["content"] for m in msgs[middle]]
    assert not any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out)
    assert [m["content"] for m in conversation(db, "s1")] == [m["content"] for m in out]
    # Each stored original is superseded by its carried copy, so no turn is shown or recalled twice.
    stored = transcript_rows(db, "s1", TranscriptRead(view=TranscriptView.ALL))
    assert len(stored) == 2 * len(msgs) and not any(row.get("compacted") for row in stored)
    # Only tool results were shortened, and each names its byte-exact original.
    shortened = [i for i, m in enumerate(out) if m["content"] != msgs[i]["content"]]
    assert shortened and all(out[i]["role"] == "tool" and "cache/pruned/" in out[i]["content"] for i in shortened)
    assert {msgs[i]["content"] for i in shortened} <= {p.read_text() for p in (home / "cache" / "pruned").iterdir()}
    telemetry = c._last_compression_telemetry
    assert (telemetry["method"], telemetry["prellm_skip_count"]) == ("deterministic_prune", 1)

    # Next turn: the provider's count is under the trigger, so nothing asks for a second rewrite.
    c.update_from_response({"prompt_tokens": _request(out), "completion_tokens": 10})
    assert not c.should_compress(_request(out + _round(90, 300)))
    assert c._ineffective_compression_count == 0 and not c._refill_watch._marginal


@pytest.mark.parametrize("why", ["large_middle", "pruning_not_enough", "archive_write_failed", "last_rewrite_did_not_clear"])
def test_the_model_still_summarizes_when_pruning_does_not_settle_it(why):
    c = _compressor()
    msgs = _session(middle_say=LARGE if why == "large_middle" else "reading")
    tokens = _request(msgs)
    if why == "pruning_not_enough":  # a system prompt and tool schemas no prune can shrink
        tokens += int(c.threshold_tokens * 0.85)
    c._ineffective_compression_count = int(why == "last_rewrite_did_not_clear")
    failed = patch("tools.results.write_pruned_original", return_value=None)
    with _summary_model() as model, failed if why == "archive_write_failed" else patch.dict({}):
        out = c.compress(msgs, current_tokens=tokens)
    if why == "last_rewrite_did_not_clear":  # the older rule for a struck session: drop, no model
        assert c._last_compression_telemetry["method"] == "deterministic_fallback"
    else:
        assert model.call_count
    assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out)


@pytest.mark.parametrize("kwargs", [{"force": True}, {"bypass_cooldown": True}, {"focus_topic": "x"}, {"fresh_summary": True}])
def test_a_requested_summary_or_a_provider_overflow_still_gets_one(kwargs):
    c, msgs = _compressor(), _session()
    with _summary_model() as model:
        out = c.compress(msgs, current_tokens=_request(msgs), **kwargs)
    assert model.call_count
    assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out)


def test_a_pruned_session_that_refills_is_summarized_instead_of_pruned_for_a_sliver():
    c, msgs = _compressor(proactive_prune_tokens=8_000), _session(middle_chars=20_000)
    with _summary_model() as model:
        out = c.compress(msgs, current_tokens=_request(msgs))
        assert model.call_count == 0
        assert c.prune_tool_results_only(out, current_tokens=_request(out)) == (out, 0)  # its runway starts here too
        # Back at the trigger with nothing new to prune: a second prune-only rewrite would buy nothing.
        c.compress(out, current_tokens=c.threshold_tokens)
        assert model.call_count


def test_an_earlier_summary_stays_and_feeds_the_next_one():
    # The summarized session's recent rounds are small, so they are the next compaction's small middle.
    c, msgs = _compressor(), _session() + [row for i in range(30, 40) for row in _round(i, 300)]
    with _summary_model():
        first = c.compress(msgs, current_tokens=_request(msgs), force=True)
    (handoff,) = [m["content"] for m in first if m.get(COMPRESSED_SUMMARY_METADATA_KEY)]
    grown = first + [row for i in range(40, 66) for row in _round(i, 16_000)]

    later = _compressor()  # a fresh process knows the summary only from its row
    with _summary_model() as model:
        out = later.compress(grown, current_tokens=_request(grown))
        assert model.call_count == 0
        assert [m["content"] for m in out if m.get(COMPRESSED_SUMMARY_METADATA_KEY)] == [handoff]
        assert [m["role"] for m in out] == [m["role"] for m in grown]
        _assert_pairs_whole(out)
        later.compress(out, current_tokens=_request(out), force=True)
    assert "Read files." in str(model.call_args)


def test_no_summary_is_prepared_or_waited_for_when_pruning_will_do():
    def host(messages):
        c = _compressor()
        c.prepared_compaction = PreparedCompaction()
        c.last_prompt_tokens = c.threshold_tokens - 1
        agent = SimpleNamespace(context_compressor=c, compression_enabled=True, api_mode="chat_completions")
        return c, pc.maybe_prepare(agent, messages, origin="tool-batch")

    msgs = _session()
    with _summary_model() as model:
        c, started = host(msgs)
        assert started is None and model.call_count == 0
        _, started = host(_session(middle_say=LARGE))  # a middle worth a summary is still prepared ahead
        started.join(20)
        assert model.call_count

    # A pass that began before the large results arrived is cancelled, not waited for.
    start, end = c._plan_compaction_window(msgs)[2:]
    running = pc._PendingPass(pc._Window("s1", start, end, pc.prefix_identities(msgs, end)))
    c.prepared_compaction._pending = running
    done = threading.Thread(target=c.compress, args=(msgs,), kwargs={"current_tokens": _request(msgs)}, daemon=True)
    done.start()
    done.join(20)
    assert not done.is_alive() and running.cancelled.is_set() and c.prepared_compaction._pending is None
    assert c._last_compression_telemetry["method"] == "deterministic_prune"


def test_an_idle_or_message_count_compaction_still_summarizes_though_pruning_would_settle_it():
    # Below the trigger the caller asked for a summary (idle, message count): pruning alone is not enough then.
    c, msgs = _compressor(), _session()
    with _summary_model() as model:
        out = c.compress(msgs, current_tokens=c.threshold_tokens - 1_000)
    assert model.call_count
    assert any(m.get(COMPRESSED_SUMMARY_METADATA_KEY) for m in out)
