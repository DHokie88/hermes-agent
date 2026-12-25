"""A turn that starts on a vision model and falls back mid-turn to a text-only one.

The fallback never receives the pixels, so ``vision_analyze`` must take the caption route for it
instead of answering "already attached" or refusing a repeat of an image it never saw.
"""
from __future__ import annotations

import json

import pytest

from agent.image_routing import build_native_content_parts
from hermes_cli.config import get_config_path
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, ToolCall
from tools import vision_tools, vision_tools_history_budget as budget

PIL = pytest.importorskip("PIL.Image")

CAPTION = "CAPTION: a plain red square"


@pytest.fixture
def captions(monkeypatch):
    """Stand-in for the auxiliary vision model; records every caption request."""
    calls: list[str] = []

    async def fake(image_url, user_prompt, model=None, **_kw):
        calls.append(image_url)
        return json.dumps({"success": True, "analysis": CAPTION})

    monkeypatch.setattr(vision_tools, "vision_analyze_tool", fake)
    with budget._repeat_lock:
        budget._repeat_counts.clear()
    return calls


def _run(tmp_path, primary_script, fallback_script, *, extra_config=""):
    image = tmp_path / "photo.png"
    PIL.new("RGB", (64, 64), (200, 40, 40)).save(image)
    parts, _skipped = build_native_content_parts("What is in this picture?", [str(image)])
    script = lambda calls: [ToolCall("vision_analyze", {"image_url": str(image), "question": "what?", **c})
                            if c is not None else Error(429, "rate limit exceeded") for c in calls]
    with FakeLLMServer(script(primary_script) + ([Text("done")] if not fallback_script else [])) as first, \
            FakeLLMServer(script(fallback_script) + [Text("done")]) as second:
        config = get_config_path()
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(
            f"model: {{provider: custom, default: fake-vision, base_url: '{first.base_url}'}}\n"
            "providers:\n  custom:\n    models:\n"
            "      fake-vision: {supports_vision: true, context_length: 128000}\n"
            "      fake-text: {supports_vision: false, context_length: 128000}\n" + extra_config,
            encoding="utf-8")
        agent = AIAgent(
            provider="custom", model="fake-vision", base_url=first.base_url, api_key="k1",
            fallback_model=[{"provider": "custom", "model": "fake-text",
                             "base_url": second.base_url, "api_key": "k2"}],
            enabled_toolsets=["vision"], quiet_mode=True, skip_context_files=True, skip_memory=True)
        result = agent.run_conversation(parts)
        return result, first.main_requests(), second.main_requests()


def _tool_results(requests):
    return [m["content"] for m in requests[-1]["messages"] if m["role"] == "tool"]


def test_text_only_fallback_gets_a_description_not_already_attached(tmp_path, captions):
    result, first, second = _run(tmp_path, [None], [{}])

    assert result["final_response"] == "done"
    assert first and '"image_url"' in json.dumps(first[0]["messages"])
    assert '"image_url"' not in json.dumps([r["messages"] for r in second])
    answer = _tool_results(second)[-1]
    assert "already attached" not in answer
    assert CAPTION in answer


def test_image_only_the_first_model_saw_is_not_a_repeat(tmp_path, captions):
    crop = {"region": [0, 0, 32, 32]}
    _result, _first, second = _run(
        tmp_path, [crop, None], [crop], extra_config="vision:\n  max_calls_per_image: 1\n")

    answer = _tool_results(second)[-1]
    assert "refused" not in answer
    assert CAPTION in answer


def test_vision_model_without_a_switch_still_sees_the_attachment(tmp_path, captions):
    _result, first, second = _run(tmp_path, [{}], [])

    assert not second and not captions
    assert "already attached natively" in _tool_results(first)[-1]
