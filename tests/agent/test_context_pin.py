"""``model.context_length`` is a visible pin: one warning when it disagrees with the advertised
window, and a ``(pinned)`` label wherever the window is rendered (#66168)."""
import logging

import pytest

from agent import context_pin
from agent.context_pin import context_pin_suffix, is_context_pinned, warn_once_on_pin_disagreement


def test_pin_disagreement_warns_once_and_keeps_pin(monkeypatch, caplog):
    monkeypatch.setattr(context_pin, "_warned_pins", set())
    monkeypatch.setattr(context_pin, "advertised_context_length", lambda model, base_url="": 200_000)
    with caplog.at_level(logging.WARNING, logger="agent.context_pin"):
        assert warn_once_on_pin_disagreement("claude-sonnet-4", "", 999_000) is True
        # Second session start in the same process: silent.
        assert warn_once_on_pin_disagreement("claude-sonnet-4", "", 999_000) is False
        # Control: a pin that matches the advertised window is not a disagreement.
        assert warn_once_on_pin_disagreement("claude-sonnet-4", "", 200_000) is False
    warnings = [r for r in caplog.records if r.name == "agent.context_pin" and r.levelno >= logging.WARNING]
    assert len(warnings) == 1


def test_family_catch_all_is_not_an_advertisement(monkeypatch, caplog):
    # 2026-12-25 field report: a local server answers 1,048,576 for "qwen4", but the
    # "qwen" family catch-all in DEFAULT_CONTEXT_LENGTHS guesses 131,072 and the warning
    # told the user to remove the correct 1M pin. A catch-all is our own guess for the
    # family, not something the provider advertises: no warning may fire from it.
    from agent import model_metadata
    monkeypatch.setattr(
        model_metadata, "get_cached_context_length",
        lambda model, base_url, **kw: None)
    monkeypatch.setattr(model_metadata, "_load_model_metadata_disk_cache", dict)
    monkeypatch.setattr(context_pin, "_warned_pins", set())
    with caplog.at_level(logging.WARNING, logger="agent.context_pin"):
        assert context_pin.warn_once_on_pin_disagreement(
            "qwen4", "http://127.0.0.1:8002/v1", 1_048_576) is False
    assert not [r for r in caplog.records
                if r.name == "agent.context_pin" and r.levelno >= logging.WARNING]


def test_endpoint_learned_window_still_warns(monkeypatch, caplog):
    # The value learned on THIS endpoint is a real source: if it disagrees with the pin,
    # the warning stays even when the model name only hits the family catch-all.
    from agent import model_metadata
    monkeypatch.setattr(
        model_metadata, "get_cached_context_length",
        lambda model, base_url, **kw: 131_072)
    monkeypatch.setattr(model_metadata, "_load_model_metadata_disk_cache", dict)
    monkeypatch.setattr(context_pin, "_warned_pins", set())
    with caplog.at_level(logging.WARNING, logger="agent.context_pin"):
        assert context_pin.warn_once_on_pin_disagreement(
            "qwen4", "http://127.0.0.1:8002/v1", 1_048_576) is True
    assert len([r for r in caplog.records
                if r.name == "agent.context_pin" and r.levelno >= logging.WARNING]) == 1


def test_exact_catalog_name_still_warns(monkeypatch, caplog):
    # "qwen3.6-plus" is an exact catalog name (1,048,576). A pin that disagrees with a
    # real catalog entry is still warned about — only family catch-alls go quiet.
    from agent import model_metadata
    monkeypatch.setattr(
        model_metadata, "get_cached_context_length",
        lambda model, base_url, **kw: None)
    monkeypatch.setattr(model_metadata, "_load_model_metadata_disk_cache", dict)
    monkeypatch.setattr(context_pin, "_warned_pins", set())
    with caplog.at_level(logging.WARNING, logger="agent.context_pin"):
        assert context_pin.warn_once_on_pin_disagreement(
            "qwen3.6-plus", "", 200_000) is True
    assert len([r for r in caplog.records
                if r.name == "agent.context_pin" and r.levelno >= logging.WARNING]) == 1


@pytest.mark.parametrize("model, expected", [
    ("qwen/qwen3.6-plus", 1_048_576),  # bare catalog name behind an org prefix
    ("anthropic/claude-opus-4-6", 1_000_000),  # and in the other version spelling
    ("deepseek-ai/DeepSeek-V3.2", None),  # the resolver never reaches that mixed-case row
    ("deepseek-v3.2", None),
    ("zai-org/GLM-5", 204_800),  # what the resolver uses: the bare "glm-5" row
    ("qwen/qwen4", None),
    ("local:qwen3.6-plus", 1_048_576),  # provider prefix
])
def test_catalog_name_counts_only_when_exact(monkeypatch, model, expected):
    from agent import model_metadata
    monkeypatch.setattr(model_metadata, "_load_model_metadata_disk_cache", dict)
    assert context_pin.advertised_context_length(model) == expected


def test_catalog_never_advertises_a_number_the_resolver_would_not_use(monkeypatch):
    from agent import model_metadata as mm
    monkeypatch.setattr(mm, "_load_model_metadata_disk_cache", dict)
    for key in mm.DEFAULT_CONTEXT_LENGTHS:
        for model in (key, key.lower(), "vendor/" + key.rsplit("/", 1)[-1]):
            advertised = context_pin.advertised_context_length(model)
            if advertised is not None:
                assert advertised == mm._longest_key_match(mm.DEFAULT_CONTEXT_LENGTHS, model.lower())[1], model


def test_models_dev_entry_is_advertised(monkeypatch):
    from agent import model_metadata
    monkeypatch.setattr(model_metadata, "_load_model_metadata_disk_cache",
                        lambda: {"vendor/model-x": {"context_length": 64_000}})
    assert context_pin.advertised_context_length("vendor/model-x") == 64_000


def test_pinned_label_only_when_shown_value_is_the_pin():
    assert is_context_pinned(999_000, 999_000) is True
    assert context_pin_suffix(999_000, 999_000) == " (pinned)"
    # Route changed / pin dropped, unpinned, or non-int pins never label.
    assert context_pin_suffix(200_000, 999_000) == ""
    assert context_pin_suffix(200_000, None) == ""
    assert context_pin_suffix(1, True) == ""
