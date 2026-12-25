"""A picture never goes to a main-chain fallback that is not known to take images."""
import importlib

import pytest

TEXT = {"provider": "text-relay", "model": "text-model"}
UNKNOWN = {"provider": "unknown-relay", "model": "unknown-model"}
SEES = {"provider": "vision-relay", "model": "vision-model"}


@pytest.fixture
def pick(monkeypatch):
    # import_module reads sys.modules; other test files reload these modules, and then the attribute on the
    # package (what a dotted monkeypatch path or "from agent import" finds) is another copy.
    ac = importlib.import_module("agent.auxiliary_client")
    config = importlib.import_module("hermes_cli.config")
    ac._reset_aux_unhealthy_cache()
    resolved = []

    def _pick(task, *chain):
        cfg = {"fallback_providers": list(chain), "providers": {
            "text-relay": {"base_url": "http://127.0.0.1:9/v1", "models": {"text-model": {"supports_vision": False}}},
            "unknown-relay": {"base_url": "http://127.0.0.1:9/v1", "models": {"unknown-model": {}}},
            "vision-relay": {"base_url": "http://127.0.0.1:9/v1", "models": {"vision-model": {"supports_vision": True}}}}}
        monkeypatch.setattr(config, "load_config_readonly", lambda *a, **k: cfg)

        def _resolve(entry):
            resolved.append(entry["model"])
            return object(), entry["model"]

        monkeypatch.setattr(ac, "_resolve_fallback_entry", _resolve)
        return ac._try_main_fallback_chain(task, "first", reason="rate limit")[1], resolved

    yield _pick
    ac._reset_aux_unhealthy_cache()


def test_vision_passes_over_text_only_and_unknown_models(pick):
    assert pick("vision", TEXT, UNKNOWN, SEES) == ("vision-model", ["vision-model"])


@pytest.mark.parametrize("entry", [TEXT, UNKNOWN])
def test_vision_gets_no_candidate_when_none_is_known_to_see(pick, entry):
    assert pick("vision", entry) == (None, [])


@pytest.mark.parametrize("entry", [TEXT, UNKNOWN])
def test_other_tasks_still_use_the_chain_in_order(pick, entry):
    assert pick("compression", entry, SEES)[0] == entry["model"]
