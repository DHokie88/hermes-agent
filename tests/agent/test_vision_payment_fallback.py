"""A picture never goes to a payment/discovery fallback that is not known to take images."""
import pytest

from agent import auxiliary_client as ac


@pytest.fixture
def discovery(monkeypatch):
    ac._reset_aux_unhealthy_cache()
    # Hermetic: no catalog probe (network); only the explicit config declarations decide.
    monkeypatch.setattr("agent.image_routing._VISION_PROBES", [])
    cfg = {"providers": {
        "openrouter": {"models": {"text-model": {"supports_vision": False}}},
        "nous": {"models": {"vision-model": {"supports_vision": True}}},
    }}
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", lambda *a, **k: cfg)
    monkeypatch.setattr(ac, "_discovery_chain_allowed", lambda *a, **k: True)
    monkeypatch.setattr(ac, "_get_provider_chain", lambda: [
        ("openrouter", lambda: (object(), "text-model")),
        ("nous", lambda: (object(), "vision-model")),
    ])
    yield
    ac._reset_aux_unhealthy_cache()


def test_vision_payment_fallback_skips_text_only_discovery_model(discovery):
    _client, model, label = ac._try_payment_fallback("paid-provider", "vision", reason="payment error")
    assert (label, model) == ("nous", "vision-model")


def test_vision_payment_fallback_gives_no_candidate_when_none_sees(monkeypatch, discovery):
    monkeypatch.setattr(ac, "_get_provider_chain", lambda: [("openrouter", lambda: (object(), "text-model"))])
    assert ac._try_payment_fallback("paid-provider", "vision", reason="payment error") == (None, None, "")


def test_other_tasks_keep_the_payment_fallback_unchanged(discovery):
    _client, model, label = ac._try_payment_fallback("paid-provider", "compression", reason="payment error")
    assert (label, model) == ("openrouter", "text-model")
