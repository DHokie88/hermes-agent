"""Keyless local endpoints and clamped MCP names are normal: neither may warn."""
import json
import logging

import pytest


@pytest.mark.parametrize("base_url, warns", [
    ("http://127.0.0.1:8002/v1", False),
    ("https://llm.example.com/v1", True),
])
def test_missing_key_warns_only_for_remote_endpoints(tmp_path, monkeypatch, caplog, base_url, warns):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(json.dumps({
        "providers": {"boxed": {"name": "Boxed", "api": base_url, "default_model": "m"}}}))
    from agent.auxiliary_client import resolve_provider_client
    with caplog.at_level(logging.WARNING):
        client, _ = resolve_provider_client("boxed", "m")
    assert client is not None
    assert ("no resolvable api_key" in caplog.text) is warns


def test_clamped_mcp_name_does_not_warn(caplog):
    from tools.mcp.schema import mcp_prefixed_tool_name
    with caplog.at_level(logging.WARNING):
        name = mcp_prefixed_tool_name("cloudflare", "log_noise_" + "x" * 80)
    assert len(name) <= 64
    assert not caplog.records
