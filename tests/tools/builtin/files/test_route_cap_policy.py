"""Route read-cap policy wiring (kanban t_3caed4d7): synthetic fixtures only.

The production policy module that connects the candidate's registry
(t_d5be2c6b) to the pinned private standby lane:

* the policy registers + selects the cap for ``aorus-qwen-standby`` and
  clears the selection for every other provider (legacy budget unchanged);
* an end-to-end read under the policy is capped and annotated, while the same
  read under a non-policy provider keeps the legacy behaviour;
* the policy is idempotent and tracks provider changes across tool rounds,
  which is the shape ``Agent._execute_tool_calls`` applies it in.
"""

import json

import pytest

from tools.builtin.files import route_read_caps as rrc
from tools.builtin.files.route_cap_policy import (
    ROUTE_READ_CAP_POLICY, apply_route_read_cap_policy)
from tools.builtin.files.tool import read_file_tool


def _j(raw: str) -> dict:
    return json.loads(raw)


def _bind_local(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))


@pytest.fixture(autouse=True)
def _clean_route_registry():
    """Keep the module-level registry clean across tests (candidate convention)."""
    rrc.clear_route_read_caps()
    rrc.select_read_route(None)
    yield
    rrc.clear_route_read_caps()
    rrc.select_read_route(None)


def test_policy_table_shape():
    # The Phase 3 contract lane is the only policy entry, at the reviewed cap.
    assert ROUTE_READ_CAP_POLICY == {"aorus-qwen-standby": 6000}


def test_policy_registers_and_selects_standby():
    apply_route_read_cap_policy("aorus-qwen-standby")
    assert rrc.registered_route_read_caps() == {"aorus-qwen-standby": 6000}
    assert rrc.active_read_route() == "aorus-qwen-standby"
    assert rrc.route_cap_active() is True
    assert rrc.resolve_read_cap_chars(lambda: 100_000) == 6000


def test_policy_is_idempotent():
    apply_route_read_cap_policy("aorus-qwen-standby")
    apply_route_read_cap_policy("aorus-qwen-standby")
    assert rrc.registered_route_read_caps() == {"aorus-qwen-standby": 6000}
    assert rrc.active_read_route() == "aorus-qwen-standby"


def test_policy_deselects_other_providers():
    apply_route_read_cap_policy("aorus-qwen-standby")
    apply_route_read_cap_policy("qwen4")
    assert rrc.active_read_route() is None
    assert rrc.route_cap_active() is False
    assert rrc.resolve_read_cap_chars(lambda: 100_000) == 100_000
    # The standby registration stays (harmless: selection is what applies it),
    # and a later round on the standby route restores the cap.
    apply_route_read_cap_policy("aorus-qwen-standby")
    assert rrc.route_cap_active() is True


def test_policy_none_and_blank_deselect():
    apply_route_read_cap_policy("aorus-qwen-standby")
    apply_route_read_cap_policy(None)
    assert rrc.active_read_route() is None
    apply_route_read_cap_policy("aorus-qwen-standby")
    apply_route_read_cap_policy("   ")
    assert rrc.active_read_route() is None
    assert rrc.route_cap_active() is False


def test_e2e_policy_capped_read_and_legacy_other_route(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "big.txt"
    # ~44k chars: the shape of the read that grew vault run 1359 to 37k+.
    lines = [f"entry-{i:04d} " + ("payload-data " * 12) for i in range(1, 401)]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    assert len(target.read_text(encoding="utf-8")) > 40_000

    apply_route_read_cap_policy("aorus-qwen-standby")
    capped = _j(read_file_tool(str(target), task_id="t3c-policy"))
    assert capped.get("error") is None, capped
    assert capped.get("route_capped") is True
    assert capped.get("read_route") == "aorus-qwen-standby"
    assert len(capped["content"]) <= 6000
    assert capped.get("truncated") is True
    assert "offset=" in capped.get("hint", "")

    # Continuation: the named resume works and serves a distinct page.
    page2 = _j(read_file_tool(str(target), offset=capped["next_offset"],
                              task_id="t3c-policy2"))
    assert not page2.get("error"), page2
    assert len(page2["content"]) <= 6000
    assert page2["content"] != capped["content"]

    # The same file under a non-policy provider: legacy profile-wide budget,
    # byte-for-byte behaviour (no route annotation, whole file served).
    apply_route_read_cap_policy("qwen4")
    legacy = _j(read_file_tool(str(target), task_id="t3c-legacy"))
    assert legacy.get("error") is None, legacy
    assert "route_capped" not in legacy
    assert len(legacy["content"]) > 6000


def test_policy_custom_prefixed_identity_matches():
    # The runtime may present the configured lane under its keyed custom
    # identity (hermes_cli.providers' stable-custom form, or the collapse the
    # registry applies elsewhere). The same route must still get its cap,
    # registered and selected under the exact pid the session reports.
    apply_route_read_cap_policy("custom:aorus-qwen-standby")
    assert rrc.registered_route_read_caps() == {"custom:aorus-qwen-standby": 6000}
    assert rrc.active_read_route() == "custom:aorus-qwen-standby"
    assert rrc.route_cap_active() is True
    assert rrc.resolve_read_cap_chars(lambda: 100_000) == 6000


def test_policy_unrelated_custom_provider_deselects():
    # Stripping the prefix must not create false matches: an unrelated custom
    # provider still deselects (legacy budget), and the standby cap restores
    # only when the standby identity returns.
    apply_route_read_cap_policy("aorus-qwen-standby")
    apply_route_read_cap_policy("custom:other-lane")
    assert rrc.active_read_route() is None
    assert rrc.route_cap_active() is False
    apply_route_read_cap_policy("aorus-qwen-standby")
    assert rrc.route_cap_active() is True


def test_e2e_prefixed_identity_capped_read(monkeypatch, tmp_path):
    _bind_local(monkeypatch, tmp_path)
    target = tmp_path / "big.txt"
    lines = [f"entry-{i:04d} " + ("payload-data " * 12) for i in range(1, 401)]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")

    apply_route_read_cap_policy("custom:aorus-qwen-standby")
    capped = _j(read_file_tool(str(target), task_id="t3c-prefixed"))
    assert capped.get("error") is None, capped
    assert capped.get("route_capped") is True
    assert capped.get("read_route") == "custom:aorus-qwen-standby"
    assert len(capped["content"]) <= 6000
    assert capped.get("truncated") is True
