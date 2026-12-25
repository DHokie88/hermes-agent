"""The "will anything dispatch this board?" warning reads the dispatching gateway's config.

The dispatcher is machine-wide: it runs inside the gateway that serves the default root, and its
singleton lock and the board live under ``kanban_home()``. The warning must therefore judge
``kanban.dispatch_in_gateway`` from that root's config.yaml, not from the calling profile's, which
opts out of dispatch on purpose in many profiles.
"""

from pathlib import Path

import pytest

import gateway.status as gateway_status
from hermes_cli import kanban as kanban_cli

GATEWAY_RUNNING_BUT_OFF = "Gateway is running but kanban.dispatch_in_gateway=false"
NO_GATEWAY = "No gateway is running"


def _write_config(home: Path, dispatch: bool | None) -> None:
    home.mkdir(parents=True, exist_ok=True)
    if dispatch is None:
        (home / "config.yaml").write_text("model: {}\n", encoding="utf-8")
    else:
        value = "true" if dispatch else "false"
        (home / "config.yaml").write_text(f"kanban:\n  dispatch_in_gateway: {value}\n", encoding="utf-8")


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """Default root (the dispatching gateway's home) plus one named profile as the caller."""
    root = tmp_path / "home" / ".hermes"
    profile = root / "profiles" / "hb"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.delenv("HERMES_KANBAN_HOME", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_DISPATCH_IN_GATEWAY", raising=False)
    profile.mkdir(parents=True, exist_ok=True)
    return root, profile


def _fake_gateway(monkeypatch, pid: int | None) -> None:
    """Stand in for a live gateway process the way the existing liveness tests do."""
    monkeypatch.setattr(gateway_status, "get_running_pid", lambda *a, **k: pid)
    monkeypatch.setattr(gateway_status, "get_running_pid_cached", lambda *a, **k: pid)


def test_profile_opt_out_does_not_warn_when_root_gateway_dispatches(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=True)
    _write_config(profile, dispatch=False)  # the caller's own, deliberate opt-out
    _fake_gateway(monkeypatch, pid=4242)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is True
    assert message == "gateway pid=4242, dispatch enabled"


def test_warns_when_dispatching_root_gateway_has_dispatch_off(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=False)
    _write_config(profile, dispatch=True)  # caller's setting must not hide the real one
    _fake_gateway(monkeypatch, pid=4242)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is False
    assert message.startswith(GATEWAY_RUNNING_BUT_OFF)
    assert str(root / "config.yaml") in message


def test_no_gateway_keeps_the_present_message(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=True)
    _write_config(profile, dispatch=True)
    _fake_gateway(monkeypatch, pid=None)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is False
    assert message.startswith(NO_GATEWAY)
    assert "hermes gateway start" in message


def test_missing_dispatch_key_defaults_to_dispatching(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=None)  # no kanban section: DEFAULT_CONFIG says dispatch on
    _write_config(profile, dispatch=False)
    _fake_gateway(monkeypatch, pid=4242)

    running, _ = kanban_cli._check_dispatcher_presence()

    assert running is True


def test_unreadable_root_config_stays_silent(layout, monkeypatch):
    root, profile = layout
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text("kanban: [unclosed\n", encoding="utf-8")
    _write_config(profile, dispatch=False)
    _fake_gateway(monkeypatch, pid=4242)

    assert kanban_cli._check_dispatcher_presence() == (True, "")
