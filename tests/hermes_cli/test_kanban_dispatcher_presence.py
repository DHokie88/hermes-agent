"""The "will anything dispatch this board?" warning reads the dispatching gateway's config.

The dispatcher is machine-wide: it runs inside the gateway that serves the default root, and its
singleton lock and the board live under ``kanban_home()``. The warning must therefore judge
``kanban.dispatch_in_gateway`` from that root's config.yaml, not from the calling profile's, which
opts out of dispatch on purpose in many profiles.
"""

from pathlib import Path

import pytest

import gateway.status as gateway_status
from gateway import host_rendezvous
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


def _fake_gateway(monkeypatch, *homes: Path) -> None:
    """A live gateway (pid 4242) for exactly these homes; every other home has none."""
    pid_files = {home / "gateway.pid" for home in homes}
    monkeypatch.setattr(gateway_status, "get_running_pid", lambda path=None, **k: 4242 if path in pid_files else None)
    monkeypatch.setattr(gateway_status, "multiplexer_liveness_for_profile", lambda home: None)


def test_profile_opt_out_does_not_warn_when_root_gateway_dispatches(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=True)
    _write_config(profile, dispatch=False)  # the caller's own, deliberate opt-out
    _fake_gateway(monkeypatch, root)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is True
    assert message == "gateway pid=4242, dispatch enabled"


def test_warns_when_dispatching_root_gateway_has_dispatch_off(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=False)
    _write_config(profile, dispatch=True)  # caller's setting must not hide the real one
    _fake_gateway(monkeypatch, root)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is False
    assert message.startswith(GATEWAY_RUNNING_BUT_OFF)
    assert str(root / "config.yaml") in message


def test_no_gateway_keeps_the_present_message(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=True)
    _write_config(profile, dispatch=True)
    _fake_gateway(monkeypatch)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is False
    assert message.startswith(NO_GATEWAY)
    assert "hermes gateway start" in message


def test_missing_dispatch_key_defaults_to_dispatching(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=None)  # no kanban section: DEFAULT_CONFIG says dispatch on
    _write_config(profile, dispatch=False)
    _fake_gateway(monkeypatch, root)

    running, _ = kanban_cli._check_dispatcher_presence()

    assert running is True


def test_unreadable_root_config_stays_silent(layout, monkeypatch):
    root, profile = layout
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.yaml").write_text("kanban: [unclosed\n", encoding="utf-8")
    _write_config(profile, dispatch=False)
    _fake_gateway(monkeypatch, root)

    assert kanban_cli._check_dispatcher_presence() == (True, "")


@pytest.mark.parametrize("root_gateway_runs", [False, True])
def test_profile_with_its_own_dispatching_gateway_does_not_warn(layout, monkeypatch, root_gateway_runs):
    root, profile = layout
    _write_config(root, dispatch=False)
    _write_config(profile, dispatch=True)
    _fake_gateway(monkeypatch, profile, *([root] if root_gateway_runs else []))

    assert kanban_cli._check_dispatcher_presence() == (True, "gateway pid=4242, dispatch enabled")


def test_profile_gateway_with_dispatch_off_names_the_profile_config(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=True)  # on, but no gateway runs there
    _write_config(profile, dispatch=False)
    _fake_gateway(monkeypatch, profile)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is False
    assert str(profile / "config.yaml") in message


def test_dashboard_profile_argument_is_the_home_that_is_asked(layout, monkeypatch):
    root, _ = layout
    other = root / "profiles" / "other"
    _write_config(root, dispatch=True)
    _write_config(other, dispatch=True)
    _fake_gateway(monkeypatch, other)

    assert kanban_cli._check_dispatcher_presence(other)[0] is True
    assert kanban_cli._check_dispatcher_presence()[0] is False


def test_multiplexed_profile_follows_the_root_setting(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=False)
    _write_config(profile, dispatch=True)
    _fake_gateway(monkeypatch)
    monkeypatch.setattr(
        gateway_status, "multiplexer_liveness_for_profile",
        lambda home: (4242, {}) if home == profile else None)

    running, message = kanban_cli._check_dispatcher_presence()

    assert running is False
    assert str(root / "config.yaml") in message


@pytest.mark.parametrize("host_dispatches", [True, False])
def test_multiplexer_hosted_by_a_named_profile_follows_that_profiles_setting(
        layout, monkeypatch, tmp_path, host_dispatches):
    root, _ = layout
    host_home = root / "profiles" / "host"
    _write_config(root, dispatch=not host_dispatches)  # the host never reads this one
    _write_config(host_home, dispatch=host_dispatches)
    monkeypatch.setenv("HERMES_GATEWAY_LOCK_DIR", str(tmp_path / "locks"))
    # A real host lock and record naming this process as the multiplexer launched from host_home.
    role = host_rendezvous.ROLE_GATEWAY
    host_rendezvous.claim_host_lock(role)
    try:
        assert host_rendezvous.publish_record(role, profiles=("default", "host", "hb"), home=str(host_home))
        running, message = kanban_cli._check_dispatcher_presence()
    finally:
        host_rendezvous.release_host_lock(role)

    assert running is host_dispatches
    assert (str(host_home / "config.yaml") in message) is not host_dispatches


def test_failed_probe_claims_nothing(layout, monkeypatch):
    root, profile = layout
    _write_config(root, dispatch=False)
    _write_config(profile, dispatch=False)

    def broken(*args, **kwargs):
        raise OSError("probe failed")

    monkeypatch.setattr(gateway_status, "get_running_pid", broken)

    assert kanban_cli._check_dispatcher_presence() == (True, "")
