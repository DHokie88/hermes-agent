"""Operator opt-out gate for external secret sources (t_c10edbf5): ``HERMES_NO_SECRETS`` / ``--no-secrets``.

ADDITIVE-ONLY scope per the PM decision on t_c10edbf5: with neither gate present the default
behavior is unchanged (enabled sources resolve at startup exactly as before, status lines and
all). With either gate present, NO external source is fetched, no value is applied, no
``applied N secret`` status line prints, and the home is not marked applied.

Synthetic env only: the source below is an in-process stub registered in the secret-source
registry; no real vault, no ``op``/``bws`` invocation, no secret value is read.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

from agent.secret_sources import registry as reg
from agent.secret_sources.base import SECRET_SOURCE_API_VERSION, FetchResult, SecretSource

STUB_KEY = "TESTVAULT_API_KEY"
STUB_VALUE = "***"


class _StubVault(SecretSource):
    """In-process bulk source: records fetches, supplies one synthetic value."""

    api_version = SECRET_SOURCE_API_VERSION
    name = "testvault"
    label = "Test Vault"
    shape = "bulk"

    fetches = 0

    def fetch(self, cfg, home_path):
        type(self).fetches += 1
        return FetchResult(secrets={STUB_KEY: STUB_VALUE})


@pytest.fixture
def vault_home(tmp_path, monkeypatch):
    """An isolated home with one enabled synthetic source; clean gates; empty registry."""
    from hermes_cli import env_loader

    reg._reset_registry_for_tests()
    monkeypatch.setattr(reg, "_ensure_builtin_sources", lambda: None)
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        "secrets:\n  sources: [testvault]\n  testvault:\n    enabled: true\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("HERMES_NO_SECRETS", raising=False)
    monkeypatch.delenv(STUB_KEY, raising=False)
    monkeypatch.setattr(sys, "argv", ["hermes"])
    _StubVault.fetches = 0
    assert reg.register_source(_StubVault(), replace=True)
    env_loader.reset_secret_source_cache()
    yield home
    os.environ.pop(STUB_KEY, None)
    os.environ.pop("HERMES_NO_SECRETS", None)
    reg._reset_registry_for_tests()
    env_loader.reset_secret_source_cache()


def _load(home):
    from hermes_cli.env_loader import load_hermes_dotenv

    return load_hermes_dotenv(hermes_home=home)


# ---------------------------------------------------------------------------
# Default behavior is UNCHANGED (additive-only contract)
# ---------------------------------------------------------------------------


def test_without_gate_the_source_applies_as_before(vault_home, capsys):
    _load(vault_home)

    assert os.environ.get(STUB_KEY) == STUB_VALUE
    assert _StubVault.fetches == 1
    assert "Test Vault: applied 1 secret" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe", "2"])
def test_falsy_or_unknown_env_values_do_not_gate(vault_home, monkeypatch, value):
    """An unset/falsy/unknown HERMES_NO_SECRETS can never change behavior."""
    monkeypatch.setenv("HERMES_NO_SECRETS", value)
    _load(vault_home)

    assert os.environ.get(STUB_KEY) == STUB_VALUE
    assert _StubVault.fetches == 1


# ---------------------------------------------------------------------------
# HERMES_NO_SECRETS env gate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", ["1", "true", "TRUE", "True", "yes", "on", " true "])
def test_truthy_env_gate_skips_vault_entirely(vault_home, capsys, monkeypatch, value):
    monkeypatch.setenv("HERMES_NO_SECRETS", value)
    _load(vault_home)

    assert STUB_KEY not in os.environ
    assert _StubVault.fetches == 0  # the vault is never even fetched
    assert "applied" not in capsys.readouterr().err  # no status line leaks into output


def test_env_gate_holds_for_a_read_only_subcommand_argv(vault_home, capsys, monkeypatch):
    """The discovery-command shape from the t_e788a0ec finding: env gate + read-only argv."""
    monkeypatch.setenv("HERMES_NO_SECRETS", "1")
    monkeypatch.setattr(sys, "argv", ["hermes", "profile", "list"])
    _load(vault_home)

    assert STUB_KEY not in os.environ
    assert _StubVault.fetches == 0
    assert "applied" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# --no-secrets argv gate (works before argparse: import-time dotenv load)
# ---------------------------------------------------------------------------


def test_no_secrets_flag_in_argv_skips_vault(vault_home, capsys, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["hermes", "--no-secrets", "profile", "list"])
    _load(vault_home)

    assert STUB_KEY not in os.environ
    assert _StubVault.fetches == 0
    assert "applied" not in capsys.readouterr().err


def test_flag_anywhere_in_argv_gates_before_argparse_can_reject_it(vault_home, monkeypatch):
    """Even a position the subcommand parser would reject: the vault is never touched first."""
    monkeypatch.setattr(sys, "argv", ["hermes", "profile", "list", "--no-secrets"])
    _load(vault_home)

    assert STUB_KEY not in os.environ
    assert _StubVault.fetches == 0


def test_argv_scan_ignores_the_program_name(vault_home, monkeypatch):
    """A literal '--no-secrets' as argv[0] (argv[0] is the program) must not gate."""
    monkeypatch.setattr(sys, "argv", ["--no-secrets"])
    _load(vault_home)

    assert os.environ.get(STUB_KEY) == STUB_VALUE
    assert _StubVault.fetches == 1


# ---------------------------------------------------------------------------
# hydrate / readiness paths honor the same gate
# ---------------------------------------------------------------------------


def test_hydrate_is_gated(vault_home, monkeypatch):
    from hermes_cli.env_loader import hydrate_profile_secret_sources

    monkeypatch.setenv("HERMES_NO_SECRETS", "1")
    assert hydrate_profile_secret_sources(vault_home) == {}
    assert _StubVault.fetches == 0

    # Not marked applied: once the gate is gone the same home resolves normally.
    monkeypatch.delenv("HERMES_NO_SECRETS")
    assert hydrate_profile_secret_sources(vault_home) == {STUB_KEY: STUB_VALUE}
    assert _StubVault.fetches == 1


def test_secret_sources_ready_is_true_under_the_gate(vault_home, monkeypatch):
    from hermes_cli.env_loader import secret_sources_ready

    monkeypatch.setenv("HERMES_NO_SECRETS", "1")
    assert secret_sources_ready(vault_home) is True


# ---------------------------------------------------------------------------
# The predicate itself
# ---------------------------------------------------------------------------


def test_predicate_env_and_argv(monkeypatch):
    from hermes_cli._early_recovery import external_secrets_suppressed

    monkeypatch.delenv("HERMES_NO_SECRETS", raising=False)
    monkeypatch.setattr(sys, "argv", ["hermes", "profile", "list"])
    assert external_secrets_suppressed() is False

    monkeypatch.setenv("HERMES_NO_SECRETS", "yes")
    assert external_secrets_suppressed() is True
    monkeypatch.delenv("HERMES_NO_SECRETS")

    monkeypatch.setattr(sys, "argv", ["hermes", "--no-secrets", "--version"])
    assert external_secrets_suppressed() is True


def test_predicate_does_not_gate_the_update_skip(monkeypatch):
    """The two skip predicates stay independent: --no-secrets is not the updater's gate."""
    from hermes_cli import _early_recovery as er

    monkeypatch.delenv("HERMES_NO_SECRETS", raising=False)
    monkeypatch.setattr(sys, "argv", ["hermes", "--no-secrets", "update"])
    assert er.external_secrets_suppressed() is True
    # argv[1:2] is "--no-secrets", not "update": the updater's own gate is NOT tripped by the flag.
    assert er._should_skip_external_secret_sources() is False
    monkeypatch.setattr(sys, "argv", ["hermes", "update"])
    assert er.external_secrets_suppressed() is False
    assert er._should_skip_external_secret_sources() is True


# ---------------------------------------------------------------------------
# CLI surface: the top-level parser accepts --no-secrets
# ---------------------------------------------------------------------------


def test_top_level_parser_accepts_no_secrets():
    from hermes_cli._parser import build_top_level_parser

    parser, _subparsers, _chat = build_top_level_parser()
    args = parser.parse_args(["--no-secrets", "chat"])
    assert args.no_secrets is True

    args = parser.parse_args(["chat"])
    assert args.no_secrets is False


def test_no_secrets_is_not_a_value_taking_flag():
    """Parity contract: store_true flags stay out of the value-flag sets argv scanners use."""
    from hermes_cli._parser import top_level_value_flag_sets

    required, optional = top_level_value_flag_sets()
    assert "--no-secrets" not in required
    assert "--no-secrets" not in optional