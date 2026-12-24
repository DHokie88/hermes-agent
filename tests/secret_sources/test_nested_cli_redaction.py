"""A secret hydrated by a nested ``hermes`` CLI must stay masked in the agent that launched it.

An agent's terminal tool can run another ``hermes`` command. That child resolves its own
``secrets:`` sources and registers the values for exact-value redaction in ITS process; the parent
is what sends the child's output to the model. These tests run the real chain: ``terminal_tool`` ->
a real child doing the CLI's own startup -> the real 1Password source -> the parent's tool-result
message. Only the ``op`` binary is a stub, and every value is synthetic.
"""

from __future__ import annotations

import json
import os
import shlex
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from agent import redact_secret_sources
from agent.tool_dispatch_helpers import make_tool_result_message
from hermes_cli import env_loader
from hermes_constants import hermes_home_key, reset_hermes_home_override, set_hermes_home_override
from tests.e2e.core._pending_fixes import known_failure
from tools.terminal_tool import terminal_tool

pytestmark = pytest.mark.platforms("posix")  # the stub ``op`` is a shell script

REPO = Path(__file__).resolve().parents[2]
NAME = "NESTED_VENDOR_TOKEN"
# No vendor prefix and no KEY= context: only the exact-value registry can recognise these.
VALUE = "mxq7Tpl2vRw9Kd"
ROTATED = "Zr4kWq8mNp2xHb"

# ``hermes_cli.main`` hydrates at import, as every ``hermes`` command does. The child then prints the
# value bare (what a debug print or a third-party tool's error does) and whether it masks it itself.
CHILD = f"""
import os
import hermes_cli.main
from agent.redact_secret_sources import redact_secret_source_values
value = os.environ[{NAME!r}]
print("child-cli:", hermes_cli.main.__file__)
print("child-masks-it:", value not in redact_secret_source_values(value))
print("echoed", value)
"""

GAP = "t_3073fabb: a nested CLI's hydrated secrets never reach the parent's redaction registry"
LEAK = "nested value reached the parent's model context"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(redact_secret_sources, "_VALUES_BY_HOME", {})
    env_loader.reset_secret_source_cache()
    environ_before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(environ_before)
    env_loader.reset_secret_source_cache()


@contextmanager
def _agent_of(home: Path):
    """This process as the agent serving *home*, started the way every entry point starts."""
    token = set_hermes_home_override(str(home))
    try:
        env_loader.load_hermes_dotenv(hermes_home=home)
        yield
    finally:
        reset_hermes_home_override(token)


def _home(tmp_path: Path, name: str, *, vault: Path | None = None) -> Path:
    """A profile home; with *vault*, one whose 1Password source supplies that file's content."""
    home = tmp_path / name
    home.mkdir()
    config = "{}\n"
    if vault is not None:
        op = home / "op"
        op.write_text(f"#!/bin/sh\ncat {shlex.quote(str(vault))}\n", encoding="utf-8")
        op.chmod(0o755)
        config = json.dumps({"secrets": {"onepassword": {
            "enabled": True, "binary_path": str(op), "cache_ttl_seconds": 0,
            "env": {NAME: "op://synthetic/item/field"}}}})
    (home / "config.yaml").write_text(config, encoding="utf-8")
    return home


def _vault(tmp_path: Path) -> Path:
    vault = tmp_path / "vault-value"
    vault.write_text(VALUE + "\n", encoding="utf-8")
    return vault


def _run_nested_cli(home: Path) -> str:
    """What the parent sends its model after its terminal tool ran a ``hermes`` child on *home*."""
    command = f"HERMES_HOME={shlex.quote(str(home))} {shlex.quote(sys.executable)} -c {shlex.quote(CHILD)}"
    result = terminal_tool(command, workdir=str(REPO), timeout=120, force=True)
    wire = make_tool_result_message("terminal", result, "call_1")["content"]
    # The child must have hydrated and registered the value, or the parent's result proves nothing.
    assert json.loads(result)["exit_code"] == 0, result
    assert "1Password: applied 1 secret" in wire
    assert "child-masks-it: True" in wire
    # The venv may hold an editable install of another checkout; the child must import this one.
    assert f"child-cli: {REPO / 'hermes_cli' / 'main.py'}" in wire
    return wire


def test_parent_that_hydrated_the_same_value_masks_the_nested_output(tmp_path):
    # Protected today, by the parent's OWN fetch: nothing comes back from the child.
    home = _home(tmp_path, "shared", vault=_vault(tmp_path))
    with _agent_of(home):
        assert f"echoed {redact_secret_sources.REDACTED_SECRET_SOURCE_VALUE}" in _run_nested_cli(home)


def test_value_only_the_nested_cli_hydrated_is_masked_in_the_parent(tmp_path):
    child_home = _home(tmp_path, "child", vault=_vault(tmp_path))
    parent_home = _home(tmp_path, "parent")
    with _agent_of(parent_home):
        wire = _run_nested_cli(child_home)
        registered = redact_secret_sources.secret_source_values(hermes_home_key())
        with known_failure(LEAK, GAP):
            assert VALUE not in wire, f"{LEAK} (in parent registry: {VALUE in registered})"


def test_value_rotated_after_the_parent_started_is_masked_in_the_parent(tmp_path):
    vault = _vault(tmp_path)
    home = _home(tmp_path, "shared", vault=vault)
    with _agent_of(home):
        vault.write_text(ROTATED + "\n", encoding="utf-8")
        wire = _run_nested_cli(home)
        registered = redact_secret_sources.secret_source_values(hermes_home_key())
        assert VALUE in registered  # the parent still masks the value it started with
        with known_failure(LEAK, GAP):
            assert ROTATED not in wire, f"{LEAK} (in parent registry: {ROTATED in registered})"
