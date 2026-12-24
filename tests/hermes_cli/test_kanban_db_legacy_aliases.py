"""Legacy import paths that existed before the kanban_db split must keep resolving.

Each name is re-exported from the module that carried it before the split. The check runs in a
fresh interpreter for every module-first entry point, because the kanban_db modules import each
other in a cycle and a re-export can break only when a particular module loads first.
"""

import subprocess
import sys

import pytest

from hermes_cli import kanban_db, kanban_db_dispatch


_LEGACY_ALIASES = [
    ("hermes_cli.kanban_db", "unlink_files_older_than", "utils", "unlink_files_older_than"),
    ("hermes_cli.kanban_db_dispatch", "Path", "pathlib", "Path"),
    ("hermes_cli.kanban_db_dispatch", "project_root_str", "hermes_cli._startup_fast", "project_root_str"),
]

_ENTRY_MODULES = [
    "hermes_cli.kanban_db",
    "hermes_cli.kanban_db_dispatch",
    "hermes_cli.kanban_db_spawn",
    "hermes_cli.kanban_db_reports",
    "hermes_cli.kanban_db_workspace",
    "hermes_cli.kanban_db_connect",
]


def test_legacy_aliases_resolve_to_original_objects_in_process():
    import importlib

    for mod_name, attr, origin_mod, origin_attr in _LEGACY_ALIASES:
        mod = importlib.import_module(mod_name)
        origin = importlib.import_module(origin_mod)
        assert getattr(mod, attr) is getattr(origin, origin_attr), f"{mod_name}.{attr}"


@pytest.mark.parametrize("entry", _ENTRY_MODULES)
def test_legacy_aliases_resolve_when_module_loads_first(entry):
    lines = [f"import {entry}"]
    for mod_name, attr, origin_mod, origin_attr in _LEGACY_ALIASES:
        lines.append(f"import {mod_name} as _m")
        lines.append(f"import {origin_mod} as _o")
        lines.append(f"assert _m.{attr} is _o.{origin_attr}, '{mod_name}.{attr}'")
    code = "\n".join(lines) + "\n"
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        stdin=subprocess.DEVNULL,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_legacy_alias_objects_are_the_live_objects_not_copies():
    # Patching the origin must be visible through the legacy path (no copied snapshot).
    from hermes_cli import _startup_fast

    assert kanban_db_dispatch.project_root_str is _startup_fast.project_root_str
    assert kanban_db_dispatch.Path.__module__ == "pathlib"
    assert callable(kanban_db.unlink_files_older_than)
