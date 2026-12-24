"""The ``kanban_db`` modules import each other in a cycle, so each must load when it is the first one in.

A name re-exported at a module's tail is missing while that module is still loading; which import
breaks depends on the entry point, and a test process that already holds the cycle cannot see it.
"""

import subprocess
import sys

import pytest


@pytest.mark.parametrize("module", [
    "kanban_db",
    "kanban_db_connect",
    "kanban_db_dispatch",
    "kanban_db_reports",
    "kanban_db_spawn",
    "kanban_db_workspace",
])
def test_module_loads_first_and_old_paths_share_the_moved_objects(module):
    code = (
        f"import hermes_cli.{module}\n"
        "from hermes_cli import kanban_db, kanban_db_dispatch, kanban_db_reports, kanban_db_spawn\n"
        "assert kanban_db_dispatch._default_spawn is kanban_db_spawn._default_spawn\n"
        "assert kanban_db._worker_terminal_timeout_env is kanban_db_spawn._worker_terminal_timeout_env\n"
        "assert kanban_db.list_runs is kanban_db_reports.list_runs\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                            stdin=subprocess.DEVNULL, check=False)
    assert result.returncode == 0, result.stderr
