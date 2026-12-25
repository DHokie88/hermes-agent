"""Give a direct pytest run the temp dir ``scripts/run_tests.sh`` uses when the inherited one changes results."""
from __future__ import annotations

import atexit
import os
import tempfile
from pathlib import Path

from hermes_constants import SCRATCH_TMP_ENV_VARS

_USER_DIRS = (Path("/home"), Path("/Users"))


def location_leaks_into_tests(base: Path) -> bool:
    """Whether a ``tmp_path`` below *base* is judged by where *base* is, not by what a test put there.

    Below a git work tree, a "no repository" fixture finds that repository (and loads its AGENTS.md):
    a home directory kept in git does this to every temp dir under it. Below ``/home`` or ``/Users``,
    the container backends read any path as a host path (``terminal_backends.config._is_host_cwd``).
    Below ``$HOME``, command approval reads it as ``~/...`` (``approval.detection.home_fold``).
    """
    real = base.resolve()
    return (any(real.is_relative_to(root) for root in (*_USER_DIRS, Path.home().resolve()))
            or any((parent / ".git").exists() for parent in (real, *real.parents)))


def leave_leaking_temp_dir() -> None:
    """Point TMPDIR (hence ``tmp_path``) at a fresh directory below the runner's disk root, removed at
    exit, when the inherited temp dir leaks into tests. An explicit ``--basetemp`` still wins, and a host
    whose disk root leaks as well keeps what it has."""
    if not location_leaks_into_tests(Path(tempfile.gettempdir())):
        return
    from scripts import run_tests_parallel as runner

    root = runner._runner_scratch_root()
    if location_leaks_into_tests(Path(root)):
        return
    runner._sweep_killed_run_roots(root)
    run_dir = tempfile.mkdtemp(prefix="d-", dir=root)
    for key in SCRATCH_TMP_ENV_VARS:
        os.environ.pop(key, None)
    os.environ["TMPDIR"] = run_dir
    tempfile.tempdir = None
    owner = os.getpid()  # a forked child that exits normally must not delete its parent's directory
    atexit.register(lambda: os.getpid() == owner and runner._rmtree_force(run_dir))
