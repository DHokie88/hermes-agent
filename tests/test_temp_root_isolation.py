"""A temp dir whose location changes test results (a git checkout, ``/home``) is left before collection."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from hermes_constants import SCRATCH_TMP_ENV_VARS
from scripts import run_tests_parallel as runner
from tests._fixtures import temp_root

REPO = Path(__file__).resolve().parent.parent


@pytest.fixture
def inherited(tmp_path, monkeypatch):
    """The inherited temp dir sits below a git work tree, as under a home directory kept in git."""
    inherited = tmp_path / "checkout" / "work" / "tmp"
    inherited.mkdir(parents=True)
    (tmp_path / "checkout" / ".git").mkdir()
    disk_root = tmp_path / "disk-root"
    disk_root.mkdir()
    for key in SCRATCH_TMP_ENV_VARS:
        monkeypatch.setenv(key, str(inherited))
    monkeypatch.setattr(tempfile, "tempdir", None)
    monkeypatch.setattr(runner, "_runner_scratch_root", lambda: str(disk_root))
    return inherited


def test_a_temp_dir_in_a_git_checkout_is_left_until_exit(inherited, tmp_path, monkeypatch):
    at_exit = []
    monkeypatch.setattr(temp_root.atexit, "register", at_exit.append)

    temp_root.leave_leaking_temp_dir()

    moved = Path(tempfile.gettempdir())
    assert moved.parent == tmp_path / "disk-root" and os.environ["TMPDIR"] == str(moved)
    with monkeypatch.context() as forked:
        forked.setattr(temp_root.os, "getpid", lambda: -1)
        at_exit[0]()
    assert moved.is_dir()
    at_exit[0]()
    assert not moved.exists()


def test_the_inherited_temp_dir_stays_when_the_disk_root_is_no_better(inherited, monkeypatch):
    monkeypatch.setattr(runner, "_runner_scratch_root", lambda: str(inherited.parent))

    temp_root.leave_leaking_temp_dir()

    assert tempfile.gettempdir() == str(inherited)


def test_only_a_checkout_or_a_user_home_leaks(inherited, tmp_path, monkeypatch):
    monkeypatch.setattr(temp_root, "_USER_DIRS", (tmp_path.resolve() / "home",))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "account")

    assert temp_root.location_leaks_into_tests(inherited)
    assert temp_root.location_leaks_into_tests(tmp_path / "home" / "me" / "tmp")
    assert temp_root.location_leaks_into_tests(tmp_path / "account" / "tmp")
    assert not temp_root.location_leaks_into_tests(tmp_path / "srv" / "tmp")


@pytest.mark.platforms("linux")
def test_conftest_leaves_it_before_any_test_module_is_imported(inherited):
    child = subprocess.run(
        [sys.executable, "-c", "import tempfile, tests.conftest; print(tempfile.gettempdir())"],
        cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)}, stdin=subprocess.DEVNULL,
        capture_output=True, text=True, check=True)

    used = Path(child.stdout.strip())
    assert not used.is_relative_to(inherited.parent.parent) and not used.exists()
