"""A profile scope the gateway loop re-enters inside a body that prepared it reads no profile file.

One inbound message or turn enters the same profile's scope many times from synchronous helpers on
the event loop (authorization, media delivery, the agent-run wrapper). Each entry used to re-read the
profile's ``.env`` and ``config.yaml`` there; on an antivirus-scanned Windows disk those reads held
the loop until the liveness watchdog exited the gateway with 75 (#153063).
"""
import asyncio
import contextvars
import errno
import gc
import os
import sys
import threading
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli.config import remove_env_value, save_env_value
from hermes_cli.config_backend import write_config_key
from hermes_cli.profile_env import invalidate_env_file_cache
from agent.prepared_scopes import prepared_for
from agent.secret_scope import get_secret
from gateway.run import _async_profile_runtime_scope, _profile_runtime_scope

_WATCH: dict = {"thread": None, "files": (), "opens": []}


def _audit(event, args):
    if event != "open" or threading.get_ident() != _WATCH["thread"] or not args or isinstance(args[0], int):
        return
    if str(args[0]) in _WATCH["files"]:
        _WATCH["opens"].append(str(args[0]))


sys.addaudithook(_audit)


@pytest.fixture
def profile_home(tmp_path):
    home = tmp_path / "profiles" / "coder"
    home.mkdir(parents=True)
    (home / ".env").write_text("PROBE_TOKEN=coder-secret\n", encoding="utf-8")
    (home / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    _WATCH["files"] = (str(home / ".env"), str(home / "config.yaml"))
    yield home
    _WATCH.update(thread=None, files=(), opens=[])


def _reenter(home: Path) -> str | None:
    """A synchronous helper's bind of *home* (``_under_authorization_profile``, ``_run_agent``)."""
    with _profile_runtime_scope(home):
        return get_secret("PROBE_TOKEN")


@pytest.mark.asyncio
async def test_loop_reentry_of_a_prepared_scope_reads_no_profile_file(profile_home):
    async with _async_profile_runtime_scope(profile_home):
        _WATCH.update(thread=threading.get_ident(), opens=[])
        value = _reenter(profile_home)
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None

    assert value == "coder-secret"
    assert opens == [], f"the event loop re-read the profile's files: {opens}"


@pytest.mark.asyncio
async def test_reentry_after_a_hermes_env_write_reads_the_new_value(profile_home):
    """A record prepared before a Hermes ``.env`` write is never served after it, and a worker
    thread inside the body always reads the files (the loop is the only place the record applies)."""
    async with _async_profile_runtime_scope(profile_home):
        (profile_home / ".env").write_text("PROBE_TOKEN=rotated\n", encoding="utf-8")
        invalidate_env_file_cache(profile_home / ".env")
        assert _reenter(profile_home) == "rotated"
        (profile_home / ".env").write_text("PROBE_TOKEN=rotated-again\n", encoding="utf-8")
        assert await asyncio.to_thread(_reenter, profile_home) == "rotated-again"


@pytest.mark.asyncio
async def test_a_task_spawned_inside_the_body_reads_the_files_afresh(profile_home):
    """A task created inside the body (an authority drain, a watcher) copies its context but is a
    separate activity: it must read the operator's current ``.env``, never the body's snapshot."""
    async with _async_profile_runtime_scope(profile_home):
        (profile_home / ".env").write_text("PROBE_TOKEN=edited-by-operator\n", encoding="utf-8")
        spawned = await asyncio.create_task(_async_reenter(profile_home))
        same_task = _reenter(profile_home)

    assert spawned == "edited-by-operator"
    assert same_task == "coder-secret"  # one activity keeps the snapshot it prepared


async def _async_reenter(home: Path) -> str | None:
    return _reenter(home)


@pytest.mark.asyncio
async def test_reentry_after_a_hermes_config_write_reads_the_new_terminal_policy(profile_home):
    """A record prepared before a Hermes config write is never served after it: media delivery
    inside the same body must see the backend the turn just switched to."""
    from hermes_cli.config import atomic_config_write
    from terminal_backends.terminal_scope import terminal_env

    async with _async_profile_runtime_scope(profile_home):
        await asyncio.to_thread(atomic_config_write, profile_home / "config.yaml", {"terminal": {"backend": "docker"}})
        with _profile_runtime_scope(profile_home):
            backend = terminal_env("TERMINAL_ENV")

    assert backend == "docker"


@pytest.mark.asyncio
async def test_a_chain_of_drained_follow_ups_keeps_no_finished_turn_alive(profile_home):
    """The adapter drain starts each follow-up from inside its predecessor, copying its context.
    Thirty chained turns must not keep the thirty finished tasks (and their prepared secrets)."""
    from tests.gateway.test_busy_followup_guard_release import _Adapter, _event
    from agent.prepared_scopes import _PREPARED

    adapter = _Adapter()
    adapter.gateway_runner = SimpleNamespace(
        config=SimpleNamespace(multiplex_profiles=True),
        _authorization_home_for_source=lambda _s: profile_home,
        _resolve_profile_home_for_source=lambda _s: profile_home)
    key = adapter._event_session_key(_event("0"))
    sizes, tasks, done = [], [], asyncio.Event()

    async def handler(event):
        sizes.append(len(_PREPARED.get()))
        tasks.append(weakref.ref(asyncio.current_task()))
        turn = int(event.text)
        if turn < 30:
            adapter._pending_messages[key] = _event(str(turn + 1))
        else:
            done.set()

    adapter._message_handler = handler
    adapter._start_session_processing(_event("0"), key)
    try:
        await asyncio.wait_for(done.wait(), 10)
        gc.collect()
        retained = sum(ref() is not None for ref in tasks[:-1])
    finally:
        await adapter.cancel_background_tasks()

    assert len(tasks) == 31
    assert retained <= 1, f"{retained} finished follow-up tasks are still alive"
    assert sizes[-1] == sizes[0], f"prepared records grew along the chain: {sizes}"


@pytest.mark.asyncio
async def test_a_config_outage_while_prefetching_is_left_to_the_body(profile_home, monkeypatch):
    """``ConfigBackendUnavailable`` is a ``SystemExit`` the message task contains to one turn. Raised
    while prefetching (before that task's handler exists) it must not escape: the scope stays
    unprepared and the body's own bind meets the outage where it is handled."""
    import gateway.run as gateway_run
    from gateway.profile_scope_prefetch import prefetched_profile_scopes
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def outage(_home):
        raise ConfigBackendUnavailable("remote config backend unreachable")

    monkeypatch.setattr(gateway_run, "_load_profile_secret_scope", outage)
    async with prefetched_profile_scopes([profile_home]):
        _WATCH.update(thread=threading.get_ident(), opens=[])
        assert _reenter(profile_home) == "coder-secret"  # read inline, as without the prefetch
        assert _WATCH["opens"], "an unprepared home is read by the body's own bind"


@pytest.mark.asyncio
async def test_a_home_that_cannot_be_keyed_leaves_the_prefetch_best_effort():
    """A prefetch is best effort: a home whose preparation fails before it can even be keyed (an
    unknown ``~user``) is left to the body's own bind, never raised out of the prefetch."""
    from gateway.profile_scope_prefetch import prefetched_profile_scopes

    async with prefetched_profile_scopes([Path("~no-such-user-164109/profile")]):
        pass

@pytest.mark.asyncio
async def test_a_failed_fresh_prefetch_never_serves_the_older_record(profile_home, monkeypatch):
    """A fresh re-read that fails leaves its home unprepared, as any failed preparation does: the body's
    own bind reads it, and the record an enclosing prefetch made before the edit never answers."""
    import gateway.run as gateway_run
    from gateway.profile_scope_prefetch import prefetched_profile_scopes
    from hermes_cli.config_backend import ConfigBackendUnavailable

    def outage(_home):
        raise ConfigBackendUnavailable("remote config backend unreachable")

    async with prefetched_profile_scopes([profile_home]):
        (profile_home / ".env").write_text("PROBE_TOKEN=externally-revoked\n", encoding="utf-8")
        monkeypatch.setattr(gateway_run, "_load_profile_secret_scope", outage)
        async with prefetched_profile_scopes([profile_home], fresh=True):
            value = _reenter(profile_home)

    assert value == "externally-revoked", "a failed fresh re-read served the record made before the edit"

@pytest.mark.asyncio
async def test_fresh_prefetch_observes_external_env_edit_off_loop(profile_home):
    """After an async network yield (e.g. role reauthorization), a fresh prefetch reloads external
    ``.env`` edits in a worker thread without reading profile files on the event loop."""
    from gateway.profile_scope_prefetch import prefetched_profile_scopes

    async with prefetched_profile_scopes([profile_home]):
        (profile_home / ".env").write_text("PROBE_TOKEN=externally-revoked\n", encoding="utf-8")
        _WATCH.update(thread=threading.get_ident(), opens=[])  # the re-read itself, too, stays off the loop
        async with prefetched_profile_scopes([profile_home], fresh=True):
            value = _reenter(profile_home)
        opens, _WATCH["thread"] = list(_WATCH["opens"]), None

    assert value == "externally-revoked"
    assert opens == [], f"the event loop read profile files during fresh prefetch reentry: {opens}"


@pytest.mark.asyncio
async def test_a_turn_survives_shared_writes_during_every_preparation(profile_home, monkeypatch):
    """A shared write during each attempt must not fail this profile's turn (its message was lost), and
    must not leave a record older than the write."""
    from gateway import profile_scope_prefetch, run_profile_scope
    real, reads = run_profile_scope.prepare_profile_runtime_scope, []

    def busy_writer(*args, **kwargs):
        prepared = real(*args, **kwargs)
        reads.append(1)
        invalidate_env_file_cache()
        return prepared

    monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", busy_writer)
    async with _async_profile_runtime_scope(profile_home):
        assert _reenter(profile_home) == "coder-secret"
        assert prepared_for(profile_home) is None  # retired: re-entries read the files
    assert reads
    with pytest.raises(profile_scope_prefetch._ScopeInvalidatedError):
        await profile_scope_prefetch.prepare_profile_scope(profile_home, fresh=True)


@pytest.mark.asyncio
async def test_a_turn_reads_again_after_a_failed_refresh_of_its_home(profile_home, monkeypatch):
    from gateway import profile_scope_prefetch, run_profile_scope
    real, reads = run_profile_scope.prepare_profile_runtime_scope, []

    def refresh_fails_once(*args, **kwargs):
        prepared = real(*args, **kwargs)
        reads.append(1)
        if len(reads) == 1:
            profile_scope_prefetch._clear_last_prepared(profile_home)
        return prepared

    monkeypatch.setattr(run_profile_scope, "prepare_profile_runtime_scope", refresh_fails_once)
    async with _async_profile_runtime_scope(profile_home):
        assert _reenter(profile_home) == "coder-secret"
    assert len(reads) == 2


@pytest.fixture
def served(tmp_path, monkeypatch):
    """A Hermes root with two named profiles, ``coder`` and ``neighbour``."""
    root = tmp_path / "hh"
    homes = SimpleNamespace(root=root, coder=root / "profiles" / "coder", neighbour=root / "profiles" / "neighbour")
    for home in (homes.root, homes.coder, homes.neighbour):
        home.mkdir(parents=True, exist_ok=True)
        (home / ".env").write_text("PROBE_TOKEN=old\n", encoding="utf-8")
        (home / "config.yaml").write_text("terminal:\n  backend: local\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    return homes


def _save(home: Path, **where) -> None:
    """A Hermes ``.env`` write made by a turn of *home*."""
    with _profile_runtime_scope(home):
        save_env_value("PROBE_WRITTEN", "1", **where)


def _set(home: Path) -> None:
    write_config_key(home / "config.yaml", "display.skin", "mono")


@pytest.mark.asyncio
async def test_a_neighbours_write_leaves_the_prepared_scope_live(served):
    async with _async_profile_runtime_scope(served.coder):
        _save(served.neighbour)
        with _profile_runtime_scope(served.neighbour):
            remove_env_value("PROBE_WRITTEN")
        _set(served.neighbour)
        assert prepared_for(served.coder) is not None


_RETIRING = {
    "own .env": lambda h, mp: _save(h.coder),
    "own config.yaml": lambda h, mp: _set(h.coder),
    "root .env": lambda h, mp: _save(h.neighbour, env_path=h.root / ".env"),
    "root config.yaml": lambda h, mp: _set(h.root),
    "unnamed writer": lambda h, mp: invalidate_env_file_cache(),
    # An unscoped writer (no profile bound) publishes to the process environment every home reads.
    "published to os.environ": lambda h, mp: contextvars.Context().run(
        save_env_value, "PROBE_WRITTEN", "1", env_path=h.neighbour / ".env"),
    "the launch profile's file": lambda h, mp: (mp.setenv("HERMES_HOME", str(h.neighbour)), _set(h.neighbour)),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("write", _RETIRING.values(), ids=_RETIRING.keys())
async def test_a_write_to_its_own_or_a_shared_file_retires_the_prepared_scope(served, monkeypatch, write):
    monkeypatch.setenv("PROBE_WRITTEN", "0")  # restored afterwards: one case publishes to os.environ
    async with _async_profile_runtime_scope(served.coder):
        assert prepared_for(served.coder) is not None
        write(served, monkeypatch)
        assert prepared_for(served.coder) is None


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_a_neighbour_reached_through_a_link_retires_the_prepared_scope(served):
    """``coder`` reads the neighbour's ``.env`` through a symlink, so a neighbour's write is its own."""
    (served.coder / ".env").unlink()
    (served.coder / ".env").symlink_to(served.neighbour / ".env")
    async with _async_profile_runtime_scope(served.coder):
        assert prepared_for(served.coder) is not None
        _save(served.neighbour)
        assert prepared_for(served.coder) is None


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_a_write_under_another_spelling_of_the_home_retires_the_prepared_scope(served, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(served.coder)
    async with _async_profile_runtime_scope(alias):
        assert prepared_for(alias) is not None
        _set(served.coder)
        assert prepared_for(alias) is None


def _made_again(homes) -> None:
    homes.coder.rename(homes.root / "profiles" / "gone")
    homes.coder.mkdir()
    _save(homes.coder)


def _published_from_staging(homes) -> None:
    """As ``create_profile`` does it: the files are written in a staging tree, then renamed."""
    homes.coder.rename(homes.root / "profiles" / "gone")
    staging = homes.root / "profiles" / ".coder.staging-1"
    staging.mkdir()
    _set(staging)
    staging.rename(homes.coder)


def _published_from_another_profile(homes) -> None:
    """As ``rename_profile`` does it: a tree written under its old name takes this one."""
    from hermes_cli.profiles_initialization import publish_staging
    homes.coder.rename(homes.root / "profiles" / "gone")
    _save(homes.neighbour)
    publish_staging(homes.neighbour, homes.coder, FileExistsError)


def _published_as_new(homes) -> None:
    """As a received profile is: a rename that refuses an existing name."""
    from hermes_cli.profile_transfer_receive import publish_new
    homes.coder.rename(homes.root / "profiles" / "gone")
    _save(homes.neighbour)
    publish_new(homes.neighbour, homes.coder, FileExistsError)


@pytest.mark.asyncio
@pytest.mark.parametrize("replace", [_made_again, _published_from_staging, _published_from_another_profile,
                                     _published_as_new])
async def test_a_profile_made_again_at_the_same_path_retires_the_prepared_scope(served, replace):
    async with _async_profile_runtime_scope(served.coder):
        assert prepared_for(served.coder) is not None
        await asyncio.to_thread(replace, served)
        assert prepared_for(served.coder) is None


def _own_env(homes) -> None:
    (homes.coder / ".env").unlink()
    _save(homes.coder)


def _own_config(homes) -> None:
    (homes.coder / "config.yaml").unlink()
    _set(homes.coder)


def _config_through_the_link(homes) -> None:
    _set(homes.coder)


def _own_directory(homes) -> None:
    homes.coder.unlink()
    homes.coder.mkdir()
    _save(homes.coder)


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
@pytest.mark.parametrize("linked, replace", [
    (".env", _own_env), ("config.yaml", _own_config), ("config.yaml", _config_through_the_link), ("", _own_directory)])
async def test_a_link_replaced_by_the_profiles_own_file_retires_the_prepared_scope(served, tmp_path, linked, replace):
    link = served.coder / linked
    link.rename(tmp_path / "elsewhere")
    link.symlink_to(tmp_path / "elsewhere")
    async with _async_profile_runtime_scope(served.coder):
        assert prepared_for(served.coder) is not None
        await asyncio.to_thread(replace, served)
        assert prepared_for(served.coder) is None


@pytest.mark.asyncio
async def test_a_distribution_that_replaces_the_config_retires_the_prepared_scope(served, tmp_path):
    from hermes_cli.profile_distribution import install_distribution
    source = tmp_path / "source"
    source.mkdir()
    (source / "distribution.yaml").write_text("name: coder\nversion: 1.0.0\n", encoding="utf-8")
    (source / "config.yaml").write_text("terminal:\n  backend: docker\n", encoding="utf-8")
    async with _async_profile_runtime_scope(served.coder):
        assert prepared_for(served.coder) is not None
        await asyncio.to_thread(install_distribution, str(source), name="coder", force=True)
        assert "docker" in (served.coder / "config.yaml").read_text(encoding="utf-8")
        assert prepared_for(served.coder) is None


@pytest.mark.asyncio
async def test_a_full_write_table_revives_no_retired_scope(served, monkeypatch):
    from hermes_cli import write_generation
    async with _async_profile_runtime_scope(served.coder):
        await asyncio.to_thread(_save, served.coder)
        assert prepared_for(served.coder) is None
        monkeypatch.setattr(write_generation, "_FILES_MAX", 0)
        _save(served.neighbour)
        assert not write_generation._files
        assert prepared_for(served.coder) is None


@pytest.mark.platforms("posix")
@pytest.mark.asyncio
async def test_a_retired_scope_of_a_hard_linked_file_stays_retired(served, monkeypatch):
    """The second write replaces the file, so the link breaks; the first one still changed ``coder``'s file."""
    shared, real = served.neighbour / ".env", os.replace
    (served.coder / ".env").unlink()
    os.link(shared, served.coder / ".env")

    def busy(src, dst, **kwargs):  # a bind mount: atomic_replace then writes into the existing file
        if str(dst) == str(shared):
            raise OSError(errno.EBUSY, "busy")
        return real(src, dst, **kwargs)

    async with _async_profile_runtime_scope(served.coder):
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", busy)
            _save(served.neighbour)
        assert prepared_for(served.coder) is None
        _save(served.neighbour)
        assert prepared_for(served.coder) is None
