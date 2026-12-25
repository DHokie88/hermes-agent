"""Gateway MCP teardown stays inside its budget with many profiles.

Measured on 5b2838f0a2a: each per-profile pass costs the close of that profile's stdio server
(about 0.4s, the server's process exit), and the passes ran one after another, so 30 profiles
took ~12s against a 5s budget. The trailing wildcard pass, the only one that stops the shared
loop, never ran in time.
"""

from __future__ import annotations

import asyncio
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent.secret_scope import get_secret, set_multiplex_active
from gateway import run_mcp_shutdown
from gateway.run import _profile_runtime_scope
from hermes_constants import get_hermes_home
from tests.tools.mcp.fixtures import reset_mcp_state
from tools.mcp.models import current_registry_scope, get_runtime_store
from tools.mcp.runtime import _ensure_mcp_loop, owned_mcp_server_names, shutdown_mcp_servers

REPO = Path(__file__).resolve().parents[2]
STUBBORN = REPO / "tests" / "tools" / "mcp" / "fixtures" / "stubborn_mcp_server.py"
CLOSE_COST = 0.4  # measured: one stdio server's close, about its process exit


def _profile_homes(root: Path, n: int) -> list[tuple[str, Path]]:
    homes = []
    for i in range(n):
        home = root / "profiles" / f"p{i:02d}"
        home.mkdir(parents=True)
        homes.append((f"p{i:02d}", home))
    return homes


@pytest.mark.asyncio
async def test_thirty_profiles_one_stuck_server_ends_in_budget_and_last_pass_runs(tmp_path, monkeypatch, caplog):
    homes = _profile_homes(tmp_path, 30)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    calls: list[dict] = []
    release = threading.Event()
    lock = threading.Lock()

    def fake_shutdown(*, scope=None, names=None, timeout=15.0, close_grace=None):
        start = time.monotonic()
        if scope is not None and scope.endswith("p00"):
            release.wait(30)  # one server that never closes within any pass
        else:
            release.wait(CLOSE_COST)  # a normal server's close costs its process exit
        with lock:
            calls.append({"scope": scope, "timeout": timeout, "start": start, "end": time.monotonic()})

    config = SimpleNamespace(multiplex_profiles=True, _runtime_profile_homes=homes)
    budget = 5.0
    try:
        with reset_mcp_state(), patch("tools.mcp.runtime.shutdown_mcp_servers", fake_shutdown):
            t0 = time.monotonic()
            await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=budget, config=config)
            elapsed = time.monotonic() - t0
    finally:
        release.set()

    assert elapsed <= budget + 0.5, f"teardown took {elapsed:.2f}s against a {budget}s budget"
    assert "mcp-shutdown-p00" in caplog.text  # the stuck profile is named, not hidden
    trailing = [c for c in calls if c["scope"] is None]
    assert trailing, "the trailing wildcard pass never ran"
    assert trailing[-1]["start"] - t0 < budget  # it started inside the budget
    # every other profile's server was closed under its own scope
    closed_scopes = {c["scope"] for c in calls if c["scope"] is not None}
    assert len(closed_scopes) >= 29, f"only {len(closed_scopes)} profiles were visited"


@pytest.mark.asyncio
@pytest.mark.parametrize("reap_s, done", [(30.0, False), (1.5, True)], ids=["past-budget", "inside-budget"])
async def test_done_only_when_no_profile_pass_is_still_running(tmp_path, monkeypatch, reap_s, done):
    """A profile pass that stops the idle loop can still be reaping after the last pass returned."""
    homes = _profile_homes(tmp_path, 2)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    release = threading.Event()

    def fake_shutdown(*, scope=None, names=None, timeout=15.0, close_grace=None):
        if scope is not None and scope.endswith("p00"):
            release.wait(reap_s)  # the last pass, with nothing left to close, returns at once

    config = SimpleNamespace(multiplex_profiles=True, _runtime_profile_homes=homes)
    budget = 2.0  # the profile passes get half of it
    try:
        with reset_mcp_state(), patch("tools.mcp.runtime.shutdown_mcp_servers", fake_shutdown):
            t0 = time.monotonic()
            answer = await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=budget, config=config)
            elapsed = time.monotonic() - t0
            running = [t.name for t in threading.enumerate() if t.name == "mcp-shutdown-p00"]
    finally:
        release.set()

    assert (answer, bool(running)) == (done, not done)
    assert elapsed <= budget + 0.5, f"teardown took {elapsed:.2f}s against a {budget}s budget"


@pytest.mark.asyncio
async def test_each_pass_reads_its_own_profile_and_the_last_pass_the_launch_profile(tmp_path, monkeypatch):
    """Multiplexed, stopped from inside one profile's scope: no pass may read another's home or secrets."""
    launch = tmp_path / "launch"
    homes = _profile_homes(tmp_path, 3)
    for name, home in [("launch", launch), *homes]:
        home.mkdir(exist_ok=True)
        (home / ".env").write_text(f"MCP_STOP_PROBE={name}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    together = threading.Barrier(len(homes))
    seen: dict[str, tuple] = {}

    def fake_shutdown(*, scope=None, names=None, timeout=15.0, close_grace=None):
        if scope is not None:
            together.wait(5)  # every profile pass is inside its own scope at the same time
        seen[Path(scope).name if scope else "last"] = (get_hermes_home().name, get_secret("MCP_STOP_PROBE"))

    config = SimpleNamespace(multiplex_profiles=True, _runtime_profile_homes=homes)
    set_multiplex_active(True)
    try:
        with reset_mcp_state(), patch("tools.mcp.runtime.shutdown_mcp_servers", fake_shutdown):
            with _profile_runtime_scope(homes[0][1], hydrate_secrets=False):
                await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=5.0, config=config)
            stopped = dict(seen)  # reset_mcp_state's own exit cleanup calls the fake again
    finally:
        set_multiplex_active(False)

    assert stopped == {**{name: (name, name) for name, _home in homes}, "last": ("launch", "launch")}


@pytest.mark.asyncio
async def test_no_mcp_child_survives_the_stop(tmp_path, monkeypatch, caplog):
    """Real stdio children: one closes cleanly, one ignores close. After the stop none is left."""
    import json
    import os

    from tools.mcp.manager import discover_mcp_tools

    launch = tmp_path / "launch"
    launch.mkdir()
    marker_env = {"PYTHONPATH": str(REPO)}
    fast = {"command": sys.executable, "args": ["-m", "tests.tools.mcp.fixtures.fake_mcp_server"],
            "cwd": str(REPO), "env": dict(marker_env), "trust": "full"}
    stuck = {"command": sys.executable, "args": [str(STUBBORN), str(tmp_path)],  # tmp_path marks it
             "cwd": str(REPO), "env": dict(marker_env), "trust": "full"}
    homes = _profile_homes(tmp_path, 2)
    (homes[0][1] / "config.yaml").write_text(json.dumps({"mcp_servers": {"fast": fast}}), encoding="utf-8")
    (homes[1][1] / "config.yaml").write_text(json.dumps({"mcp_servers": {"stuck": stuck}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))

    with reset_mcp_state():
        for _name, home in homes:
            with _profile_runtime_scope(home, hydrate_secrets=False):
                discover_mcp_tools()
        config = SimpleNamespace(multiplex_profiles=True, _runtime_profile_homes=homes)

        def children() -> list[int]:
            found = []
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    cmd = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
                except OSError:
                    continue
                if b"fake_mcp_server" in cmd or b"stubborn_mcp_server" in cmd:
                    try:
                        env = (entry / "environ").read_bytes()
                    except OSError:
                        env = b""
                    if str(tmp_path).encode() in cmd or str(tmp_path).encode() in env:
                        found.append(int(entry.name))
            return found

        before = children()
        assert len(before) >= 2, f"expected both real servers running, saw {before}"
        await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=5.0, config=config)
        deadline = time.monotonic() + 5.0
        left = children()
        while left and time.monotonic() < deadline:
            await asyncio.sleep(0.1)
            left = children()
    assert left == [], f"MCP children left after the stop: {left}"
    assert "stuck of profile 'p01' did not close" in caplog.text


class _CloseProbeServer:
    """A stand-in MCP server: its close returns at once, or never answers (blocks on an Event)."""

    def __init__(self, name: str, *, hang: asyncio.Event | None = None):
        self.name = name
        self._hang = hang

    async def shutdown(self):
        if self._hang is not None:
            await self._hang.wait()


def test_one_stuck_server_among_five_is_named_alone_and_the_others_are_forgotten():
    """shutdown_mcp_servers bounds each server's close on its own.

    The live stop (t_8948c054) named all five servers of one profile together: the single batch
    gather cleaned the registry only once every server had answered, so one server that never
    answered its close held the batch to the budget and was named with the four that had already
    closed. With the per-server close the four that answer are forgotten as they finish, and only
    the stuck one stays registered for the trailing pass to name and reap.
    """
    scope = "/probe/default"
    good = ["canva", "cloudflare", "crawl4ai", "hugging_face"]
    stuck = "yahoo_thunderbird"
    store = get_runtime_store()
    probes: dict[str, _CloseProbeServer] = {}
    with reset_mcp_state():
        _ensure_mcp_loop()
        for name in [*good, stuck]:
            srv = _CloseProbeServer(name, hang=asyncio.Event() if name == stuck else None)
            probes[name] = srv
            with store.lock:
                store.servers[(scope, name)] = srv
                store.scope_keys[(scope, name)] = scope
        t0 = time.monotonic()
        shutdown_mcp_servers(scope=scope, timeout=4.0, close_grace=2.0)
        elapsed = time.monotonic() - t0
        named = owned_mcp_server_names(scope)
        still_registered = {name for name in [*good, stuck] if (scope, name) in store.servers}
        probes[stuck]._hang.set()  # let the fixture cleanup's wildcard pass close it at once
    assert named == {stuck}, f"the trailing pass would name {sorted(named)}, expected only {stuck}"
    assert still_registered == {stuck}, f"servers still registered after the pass: {sorted(still_registered)}"
    # A server that never answers is cut at the close grace, not held to the whole budget.
    assert elapsed < 3.5, f"one stuck server consumed {elapsed:.2f}s of the 4s budget"


def test_a_slow_server_is_closed_and_forgotten_outside_the_gateway_stop(monkeypatch):
    """A reload waits for a slow close; cut off, the server would stay registered and not reconnect."""
    monkeypatch.setattr("tools.mcp.models._MCP_SHUTDOWN_CLOSE_GRACE_SECONDS", 0.05)
    scope, closed = "/probe/reload", threading.Event()

    class SlowServer:
        name = "slow"

        async def shutdown(self):
            await asyncio.wait([asyncio.ensure_future(asyncio.Event().wait())], timeout=0.3)
            closed.set()

    store = get_runtime_store()
    with reset_mcp_state():
        _ensure_mcp_loop()
        with store.lock:
            store.servers[(scope, "slow")] = SlowServer()
            store.scope_keys[(scope, "slow")] = scope
        shutdown_mcp_servers(scope=scope)
        registered = (scope, "slow") in store.servers
    assert closed.is_set(), "the slow close was cut off"
    assert not registered, "a half-closed server stayed registered; the reload would skip it"


@pytest.mark.asyncio
@pytest.mark.parametrize("owner", ["named", "single"])
async def test_five_real_servers_one_stubborn_stop_inside_the_budget(tmp_path, monkeypatch, caplog, owner):
    """The stubborn server's close, SIGTERM grace and loop drain overlap, so the whole stop fits."""
    import json

    import psutil

    from tools.mcp import runtime
    from tools.mcp.manager import discover_mcp_tools

    launch, named_home = tmp_path / "launch", tmp_path / "launch" / "profiles" / "named"
    named_home.mkdir(parents=True)
    home = named_home if owner == "named" else launch
    common = {"command": sys.executable, "cwd": str(REPO), "env": {"PYTHONPATH": str(REPO)}, "trust": "full"}
    servers = {f"good{i}": {**common, "args": ["-m", "tests.tools.mcp.fixtures.fake_mcp_server"]} for i in range(4)}
    servers["stuck"] = {**common, "args": [str(STUBBORN)]}
    (home / "config.yaml").write_text(json.dumps({"mcp_servers": servers}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    config = SimpleNamespace(multiplex_profiles=owner != "single",
                             _runtime_profile_homes=[("default", launch), ("named", named_home)])

    with reset_mcp_state():
        if owner == "named":
            with _profile_runtime_scope(home, hydrate_secrets=False):
                discover_mcp_tools()
        else:
            discover_mcp_tools()
        pids = dict(runtime._stdio_pids)
        assert len(pids) >= len(servers)
        t0 = time.monotonic()
        done = await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=5.0, config=config)
        elapsed = time.monotonic() - t0

        def alive(pid: int) -> bool:
            try:
                return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return False

        deadline = time.monotonic() + 2.0  # SIGKILL was sent; the kernel ends the process a moment later
        while (left := [pid for pid in pids if alive(pid)]) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)

    home_name = "named" if owner == "named" else "default"
    assert done, f"the stop was given up after {elapsed:.2f}s"
    assert left == []
    named = [r.getMessage() for r in caplog.records if "did not close within" in r.getMessage()]
    assert len(named) == 1 and named[0].startswith(f"MCP server(s) stuck of profile '{home_name}'")


@pytest.mark.asyncio
async def test_a_server_with_thousands_of_tools_does_not_hold_up_the_others(tmp_path, monkeypatch, caplog):
    """The live stop named all five servers, remote and local alike: one of them had 3,083 tools, and
    each deregistration walked that whole list again on the shared MCP loop, so none could close."""
    from tools.mcp.connection import MCPServerTask
    from tools.registry import registry

    ((profile, home),) = _profile_homes(tmp_path, 1)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    config, store = SimpleNamespace(multiplex_profiles=True, _runtime_profile_homes=[(profile, home)]), get_runtime_store()
    with reset_mcp_state():
        with _profile_runtime_scope(home, hydrate_secrets=False):
            scope = current_registry_scope()
        _ensure_mcp_loop()
        for name, count in {"big": 5000, "small": 3}.items():
            server = MCPServerTask(name)
            server._registered_tool_names = [f"mcp__{name}__t{i:04d}" for i in range(count)]
            for tool in server._registered_tool_names:
                registry.register(tool, f"mcp-{name}", {"name": tool}, lambda args, **kw: "{}", scope=scope)
            registry.register_toolset_alias(name, f"mcp-{name}")
            with store.lock:
                store.servers[(scope, name)] = server
                store.scope_keys[(scope, name)] = scope
                store.tool_scopes[(scope, name)] = {scope}
        done = await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=5.0, config=config)
        left = [name for name in registry._scoped_tools.get(scope, {}) if name.startswith("mcp__")]
        aliases = registry.get_registered_toolset_aliases()
    assert "did not close within" not in caplog.text
    assert done and left == []
    assert not {"big", "small"} & set(aliases)


def _child_that_ignores_sigterm() -> subprocess.Popen:
    child = subprocess.Popen(
        [sys.executable, "-c", "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); signal.pause()"],
        stdout=subprocess.PIPE, start_new_session=True)
    child.stdout.readline()  # SIGTERM is ignored from here on
    return child


@pytest.mark.asyncio
async def test_a_close_that_ends_only_with_its_process_does_not_outlast_the_stop(tmp_path, monkeypatch):
    """Such a close ignores its cancellation too: with the SIGTERM grace after the loop drain, the
    stop needed 2 s close + 3 s drain + 2 s grace and was given up at 5 s."""
    from tools.mcp import runtime

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "launch"))
    child = _child_that_ignores_sigterm()
    asked: list[float] = []

    class ClosesWithItsProcess:
        name = "stuck"

        async def shutdown(self):
            asked.append(time.monotonic())
            while child.poll() is None:
                try:
                    await asyncio.wait([asyncio.ensure_future(asyncio.Event().wait())], timeout=0.05)
                except asyncio.CancelledError:
                    continue

    config, store = SimpleNamespace(multiplex_profiles=False), get_runtime_store()
    try:
        with reset_mcp_state():
            _ensure_mcp_loop()
            with store.lock:
                store.servers["stuck"] = ClosesWithItsProcess()
                runtime._stdio_pids[child.pid] = "stuck"
                runtime._stdio_pgids[child.pid] = child.pid
            done = await run_mcp_shutdown.shutdown_mcp_servers_nonblocking(timeout=5.0, config=config)
            ended = child.poll() is not None
    finally:
        child.kill()
        child.wait()
        child.stdout.close()
    assert done, "the stop was given up"
    assert ended, "the stuck server's process outlived the stop"
    assert len(asked) == 1, "a server that did not answer its close was asked again"
