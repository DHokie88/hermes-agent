"""Bounded MCP teardown at gateway stop: every served profile's servers, then the shared loop."""
from __future__ import annotations

import logging
import threading
import time
from contextlib import nullcontext
from contextvars import Context
from pathlib import Path
from typing import Any

logger = logging.getLogger("gateway.run")


def _close_profile_servers(profile_name: str, profile_home: Path | None, timeout: float, stuck: list[str]) -> None:
    """Close one profile's servers under its own runtime scope (no home: a gateway serving only itself).

    The ones that did not close are named, added to ``stuck`` and forgotten: they will not answer the
    last pass either, so it must not wait for them again.
    """
    from gateway.run import _profile_runtime_scope
    from tools.mcp.models import _MCP_SHUTDOWN_CLOSE_GRACE_SECONDS, current_registry_scope
    from tools.mcp.runtime import owned_mcp_server_names, release_mcp_servers, shutdown_mcp_servers
    grace = min(timeout, _MCP_SHUTDOWN_CLOSE_GRACE_SECONDS)
    try:
        with nullcontext() if profile_home is None else _profile_runtime_scope(Path(profile_home), hydrate_secrets=False):
            scope = current_registry_scope()
            # The launch profile's servers are unscoped, and neither scope nor names is the wildcard pass:
            # it would close every other profile's servers from here and stop the loop under their passes.
            names = owned_mcp_server_names(None) if scope is None else None
            if scope is None and not names:
                return
            shutdown_mcp_servers(scope=scope, names=names, timeout=timeout, close_grace=grace)
            left = sorted(release_mcp_servers(scope))
        if left:
            stuck.extend(left)
            logger.warning("MCP server(s) %s of profile '%s' did not close within %.1fs; ending their processes",
                           ", ".join(left), profile_name, grace)
    except Exception:
        logger.debug("MCP shutdown raised for profile '%s'", profile_name, exc_info=True)


def _close_all_servers(profile_homes: list, timeout: float) -> None:
    """Profile passes side by side, then the wildcard pass with what they left of ``timeout``."""
    from tools.mcp.models import _MCP_SHUTDOWN_CLOSE_GRACE_SECONDS
    from tools.mcp.runtime import _kill_orphaned_mcp_children, shutdown_mcp_servers
    from tui_gateway.launch_profile_policy import launch_profile_scope_if_multiplexed
    reserve = min(1.0, timeout / 2)
    started = time.monotonic()
    stuck: list[str] = []
    workers = [
        # health: allow HX012 -- a fresh context per profile pass: it binds its own scope, never the caller's
        threading.Thread(target=Context().run, args=(_close_profile_servers, name, home, timeout - reserve, stuck),
                         name=f"mcp-shutdown-{name}", daemon=True)
        for name, home in profile_homes or [("default", None)]
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(max(0.0, started + timeout - reserve - time.monotonic()))
    wedged = [worker.name for worker in workers if worker.is_alive()]
    if wedged:
        logger.warning("MCP shutdown pass(es) still running after %.1fs: %s", timeout - reserve, ", ".join(wedged))
    if stuck:
        # Every pass had its grace, so each process still alive belongs to a stuck server: its SIGTERM
        # grace runs beside the loop drain below, not after it. All of them, not by server name: servers
        # that connect side by side can be booked under each other's name.
        # health: allow HX012 -- a fresh context on purpose: signalling a process reads no profile
        reaper = threading.Thread(target=Context().run, args=(_kill_orphaned_mcp_children, True),
                                  name="mcp-shutdown-reap", daemon=True)
        workers.append(reaper)
        reaper.start()
    try:
        with launch_profile_scope_if_multiplexed():
            left = max(reserve, started + timeout - time.monotonic())
            shutdown_mcp_servers(timeout=left, close_grace=min(left, _MCP_SHUTDOWN_CLOSE_GRACE_SECONDS))
    except Exception:
        logger.debug("MCP shutdown raised", exc_info=True)
    # The last pass returns at once when a profile pass already took the idle loop, though that one
    # may still be reaping. This thread ends with the last pass to end; the caller's wait bounds it.
    for worker in workers:
        worker.join()


async def shutdown_mcp_servers_nonblocking(timeout: float = 5.0, config: Any = None) -> bool:
    """Close MCP servers off-loop with a bounded wait; True when every pass ended within ``timeout``.
    ``shutdown_mcp_servers()`` can block ~15s; on the loop thread short-grace supervisors (s6 3s)
    SIGKILL us before ``mark_exited()`` runs, so every later boot reports a phantom unclean death.
    On timeout shutdown proceeds and the daemon thread is left to finish or die.

    Teardown is per served profile, under that profile's runtime scope — the mirror of startup
    discovery (``_discover_mcp_tools_for_profiles``) and of the periodic reconcile chore. A
    server's close path reads its own config/credentials at call time, so an unscoped shutdown on
    a bare thread resolved every served profile's teardown against the LAUNCH home. The trailing
    wildcard call (under the launch profile's own scope) stops the shared loop and reaps anything
    the per-profile passes did not own.

    ``timeout`` is a TOTAL budget. The profile passes run side by side: closing one stdio server
    costs its process exit (about 0.4s), so 30 passes in a row needed 12s of a 5s budget and the
    trailing wildcard pass — the only one that stops the shared loop — never ran. It keeps a
    reserve of up to 1s, so a profile whose server does not close cannot starve it.

    The worker runs in a FRESH context, not ``copy_context()``: the caller may sit inside a served
    profile's scope, and the trailing wildcard pass must run under the launch profile's own scope
    (``launch_profile_scope_if_multiplexed`` binds the launch home) — inheriting the caller's made it
    resolve the live home to that profile.

    See #82874.
    """
    from gateway.run import _await_thread_exit, _multiplex_profile_homes
    profile_homes = _multiplex_profile_homes(config) if getattr(config, "multiplex_profiles", False) else []
    # health: allow HX012 -- a fresh context on purpose: spawn_context_thread inherits the caller's profile scope
    thread = threading.Thread(target=Context().run, args=(_close_all_servers, profile_homes, timeout),
                              name="mcp-shutdown", daemon=True)
    thread.start()
    done = await _await_thread_exit(thread, timeout=timeout)
    if not done:
        logger.warning(
            "MCP shutdown did not finish within %.1fs; continuing gateway "
            "teardown (background thread will be reaped at process exit)", timeout)
    return done
