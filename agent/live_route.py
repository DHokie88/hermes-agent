"""The provider and endpoint the running turn talks to NOW. ``set_runtime_main`` names the route a turn
started on; a mid-turn fallback swaps the agent's route in place, so this asks the agent itself."""
from __future__ import annotations

from collections.abc import Callable
from contextvars import ContextVar
from typing import Any, Optional

_live_route: ContextVar[Optional[Callable[[], tuple[str, str]]]] = ContextVar("agent_live_route", default=None)


def publish_live_route(agent: Any) -> None:
    """Bind *agent* as the one answering :func:`live_route` in the current context."""
    _live_route.set(lambda: (str(getattr(agent, "provider", "") or ""), str(getattr(agent, "base_url", "") or "")))


def live_route() -> Optional[tuple[str, str]]:
    """``(provider, base_url)`` of the turn's agent, or ``None`` outside a turn."""
    read = _live_route.get()
    return read() if read is not None else None
