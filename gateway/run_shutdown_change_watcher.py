"""Gateway stop: end the tui change watcher before the SessionDB stores are closed.

The watcher reads those stores on a timer. A pass that runs after the close reopens a closed
handle, so the stop signals the loop first and waits a bounded time. A pass still running past
that wait keeps the stores open (the caller skips the close), as the live-writer skips do.
"""

from __future__ import annotations

import logging
import sys

logger = logging.getLogger("gateway.run")


def stop_change_watcher_before_close() -> bool:
    """True when the stores may be closed now: no tui server was loaded in this process, or its
    watcher has ended. False when a watcher pass is still running; the caller must leave them open."""
    stop = getattr(sys.modules.get("tui_gateway.server"), "_stop_skin_watcher", None)
    if stop is None or stop():
        return True
    logger.warning(
        "Shutdown phase: change watcher still in a pass after its bounded stop wait — skipping the "
        "SessionDB close/checkpoint so the pass cannot reopen a closed store; handles are left open",
    )
    return False
