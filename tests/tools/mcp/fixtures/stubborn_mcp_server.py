"""Stdio MCP server that never finishes closing.

Serves the fake MCP server normally, but ignores SIGTERM and swallows stdin EOF, so a client
that closes the transport can only end it by SIGKILL. Used to prove the gateway MCP teardown
stays inside its budget and that no child survives the stop.
"""

import os
import signal
import sys
import threading

signal.signal(signal.SIGTERM, signal.SIG_IGN)

_read_fd, _write_fd = os.pipe()


def _pump() -> None:
    while True:
        chunk = os.read(0, 65536)
        if not chunk:
            break  # the client closed stdin: do not forward the EOF
        os.write(_write_fd, chunk)
    threading.Event().wait()  # never returns: the server never sees EOF


threading.Thread(target=_pump, daemon=True).start()
sys.stdin = os.fdopen(_read_fd, "r", closefd=False)

from tests.tools.mcp.fixtures.fake_mcp_server import build_stdio_server

build_stdio_server().run(transport="stdio")
