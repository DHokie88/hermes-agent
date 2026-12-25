"""A client that simply left must end the read loop quietly, not log an ERROR traceback.

Once a send has noticed the peer is gone, starlette's next ``receive_text()`` raises
``WebSocketDisconnected`` (a ``RuntimeError``), not ``WebSocketDisconnect``. The socket is a real
starlette ``WebSocket`` over a scripted ASGI channel, because which of its two state fields a failed
send moves is what decides the classification.
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace

import pytest
from starlette.websockets import WebSocket, WebSocketState

from hermes_cli.web_server_keepalive import SERVER_CUT_EXTENSION
from tui_gateway import server
from tui_gateway import ws as ws_mod

_SCOPE = {"type": "websocket", "path": "/api/ws", "headers": [], "query_string": b""}


class _NeverAccepted(WebSocket):
    """Skips the handshake. ``send_text`` is stubbed so the ready frame lets the read loop start;
    ``receive_text`` is starlette's own."""

    async def accept(self, subprotocol=None, headers=None):
        pass

    async def send_text(self, data):
        pass


def _run(monkeypatch, caplog, on_read, *, socket=WebSocket, peer_gone_after=None):
    """Drive ``handle_ws``; return (receive ERRORs, all ERRORs, close line, sessions torn down).

    *on_read* runs inside the client's first frame; the blank frame it then delivers is skipped, so
    the next ``receive_text()`` meets whatever state the socket was left in.
    """
    torn_down, transports, sends = [], [], []
    monkeypatch.setattr(server, "_close_sessions_for_transport",
                        lambda transport, **_k: torn_down.append(transport) or (0, 0))
    monkeypatch.setattr(server, "_release_wake_for_transport", lambda *_a: None)
    real = ws_mod.WSTransport
    monkeypatch.setattr(ws_mod, "WSTransport",
                        lambda *a, **k: transports.append(real(*a, **k)) or transports[-1])
    inbound = [{"type": "websocket.connect"}]

    async def main():
        async def receive():
            if inbound:
                return inbound.pop()
            await on_read(ws, transports[-1])
            return {"type": "websocket.receive", "text": "\n"}

        async def send(_message):
            sends.append(1)
            if peer_gone_after is not None and len(sends) > peer_gone_after:
                raise OSError("peer gone")  # what uvicorn raises once the client is gone

        ws = socket({**_SCOPE, "app": SimpleNamespace(state=SimpleNamespace())}, receive, send)
        await asyncio.wait_for(ws_mod.handle_ws(ws), 5)

    caplog.set_level(logging.INFO, logger=ws_mod._log.name)
    asyncio.run(main())
    errors = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    closed = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ws closed")]
    return [e for e in errors if e.startswith("ws receive failed")], errors, closed[-1], torn_down == transports


async def _push_event(_ws, transport):
    await transport.write_async({"jsonrpc": "2.0", "method": "event", "params": {"type": "status.update"}})


def test_client_that_left_ends_the_loop_without_an_error(monkeypatch, caplog):
    # Accept and the ready frame go out; the next send finds the peer gone.
    _, errors, closed, torn_down = _run(monkeypatch, caplog, _push_event, peer_gone_after=2)

    assert errors == []
    assert "reason=client_left" in closed
    assert torn_down


def test_client_that_left_before_the_ready_frame_is_not_an_error(monkeypatch, caplog):
    # Only the accept goes out; the ready frame finds the peer gone.
    _, errors, closed, torn_down = _run(monkeypatch, caplog, _push_event, peer_gone_after=1)

    assert errors == []
    assert "reason=client_left" in closed
    assert torn_down


@pytest.mark.parametrize("sends_before_gone", [1, 2], ids=["ready-frame", "read-loop"])
def test_send_that_finds_the_socket_cut_by_the_server_is_not_blamed_on_the_client(monkeypatch, caplog,
                                                                               sends_before_gone):
    class _CutByGuard(WebSocket):
        async def accept(self, subprotocol=None, headers=None):
            self.scope["extensions"] = {SERVER_CUT_EXTENSION: True}  # what the drain guard leaves behind
            await super().accept(subprotocol, headers)

    _, errors, closed, torn_down = _run(monkeypatch, caplog, _push_event, socket=_CutByGuard,
                                        peer_gone_after=sends_before_gone)

    assert errors == []
    assert "reason=server_cut" in closed
    assert torn_down


async def _read_disconnect_then_close(ws, _transport):
    await ws.close()
    ws.client_state = WebSocketState.DISCONNECTED  # the peer's disconnect message was already read


def test_receive_failure_after_the_peers_disconnect_was_read_is_quiet(monkeypatch, caplog):
    _, errors, closed, _ = _run(monkeypatch, caplog, _read_disconnect_then_close)

    assert errors == []
    assert "reason=client_left" in closed


class _CutByServerBeforeRead(WebSocket):
    async def accept(self, subprotocol=None, headers=None):
        self.scope["extensions"] = {SERVER_CUT_EXTENSION: True}
        await super().accept(subprotocol, headers)


async def _refuse_read_after_cut(ws, _transport):
    # a cut whose failed send left the app's next receive refused: what the read loop meets
    raise RuntimeError('Need to call "accept" first')


def test_read_refused_after_a_server_cut_is_not_logged_as_a_failure(monkeypatch, caplog):
    _, errors, closed, _ = _run(monkeypatch, caplog, _refuse_read_after_cut, socket=_CutByServerBeforeRead)

    assert errors == []
    assert "reason=server_cut" in closed


class _BrokenReadySend(WebSocket):
    async def send_text(self, data):
        raise RuntimeError("send broke on our side")


def test_ready_frame_that_fails_on_our_side_is_still_an_error(monkeypatch, caplog):
    _, errors, closed, _ = _run(monkeypatch, caplog, _push_event, socket=_BrokenReadySend)

    assert [e for e in errors if e.startswith("ws ready frame send failed")]
    assert "reason=ready_send_failed" in closed


async def _close_ourselves(ws, _transport):
    await ws.close()


async def _boom(_ws, _transport):
    raise RuntimeError("boom")


@pytest.mark.parametrize("on_read, socket", [
    (_push_event, _NeverAccepted),
    (_close_ourselves, WebSocket),
    (_boom, WebSocket),
], ids=["never-accepted", "closed-by-us", "other-runtime-error"])
def test_receive_failure_without_a_departed_client_is_still_an_error(monkeypatch, caplog, on_read, socket):
    receive_errors, _, closed, _ = _run(monkeypatch, caplog, on_read, socket=socket)

    assert len(receive_errors) == 1
    assert "reason=receive_failed" in closed
    assert [r for r in caplog.records if r.exc_info and r.getMessage().startswith("ws receive failed")]
