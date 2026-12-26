"""A write that times out on a stalled loop logs what the loop thread was running."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import selectors
import socket
import sys
import threading

import pytest

import tui_gateway.ws as ws_mod

_OLD_WARNING = "ws write slow (loop stalled"
_STACK_LINE = "ws loop stall stack"
_REPLY = {"id": "1", "result": {}}


class _FastWS:
    async def send_text(self, line: str) -> None:
        pass


class _HungWS:
    """The send never finishes, but the loop itself stays free."""

    async def send_text(self, line: str) -> None:
        await asyncio.Event().wait()


@pytest.fixture(autouse=True)
def _short_wait_and_fresh_window(monkeypatch):
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(ws_mod, "_stall_stack_at", float("-inf"), raising=False)


@pytest.fixture
def loop():
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    for task in asyncio.all_tasks(loop):
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            loop.run_until_complete(task)
    loop.close()


@contextlib.contextmanager
def _blocked(loop):
    """Hold the loop thread inside ``hog_the_chat_loop``, itself waiting in a selector: not idle."""
    reader, writer = socket.socketpair()
    entered = threading.Event()

    def hog_the_chat_loop() -> None:
        with selectors.DefaultSelector() as selector:
            selector.register(reader, selectors.EVENT_READ)
            entered.set()
            selector.select(5)  # SOURCE-TEXT-MARKER

    loop.call_soon_threadsafe(hog_the_chat_loop)
    try:
        assert entered.wait(5)
        yield
    finally:
        writer.send(b"x")
        # A round trip proves the loop is free again before the sockets close under it.
        asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=5)
        reader.close()
        writer.close()


def _messages(caplog, marker: str) -> list[str]:
    return [r.getMessage() for r in caplog.records if marker in r.getMessage()]


def test_blocked_loop_logs_the_blocking_function(loop, caplog):
    transport = ws_mod.WSTransport(_FastWS(), loop, peer="127.0.0.1:1")
    with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"), _blocked(loop):
        assert transport.write(_REPLY) is True
    assert len(_messages(caplog, _OLD_WARNING)) == 1
    [line] = _messages(caplog, _STACK_LINE)
    assert " hog_the_chat_loop" in line
    assert "some_avg10=" in line and "full_avg10=" in line
    assert "loop already running again" not in line
    assert "SOURCE-TEXT-MARKER" not in line and "\n" not in line
    assert line.count(" < ") <= 14


def test_second_timeout_in_the_window_warns_without_a_second_stack(loop, caplog):
    transport = ws_mod.WSTransport(_FastWS(), loop, peer="127.0.0.1:1")
    with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"), _blocked(loop):
        assert transport.write(_REPLY) is True
        assert transport.write(_REPLY) is True
    assert len(_messages(caplog, _OLD_WARNING)) == 2
    assert len(_messages(caplog, _STACK_LINE)) == 1


def test_idle_loop_is_reported_as_running_again(loop, caplog, monkeypatch):
    # No /proc/pressure (macOS, Windows): the stack is still logged.
    monkeypatch.setattr(ws_mod, "sample_pressure_stall", dict, raising=False)
    transport = ws_mod.WSTransport(_HungWS(), loop, peer="127.0.0.1:1")
    with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"):
        assert transport.write(_REPLY) is True
    [line] = _messages(caplog, _STACK_LINE)
    assert "loop already running again" in line
    assert "some_avg10=n/a full_avg10=n/a" in line


def test_failing_stack_read_changes_nothing(loop, caplog, monkeypatch):
    reads = []

    def _broken():
        reads.append(1)
        raise RuntimeError("no frames")

    transport = ws_mod.WSTransport(_FastWS(), loop, peer="127.0.0.1:1")
    with caplog.at_level(logging.WARNING, logger="tui_gateway.ws"), _blocked(loop):
        monkeypatch.setattr(sys, "_current_frames", _broken)
        assert transport.write(_REPLY) is True
    assert reads == [1]
    assert len(_messages(caplog, _OLD_WARNING)) == 1
    assert not _messages(caplog, _STACK_LINE)
