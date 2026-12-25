"""The gateway stop ends the tui change watcher before it closes the stores the watcher reads.

A watcher pass that runs after the SessionDB close would read a closed store and reopen it
(the ``was closed while a read was still in flight`` warning). The stop must end the watcher
loop first; a pass still in progress past the bounded wait keeps the handles open instead.
"""
import threading
import time

import pytest

from tests.gateway import test_profile_reserve_reopen_warning as reopen

served = reopen.served

_WATCHER = "hermes-change-watcher"


class _FakeStore:
    """Stands in for the runner's SessionDB: records a read that lands after its close."""

    def __init__(self):
        self.closed = False
        self.reads_after_close = 0

    def close(self):
        self.closed = True

    def read(self):
        if self.closed:
            self.reads_after_close += 1


def _watcher_threads():
    return [t for t in threading.enumerate() if t.name == _WATCHER and t.is_alive()]


def _quiet_watcher(monkeypatch, server):
    monkeypatch.setattr(server, "_skin_watcher_started", False)
    monkeypatch.setattr(server, "_skin_watcher_thread", None)
    monkeypatch.setattr(server, "_skin_watcher_stop", None)
    # the start seeds these; restore them so no other test sees a baseline this one took
    for name in ("_change_sigs", "_change_checked_at", "_change_broadcast_at"):
        monkeypatch.setattr(server, name, {})
    monkeypatch.setattr(server, "_note_skin_broadcast", lambda: None)
    monkeypatch.setattr(server, "_broadcast_skin_if_changed", lambda: None)
    monkeypatch.setattr(server, "_wake_room_drivers", lambda: None)


def _stop_context():
    from gateway.run_shutdown import GatewayShutdownMixin
    return GatewayShutdownMixin._StopContext(deferred_count=lambda: 0, started_at=time.monotonic())


@pytest.fixture
def watcher(served, monkeypatch):
    from tui_gateway import server
    runner, _alpha = served
    store = _FakeStore()
    runner._session_db = store
    ticked = threading.Event()

    def pass_over_store():
        store.read()
        ticked.set()

    _quiet_watcher(monkeypatch, server)
    monkeypatch.setattr(server, "_broadcast_watched_changes", pass_over_store)
    yield runner, store, ticked, server
    server._stop_skin_watcher()


def test_gateway_stop_ends_the_watcher_before_the_store_close(watcher):
    from gateway.run import GatewayRunner
    runner, store, ticked, server = watcher
    server._ensure_skin_watcher()
    assert ticked.wait(5.0), "the watcher never ran a pass"
    assert _watcher_threads()

    GatewayRunner._stop_quiesce_and_close_session_dbs(runner, 60.0, _stop_context())

    assert store.closed, "the stop must still close the session DB"
    assert _watcher_threads() == [], "the watcher thread must end before the stop closes the stores"
    assert store.reads_after_close == 0


def test_a_pass_still_running_at_stop_keeps_the_stores_open(watcher, monkeypatch):
    from gateway.run import GatewayRunner
    runner, store, _ticked, server = watcher
    release = threading.Event()
    entered = threading.Event()

    def blocked_pass():
        entered.set()
        release.wait(10.0)
        store.read()

    monkeypatch.setattr(server, "_broadcast_watched_changes", blocked_pass)
    monkeypatch.setattr(server, "_SKIN_WATCHER_STOP_WAIT_S", 0.05)
    server._ensure_skin_watcher()
    assert entered.wait(5.0)

    GatewayRunner._stop_quiesce_and_close_session_dbs(runner, 60.0, _stop_context())

    assert not store.closed, "a pass still running must not find its store closed under it"
    release.set()
    assert store.reads_after_close == 0


def test_a_second_start_after_the_stop_runs_a_fresh_watcher(watcher):
    from gateway.run import GatewayRunner
    runner, store, ticked, server = watcher
    server._ensure_skin_watcher()
    assert ticked.wait(5.0)
    GatewayRunner._stop_quiesce_and_close_session_dbs(runner, 60.0, _stop_context())
    assert _watcher_threads() == []

    store.closed = False  # an in-process restart reopens the store
    ticked.clear()
    server._ensure_skin_watcher()
    assert ticked.wait(5.0), "a start after the stop must run the loop again"
    assert len(_watcher_threads()) == 1
