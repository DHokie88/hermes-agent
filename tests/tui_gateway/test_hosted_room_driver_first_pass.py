"""First passes of the hosted-room supervisors take turns.

A multiplexed gateway starts every served profile's supervisor in the same instant and each first pass reads that
profile's store, which used up the process's pooled readers. Only a few first passes run at once; one that
waited its full turn runs anyway.
"""

from __future__ import annotations

import threading
from contextlib import nullcontext
from pathlib import Path

import pytest

from persistence_assembly import open_persistence, profile_scope
from tests.waiting import wait_until
from tui_gateway import hosted_room_driver
from tui_gateway.hosted_room_driver import HostedRoomRuntime


class _Slots:
    """``slots`` turns; counts who asked and the longest wait each was willing to take."""

    def __init__(self, slots: int) -> None:
        self._free = threading.Semaphore(slots)
        self.waits: list[float] = []

    def acquire(self, timeout: float) -> bool:
        self.waits.append(timeout)
        # Far past the test's own deadlines: here a turn only ever comes from a release.
        return self._free.acquire(timeout=60)

    def release(self) -> None:
        self._free.release()


@pytest.fixture
def store(tmp_path: Path):
    with open_persistence(profile_scope(home=tmp_path)) as db:
        yield db


def _runtime(store, rooms) -> HostedRoomRuntime:
    return HostedRoomRuntime(store=store, placement="profile", rooms=rooms, rpc=object(),
                             turn_lock=lambda _profile: nullcontext())


def test_only_a_few_supervisors_run_their_first_pass_at_once(store, monkeypatch):
    slots, entered, finish = _Slots(8), [], threading.Event()
    monkeypatch.setattr(hosted_room_driver, "_FIRST_PASSES", slots, raising=False)

    def rooms():
        entered.append(threading.current_thread())
        finish.wait(timeout=30)
        return ()

    runtimes = [_runtime(store, rooms) for _ in range(12)]
    try:
        for runtime in runtimes:
            runtime.start()
        assert wait_until(lambda: len(entered) == 12 or (len(slots.waits) == 12 and len(entered) == 8), timeout=20)
        assert len(entered) == 8
        finish.set()
        assert wait_until(lambda: len(set(entered)) == 12, timeout=20)  # every one gets its turn
    finally:
        finish.set()
        for runtime in runtimes:
            assert runtime.stop(timeout=10)


def test_a_first_pass_without_a_free_turn_runs_after_at_most_a_second(store, monkeypatch):
    waits: list[float] = []

    class NoTurn:
        def acquire(self, timeout: float) -> bool:
            waits.append(timeout)
            return False  # the wait ran out

        def release(self) -> None:
            raise AssertionError("released a turn it never got")

    monkeypatch.setattr(hosted_room_driver, "_FIRST_PASSES", NoTurn(), raising=False)
    ran = threading.Event()
    runtime = _runtime(store, lambda: ran.set() or ())
    try:
        runtime.start()
        assert ran.wait(timeout=20)
        assert waits == [1.0]
    finally:
        assert runtime.stop(timeout=10)
