"""A cold start does not wait out a long poll: a bot with nothing queued connects as fast as a busy one."""

import asyncio
import threading

import pytest

pytest.importorskip("telegram", reason="python-telegram-bot not installed")

from gateway.config import PlatformConfig
from plugins.platforms.telegram.adapter import TelegramAdapter
from tests.fakes.platforms.telegram_standin import TelegramStandin
from tests.waiting import async_wait_until


class _EmptyQueue(TelegramStandin):
    """Bot API with no updates: a poll that asks to wait is held until the test releases it."""

    def __init__(self):
        super().__init__()
        self.asked: list[float] = []
        self.released = threading.Event()

    async def _get_updates(self, params):
        self.asked.append(float(params.get("timeout") or 0))
        if self.asked[-1]:
            await asyncio.to_thread(self.released.wait, 60)
        return []


@pytest.mark.asyncio
async def test_cold_start_connects_while_the_update_queue_is_empty(monkeypatch):
    monkeypatch.setenv("HERMES_TELEGRAM_DISABLE_FALLBACK_IPS", "1")
    with _EmptyQueue() as api:
        adapter = TelegramAdapter(PlatformConfig(enabled=True, token=api.token, extra={
            "base_url": api.api_base, "base_file_url": api.file_base}))
        connecting = asyncio.create_task(adapter.connect())
        try:
            done, _ = await asyncio.wait({connecting}, timeout=10)
            assert done, f"connect() still waits for a long poll on an empty queue; polls asked for {api.asked} s"
            assert connecting.result() is True
            # Only the readiness poll is short: the loop goes back to long polling, not to a busy loop.
            await async_wait_until(lambda: len(api.asked) > 1)
            assert api.asked[0] == 0
            assert api.asked[1] > 0
        finally:
            api.released.set()
            await connecting
            await adapter.disconnect()
