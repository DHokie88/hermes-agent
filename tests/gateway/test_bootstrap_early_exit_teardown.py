"""start_gateway exits that never reach running mode must not look like a clean shutdown."""
import asyncio
import logging
import re
import threading
import time

import pytest


_READY_NUMBERS = re.compile(
    r'Gateway runtime ready in (\d+(?:\.\d+)?)s: plugin recovery (\d+(?:\.\d+)?)s, '
    r'launch store (\d+(?:\.\d+)?)s, session authority (\d+(?:\.\d+)?)s, '
    r'control socket (\d+(?:\.\d+)?)s, other (\d+(?:\.\d+)?)s')


def _ready_line_values(line):
    """The six displayed seconds of the ready line: total, four named parts, other."""
    match = _READY_NUMBERS.search(line)
    assert match, line
    return tuple(float(value) for value in match.groups())


def _assert_ready_line_accounts(line):
    """The total equals the four named parts plus 'other' within display rounding.

    Each of the five displayed components is rounded to the nearest 0.1 s (error at
    most half a rounding unit each), so the rounded total can differ from the sum of
    the rounded parts by at most 0.30 s; a little slack covers float representation.
    """
    total, *parts = _ready_line_values(line)
    assert abs(total - sum(parts)) <= 0.35, line


class _ScriptedClock:
    """Drop-in ``time`` module stand-in scripting ``perf_counter``.

    Every attribute except ``perf_counter`` passes through to the real module, so
    only the boot window's clock is controlled. A window timed more often than
    scripted fails loudly (IndexError) instead of silently reusing a value.
    """

    def __init__(self, values):
        self._values = list(values)
        self._index = 0

    def __getattr__(self, name):
        return getattr(time, name)

    def perf_counter(self):
        value = self._values[self._index]
        self._index += 1
        return value


@pytest.mark.asyncio
async def test_refused_startup_keeps_startup_failed_and_crash_recovery(monkeypatch):
    from gateway import run as gateway_run
    from gateway.config import GatewayConfig, Platform, PlatformConfig
    from gateway.run_bootstrap import start_gateway
    from gateway.status import read_runtime_status
    from hermes_constants import get_hermes_home

    home = get_hermes_home()
    home.chmod(0o700)
    monkeypatch.setattr(gateway_run, '_hermes_home', home)
    for name in ('GATEWAY_ALLOW_ALL_USERS', 'WHATSAPP_ALLOW_ALL_USERS', 'WHATSAPP_DM_POLICY'):
        monkeypatch.delenv(name, raising=False)
    # The open-DM refusal: start() writes startup_failed and requests a clean exit before recovery.
    config = GatewayConfig(platforms={Platform.WHATSAPP: PlatformConfig(
        enabled=True, extra={'dm_policy': 'open'})})

    assert await asyncio.wait_for(start_gateway(config), 30) is True

    assert not (home / '.clean_shutdown').exists(), 'refused start wrote the clean-shutdown marker'
    assert read_runtime_status()['gateway_state'] == 'startup_failed'
    assert not (home / 'gateway.pid').exists()


@pytest.mark.asyncio
async def test_ready_publication_failure_stops_cron_and_housekeeping(monkeypatch, caplog):
    from gateway import run_bootstrap, run_runtime
    from gateway.config import GatewayConfig
    from hermes_constants import get_hermes_home

    get_hermes_home().chmod(0o700)
    stopped = threading.Event()
    threads = []

    def start_owned_threads(runner):
        for _ in range(2):
            thread = threading.Thread(target=stopped.wait, daemon=True)
            thread.start()
            threads.append(thread)
        return stopped, None, *threads

    def refuse_ready(runner):
        raise RuntimeError('gateway stopped before session API readiness')

    monkeypatch.setattr(run_bootstrap, '_start_gateway_start_cron_and_housekeeping', start_owned_threads)
    monkeypatch.setattr(run_runtime, 'publish_gateway_runtime_ready', refuse_ready)
    caplog.set_level(logging.INFO, logger='gateway.run')
    caplog.set_level(logging.INFO, logger='gateway.run_runtime')
    try:
        with pytest.raises(RuntimeError, match='before session API readiness'):
            await asyncio.wait_for(run_bootstrap.start_gateway(GatewayConfig()), 30)
        assert threads
        assert stopped.is_set(), 'READY failure left the cron ticker running'
        assert all(not thread.is_alive() for thread in threads)
        # The boot window's lines: this start emits each exactly once, holding its timed parts
        # and nothing that identifies a path, profile or key.
        ready = [record.getMessage() for record in caplog.records
                 if 'Gateway runtime ready in' in record.getMessage()]
        assert len(ready) == 1, ready
        for label in ('plugin recovery', 'launch store',
                      'session authority', 'control socket', 'other'):
            assert re.search(re.escape(label) + r' \d+(?:\.\d+)?s',
                             ready[0]), ready[0]
        assert str(get_hermes_home()) not in ready[0], ready[0]
        _assert_ready_line_accounts(ready[0])
        initialized = [record.getMessage() for record in caplog.records
                       if 'Gateway runtime initialization in' in record.getMessage()]
        assert len(initialized) == 1, initialized
        for label in ('profile store prewarm', 'authority loop', 'slowest home'):
            assert re.search(re.escape(label) + r' \d+(?:\.\d+)?s',
                             initialized[0]), initialized[0]
        assert str(get_hermes_home()) not in initialized[0], initialized[0]
    finally:
        stopped.set()
        for thread in threads:
            thread.join(timeout=2)


@pytest.mark.asyncio
async def test_ready_line_other_covers_every_unmeasured_interval(monkeypatch, caplog):
    """'other' is the residue of the total: it must carry the work BETWEEN the four
    named stages, and the parts plus other must equal the total exactly.

    A scripted clock gives each of the window's eight perf_counter reads a distinct
    value, so the reported numbers pin down which intervals are measured and which
    fall into 'other' — deterministic, no wall-clock dependence, no sleeps.
    """
    from gateway import run_bootstrap, run_runtime
    from gateway.config import GatewayConfig
    from hermes_constants import get_hermes_home

    get_hermes_home().chmod(0o700)
    stopped = threading.Event()
    threads = []

    def start_owned_threads(runner):
        for _ in range(2):
            thread = threading.Thread(target=stopped.wait, daemon=True)
            thread.start()
            threads.append(thread)
        return stopped, None, *threads

    def refuse_ready(runner):
        raise RuntimeError('gateway stopped before session API readiness')

    monkeypatch.setattr(run_bootstrap, '_start_gateway_start_cron_and_housekeeping', start_owned_threads)
    monkeypatch.setattr(run_runtime, 'publish_gateway_runtime_ready', refuse_ready)
    # The eight reads in order: recovery start/end, store start/end, authority start/end,
    # socket start/end. The gaps between the pairs are the unmeasured intervals:
    # 12->13 the config-reload verdict, 14->15 runner construction, 16->20 the
    # logging/signal wiring between authority completion and the socket start.
    monkeypatch.setattr(
        run_bootstrap, 'time',
        _ScriptedClock([10.0, 12.0, 13.0, 14.0, 15.0, 16.0, 20.0, 21.0]))
    caplog.set_level(logging.INFO, logger='gateway.run')
    try:
        with pytest.raises(RuntimeError, match='before session API readiness'):
            await asyncio.wait_for(run_bootstrap.start_gateway(GatewayConfig()), 30)
        ready = [record.getMessage() for record in caplog.records
                 if 'Gateway runtime ready in' in record.getMessage()]
        assert len(ready) == 1, ready
        assert str(get_hermes_home()) not in ready[0], ready[0]
        total, recovery, store, authority, socket_s, other = _ready_line_values(ready[0])
        assert (total, recovery, store, authority, socket_s) == (11.0, 2.0, 1.0, 1.0, 1.0), ready[0]
        # 'other' is exactly the three unmeasured gaps (1 + 1 + 4) and larger than any
        # single named stage: it carries the between-stage work, not a stage of its own.
        assert other == 6.0, ready[0]
        assert other > max(recovery, store, authority, socket_s), ready[0]
        assert total == recovery + store + authority + socket_s + other, ready[0]
        _assert_ready_line_accounts(ready[0])
    finally:
        stopped.set()
        for thread in threads:
            thread.join(timeout=2)
