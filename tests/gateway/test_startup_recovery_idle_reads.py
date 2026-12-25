"""A profile with nothing queued reads its store a fixed number of times in native recovery.

The route index is the whole host's, and recovery runs for every served profile at start and again
each time one profile is hot-served. One lineage read per route was ~1,250 reads per idle profile.
"""
import pytest


@pytest.mark.asyncio
async def test_recovery_reads_of_an_idle_profile_do_not_grow_with_the_route_index(tmp_path, monkeypatch):
    from gateway.config import GatewayConfig, Platform
    from gateway.run import GatewayRunner
    from gateway.run_runtime import recover_profile_native_sessions
    from gateway.session import SessionSource
    from gateway.session_authority import initialize_session_authority
    from persistence.sqlite._state.readpool import read_pool_stats

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    monkeypatch.setattr('gateway.run._hermes_home', tmp_path)
    monkeypatch.setattr('hermes_state.DEFAULT_DB_PATH', tmp_path / 'state.db')
    runner = GatewayRunner(GatewayConfig(multiplex_profiles=False, sessions_dir=tmp_path / 'sessions'))
    authority = await initialize_session_authority(runner, profile_id=str(tmp_path), instance_id='idle')

    def route(chats):
        for chat in chats:
            runner.session_store.get_or_create_session(
                SessionSource(platform=Platform.TELEGRAM, chat_id=chat, chat_type='dm', user_id=chat))

    def reads():
        return sum(s['reads'] + s['writer_reads'] for s in read_pool_stats().values())

    async def reads_of_one_recovery():
        before = reads()
        assert await recover_profile_native_sessions(runner, authority) == {}
        return reads() - before

    try:
        route(['a'])
        few = await reads_of_one_recovery()
        assert few, 'no store read was counted, so this test proves nothing'
        route([f'chat-{n}' for n in range(20)])
        assert await reads_of_one_recovery() == few
    finally:
        runner.session_store.close_all_db_handles()
