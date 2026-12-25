"""A Kanban card pinned to a self-hosted provider never walks a cloud fallback (card t_9ebb1607).

The pin sets only the first model. Today the owner profile's ``fallback_providers`` could still
carry a pinned card onto a cloud provider at three points: resolution time
(``resolve_runtime_with_fallback`` walking the frozen config's chain after an AuthError), mid-run
(the ``AIAgent(fallback_model=...)`` provider ladder in ``agent/turn_recovery.py``), and helper
calls (``_try_main_fallback_chain`` / ``_try_configured_fallback_chain`` reading the config the
managed worker's child serves — the session's frozen config). A card pinned to a self-hosted
(loopback/private/tailnet) provider now freezes a self-hosted-only chain at launch
(``local_fallback_only``); with nothing self-hosted left the run fails with the pinned provider's
own error. Unpinned cards and cards pinned to a cloud provider keep today's exact behaviour.

Stubs only, no network: every provider resolve is patched; the loopback URLs are never dialed.
"""

import json
from dataclasses import asdict
from types import SimpleNamespace
from unittest.mock import patch

from hermes_cli.auth import AuthError
from hermes_cli.fallback_config import get_fallback_chain

LOCAL_PIN = 'http://127.0.0.1:9/v1'      # the pinned provider's own endpoint (stub, never dialed)
LOCAL_RUNG = 'http://127.0.0.1:10/v1'    # a second self-hosted fallback (stub, never dialed)
CLOUD = 'https://cloud.stub/v1'          # a cloud fallback (stub, never dialed)

# The profile's declared chain: one self-hosted rung that must survive a stay-local restriction,
# and one cloud rung that must never ride a self-hosted-pinned card.
CHAIN = [
    {'provider': 'qwen4stub2', 'model': 'local-two'},
    {'provider': 'cloudstub', 'model': 'cloud-model'},
]

PROFILE_CHAIN = [{'provider': 'cloudstub', 'model': 'cloud-model'}]


def _config(chain=None, **extra):
    config = {
        'model': {'default': 'qwen4stub', 'provider': 'qwen4stub', 'base_url': LOCAL_PIN},
        'providers': {
            'qwen4stub': {'name': 'qwen4stub', 'api': LOCAL_PIN},
            'qwen4stub2': {'name': 'qwen4stub2', 'api': LOCAL_RUNG},
        },
        'fallback_providers': list(CHAIN if chain is None else chain),
    }
    config.update(extra)
    return config


def _task(**overrides):
    fields = {'model_override': 'qwen4stub', 'provider_override': 'qwen4stub',
              'reasoning_effort': None, 'assignee': 'tester', 'id': 't_local_fallback'}
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _authority(profile_chain):
    """The owner side ``_fallback_chain`` reads from: an ordinary session's refresh returns the
    profile's live chain — the thing a pinned card must not inherit."""
    return SimpleNamespace(runner=SimpleNamespace(_refresh_fallback_model=lambda: list(profile_chain)))


def _launch(task, cwd, config):
    """The launch policy in the shape production produces: ``build_kanban_policy`` marks the card's
    policy with its kanban context (``kanban_json``) beside the request."""
    from dataclasses import replace
    from gateway.session_kanban import kanban_launch_policy
    return replace(kanban_launch_policy(task, cwd, config),
                   kanban_json=json.dumps({'task_id': 't_local_fallback'}))


def _failing_resolver(requested, cloud='cloudstub'):
    """``resolve_runtime_provider`` stub: the pinned primary and every local rung raise AuthError;
    the cloud entry resolves. Records every requested provider."""
    def resolve(**kwargs):
        provider = str(kwargs.get('requested') or '')
        requested.append(provider)
        if provider == cloud:
            return {'api_key': 'stub', 'base_url': CLOUD, 'provider': cloud,
                    'api_mode': 'chat_completions'}
        raise AuthError(f'no credentials for {provider}')
    return resolve


def test_loopback_pinned_card_resolution_failure_does_not_reach_cloud(tmp_path):
    """First vector: the pinned endpoint fails at resolution. The walk must stay on self-hosted
    entries; with every local rung down, the run fails with the pinned provider's own error
    instead of crossing to the cloud entry."""
    from gateway.session_worker_construct import route_runtime
    requested = []
    policy = _launch(_task(), str(tmp_path), _config())
    frozen, model = policy.effective()
    outcome, failure = None, None
    with patch('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime', return_value=None), \
         patch('hermes_cli.runtime_provider.resolve_runtime_provider', side_effect=_failing_resolver(requested)):
        try:
            outcome = route_runtime(policy, frozen, model, None)
        except AuthError as exc:
            failure = exc
    assert 'cloudstub' not in requested, (
        f'hole: a self-hosted-pinned card walked onto a cloud fallback (requested: {requested})')
    assert outcome is None, 'a substituted route was returned to the card'
    assert failure is not None and 'qwen4stub' in str(failure), (
        "with nothing self-hosted left the run must fail with the pinned provider's own error")


def test_loopback_pinned_card_mid_run_chain_is_self_hosted_only(tmp_path):
    """Second vector: the chain handed to the managed worker (``construct_v1`` -> the agent's
    provider ladder) must be the frozen self-hosted-only restriction, never the profile's live
    chain."""
    from gateway.session_worker_construct import _fallback_chain
    policy = _launch(_task(), str(tmp_path), _config())
    chain = _fallback_chain(_authority(PROFILE_CHAIN), policy) or []
    providers = {str(entry.get('provider')) for entry in chain}
    assert 'cloudstub' not in providers, (
        f"hole: the card's mid-run ladder would walk the profile chain {chain}")
    assert 'qwen4stub2' in providers, 'the self-hosted rung must survive the restriction'
    assert json.loads(policy.request_json).get('local_fallback_only') is True


def test_loopback_pinned_card_auxiliary_chain_stays_local(tmp_path, monkeypatch):
    """Third vector: a helper call (compression; vision and title walk the same router) whose main
    provider is down reads the main fallback chain from the config its process serves — the
    session's frozen config in a managed worker. It must see self-hosted entries only."""
    from agent import auxiliary_client
    policy = _launch(_task(), str(tmp_path), _config())
    home = tmp_path / 'worker-home'
    home.mkdir()
    (home / 'config.yaml').write_text(json.dumps(policy.effective()[0]), encoding='utf-8')
    monkeypatch.setenv('HERMES_HOME', str(home))
    resolved = []

    def resolve_client(provider, model=None, **kwargs):
        resolved.append(str(provider))
        if str(provider).endswith('cloudstub'):
            return SimpleNamespace(base_url=CLOUD), 'cloud-model'  # the cloud rung is up
        return None, None  # the pin and every local rung are down

    with patch('agent.auxiliary_client.resolve_provider_client', side_effect=resolve_client), \
         patch('agent.auxiliary_client._is_provider_unhealthy', return_value=False):
        client, _model, label = auxiliary_client._try_main_fallback_chain('compression', 'qwen4stub')
    # Fidelity first: the walker must have read the fixture's chain, not some other config.
    assert 'qwen4stub2' in resolved, (
        f'the aux walker did not read the fixture chain (resolved: {resolved})')
    assert 'cloudstub' not in str(label), (
        f'hole: the auxiliary chain walked onto a cloud fallback (label: {label})')
    assert client is None or 'cloudstub' not in str(label)


def test_loopback_pinned_card_with_only_cloud_fallbacks_fails_without_crossing(tmp_path):
    """Nothing self-hosted left: the frozen chain is empty and the resolution walk exhausts, so the
    run fails with the pinned provider's own error; the cloud entry is never requested."""
    from gateway.session_worker_construct import route_runtime
    requested = []
    policy = _launch(_task(), str(tmp_path),
                     _config(chain=[{'provider': 'cloudstub', 'model': 'cloud-model'}]))
    assert get_fallback_chain(policy.effective()[0]) == [], (
        'a cloud-only chain must restrict to nothing, not survive')
    frozen, model = policy.effective()
    failure = None
    with patch('hermes_cli.runtime_provider_custom._resolve_named_custom_runtime', return_value=None), \
         patch('hermes_cli.runtime_provider.resolve_runtime_provider', side_effect=_failing_resolver(requested)):
        try:
            route_runtime(policy, frozen, model, None)
        except AuthError as exc:
            failure = exc
    assert 'cloudstub' not in requested, (
        f'hole: a self-hosted-pinned card walked onto a cloud fallback (requested: {requested})')
    assert failure is not None and 'qwen4stub' in str(failure)


def test_unpinned_card_keeps_the_profile_chain(tmp_path):
    """A card without a pin behaves as before: no marker, no restriction, the profile's live chain
    at every point."""
    from gateway.session_worker_construct import _fallback_chain
    policy = _launch(_task(model_override=None, provider_override=None), str(tmp_path), _config())
    assert 'local_fallback_only' not in json.loads(policy.request_json)
    assert {entry['provider'] for entry in get_fallback_chain(policy.effective()[0])} == {
        'qwen4stub2', 'cloudstub'}
    chain = _fallback_chain(_authority(PROFILE_CHAIN), policy) or []
    assert [entry['provider'] for entry in chain] == ['cloudstub']


def test_cloud_pinned_card_keeps_the_profile_chain(tmp_path):
    """A card pinned to a cloud provider behaves as before — and the held loopback ``base_url`` is
    NOT the pin's endpoint, so no restriction fires just because the profile's own route is local."""
    from gateway.session_worker_construct import _fallback_chain
    policy = _launch(_task(model_override='claude-sonnet-5', provider_override='anthropic'),
                     str(tmp_path), _config())
    assert 'local_fallback_only' not in json.loads(policy.request_json)
    assert {entry['provider'] for entry in get_fallback_chain(policy.effective()[0])} == {
        'qwen4stub2', 'cloudstub'}
    chain = _fallback_chain(_authority(PROFILE_CHAIN), policy) or []
    assert [entry['provider'] for entry in chain] == ['cloudstub']


def test_restriction_covers_both_fallback_config_shapes(tmp_path):
    """The legacy ``fallback_model`` key and the per-task ``auxiliary.<task>.fallback_chain`` list
    are restricted exactly like ``fallback_providers``."""
    config = _config()
    config['fallback_model'] = [
        {'provider': 'cloudstub', 'model': 'legacy-cloud'},
        {'provider': 'qwen4stub2', 'model': 'legacy-local'},
    ]
    config['auxiliary'] = {'compression': {'fallback_chain': [
        {'provider': 'cloudstub', 'model': 'aux-cloud'},
        {'provider': 'qwen4stub2', 'model': 'aux-local'},
    ]}}
    policy = _launch(_task(), str(tmp_path), config)
    frozen = policy.effective()[0]
    providers = {entry['provider'] for entry in get_fallback_chain(frozen)}
    assert 'cloudstub' not in providers, f'hole: a cloud entry survived the restriction: {providers}'
    assert 'qwen4stub2' in providers
    aux_chain = (frozen.get('auxiliary') or {}).get('compression', {}).get('fallback_chain')
    assert {entry['provider'] for entry in aux_chain} == {'qwen4stub2'}


def test_restriction_survives_policy_restore_after_a_crash(tmp_path):
    """A retry of an attempt admitted before a crash restores the stored policy: the marker and the
    restricted chain must ride it."""
    from gateway.session_policy import restore_policy
    from gateway.session_worker_construct import _fallback_chain
    policy = _launch(_task(), str(tmp_path), _config())
    restored = restore_policy(asdict(policy))
    assert json.loads(restored.request_json).get('local_fallback_only') is True
    chain = _fallback_chain(_authority(PROFILE_CHAIN), restored) or []
    providers = {entry['provider'] for entry in chain}
    assert 'cloudstub' not in providers, f'hole: the restored policy walked the profile chain: {chain}'
    assert 'qwen4stub2' in providers