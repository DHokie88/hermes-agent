"""Which ``gateway.detached_workers`` a card worker of a multiplexed gateway follows.

One gateway process serves every profile, so its restart is what a worker has to survive. A card runs
as its assignee, whose own ``config.yaml`` rarely names the option: the setting of the gateway that
owns the process decides then, and a profile that does name it keeps its own answer.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gateway import session_managed_worker as managed
from gateway import systemd_scope
from gateway.run import _load_gateway_config, _profile_runtime_scope
from gateway.session_kanban import kanban_launch_policy
from gateway.session_local import _bypass_policy

pytestmark = pytest.mark.platforms('linux')

MODEL = 'model: {provider: custom, default: m, base_url: "http://127.0.0.1:9/v1"}\n'
CARD = SimpleNamespace(model_override=None, provider_override=None, reasoning_effort=None, assignee='worker')
ROW = {'admission_id': 'a' * 32}


@pytest.fixture
def homes(tmp_path, monkeypatch):
    """The gateway's own home and one served profile, under a systemd-supervised gateway with a user bus."""
    owner = tmp_path / '.hermes'
    worker = owner / 'profiles' / 'worker'
    worker.mkdir(parents=True)
    tools = tmp_path / 'bin'
    tools.mkdir()
    (tools / 'systemd-run').write_text('#!/bin/sh\nexit 1\n')
    (tools / 'systemd-run').chmod(0o755)
    monkeypatch.setenv('PATH', f"{tools}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv('HOME', str(tmp_path))
    monkeypatch.setenv('HERMES_HOME', str(owner))
    monkeypatch.setenv('INVOCATION_ID', 'gateway-unit')
    monkeypatch.setattr(systemd_scope, '_is_supervised_gateway_process', lambda: True)
    monkeypatch.setattr(systemd_scope, '_systemd_run_user_scope_available', lambda: True)
    return owner, worker


def _launch(home: Path, cwd: Path, *, bypass=False):
    """Freeze the policy as ``kanban.run`` does, in the serving profile's scope, and launch its worker."""
    with _profile_runtime_scope(home):
        config = _load_gateway_config()
        policy = (_bypass_policy({'cwd': str(cwd), 'model': 'm', 'ignore_user_config': True}, private_secrets={})
                  if bypass else kanban_launch_policy(CARD, str(cwd), config))
        argv, _env, detachable = managed._worker_launch(SimpleNamespace(profile_id=str(home)), ROW, policy)
    assert detachable is ('hermes-worker-mw-aaaaaaaaaaaa' in argv)  # detachable and scoped, or neither
    return detachable


@pytest.mark.parametrize('owner_says, profile_says, detached', [
    ('true', None, True),       # the board's workers: only the gateway's own config names it
    ('true', 'false', False),   # the profile opted out
    ('false', 'true', True),    # the profile opted in, as before
    ('false', None, False),
    (None, None, False),
    ('1', None, False),         # only a real true opts in
])
def test_card_worker_follows_the_gateway_unless_its_profile_answers(homes, tmp_path, owner_says, profile_says,
                                                                    detached):
    for home, value in zip(homes, (owner_says, profile_says), strict=True):
        (home / 'config.yaml').write_text(MODEL + (
            f'gateway: {{detached_workers: {value}}}\n' if value else 'gateway: {strict: false}\n'))
    assert _launch(homes[1], tmp_path) is detached


def test_a_session_that_ignores_config_does_not_follow_the_gateway(homes, tmp_path):
    for home in homes:
        (home / 'config.yaml').write_text(MODEL + 'gateway: {detached_workers: true}\n')
    assert _launch(homes[1], tmp_path)  # control: the same homes detach an ordinary card
    assert not _launch(homes[1], tmp_path, bypass=True)
