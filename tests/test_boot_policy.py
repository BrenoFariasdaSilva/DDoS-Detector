"""The effective OOM setting implies boot eligibility without another opt-in."""

import argparse
from typing import Any

import pytest

from utils.boot_policy import BootPolicy, resolve_boot_policy
from utils.oom_policy import resolve_restart_policy


@pytest.mark.parametrize('script', ['pca', 'stacking'])
@pytest.mark.parametrize('oom', [True, False])
@pytest.mark.parametrize('boot', ['auto', 'enabled', 'disabled'])
def test_required_policy_matrix(script, oom, boot):
    config = {'execution': {'oom_recovery': {'enabled': oom}, 'boot_recovery': {'policy': boot}}}
    if script == 'stacking':
        config['stacking'] = {'oom_recovery': {'enabled': oom}}
    restart = resolve_restart_policy(config, script)
    policy = resolve_boot_policy(config, script)
    if oom and boot == 'disabled':
        with pytest.raises(ValueError, match='cannot be disabled'):
            policy.requested(restart)
    else:
        assert policy.requested(restart) is (oom or boot == 'enabled')
        assert restart.enabled is oom


def test_legacy_configuration_and_actual_oom_precedence():
    config: dict[str, Any] = {'stacking': {'auto_restart_on_oom': False}}
    assert not resolve_boot_policy(config, 'stacking').requested(resolve_restart_policy(config, 'stacking'))
    args = argparse.Namespace(auto_restart_on_oom=True)
    assert resolve_boot_policy(config, 'stacking').requested(resolve_restart_policy(config, 'stacking', args))
    config = {'execution': {'oom_recovery': {'enabled': False}}, 'pca': {'oom_recovery': {'enabled': True}}}
    assert resolve_boot_policy(config, 'pca').requested(resolve_restart_policy(config, 'pca'))
    args = argparse.Namespace(auto_restart_on_oom=False, boot_recovery='enabled')
    assert resolve_boot_policy(config, 'pca', args).requested(resolve_restart_policy(config, 'pca', args))
    assert not resolve_restart_policy(config, 'pca', args).enabled


def test_boot_precedence_and_invalid_settings():
    config = {
        'execution': {'boot_recovery': {'policy': 'disabled', 'backend': 'cron'}},
        'pca': {'boot_recovery': {'policy': 'enabled'}},
    }
    assert resolve_boot_policy(config, 'pca').policy == 'enabled'
    assert resolve_boot_policy(config, 'pca', argparse.Namespace(boot_recovery='auto')).policy == 'auto'
    assert resolve_boot_policy(config, 'pca').backend == 'cron'
    for values in (
        {'max_attempts': True},
        {'max_concurrent': 0},
        {'readiness_attempts': -1},
        {'retry_seconds': float('nan')},
        {'retry_seconds': True},
        {'retry_seconds': 0},
        {'backend': 'login'},
        {'policy': False},
    ):
        with pytest.raises(ValueError):
            BootPolicy(**values)
    with pytest.raises(ValueError):
        resolve_boot_policy({'execution': {'boot_recovery': {'unknown': 1}}}, 'pca')


def test_native_stacking_legacy_default_keeps_boot_requested_when_shared_policy_is_disabled():
    config: dict[str, Any] = {'execution': {'oom_recovery': {'enabled': False}}}
    restart = resolve_restart_policy(config, 'stacking')
    assert restart.enabled is True
    assert resolve_boot_policy(config, 'stacking').requested(restart) is True
    config['execution']['boot_recovery'] = {'policy': 'disabled'}
    with pytest.raises(ValueError, match='cannot be disabled'):
        resolve_boot_policy(config, 'stacking').requested(restart)
    config['stacking'] = {'oom_recovery': {'enabled': False}}
    assert not resolve_boot_policy(config, 'stacking').requested(resolve_restart_policy(config, 'stacking'))
