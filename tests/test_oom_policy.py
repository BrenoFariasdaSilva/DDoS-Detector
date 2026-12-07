"""Shared OOM configuration and retry policy contracts."""

import argparse
from typing import Any

import pytest

from utils.oom_policy import RestartPolicy, add_oom_recovery_arguments, apply_oom_cli_overrides, resolve_restart_policy
from utils.stacking import cli_config


def test_policy_precedence_and_legacy_stacking_toggle():
    config: dict[str, Any] = {
        'execution': {'oom_recovery': {'enabled': True, 'max_restart_attempts': 4}},
        'stacking': {'auto_restart_on_oom': False, 'oom_max_restart_attempts': 2},
    }
    assert not resolve_restart_policy(config, 'stacking').enabled
    assert resolve_restart_policy(config, 'stacking').max_restart_attempts == 2
    assert resolve_restart_policy(config, 'pca').max_restart_attempts == 4
    cli = argparse.Namespace(auto_restart_on_oom=True, oom_max_restart_attempts=1)
    assert resolve_restart_policy(config, 'stacking', cli) == RestartPolicy(max_restart_attempts=1)
    config['stacking']['oom_recovery'] = {'enabled': True, 'max_restart_attempts': 5}
    assert resolve_restart_policy(config, 'stacking').max_restart_attempts == 5
    assert resolve_restart_policy(config, 'stacking').enabled


def test_policy_validation_and_bounded_backoff():
    policy = RestartPolicy(restart_delay_seconds=10, backoff_factor=2, max_restart_delay_seconds=25)
    assert [policy.delay_for(attempt) for attempt in (1, 2, 3, 10000)] == [10, 20, 25, 25]
    for values in (
        {'enabled': 1},
        {'max_restart_attempts': -1},
        {'backoff_factor': 0.5},
        {'restart_delay_seconds': float('nan')},
        {'max_restart_delay_seconds': -1},
    ):
        with pytest.raises(ValueError):
            RestartPolicy(**values)
    with pytest.raises(ValueError):
        policy.delay_for(0)


def test_shared_cli_options_are_mutually_exclusive():
    parser = argparse.ArgumentParser()
    add_oom_recovery_arguments(parser)
    args = parser.parse_args(['--auto-restart-on-oom', '--oom-max-restart-attempts', '2'])
    assert args.auto_restart_on_oom is True
    assert args.oom_max_restart_attempts == 2
    with pytest.raises(SystemExit):
        parser.parse_args(['--auto-restart-on-oom', '--no-auto-restart-on-oom'])


def test_stacking_cli_uses_shared_options_and_preserves_legacy_toggle():
    parser = argparse.ArgumentParser()
    cli_config.register_pipeline_options(parser, int, int)
    args = parser.parse_args(
        [
            '--no-auto-restart-on-oom',
            '--oom-max-restart-attempts',
            '2',
            '--oom-restart-delay',
            '1.5',
            '--oom-restart-backoff-factor',
            '3',
            '--oom-restart-max-delay',
            '9',
        ]
    )
    config: dict[str, Any] = {
        'execution': {'oom_recovery': {'enabled': True}},
        'stacking': {'auto_restart_on_oom': True},
    }
    apply_oom_cli_overrides(config, 'stacking', args)
    assert config['stacking']['auto_restart_on_oom'] is False
    assert resolve_restart_policy(config, 'stacking') == RestartPolicy(
        enabled=False,
        max_restart_attempts=2,
        restart_delay_seconds=1.5,
        backoff_factor=3,
        max_restart_delay_seconds=9,
    )
    with pytest.raises(ValueError, match='delay'):
        resolve_restart_policy(config, 'stacking', argparse.Namespace(oom_restart_delay=-1))
