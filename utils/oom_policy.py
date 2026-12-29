"""Shared OOM retry policy and configuration precedence."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from typing import Any

STACKING_AUTO_RESTART_ON_OOM_DEFAULT = True

CLI_POLICY_FIELDS = {
    'auto_restart_on_oom': 'enabled',
    'oom_max_restart_attempts': 'max_restart_attempts',
    'oom_restart_delay': 'restart_delay_seconds',
    'oom_restart_backoff_factor': 'backoff_factor',
    'oom_restart_max_delay': 'max_restart_delay_seconds',
}


@dataclass(frozen=True)
class RestartPolicy:
    """Validated limits shared by worker and primary-process recovery."""

    enabled: bool = True
    max_restart_attempts: int = 3
    restart_delay_seconds: float = 10.0
    backoff_factor: float = 2.0
    max_restart_delay_seconds: float = 300.0

    def __post_init__(self) -> None:
        if type(self.enabled) is not bool:
            raise ValueError('OOM recovery enabled must be a boolean')
        if type(self.max_restart_attempts) is not int or self.max_restart_attempts < 0:
            raise ValueError('OOM max restart attempts must be a nonnegative integer')
        for name in ('restart_delay_seconds', 'backoff_factor', 'max_restart_delay_seconds'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'OOM {name} must be a finite number')
        if self.restart_delay_seconds < 0 or self.max_restart_delay_seconds < 0 or self.backoff_factor < 1:
            raise ValueError('OOM delay limits must be nonnegative and backoff factor at least one')

    def delay_for(self, attempt: int) -> float:
        """Return bounded exponential delay for a one-based restart attempt."""
        if type(attempt) is not int or attempt < 1:
            raise ValueError('OOM restart attempt must be positive')
        if self.restart_delay_seconds == 0:
            return 0.0
        try:
            delay = self.restart_delay_seconds * self.backoff_factor ** (attempt - 1)
        except OverflowError:
            return self.max_restart_delay_seconds
        return min(self.max_restart_delay_seconds, delay)


def resolve_restart_policy(config: dict, script: str, cli: argparse.Namespace | None = None) -> RestartPolicy:
    """Resolve CLI over script and shared policy, including native script defaults."""
    execution = config.get('execution', {})
    script_config = config.get(script, {})
    if not isinstance(execution, dict) or not isinstance(script_config, dict):
        raise ValueError('OOM configuration sections must be mappings')
    shared = execution.get('oom_recovery', {})
    specific = script_config.get('oom_recovery', {})
    if not isinstance(shared, dict) or not isinstance(specific, dict):
        raise ValueError('OOM recovery sections must be mappings')
    values: dict[str, Any] = dict(shared)
    if script == 'stacking':
        values['enabled'] = script_config.get('auto_restart_on_oom', STACKING_AUTO_RESTART_ON_OOM_DEFAULT)
    if script == 'stacking' and 'oom_max_restart_attempts' in script_config:
        values['max_restart_attempts'] = script_config['oom_max_restart_attempts']
    values.update(specific)
    if cli is not None:
        values.update(
            {
                target: getattr(cli, source)
                for source, target in CLI_POLICY_FIELDS.items()
                if getattr(cli, source, None) is not None
            }
        )
    return RestartPolicy(**values)


def apply_oom_cli_overrides(config: dict, script: str, cli: argparse.Namespace) -> None:
    """Persist explicit CLI choices for a script's existing config pipeline."""
    overrides = {
        target: getattr(cli, source)
        for source, target in CLI_POLICY_FIELDS.items()
        if getattr(cli, source, None) is not None
    }
    if overrides:
        script_config = config.setdefault(script, {})
        script_config.setdefault('oom_recovery', {}).update(overrides)
        if script == 'stacking' and 'enabled' in overrides:
            script_config['auto_restart_on_oom'] = overrides['enabled']


def add_oom_recovery_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the same optional recovery controls on script parsers."""
    from utils.boot_policy import add_boot_recovery_arguments
    from utils.provenance_options import add_arguments

    add_boot_recovery_arguments(parser)
    add_arguments(parser)
    enabled = parser.add_mutually_exclusive_group()
    enabled.add_argument(
        '--auto-restart-on-oom',
        action='store_true',
        dest='auto_restart_on_oom',
        default=None,
        help='Enable automatic recovery after confirmed OOM',
    )
    enabled.add_argument(
        '--no-auto-restart-on-oom',
        action='store_false',
        dest='auto_restart_on_oom',
        default=None,
        help='Disable automatic OOM recovery',
    )
    parser.add_argument('--oom-max-restart-attempts', type=int, help='Maximum automatic OOM restarts')
    parser.add_argument('--oom-restart-delay', type=float, help='Initial restart delay in seconds')
    parser.add_argument('--oom-restart-backoff-factor', type=float, help='Multiplier for successive restart delays')
    parser.add_argument('--oom-restart-max-delay', type=float, help='Maximum restart delay in seconds')
