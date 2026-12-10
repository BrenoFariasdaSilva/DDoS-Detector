"""Boot eligibility follows the authoritative effective OOM policy."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

from utils.oom_policy import RestartPolicy


@dataclass(frozen=True)
class BootPolicy:
    """Operational limits, independent of the scientific and OOM retry budgets."""

    policy: str = 'auto'
    backend: str = 'auto'
    max_attempts: int = 3
    readiness_attempts: int = 12
    retry_seconds: float = 30.0
    max_concurrent: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.policy, str) or self.policy not in {'auto', 'enabled', 'disabled'}:
            raise ValueError('boot recovery policy must be auto, enabled or disabled')
        if not isinstance(self.backend, str) or self.backend not in {'auto', 'systemd', 'cron'}:
            raise ValueError('boot recovery backend must be auto, systemd or cron')
        for name in ('max_attempts', 'readiness_attempts', 'max_concurrent'):
            if type(getattr(self, name)) is not int or not 1 <= getattr(self, name) <= 100:
                raise ValueError(f'boot recovery {name} must be an integer between 1 and 100')
        if (
            isinstance(self.retry_seconds, bool)
            or not isinstance(self.retry_seconds, (int, float))
            or not math.isfinite(self.retry_seconds)
            or not 1 <= self.retry_seconds <= 3600
        ):
            raise ValueError('boot recovery retry_seconds must be between 1 and 3600')

    def requested(self, oom: RestartPolicy) -> bool:
        """Reject a per-run opt-out that contradicts enabled OOM recovery."""
        if oom.enabled and self.policy == 'disabled':
            raise ValueError('boot recovery cannot be disabled for a run with effective OOM restart enabled')
        return oom.enabled or self.policy == 'enabled'


def resolve_boot_policy(config: dict, script: str, cli: argparse.Namespace | None = None) -> BootPolicy:
    """Resolve CLI over script over shared settings; legacy configs follow OOM."""
    values = {}
    for section in (config.get('execution', {}), config.get(script, {})):
        if not isinstance(section, dict) or not isinstance(section.get('boot_recovery', {}), dict):
            raise ValueError('boot recovery configuration sections must be mappings')
        values.update(section.get('boot_recovery', {}))
    if cli is not None and getattr(cli, 'boot_recovery', None) is not None:
        values['policy'] = cli.boot_recovery
    try:
        return BootPolicy(**values)
    except TypeError as error:
        raise ValueError(f'invalid boot recovery settings: {error}') from error


def add_boot_recovery_arguments(parser: argparse.ArgumentParser) -> None:
    """Expose standalone recovery without adding another required opt-in."""
    parser.add_argument(
        '--boot-recovery',
        choices=('auto', 'enabled', 'disabled'),
        default=None,
        help='Boot recovery policy (auto follows effective OOM; disabled conflicts with enabled OOM)',
    )
