"""Opt-in, run-local scheduling policy; never authorizes cache recovery."""

from collections.abc import Mapping
from dataclasses import dataclass

QUALITY_METRICS = ("weighted_f1_score", "accuracy")
DIRECTIONS = {"weighted_f1_score": "desc", "accuracy": "desc", "elapsed_time_s": "asc"}
DEFAULT_CRITERIA = tuple(DIRECTIONS.items())
CLI_CRITERIA = {
    "f1": (("weighted_f1_score", "desc"), ("elapsed_time_s", "asc")),
    "accuracy": (("accuracy", "desc"), ("elapsed_time_s", "asc")),
    "metrics": DEFAULT_CRITERIA,
}


@dataclass(frozen=True)
class PendingSortPolicy:
    """Validated configuration for the ordinary pending experiment scheduler."""

    enabled: bool = False
    criteria: tuple[tuple[str, str], ...] = DEFAULT_CRITERIA

    def as_config(self) -> dict:
        """Return fresh YAML-compatible values."""
        return {
            "enabled": self.enabled,
            "criteria": [{name: direction} for name, direction in self.criteria],
            "cache_scope": "current_run",
            "missing_metrics": "last",
        }


def resolve_policy(config: Mapping) -> PendingSortPolicy:
    """Validate the supported schema, including disabled policies."""
    raw = config.get("stacking", {}).get("pending_sort", {})
    prefix = "stacking.pending_sort"
    if not isinstance(raw, Mapping):
        raise ValueError(f"{prefix} must be a mapping")
    if set(raw) - {"enabled", "criteria", "cache_scope", "missing_metrics"}:
        raise ValueError(f"{prefix} contains unknown settings")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError(f"{prefix}.enabled must be a boolean")
    if raw.get("cache_scope", "current_run") != "current_run":
        raise ValueError(f"{prefix}.cache_scope must be current_run")
    if raw.get("missing_metrics", "last") != "last":
        raise ValueError(f"{prefix}.missing_metrics must be last")
    criteria = raw.get("criteria", [{name: direction} for name, direction in DEFAULT_CRITERIA])
    if not isinstance(criteria, list) or not criteria:
        raise ValueError(f"{prefix}.criteria must be a nonempty list of single-key mappings")
    parsed: list[tuple[str, str]] = []
    for entry in criteria:
        if not isinstance(entry, Mapping) or len(entry) != 1:
            raise ValueError(f"{prefix}.criteria entries must be single-key mappings")
        name, direction = next(iter(entry.items()))
        if name not in DIRECTIONS or direction != DIRECTIONS[name]:
            raise ValueError(f"{prefix}.criteria has an unsupported metric or direction: {entry}")
        if any(previous == name for previous, _ in parsed):
            raise ValueError(f"{prefix}.criteria must not contain duplicate metrics")
        parsed.append((name, direction))
    if parsed[0][0] not in QUALITY_METRICS:
        raise ValueError(f"{prefix}.criteria must start with a quality metric")
    if any(name == "elapsed_time_s" for name, _ in parsed[:-1]):
        raise ValueError(f"{prefix}.criteria may use elapsed_time_s only as the last tie-breaker")
    return PendingSortPolicy(enabled, tuple(parsed))


def apply_cli_policy(config: dict, cli_args) -> None:
    """Apply explicit CLI choice over YAML, then validate the effective policy."""
    stacking = config.setdefault("stacking", {})
    choice = getattr(cli_args, "pending_metric_sort", None)
    elapsed = getattr(cli_args, "sort_pending_by_elapsed_time", None)
    # Validate the YAML schema before changing only the selected settings.
    policy = resolve_policy(config)
    if choice in CLI_CRITERIA:
        policy = PendingSortPolicy(True, CLI_CRITERIA[choice])
        stacking["sort_pending_by_elapsed_time"] = False
    elif choice == "disabled" or elapsed is True:
        policy = PendingSortPolicy(False, policy.criteria)
    stacking["pending_sort"] = policy.as_config()
    if policy.enabled and stacking.get("rerun_cached_experiments", 0):
        raise ValueError("Pending metric sorting is incompatible with --rerun-cached-experiments")
