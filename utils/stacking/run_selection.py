"""Validate Stacking run selection before supervision and scientific imports."""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable, Mapping
from typing import Any

_SETTING = "experiment_run_workers"
_SOURCE = "evaluation." + _SETTING
# The existing seed derivation repeats after this many runs.
_SEED_PERIOD = 2**32 - 1


class RunSelectionError(ValueError):
    """A malformed or incompatible run selection must never fall back to Run 1."""


def _workers(entries: Iterable[tuple[Any, Any]], source: str) -> dict[int, int]:
    workers: dict[int, int] = {}
    for key, count in entries:
        if isinstance(key, str) and re.fullmatch(r"[1-9][0-9]{0,9}", key):
            key = int(key)
        if type(key) is not int or not 1 <= key <= _SEED_PERIOD:
            raise RunSelectionError(f"{source} needs canonical decimal run IDs from 1 through {_SEED_PERIOD}")
        if key in workers:
            raise RunSelectionError(f"Duplicate {source} entry for Run {key}")
        if type(count) is not int or count not in (0, 1):
            raise RunSelectionError(f"{source} for Run {key} must be the integer 0 or 1")
        workers[key] = count
    return workers


def _mapping(value: object) -> dict[int, int]:
    if not isinstance(value, Mapping):
        raise RunSelectionError(f"{_SOURCE} must be a mapping, e.g. {{2: 1, 6: 1}}")
    return _workers(value.items(), _SOURCE)


def parse_workers(value: str) -> dict[int, int]:
    """Parse assignments without allowing last-write-wins or numeric coercion."""
    entries = []
    for pair in value.split(","):
        match = re.fullmatch(r"([1-9][0-9]*)=([01])", pair)
        if not match:
            raise RunSelectionError("--experiment-run-workers expects RUN=0 or RUN=1, e.g. 2=1,6=1")
        entries.append((match[1], int(match[2])))
    return _workers(entries, "--experiment-run-workers")


class _RunWorkers(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        if getattr(namespace, self.dest, None) is not None:
            raise argparse.ArgumentError(self, "supply one comma-separated map")
        try:
            setattr(namespace, self.dest, parse_workers(values))
        except RunSelectionError as error:
            raise argparse.ArgumentError(self, str(error)) from error


def register_workers(parser: argparse.ArgumentParser) -> None:
    """Keep preflight and normal CLI parsing identical."""
    parser.add_argument(
        "--experiment-run-workers",
        action=_RunWorkers,
        metavar="RUN=0|1,...",
        help=(
            "Replace evaluation.experiment_run_workers. An absent or all-zero map runs 1 through --experiment-runs "
            "sequentially. Positive entries select only those IDs in numeric order, e.g. 2=1,6=1, "
            "regardless of the count. Multiple IDs use resource-admitted processes on Linux or macOS "
            "and require feature-set workers off. Feature workers support only a single selected ID in combined mode."
        ),
    )


def load_yaml(stream: Any) -> Any:
    """Load one document, checking run-worker spellings and duplicates before building dictionaries.

    Require PyYAML only here. Return None for an empty stream. Invalid worker maps raise
    RunSelectionError and YAML errors propagate. Dispose the loader but leave the caller's stream open.
    """
    import yaml

    loader = yaml.SafeLoader(stream)
    try:
        root = loader.get_single_node()
        if root is None:
            return None
        if isinstance(root, yaml.MappingNode):
            loader.flatten_mapping(root)
            sections = [value for key, value in root.value if key.value == "evaluation"]
            maps: list[yaml.Node] = []
            for section in sections:
                if isinstance(section, yaml.MappingNode):
                    loader.flatten_mapping(section)
                    maps.extend(value for key, value in section.value if key.value == _SETTING)
            if maps and (len(maps) > 1 or len(sections) > 1):
                raise RunSelectionError(f"Duplicate {_SOURCE} section")
            for workers in maps:
                if not isinstance(workers, yaml.MappingNode) or workers.tag != "tag:yaml.org,2002:map":
                    raise RunSelectionError(f"{_SOURCE} must be a mapping")
                loader.flatten_mapping(workers)
                entries = []
                for key, count in workers.value:
                    if key.tag not in ("tag:yaml.org,2002:int", "tag:yaml.org,2002:str"):
                        raise RunSelectionError(f"{_SOURCE} needs positive integer or decimal string run IDs")
                    if count.tag != "tag:yaml.org,2002:int" or count.value not in ("0", "1"):
                        raise RunSelectionError(f"{_SOURCE} values must be the integer 0 or 1")
                    entries.append((key.value, int(count.value)))
                _workers(entries, _SOURCE)
        return loader.construct_document(root)
    finally:
        loader.dispose()


def selected_run_ids(config: dict) -> tuple[int, ...]:
    """Return active IDs in admission order, or an empty tuple for the legacy path."""
    workers = _mapping(config.get("evaluation", {}).get(_SETTING, {}))
    return tuple(sorted(run for run, active in workers.items() if active))


def experiment_run_ids(config: dict) -> tuple[int, ...] | range:
    """Resolve the requested runs without expanding sparse gaps or allocating a count-sized tuple."""
    from utils.stacking.cli_config import validate_experiment_runs

    count = validate_experiment_runs(config.get("stacking", {}).get("experiment_runs", 1), "stacking.experiment_runs")
    return selected_run_ids(config) or range(1, count + 1)


def describe_runs(config: dict) -> str:
    """Distinguish selected IDs from the sequential count in startup summaries."""
    if selected := selected_run_ids(config):
        return "selected IDs " + ", ".join(map(str, selected)) + " only (numeric admission order)"
    if config.get("stacking", {}).get("rerun_cached_experiments"):
        return "cached rerun allocation"
    return f"{config.get('stacking', {}).get('experiment_runs', 1)} sequential (no active run workers)"


def apply_selection(config: dict, args: argparse.Namespace | None = None) -> None:
    """Apply CLI replacement and validate the effective selection on an isolated config."""
    evaluation = dict(config.get("evaluation", {}))
    override = getattr(args, _SETTING, None)
    if isinstance(override, str):
        override = parse_workers(override)
    workers = _mapping(evaluation.get(_SETTING, {}) if override is None else override)
    evaluation[_SETTING] = workers
    config["evaluation"] = evaluation
    if not any(workers.values()):
        return

    stacking = config.get("stacking", {})
    if stacking.get("rerun_cached_experiments") or getattr(args, "rerun_cached_experiments", None):
        raise RunSelectionError("Positive run workers cannot be combined with --rerun-cached-experiments")
    if getattr(args, "cache_statistics_only", False) or getattr(args, "prune_completed_models", None):
        raise RunSelectionError("Clear run selection with --experiment-run-workers 1=0 for offline maintenance")

    def check_seed(section: str, seed: object) -> None:
        if type(seed) is not int or not 0 <= seed <= _SEED_PERIOD:
            raise RunSelectionError(f"{section}.random_state must be an integer between 0 and {_SEED_PERIOD}")

    check_seed("evaluation", evaluation.get("random_state", 42))
    for section in ("dataset", "automl", "tsne", "explainability"):
        if (seed := config.get(section, {}).get("random_state")) is not None:
            check_seed(section, seed)
    for name, model in config.get("models", {}).items():
        if isinstance(model, dict) and "random_state" in model:
            check_seed(f"models.{name}", model["random_state"])

    from utils.stacking.cli_config import resolve_cli_execution_mode, validate_feature_set_workers
    from utils.stacking.planning import FEATURE_SET_WORKER_KEYS

    feature_option = getattr(args, "feature_set_workers", None)
    features = evaluation.get("feature_set_workers") if feature_option is None else feature_option
    counts = validate_feature_set_workers(
        features, "evaluation.feature_set_workers", FEATURE_SET_WORKER_KEYS=FEATURE_SET_WORKER_KEYS
    )
    multiple = sum(workers.values()) > 1
    if any(counts.values()):
        if multiple:
            raise RunSelectionError("Multiple selected runs require all --feature-set-workers counts to be zero")
        mode = config.get("execution", {}).get("execution_mode", "both")
        if args is not None:
            mode = resolve_cli_execution_mode(config, args)
        if mode != "combined_files":
            raise RunSelectionError("Feature-set workers with a selected run require --combined-files")
    if multiple:
        diagnostic = getattr(args, "cache_recovery_only", None) or config.get("execution", {}).get(
            "cache_recovery_only"
        )
        if sys.platform not in ("linux", "darwin") and not diagnostic:
            raise RunSelectionError("Multiple selected runs require Linux or macOS process supervision")


def validate_launch(config: dict, argv: list[str]) -> None:
    """Reject invalid selections before boot enrollment or notification setup."""
    parser = argparse.ArgumentParser(add_help=False)
    register_workers(parser)
    parser.add_argument("--experiment-runs", type=int)
    parser.add_argument("--rerun-cached-experiments", nargs="?", const=1)
    parser.add_argument("--feature-set-workers")
    parser.add_argument("--combined-files", dest="combined_files_flag", action="store_true", default=None)
    parser.add_argument("--separate-files", dest="combined_files_flag", action="store_false")
    parser.add_argument("--both", action="store_true")
    parser.add_argument("--cache-recovery-only", action="store_true")
    parser.add_argument("--cache-statistics-only", action="store_true")
    parser.add_argument("--prune-completed-models")
    args, _ = parser.parse_known_args(argv)
    effective = dict(config)
    apply_selection(effective, args)
    if selected_run_ids(effective):
        from utils.stacking.cli_config import validate_experiment_runs

        count = args.experiment_runs
        if count is None:
            count = config.get("stacking", {}).get("experiment_runs", 1)
        validate_experiment_runs(count, "stacking.experiment_runs")
