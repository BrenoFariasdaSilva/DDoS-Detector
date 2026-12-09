"""Evaluate a bounded successive-halving study on explicit validation evidence."""

from collections.abc import Callable, Mapping, Sequence
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from time import monotonic
from typing import Any

from filelock import FileLock
import numpy as np

from utils.atomic_file import atomic_write


def sample_training_configs(
    search_space: Mapping[str, Sequence[Any]], *, seed: int, max_trials: int
) -> list[dict[str, Any]]:
    """Draw mixed-radix trial indexes without materializing a Cartesian grid."""
    dimensions = sorted(search_space)
    choices = [list(values) for values in (search_space[name] for name in dimensions)]
    for values in choices:
        if not values or len(set(map(_canonical, values))) != len(values):
            raise ValueError("Each search dimension needs distinct choices")
    cardinality = 1
    for values in choices:
        cardinality *= len(values)
    if not dimensions or not 1 <= max_trials <= min(cardinality, 1024) or cardinality >= 2**63:
        raise ValueError("Provide a valid search space and a trial budget up to 1024")
    indices = np.random.default_rng(seed).choice(cardinality, size=max_trials, replace=False, shuffle=False)
    trials = []
    for index in indices:
        selected = {}
        position = int(index)
        for name, values in zip(dimensions, choices, strict=True):
            position, offset = divmod(position, len(values))
            selected[name] = values[offset]
        trials.append(selected)
    return trials


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def run_budgeted_study(
    configs: Sequence[dict[str, Any]],
    budgets: Sequence[int],
    evaluator: Callable[[dict[str, Any], int, Path, float], dict[str, Any]],
    *,
    workspace: Path,
    real_validation_sha256: str,
    scoring_policy: str,
    max_seconds: float,
) -> dict[str, Any]:
    """Resume validation-only trials and keep the top half at equal cumulative update budgets.

    The evaluator owns training and checkpoint recovery inside its trial workspace. It receives
    a monotonic deadline and reports actual optimizer updates and processed observations.
    """
    if (
        not 1 <= len(configs) <= 1024
        or not budgets
        or any(type(value) is not int or value < 1 for value in budgets)
        or list(budgets) != sorted(set(budgets))
        or not isfinite(max_seconds)
        or max_seconds <= 0
        or not real_validation_sha256
        or not scoring_policy
    ):
        raise ValueError("Provide bounded trials, increasing positive update budgets, and identified validation")
    trial_configs = {sha256(_canonical(config).encode()).hexdigest(): config for config in configs}
    if len(trial_configs) != len(configs):
        raise ValueError("Trial configurations must be distinct")
    study = {
        "version": 1,
        "trials": trial_configs,
        "budgets": list(budgets),
        "real_validation_sha256": real_validation_sha256,
        "scoring_policy": scoring_policy,
    }
    identity = sha256(_canonical(study).encode()).hexdigest()
    workspace = workspace / identity
    workspace.mkdir(parents=True, exist_ok=True)
    state_path = workspace / "evidence.json"
    deadline = monotonic() + max_seconds
    with FileLock(str(workspace / ".study.lock"), timeout=max_seconds):
        state: dict[str, Any] = (
            json.loads(state_path.read_text(encoding="utf-8"))
            if state_path.exists()
            else {"identity": identity, "study": study, "evidence": {}}
        )
        if state["identity"] != identity or _canonical(state["study"]) != _canonical(study):
            raise ValueError("Saved study does not match the active configuration")
        active = sorted(trial_configs)
        for budget in budgets:
            rung = state["evidence"].setdefault(str(budget), {})
            for trial in active:
                if trial not in rung:
                    if monotonic() >= deadline:
                        return {**state, "status": "time_budget_exhausted", "winning_trial": None}
                    trial_directory = workspace / trial
                    trial_directory.mkdir(exist_ok=True)
                    proof = evaluator(trial_configs[trial], budget, trial_directory, deadline)
                    _validate_evidence(proof, budget, real_validation_sha256, scoring_policy)
                    rung[trial] = proof

                    def write(staged: str) -> None:
                        Path(staged).write_text(_canonical(state), encoding="utf-8")

                    atomic_write(state_path, write)
                _validate_evidence(rung[trial], budget, real_validation_sha256, scoring_policy)
            active = sorted(
                (trial for trial in active if rung[trial]["eligible"]),
                key=lambda trial: (-rung[trial]["score"], trial),
            )
            if not active:
                return {**state, "status": "no_eligible_trials", "winning_trial": None}
            if budget != budgets[-1]:
                active = active[: (len(active) + 1) // 2]
        return {**state, "status": "complete", "winning_trial": active[0]}


def _validate_evidence(proof: dict, budget: int, validation: str, policy: str) -> None:
    if (
        proof.get("evaluation_population") != "real_validation"
        or proof.get("real_validation_sha256") != validation
        or proof.get("scoring_policy") != policy
        or proof.get("optimizer_updates") != budget
        or type(proof.get("eligible")) is not bool
        or not 0 <= proof.get("score", -1) <= 1
        or type(proof.get("observations_processed")) is not int
        or proof["observations_processed"] < budget
    ):
        raise ValueError("Trial evidence must match the validation policy and actual cumulative update budget")


def main(argv: Sequence[str] | None = None) -> int:
    """Run a bounded search using an explicitly trusted local experiment evaluator."""
    import argparse
    from importlib import import_module

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--spec", type=Path, required=True, help="JSON study space, budgets, and validation identity")
    parser.add_argument("--evaluator", required=True, help="Trusted local module:function")
    parser.add_argument("--workspace", type=Path, required=True, help="Isolated output directory for trials")
    parser.add_argument("--time-limit", type=float, required=True, help="Maximum study wall-clock budget in seconds")
    args = parser.parse_args(argv)
    try:
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        module, separator, name = args.evaluator.partition(":")
        if not separator or not name.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
            raise ValueError("Evaluator must be a trusted local module:function")
        evaluator = getattr(import_module(module), name)
        if not callable(evaluator):
            raise ValueError("Evaluator must be a callable Python function")
        configs = sample_training_configs(spec["search_space"], seed=spec["seed"], max_trials=spec["max_trials"])
        report = run_budgeted_study(
            configs,
            spec["update_budgets"],
            evaluator,
            workspace=args.workspace,
            real_validation_sha256=spec["real_validation_sha256"],
            scoring_policy=spec["scoring_policy"],
            max_seconds=args.time_limit,
        )
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ImportError, AttributeError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
