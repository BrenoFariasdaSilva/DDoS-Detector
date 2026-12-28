"""Pair validation benchmarks by seed and aggregate repeats by independent source unit."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import binomtest

ABLATABLE_RATIOS = (0.05, 0.10, 0.15, 0.25, 0.50, 0.75, 1.00)
SUMMARY_METRICS = ("weighted_f1", "macro_f1", "accuracy", "balanced_accuracy")


@dataclass(frozen=True)
class AblationRun:
    """One within-population benchmark and its caller-declared source replication unit."""

    ratio: float
    source_unit: str
    report: dict[str, Any]


def summarize_paired_ablations(runs: Sequence[AblationRun], *, seed: int = 42) -> dict:
    """Report paired deltas against 0% and give each declared independent source unit equal weight."""
    pairs: dict[tuple[float, str, str], dict[str, dict[int, dict]]] = defaultdict(lambda: defaultdict(dict))
    supplied: dict[float, set[tuple[str, int]]] = defaultdict(set)
    for run in runs:
        if run.ratio not in ABLATABLE_RATIOS or not run.source_unit:
            raise ValueError("Ablations require a supported positive ratio and a declared source unit")
        report = run.report
        if report.get("evaluation_population") != "real_validation":
            raise ValueError("Ablation reports must evaluate on real validation data")
        pair_seed = report["seed"]
        run_key = (run.source_unit, pair_seed)
        if run_key in supplied[run.ratio]:
            raise ValueError(f"Duplicate ablation ratio, source unit, and seed: {run.ratio}, {run_key}")
        supplied[run.ratio].add(run_key)
        original = report["arms"]["original_only"]
        for name, arm in report["arms"].items():
            if name == "original_only":
                continue
            if arm["validation_rows"] != original["validation_rows"]:
                raise ValueError("Ablation arm and 0% control must share a validation population")
            for classifier, control in original["classifiers"].items():
                candidate = arm["classifiers"][classifier]
                deltas = {
                    metric: float(candidate[metric]) - float(control[metric])
                    for metric in SUMMARY_METRICS
                    if metric in control and metric in candidate
                }
                for label, expected in control.get("per_class", {}).items():
                    measured = candidate.get("per_class", {}).get(label, {})
                    for metric in ("f1", "precision", "recall"):
                        if measured.get(metric) is not None and expected.get(metric) is not None:
                            deltas[f"per_class/{label}/{metric}"] = float(measured[metric]) - float(expected[metric])
                if any(not np.isfinite(delta) or not -1 <= delta <= 1 for delta in deltas.values()):
                    raise ValueError("Ablation metric differences must be finite and lie in [-1, 1]")
                pairs[run.ratio, name, classifier][run.source_unit][pair_seed] = deltas

    if not pairs:
        raise ValueError("Specify at least one compared augmentation arm")
    rng = np.random.default_rng(seed)
    comparisons, significance = [], []
    for (ratio, arm_name, classifier), sources in sorted(pairs.items()):
        paired = {(source, pair_seed) for source, repeats in sources.items() for pair_seed in repeats}
        if supplied[ratio] != paired:
            raise ValueError(f"Ablation arm {arm_name!r} is missing paired trials for ratio {ratio}")
        comparison: dict[str, Any] = {
            "ratio": ratio,
            "control_ratio": 0.0,
            "arm": arm_name,
            "classifier": classifier,
            "source_units": len(sources),
            "deltas_by_source_and_seed": sources,
            "metrics": {},
        }
        observations = [entry for repeats in sources.values() for entry in repeats.values()]
        class_metrics = sorted(set().union(*(entry.keys() for entry in observations)) - set(SUMMARY_METRICS))
        for metric in (*SUMMARY_METRICS, *class_metrics):
            if any(metric not in entry for entry in observations):
                comparison["metrics"][metric] = {"status": "incomplete_metric"}
                continue
            unit_means = np.array(
                [np.mean([entry[metric] for entry in sources[name].values()]) for name in sorted(sources)]
            )
            summary: dict[str, Any] = {
                "mean_paired_delta": float(unit_means.mean()),
                "standard_deviation_across_units": float(unit_means.std(ddof=1)) if len(unit_means) > 1 else None,
                "bootstrap_95_percent_interval": None,
                "paired_sign_test_p_value": None,
                "holm_adjusted_p_value": None,
            }
            if len(unit_means) >= 5:
                summary["bootstrap_95_percent_interval"] = bootstrap_interval(unit_means, rng)
                positives = int(np.count_nonzero(unit_means > 0))
                nonzero = int(np.count_nonzero(unit_means))
                if nonzero >= 5:
                    pvalue = float(binomtest(positives, nonzero, p=0.5).pvalue)
                    summary["paired_sign_test_p_value"] = pvalue
                    significance.append((pvalue, summary))
            comparison["metrics"][metric] = summary
        comparisons.append(comparison)

    for (_, summary), adjusted in zip(significance, holm([p for p, _ in significance]), strict=True):
        summary["holm_adjusted_p_value"] = adjusted
    return {
        "schema_version": 1,
        "evaluation_population": "real_validation",
        "statistical_unit": "caller_declared_independent_source",
        "minimum_units_for_inference": 5,
        "comparisons": comparisons,
    }


def bootstrap_interval(
    values: np.ndarray, rng: np.random.Generator, iterations: int = 2000, confidence: float = 0.95
) -> list[float]:
    """Return a bounded-batch percentile interval over independent source means."""
    if iterations < 1 or not 0 < confidence < 1 or len(values) == 0:
        raise ValueError("Invalid bootstrap parameters")
    bootstraps = np.empty(iterations)
    for start in range(0, iterations, 64):
        end = min(start + 64, iterations)
        samples = rng.integers(len(values), size=(end - start, len(values)))
        bootstraps[start:end] = values[samples].mean(axis=1)
    tail = 0.025 if confidence == 0.95 else (1 - confidence) / 2
    return np.quantile(bootstraps, (tail, 1 - tail)).tolist()


def holm(probabilities: Sequence[float]) -> list[float]:
    """Apply the Holm step-down adjustment and restore input ordering."""
    result = [0.0] * len(probabilities)
    adjusted = 0.0
    for index, (position, value) in enumerate(sorted(enumerate(probabilities), key=lambda item: item[1])):
        if not 0 <= value <= 1:
            raise ValueError("Invalid probability")
        adjusted = max(adjusted, min(1.0, (len(probabilities) - index) * value))
        result[position] = adjusted
    return result
