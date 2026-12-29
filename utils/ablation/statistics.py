"""Separate repeated-run descriptions from verified independent-source inference."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from statistics import mean

import numpy as np
from scipy.stats import binomtest, wilcoxon

from utils.augmentation_ablation import bootstrap_interval, holm
from utils.stacking.statistics_analysis import DIRECTIONS
from utils.stacking.statistics_identity import persisted_value, token
from utils.stacking.statistics_summary import calculate_metric_statistics

from .cross_dataset.compatibility import protocol
from .effects import Record, class_scores
from .observations import Result, verified_terms


@dataclass(frozen=True)
class Policy:
    """Prespecify inferential assumptions. Signed ranks require symmetric differences."""

    confidence: float = 0.95
    iterations: int = 2000
    minimum_sources: int = 5
    seed: int = 42
    symmetric: bool = False

    def __post_init__(self) -> None:
        if self.minimum_sources < 5 or not 0 < self.confidence < 1 or self.iterations < 1 or self.seed < 0:
            raise ValueError("Invalid statistical policy")


def describe(values: list[tuple[int, float]], metric: str) -> Record:
    """Summarize raw deltas without treating repeated measurements as independent."""
    direction = DIRECTIONS.get(metric, "higher")
    summary = calculate_metric_statistics(values, direction)
    for key in ("95% CI Lower", "95% CI Upper"):
        summary.pop(key)
    if not values:
        return summary
    raw = np.array([v for _, v in values], dtype=float)
    oriented = raw if direction == "higher" else -raw
    low, median, high = np.quantile(raw, [0.25, 0.5, 0.75])
    wins = int((oriented > 0).sum())
    losses = int((oriented < 0).sum())
    summary.update(
        median=float(median),
        iqr=float(high - low),
        minimum=float(raw.min()),
        maximum=float(raw.max()),
        variance=float(raw.var(ddof=1)) if len(raw) > 1 else None,
        wins=wins,
        losses=losses,
        ties=len(values) - wins - losses,
        improvement=float(oriented.mean()),
        win_fraction=wins / len(values),
        paired_dominance=(wins - losses) / len(values),
    )
    return summary


def infer(groups: Mapping[str, Mapping[str, list[float]]], policy: Policy) -> dict[str, Record]:
    """Weight each declared independent source equally and correct the tested family."""
    output: dict[str, Record] = {}
    tests: list[tuple[Record, str, float]] = []
    rng = np.random.default_rng(policy.seed)
    for design, units in sorted(groups.items()):
        values = np.array([mean(repeats) for _, repeats in sorted(units.items()) if repeats], dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite paired differences")
        result: Record = dict(source_count=len(values), status="insufficient independent sources")
        output[design] = result
        if len(values) < policy.minimum_sources:
            continue
        result.update(
            status="interval only",
            source_mean=float(values.mean()),
            confidence=policy.confidence,
            interval=bootstrap_interval(values, rng, policy.iterations, policy.confidence),
        )
        nonzero = values[values != 0]
        if len(nonzero) < policy.minimum_sources:
            continue
        result.update(status="tested", nonzero_sources=len(nonzero))
        tests.append((result, "sign", float(binomtest(int((nonzero > 0).sum()), len(nonzero)).pvalue)))
        if policy.symmetric and len(nonzero) == len(values) and len(set(abs(nonzero))) == len(nonzero):
            tests.append((result, "signed_rank", float(wilcoxon(nonzero, method="auto").pvalue)))
    for (record, name, p), adjusted in zip(tests, holm([item[2] for item in tests]), strict=True):
        record[name + "_p"] = p
        record[name + "_holm"] = adjusted
    return output


def _design(row: Record, timing: bool) -> str:
    keys = (
        "task",
        "attack_types_combined",
        "train_test_split",
        "n_features",
        "execution_mode",
        "evaluation_population",
        "cv_method",
        "class_label_mapping",
        "classes",
        "label_mapping",
        "model_name",
        "classifier_type",
        "model",
        "feature_set",
        "augmentation_ratio",
        "augmentation_method",
        "augmentation_allocation",
        "hyperparameter_mode",
        "architecture",
        "base_classifiers",
        "experiment_mode",
        "feature_groups",
    )
    return token(
        [
            protocol(row),
            *(row.get(k) for k in keys),
            persisted_value(row, "hyperparameters"),
            persisted_value(row, "features_list"),
            row["Hardware"] if timing else None,
        ]
    )


def summarize(
    edges: Iterable[Record],
    observations: Mapping[str, Result],
    *,
    source_units: Mapping[str, str] | None = None,
    policy: Policy = Policy(),
    inference_enabled: bool = True,
) -> list[Record]:
    """Keep metric-specific support and isolate unverified or undeclared source populations."""
    samples: dict[str, list[tuple[int, float]]] = defaultdict(list)
    relative: dict[str, list[float]] = defaultdict(list)
    units: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    metadata: dict[str, Record] = {}
    pairs: dict[str, list[Record]] = defaultdict(list)
    owners: dict[tuple[str, str], str] = {}
    conflicts: set[str] = set()
    seen = set()
    for edge in edges:
        left, right = (observations[edge[k]].row for k in ("reference", "candidate"))
        dataset = edge["dataset"]
        source = (source_units or {}).get(dataset)
        eligible = (
            inference_enabled
            and source
            and edge["grade"] == "A"
            and all(
                row.get("task")
                and row.get("cv_method")
                and row.get("evaluation_population") == "real_validation"
                and verified_terms(row)
                for row in (left, right)
            )
        )
        designs = {}
        for name, value in edge["deltas"].items():
            pair = (edge["reference"], edge["candidate"], edge["factor"], edge.get("label"), name)
            if pair in seen:
                continue
            seen.add(pair)
            timing = name.endswith("_s")
            if timing not in designs:
                designs[timing] = [_design(r, timing) for r in (left, right)]
            design = token([designs[timing], edge["factor"], edge["grade"], edge.get("label"), name])
            key = token(
                [
                    dataset,
                    design,
                    left["cache_family"],
                    left.get("dataset"),
                    left.get("n_samples_test"),
                    left.get("dataset_sha256"),
                    left.get("split_id"),
                    left.get("partition_identity"),
                ]
            )
            baseline = class_scores(left).get(edge["label"]) if "label" in edge else left.get(name)
            if baseline:
                relative[key].append(100 * value / baseline)
            pairs[key].append(dict(reference=edge["reference"], candidate=edge["candidate"], run=edge["run"]))
            metadata[key] = dict(
                pairs=pairs[key],
                model_name=left["model_name"],
                unit="seconds" if timing else "native score",
                dataset=dataset,
                design=design,
                factor=edge["factor"],
                before=edge["before"],
                after=edge["after"],
                grade=edge["grade"],
                metric=name,
                label=edge.get("label"),
                relative_count=len(relative[key]),
                mean_relative_percent=mean(relative[key]) if relative[key] else None,
                source_unit=source,
            )
            samples[key].append((edge["run"], value))
            if eligible and source:
                fingerprint = str(left.get("dataset_sha256") or "").lower()
                if not fingerprint or owners.setdefault((design, fingerprint), source) != source:
                    conflicts.add(design)
                units[design][source].append(value)
    for design in conflicts:
        units.pop(design, None)
    inference = infer(units, policy) if inference_enabled else {}
    for design in conflicts:
        inference[design] = {"status": "unverified independent source fingerprints"}
    return [
        {
            **metadata[k],
            **describe(samples[k], metadata[k]["metric"]),
            "inference": (
                {"status": "cross-dataset inference disabled"}
                if not inference_enabled
                else (
                    inference.get(metadata[k]["design"], {"status": "no verified independent validation evidence"})
                    if metadata[k]["source_unit"]
                    else {"status": "undeclared source"}
                )
            ),
        }
        for k in sorted(metadata)
    ]
