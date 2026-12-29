"""Configure independently selected cross-dataset studies and neutral bands."""

from argparse import ArgumentParser, BooleanOptionalAction
from math import isfinite
import re

from ..observations import SCORES
from .compatibility import Record

STUDIES = (
    "component_contributions",
    "direction_consistency",
    "magnitude_consistency",
    "classifier_rankings",
    "feature_selection",
    "augmentation_effectiveness",
    "augmentation_dose_response",
    "hyperparameter_optimization",
    "ensemble_contributions",
    "per_class",
    "computational_efficiency",
    "pareto_efficiency",
    "dataset_associations",
    "heterogeneity",
    "meta_analysis",
    "sensitivity_analysis",
    "methodological_robustness",
)


def arguments(parser: ArgumentParser) -> None:
    """Keep cross-dataset switches separate from within-dataset selection."""
    for name in STUDIES:
        parser.add_argument("--cross-" + name.replace("_", "-"), action=BooleanOptionalAction)
    parser.add_argument("--associations-enabled", action=BooleanOptionalAction)
    parser.add_argument("--associations-minimum-independent-sources", type=int)
    parser.add_argument("--meta-estimator", choices=("reml", "paule_mandel"))
    parser.add_argument("--meta-minimum-independent-sources", type=int)
    parser.add_argument("--meta-confidence-level", type=float)
    for name in (
        "meta-enabled",
        "meta-prediction-interval",
        "sensitivity-enabled",
        "sensitivity-leave-one-source-out",
        "sensitivity-leave-one-dataset-out",
    ):
        parser.add_argument("--" + name, action=BooleanOptionalAction)
    parser.add_argument("--practical-equivalence", action=BooleanOptionalAction)
    parser.add_argument("--neutral-threshold", metavar="METRIC=VALUE", action="append")


def configure(config: Record, args: Record) -> None:
    """Override thresholds by metric and reject ambiguous or unbounded values."""
    for name in STUDIES:
        if "cross_" + name in args:
            config["studies"][name] = args.pop("cross_" + name)
    _inference(config, args)
    band = config["practical_equivalence"]
    band["thresholds"] = dict(band["thresholds"])
    if "practical_equivalence" in args:
        band["enabled"] = args.pop("practical_equivalence")
    seen = set()
    for spec in args.pop("neutral_threshold", []):
        metric, _, number = spec.partition("=")
        if metric in seen:
            raise ValueError("Duplicate neutral threshold")
        seen.add(metric)
        band["thresholds"][metric] = float(number)
    for metric, value in band["thresholds"].items():
        if (
            metric not in (*SCORES, "f1_score")
            or type(value) not in (int, float)
            or not 0 <= value <= 1
            or metric.endswith("_s")
            or not isfinite(value)
        ):
            raise ValueError("Expected a predictive metric and a neutral threshold in [0, 1]")
    if band["enabled"] and not band["thresholds"]:
        raise ValueError("Declare practical equivalence thresholds before enabling them")


def _inference(config: Record, args: Record) -> None:
    """Validate each variance declaration and mandatory scientific safeguards."""
    for key, prefix in (("associations", "associations"), ("meta_analysis", "meta"), ("sensitivity", "sensitivity")):
        for field in config[key]:
            flag = prefix + "_" + field
            if flag in args:
                config[key][field] = args.pop(flag)
    if config["associations"]["minimum_independent_sources"] < 10:
        raise ValueError("Association tests require at least ten independent sources")
    meta = config["meta_analysis"]
    if (
        meta["minimum_independent_sources"] < 5
        or not 0 < meta["confidence_level"] < 1
        or meta["estimator"] not in ("reml", "paule_mandel")
        or meta["model"] != "random_effects"
        or not meta["require_verified_matching"]
        or not meta["require_sampling_variance"]
    ):
        raise ValueError("Invalid random-effects settings or disabled safeguard")
    for key, entry in config["sampling_variances"].items():
        if (
            not isinstance(key, str)
            or not re.fullmatch("[0-9a-f]{64}", key)
            or not isinstance(entry, dict)
            or set(entry) != {"variance", "source_unit", "method", "evidence", "sample_size", "verified"}
            or type(entry["variance"]) not in (float, int)
            or not 0 < entry["variance"] <= 1
            or type(entry["sample_size"]) is not int
            or entry["sample_size"] < 2
            or not all(isinstance(entry[k], str) and entry[k].strip() for k in ("source_unit", "evidence"))
            or entry["method"] not in ("paired_bootstrap", "paired_analytic", "paired_jackknife")
            or entry["verified"] is not True
        ):
            raise ValueError("Invalid paired sampling variance declaration")
