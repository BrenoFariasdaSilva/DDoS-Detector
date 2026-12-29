"""Configure independently selected cross-dataset studies and neutral bands."""

from argparse import ArgumentParser, BooleanOptionalAction
from math import isfinite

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
)


def arguments(parser: ArgumentParser) -> None:
    """Keep cross-dataset switches separate from within-dataset selection."""
    for name in STUDIES:
        parser.add_argument("--cross-" + name.replace("_", "-"), action=BooleanOptionalAction)
    parser.add_argument("--practical-equivalence", action=BooleanOptionalAction)
    parser.add_argument("--neutral-threshold", metavar="METRIC=VALUE", action="append")


def configure(config: Record, args: Record) -> None:
    """Override thresholds by metric and reject ambiguous or unbounded values."""
    for name in STUDIES:
        if "cross_" + name in args:
            config["studies"][name] = args.pop("cross_" + name)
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
