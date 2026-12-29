"""Validate Stacking's metric conventions and report original and derived availability."""

import json
from math import isclose, isfinite

from utils.stacking.cache_schema import parse_cache_flag

from utils.stacking.statistics_analysis import metric_value, text
from .effects import Record, class_scores
from .observations import ALIASES, SCORES, Result
from .readers import _object

_CLASSES = "per_class_f1_scores"

# All fields emitted in experiment_metrics_metadata.json by persist_best_result_artifacts.
_IDENTITY = (
    "dataset execution_mode attack_types_combined feature_set classifier_type model_name model hyperparameter_mode "
    "experiment_id experiment_run experiment_mode augmentation_ratio data_augmentation_enabled n_features "
    "n_samples_train n_samples_test cv_method hyperparameters features_list"
).split()


def _field(name: str, value):
    if name == "data_augmentation_enabled":
        flag = parse_cache_flag(value)
        if flag is None:
            raise ValueError("Missing augmentation flag")
        return flag
    if name == "augmentation_ratio":
        ratio = float(value)
        if isinstance(value, bool) or not isfinite(ratio) or ratio < 0:
            raise ValueError("Invalid augmentation ratio")
        return ratio
    if name in ("experiment_run", "n_features", "n_samples_train", "n_samples_test"):
        if not text(value).isascii() or not text(value).isdecimal() or int(value) < 1:
            raise ValueError(f"Invalid experiment count: {name}")
        return int(value)
    if name in ("features_list", "hyperparameters", "attack_types_combined"):
        if name == "attack_types_combined" and (value is None or value == ""):
            return None
        if isinstance(value, str):
            value = json.loads(value, object_pairs_hook=_object)
        if name == "attack_types_combined" and value == []:
            return None
        if name == "hyperparameters":
            if not isinstance(value, dict):
                raise ValueError("Missing estimator parameters")
        elif (
            not isinstance(value, list)
            or not value
            or not all(isinstance(x, str) and text(x) for x in value)
            or len(set(value)) != len(value)
        ):
            raise ValueError(f"Invalid ordered experiment field: {name}")
        return value
    if not isinstance(value, str) or not text(value):
        raise ValueError(f"Missing experiment field: {name}")
    return value


def verify_identity(observed: Record, raw: Record, experiment: Record) -> None:
    """Require the complete three-way producer identity, decoding CSV representations only."""
    if not isinstance(experiment, dict):
        raise ValueError("Missing experiment metadata")
    for name in _IDENTITY:
        if any(name not in item for item in (observed, raw, experiment)):
            raise ValueError(f"Incomplete experiment identity: {name}")
        values = {
            json.dumps(_field(name, item[name]), sort_keys=True, allow_nan=False)
            for item in (observed, raw, experiment)
        }
        if len(values) != 1:
            raise ValueError(f"Conflicting experiment identity: {name}")
    if len(_field("features_list", observed["features_list"])) != observed["n_features"]:
        raise ValueError("Feature count differs from recorded predictors")
    if observed["execution_mode"] == "combined_files" and not _field(
        "attack_types_combined", observed["attack_types_combined"]
    ):
        raise ValueError("Missing combined label identity")
    if not text(observed.get("data_source")) or observed["data_source"] != raw.get("data_source"):
        raise ValueError("Conflicting data source")


def _labels(value) -> list[str]:
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, dict):
        value = [value[str(i)] for i in range(len(value))]
    if not isinstance(value, list) or not value or any(type(x) not in (str, int, float) or not text(x) for x in value):
        raise ValueError("Invalid class vocabulary")
    labels = list(map(str, value))
    if len(set(labels)) != len(labels):
        raise ValueError("Ambiguous class vocabulary")
    return labels


def _declared_labels(row: Record, key: str) -> list[str] | None:
    if not text(row.get(key)):
        return None
    if (
        key == "attack_types_combined"
        and row.get("execution_mode") == "separate_files"
        and _field(key, row[key]) is None
    ):
        return None
    return _labels(row[key])


def labels_for(row: Record, mapping: Record) -> list[str]:
    """Require the same class names, order and encoded identities across all available mappings."""
    if not isinstance(mapping.get("confusion_matrix_order"), list):
        raise ValueError("Missing ordered labels")
    labels = _labels(mapping["confusion_matrix_order"])
    for key in ("attack_types_combined", "classes", "class_label_mapping", "label_mapping"):
        actual = _declared_labels(row, key)
        if actual is None:
            continue
        if set(actual) != set(labels) or (key != "attack_types_combined" and actual != labels):
            raise ValueError(f"Conflicting class evidence in {key}")
    if "classification_report_order" in mapping and (
        not isinstance(mapping["classification_report_order"], list)
        or _labels(mapping["classification_report_order"]) != labels
    ):
        raise ValueError("Conflicting classification report order")
    if "encoded_to_class" in mapping:
        entries = mapping["encoded_to_class"]
        if not isinstance(entries, list) or len(entries) != len(labels):
            raise ValueError("Incomplete encoded mapping")
        for index, entry in enumerate(entries):
            if (
                type(entry["encoded_label"]) is not int
                or entry["encoded_label"] != index
                or _labels([entry["class_label"]])[0] != labels[index]
            ):
                raise ValueError("Conflicting encoded mapping")
    return labels


def check_contract(row: Record, labels: list[str], averages: set[str]) -> None:
    """Refuse overrides of the native weighted, macro and zero-division conventions."""
    for name in ("metric_average", "average", "averaging"):
        if name in row:
            if row[name] not in ("weighted", "macro"):
                raise ValueError("Unsupported or unknown averaging convention")
            averages.add(row[name])
            if len(averages) > 1:
                raise ValueError("Conflicting averaging conventions")
    if "zero_division" in row:
        value = row["zero_division"]
        if isinstance(value, bool) or value not in (0, "0"):
            raise ValueError("Unsupported or unknown zero-division convention")
    if "positive_label" in row and (len(labels) != 2 or str(row["positive_label"]) != labels[1]):
        raise ValueError("Incompatible positive label")
    if "metric_definitions" in row:
        definitions = row["metric_definitions"]
        if isinstance(definitions, str):
            definitions = json.loads(definitions)
        if not isinstance(definitions, dict) or not set(definitions).issubset(
            {"average", "metric_average", "averaging", "zero_division", "positive_label"}
        ):
            raise ValueError("Unsupported metric definitions")
        check_contract(definitions, labels, averages)


def _agree(record: Record, name: str, expected: float) -> None:
    value = metric_value(record, name)
    if value is None or not isclose(value, expected, abs_tol=1e-12, rel_tol=1e-12):
        raise ValueError(f"Conflicting {name}")


def check_metrics(record: Record, derived: Record) -> None:
    """Validate every recorded score before filling even one gap."""
    if set(record.get("_invalid_metrics", ())).intersection(derived):
        raise ValueError("Invalid original measurement")
    for key, expected in derived.items():
        if key == _CLASSES:
            if not text(record.get(key)):
                continue
            values = record[key]
            if isinstance(values, str):
                values = json.loads(values)
            if not isinstance(values, list) or len(values) != len(expected):
                raise ValueError("Conflicting class measurements")
            for original, computed in zip(values, expected, strict=True):
                if not isinstance(original, dict) or _labels([original["class_label"]])[0] != computed["class_label"]:
                    raise ValueError("Conflicting per-class order")
                for field in ("precision", "recall", "f1_score"):
                    if field == "f1_score" or field in original:
                        _agree(original, field, computed[field])
            continue
        for metric in (key, ALIASES.get(key)):
            if metric and text(record.get(metric)):
                _agree(record, metric, expected)


def _valid_classes(row: Record) -> bool:
    values = row.get(_CLASSES)
    if not isinstance(values, list) or not values:
        return False
    scores = class_scores(row)
    if len(scores) != len(values):
        return False
    try:
        for field in ("classes", "label_mapping", "class_label_mapping", "attack_types_combined"):
            labels = _declared_labels(row, field)
            if labels is not None and set(labels) != set(scores):
                return False
        return bool(_labels([entry["class_label"] for entry in values]))
    except (ValueError, TypeError, KeyError, RecursionError):
        return False


def metric_audit(results: list[Result]) -> list[dict]:
    """Report one row per reconciled identity, including unrecoverable timing gaps."""
    records = []
    for result in results:
        row = result.row
        derived = list(row.get("derived_metrics", ()))
        missing = [name for name in SCORES if row.get(name) is None]
        invalid = list(row.get("_invalid_metrics", ()))
        if not _valid_classes(row):
            missing.append(_CLASSES)
            if row.get(_CLASSES) is not None:
                invalid.append(_CLASSES)
        original = sorted(set(missing).union(derived))
        records.append(
            dict(
                identity=result.identity,
                cache_family=row.get("cache_family"),
                experiment_run=row.get("experiment_run"),
                original_missing=original,
                missing_count=len(original),
                missing_macro_f1_score=int("macro_f1_score" in original),
                missing_per_class_f1_scores=int(_CLASSES in original),
                invalid_metrics=sorted(set(invalid)),
                derived_metrics=derived,
                derived_count=len(derived),
                derived_values={name: row[name] for name in derived},
                evidence=row.get("_metric_evidence", []),
                method=(
                    "Raw confusion counts, true-support weighting, unweighted macro mean, zero_division=0"
                    if derived
                    else ""
                ),
                remaining_missing=missing,
                remaining_count=len(missing),
            )
        )
    return records
