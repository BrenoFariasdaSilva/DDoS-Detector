"""Read canonical training contrasts without touching the producer or its locks."""

from collections import defaultdict
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation
from io import StringIO
import json
from math import isfinite
from pathlib import Path, PurePosixPath

from Dashboards.catalog import Artifact
from Dashboards.readers import ArtifactError, read_bytes, safe_path
from Dashboards.research.methodology_source import MAX_SOURCE_ROWS, _cache_member, _identity
from utils.stacking.cache_identity import (
    augmented_training_count_matches,
    merge_measurements,
    parameters_match,
    scientific_parameters,
)
from utils.stacking.cache_schema import CACHE_COLUMNS, parse_cache_flag, read_csv_rows
from utils.stacking.canonical_cache import methodology_status
from utils.stacking.statistics_analysis import factor_key
from utils.stacking.statistics_identity import token


def _count(value: str, field: str) -> int:
    """Validate persisted counts before converting to a bounded integer."""
    number = Decimal(value)
    if not number.is_finite() or not 0 < number < 2**63 or number != number.to_integral_value():
        raise ValueError(f"Invalid {field}")
    return int(number)


def _ratio(text: str) -> Decimal:
    """Normalize a decimal fraction or explicitly suffixed percentage."""
    value = text.strip()
    number = Decimal(value.removesuffix("%"))
    if not number.is_finite() or number < 0:
        raise ValueError("Invalid augmentation ratio")
    if not number:
        return Decimal(0)
    if not float(number) or not isfinite(float(number) * 2**63):
        raise ValueError("Invalid augmentation ratio")
    if value.endswith("%"):
        number /= 100
    if not float(number) or number != number.normalize():
        raise ValueError("Unrepresentable augmentation ratio")
    return number.normalize()


def _identity_key(row: dict, run: int) -> tuple:
    """Require producer identity, ordered features and compatible evaluation evidence."""
    if not row["experiment_run"].strip().isdecimal() or int(row["experiment_run"]) != run:
        raise ValueError("Run differs from filename")
    row["experiment_run"] = run
    for field in ("n_samples_train", "n_samples_test", "n_features"):
        row[field] = _count(row[field], field)
    if row["execution_mode"] not in {"combined_files", "separate_files"} or any(
        not row[field].strip() for field in ("model", "model_name", "feature_set")
    ):
        raise ValueError("Invalid execution mode or estimator")
    if row["classifier_type"] != ("Stacking" if row["model_name"] == "StackingClassifier" else "Individual"):
        raise ValueError("Invalid classifier type")
    ratio = _ratio(row["augmentation_ratio"])
    row["augmentation_ratio"] = str(ratio)
    identity = _identity(row)
    row["cache_identity"] = json.dumps(identity)
    feature_selection = parse_cache_flag(row["feature_selection_enabled"])
    if (
        feature_selection is None
        or (feature_selection and row["feature_set"] == "Full Features")
        or parse_cache_flag(row["hyperparameters_enabled"]) != (identity[5] == "optimized")
        or parse_cache_flag(row["data_augmentation_enabled"]) != bool(ratio)
        or (row["experiment_mode"] == "original_only" and ratio)
    ):
        raise ValueError("Contradictory experiment flags or ratio")

    features = json.loads(row["features_list"])
    if (
        not isinstance(features, list)
        or len(features) != row["n_features"]
        or not all(isinstance(name, str) and name.strip() for name in features)
    ):
        raise ValueError("Invalid ordered features")
    attacks = json.loads(row["attack_types_combined"] or "[]")
    if not all(isinstance(label, str) and label for label in attacks) or len(set(attacks)) != len(attacks):
        raise ValueError("Invalid attack scope")
    if row["per_class_f1_scores"]:
        for item in json.loads(row["per_class_f1_scores"]):
            if not isinstance(item, dict) or not 0 <= float(item["f1_score"]) <= 1:
                raise ValueError("Invalid per-class F1")
    status = methodology_status(row, identity, {"expected_cv_method": row["cv_method"]})
    if status != "compatible":
        raise ValueError(status)

    params = json.loads(row["hyperparameters"])
    if not isinstance(params, dict):
        raise ValueError("Invalid estimator parameters")
    json.dumps(params, allow_nan=False)
    # Sequence counts are fitted metadata. The producer's parameters_match
    # handles these after indexing rather than treating them as design factors.
    scoped = row
    if row["model"] == "LSTMClassifier":
        for counter in ("sequence_source_row_count", "discarded_prefix_rows", "mixed_label_windows", "skipped_groups"):
            params.pop(counter, None)
        scoped = {**row, "hyperparameters": params}
    key = factor_key(scoped, "Augmentation")
    if key is None:
        raise ValueError("Unsupported training contrast, data source or evaluation context")
    return (*key, feature_selection)


def _training_count(row: dict) -> int:
    """Use pre-window source sizes for sequence models when recorded."""
    count = row["n_samples_train"]
    if row["model"] == "LSTMClassifier":
        params = json.loads(row["hyperparameters"])
        if "sequence_source_row_count" not in params:
            raise ValueError("Missing sequence source count")
        count = _count(str(params["sequence_source_row_count"]), "sequence source count")
        if count < row["n_samples_train"]:
            raise ValueError("Inconsistent sequence source count")
    return count


def _matches(base: dict, candidate: dict) -> bool:
    """Apply producer parameter and training-population rules to one potential pair."""
    task = {
        "expected_model": base["model"],
        "expected_parameters": scientific_parameters(base["hyperparameters"]),
        "original_train_count": _training_count(base),
        "augmentation_ratio": float(candidate["augmentation_ratio"]),
    }
    if not parameters_match(task, candidate) or not augmented_training_count_matches(task, _training_count(candidate)):
        return False
    if base["execution_mode"] == "separate_files" and base["per_class_f1_scores"] and candidate["per_class_f1_scores"]:
        labels = [item["class_label"] for item in json.loads(base["per_class_f1_scores"])]
        return methodology_status(candidate, (), {"expected_class_labels": labels}) == "compatible"
    return True


def _location(row: dict) -> str:
    return f"{row['source_artifact']} · row {row['source_row']} · {row['model_name']} · {row['feature_set']}"


def _pair(records: list[tuple[tuple, dict]], audit: list[str]) -> tuple[list[dict], list[str], list[str]]:
    """Index baselines first and withhold ambiguous observations in either direction."""
    anchors: dict[tuple, list[dict]] = defaultdict(list)
    candidates = []
    ratios = set()
    seen: dict[str, dict] = {}
    conflicts = set()
    for key, row in records:
        ratio = Decimal(row["augmentation_ratio"])
        if ratio:
            ratios.add(ratio)
        identity = token(
            (key, str(ratio.normalize()), row["n_samples_train"], scientific_parameters(row["hyperparameters"]))
        )
        if identity in seen:
            try:
                compatible = merge_measurements(seen[identity], row)
            except (ValueError, TypeError, OverflowError):
                compatible = False
            if not compatible:
                conflicts.add(identity)
                audit.append(f"{_location(row)} · conflict with row {seen[identity]['source_row']}")
            continue
        seen[identity] = row
        if ratio:
            candidates.append((key, identity, row))
        else:
            anchors[key].append({"baseline": row, "identity": identity, "candidates": {}})

    def percent(ratio: Decimal) -> str:
        return f"{format((ratio * 100).normalize(), 'f')}%"

    blocked = set()
    for key, identity, row in candidates:
        eligible = [pair for pair in anchors.get(key, []) if _matches(pair["baseline"], row)]
        if len(eligible) != 1 or eligible[0]["identity"] in conflicts:
            reason = "ambiguous baseline" if eligible else "no compatible baseline"
            audit.append(f"{_location(row)} · unmatched · {reason}")
            continue
        pair = eligible[0]
        label = percent(Decimal(row["augmentation_ratio"]))
        cell = pair["identity"], label
        if identity in conflicts:
            blocked.add(cell)
            pair["candidates"].pop(label, None)
        elif label in pair["candidates"] or cell in blocked:
            blocked.add(cell)
            pair["candidates"].pop(label, None)
            audit.append(f"{_location(row)} · conflicting {label} candidates")
        else:
            pair["candidates"][label] = row
    pairs = [pair for group in anchors.values() for pair in group if pair["identity"] not in conflicts]
    return pairs, [percent(ratio) for ratio in sorted(ratios)], audit


def _stamp(root: Path, relative: str) -> tuple[int, int, int, int]:
    stat = safe_path(root, relative).stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def load_pairs(root: Path, artifacts: Sequence[Artifact]) -> tuple[list[dict], list[str], list[str]]:
    """Read one bounded snapshot of selected primary runs and explain rejected evidence."""
    audit: list[str] = []
    records: list[tuple[tuple, dict]] = []
    stamps = {}
    count = 0
    for artifact in artifacts:
        path = PurePosixPath(artifact.path)
        if artifact.producer != "stacking" or path.parent.parent.name.casefold() != "stacking":
            continue
        member = _cache_member(path)
        if member is None or artifact.path in stamps:
            continue
        relative = artifact.path
        try:
            stamps[relative] = _stamp(root, relative)
            content = read_bytes(root, relative)
            stream = StringIO(content.decode("utf-8-sig"), newline="")
            batch = []
            for number, values in enumerate(read_csv_rows(stream, relative), start=2):
                count += 1
                if count > MAX_SOURCE_ROWS:
                    return [], [], [f"{relative} · comparison exceeds the {MAX_SOURCE_ROWS:,}-row limit"]
                row: dict = dict(zip(CACHE_COLUMNS, values, strict=True))
                row.update(cache_family=str(path.parent / member[0]), source_artifact=relative, source_row=number)
                try:
                    key = _identity_key(row, member[1])
                    _training_count(row)
                    batch.append((key, row))
                except (ValueError, TypeError, KeyError, InvalidOperation, OverflowError, RecursionError) as exc:
                    audit.append(f"{relative} · row {number} excluded · {str(exc)[:160]}")
            records.extend(batch)
            if not batch:
                audit.append(f"{relative} · no valid records")
        except OSError as exc:
            audit.append(f"{relative} · cannot read canonical cache · {exc.strerror}")
        except ValueError as exc:
            audit.append(f"{relative} · cannot read canonical cache · {str(exc)[:160]}")
    for relative, before in stamps.items():
        try:
            if before == _stamp(root, relative):
                continue
        except (OSError, ArtifactError):
            pass
        return [], [], [f"{relative} · cache changed during reading. Refresh to retry."]
    return _pair(records, audit)
