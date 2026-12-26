"""Validate ranked Extra Trees exports independently of the current generation request."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from utils.feature_payloads import decode_feature_payload


def _identity(name):
    return re.sub(r"[\s_:]+", " ", re.sub(r"[\u200b-\u200d\ufeff\u2060]", "", name)).strip().casefold()


RESERVED = {
    "unnamed 0",
    "flow id",
    "source ip",
    "destination ip",
    "timestamp",
    "label",
    "attack type",
    "class",
    "target",
    "stacking lstm source file",
    "stacking lstm row order",
}


def reserved_predictor(name):
    """Use the same leakage exclusions for generation and historical imports."""
    return _identity(str(name)) in RESERVED


def _single(frame, field):
    if field not in frame:
        return None
    values = frame[field].astype(str).str.strip().unique()
    if frame[field].isna().any() or len(values) != 1 or not values[0]:
        raise ValueError(f"Missing or inconsistent Extra Trees {field}")
    return values[0]


def validate_dataset(frame, reference, combined=False):
    """A combined run can use a directory ranking through its reference file."""
    active = Path(reference).expanduser().resolve()
    path = _single(frame, "dataset_path")
    dataset = _single(frame, "dataset")
    directory = active.is_dir() or (active.name == "metadata.csv" and not active.exists())
    scope = active.parent if directory and not active.is_dir() else active
    expected = {scope.stem, scope.name}
    if combined and not directory:
        expected.add(scope.parent.name)
    if path:
        stored = Path(path).expanduser().resolve()
        if not (
            stored == scope
            or (directory and stored.parent == scope)
            or (combined and not directory and stored == scope.parent)
        ):
            raise ValueError(f"Extra Trees results belong to {path}, not {reference}")
        expected = {stored.stem, stored.name}
    if dataset and dataset not in expected:
        raise ValueError(f"Extra Trees dataset {dataset} does not match {reference}")


def _count(frame, field, default):
    if field not in frame:
        return default
    values = pd.to_numeric(frame[field], errors="raise")
    if not np.isfinite(values).all() or values.nunique() != 1 or values.iloc[0] < 1 or values.iloc[0] % 1:
        raise ValueError(f"Invalid or inconsistent Extra Trees {field}")
    return int(values.iloc[0])


def _payload(frame, field):
    value = _single(frame, field)
    if value is None:
        return None
    try:
        names = decode_feature_payload(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"Invalid Extra Trees {field}") from exc
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Invalid Extra Trees {field}")
    return names


def selected_rows(frame, *, legacy_flags=False):
    """Return selected rows in rank order, retaining timing and provenance columns."""
    required = {"feature_name", "importance_rank", "extra_trees_importance", "selected"}
    missing = required.difference(frame.columns)
    # Pandas disambiguates duplicate CSV headers with numeric suffixes.
    duplicate = any(re.sub(r"\.\d+$", "", name) in frame and re.search(r"\.\d+$", name) for name in frame)
    if missing or frame.empty or not frame.columns.is_unique or duplicate:
        raise ValueError(f"Empty or malformed Extra Trees ranking, missing columns: {sorted(missing)}")
    names = frame["feature_name"]
    if names.isna().any() or not names.map(lambda x: isinstance(x, str) and bool(_identity(x))).all():
        raise ValueError("Invalid Extra Trees feature names")
    names = names.str.strip()
    if names.str.contains(r"[\x00-\x1f]").any():
        raise ValueError("Malformed Extra Trees feature names")
    if names.str.casefold().duplicated().any():
        raise ValueError("Duplicate Extra Trees feature names")
    ranks = pd.to_numeric(frame["importance_rank"], errors="raise")
    if set(ranks) != set(range(1, len(frame) + 1)):
        raise ValueError("Invalid or duplicate Extra Trees ranks")
    if "original_feature_index" in frame:
        indices = pd.to_numeric(frame["original_feature_index"], errors="raise")
        if set(indices) != set(range(len(frame))):
            raise ValueError("Invalid Extra Trees original_feature_index")
    importance = pd.to_numeric(frame["extra_trees_importance"], errors="raise")
    if (
        not np.isfinite(importance).all()
        or (importance < 0).any()
        or not importance.loc[ranks.sort_values().index].is_monotonic_decreasing
    ):
        raise ValueError("Invalid Extra Trees importance or ranking")
    flags = frame["selected"].astype(str).str.strip().str.lower()
    yes, no = {"true", "1"}, {"false", "0"}
    if legacy_flags:
        yes.update(("yes", "selected"))
        no.update(("no", "not selected"))
    if not flags.isin(yes | no).all():
        raise ValueError("Invalid Extra Trees selected flags")
    selected = frame.assign(feature_name=names, importance_rank=ranks)[flags.isin(yes)].sort_values("importance_rank")
    count = len(selected)
    eligible = _count(frame, "eligible_feature_count", len(frame))
    source = _count(frame, "source_feature_count", eligible)
    configured = _count(frame, "configured_selected_feature_count", count)
    actual = _count(frame, "actual_selected_feature_count", count)
    if (
        not count
        or count != actual
        or eligible != len(frame)
        or source < eligible
        or count != min(configured, eligible)
    ):
        raise ValueError(
            f"Inconsistent Extra Trees counts: selected={count}, actual={actual}, requested={configured},"
            f" eligible={eligible}, source={source}"
        )
    best = _payload(frame, "best_features")
    if best is not None and best != selected.feature_name.tolist():
        raise ValueError("Extra Trees best_features disagree with selected rows")
    excluded = set(RESERVED)
    excluded.update(_identity(name) for name in _payload(frame, "excluded_columns") or [])
    excluded.add(_identity(_single(frame, "target_column") or ""))
    blocked = [name for name in selected.feature_name if _identity(name) in excluded]
    if blocked:
        raise ValueError(f"Extra Trees selected target or excluded metadata columns: {blocked}")
    return selected
