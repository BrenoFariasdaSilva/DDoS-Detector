"""Validate imported tuning against the actual Stacking evaluation population."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from utils.hpo_features import canonical, digest, file_digest, indices_digest
from utils.stacking.selection_validation import split

_SOURCE = "__stacking_lstm_source_file"
_ROW = "__stacking_lstm_row_order"
_destination: ContextVar[Callable | None] = ContextVar("hpo_destination", default=None)


@contextmanager
def destination_scope(load_original, config):
    """Read destination coordinates once, only when a validated constituent is offered."""

    @lru_cache(maxsize=1)
    def coordinates():
        frame = load_original()
        if _SOURCE not in frame or _ROW not in frame:
            return None
        _, holdout = split(frame, config)
        files = frame[_SOURCE].take(holdout)
        rows = frame[_ROW].take(holdout).to_numpy()
        if rows.dtype.kind not in "iu" or files.isna().any() or np.any(rows < 0):
            raise ValueError("Invalid combined HPO holdout coordinates")
        # Keep original positions, including gaps left by cleaning. Group by position,
        # never by the combined index, which was reset during concatenation.
        return tuple(
            (Path(name).resolve(), rows[positions]) for name, positions in files.groupby(files).indices.items()
        )

    token = _destination.set(coordinates)
    try:
        yield
    finally:
        _destination.reset(token)
        coordinates.cache_clear()


def unknown(config, reason):
    """Keep historical transfers qualified independently of manifest collection."""
    if config.get("provenance", {}).get("policy") == "strict":
        raise ValueError(f"Unverified HPO destination holdout: {reason}")
    print(f"[WARNING] HPO destination holdout overlap unknown: {reason}")
    return "unknown"


def check_constituent(source, frame, data, config):
    """A verified per-file split alone cannot justify transfer to a combined holdout."""
    current = _destination.get()
    held_out = current() if current is not None else None
    if held_out is None:
        return unknown(config, "combined source coordinates unavailable")
    # The entire outer training partition can influence even sampled searches
    # through variance filtering or imported selectors.
    train, _ = split(frame, {"evaluation": {"random_state": data["seed"]}})
    positions = frame.index.to_numpy()[train]
    if indices_digest(positions) != data["train_rows_sha256"]:
        raise ValueError("Inconsistent HPO training membership")
    source = Path(source).resolve()
    size = source.stat().st_size
    matched = False
    for path, rows in held_out:
        # A copied constituent with another filename can still be the identical population.
        if path != source and (path.stat().st_size != size or file_digest(path) != data["source_sha256"]):
            continue
        matched = True
        if np.isin(rows, positions).any():
            raise ValueError("HPO training rows overlap the combined final holdout")
    if not matched:
        return unknown(config, "cross-file row equivalence unavailable")
    return "source_rows_disjoint"


def check_tuned_ensemble(optimized, config):
    """Imported parameters are fixed before the ensemble builds its out-of-fold predictions."""
    if not optimized:
        return
    reason = "StackingClassifier inner predictions condition on previously tuned parameters"
    if config.get("provenance", {}).get("policy") == "strict":
        raise ValueError(f"{reason}. Use --disable-stacking or --disable-hyperparameters")
    print(f"[WARNING] {reason}. This evaluation is not nested CV")


def record_sources(sources, parameters, config):
    """Bind the actual parameter choices and origin evidence without exposing raw rows or paths."""
    from utils import provenance

    if not provenance.enabled() or config.get("execution", {}).get("cache_recovery_only"):
        return
    from utils.hpo_search import parameter_identity

    for feature, models in sources.items():
        for model, proof in models.items():
            identity = {
                "feature": feature,
                "model": model,
                "source": proof.get("source_row_sha256") or proof.get("experiment_id"),
                "selection": proof.get("selection"),
                "holdout": proof.get(
                    "destination_holdout", "unknown" if not proof.get("experiment_id") else "per_file"
                ),
                "parameters": parameter_identity(parameters[feature][model]),
            }
            provenance.record_digest("input", digest(identity), size=len(canonical(identity).encode("utf-8")))
