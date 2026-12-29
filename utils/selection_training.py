"""Shared training-only population and transformation rules for feature selectors."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from utils.stacking.target_resolution import configure_target, resolve_target


def configure(config, cli_target):
    """Scope the shared target option without adding unrelated stacking paths."""
    scoped = {"dataset": config.get("dataset", {}).copy()}
    configure_target(scoped, SimpleNamespace(target_column=cli_target))
    config["dataset"] = scoped["dataset"]


def clean_frame(frame, config, preprocess):
    """Resolve the raw target before applying the established complete-case row policy."""
    name = resolve_target(frame, config).column
    ordered = frame.copy(deep=False)
    if name != ordered.columns[-1]:
        ordered[name] = ordered.pop(name)
    cleaned = preprocess(ordered)
    if not cleaned.columns.is_unique:
        raise ValueError("Feature names collide after sanitization")
    cleaned.attrs["selection_target"] = name
    return cleaned


def freeze(frame, source, method, seed, fraction, source_digest, *, allow_rare=False):
    """Freeze original row positions using raw target labels, before learning any transform."""
    from utils import selection_evidence

    X = frame.iloc[:, :-1].select_dtypes(include=["number"])
    y = frame.iloc[:, -1]
    if X.empty or not X.columns.is_unique or not frame.index.is_unique:
        raise ValueError("Expected numeric predictors and unique row and column identifiers")
    counts = y.value_counts()
    if len(counts) < 2:
        raise ValueError("Classification requires at least two target classes")
    n_test = int(np.ceil(len(y) * fraction))
    feasible = counts.min() >= 2 and min(n_test, len(y) - n_test) >= len(counts)
    if not feasible and not allow_rare:
        raise ValueError("Not enough rows for stratified training and testing")
    train, test = train_test_split(
        np.arange(len(y)), test_size=fraction, random_state=seed, stratify=y if feasible else None
    )
    x_train, x_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train].to_numpy(), y.iloc[test].to_numpy()
    if len(pd.unique(y_train)) < 2:
        raise ValueError("Training partition must contain at least two classes")
    evidence = selection_evidence.build(
        method,
        Path(source),
        frame.attrs["selection_target"],
        list(X.columns),
        x_train.index.to_numpy(),
        x_test.index.to_numpy(),
        seed,
        source_digest=source_digest,
    )
    return x_train, x_test, y_train, y_test, evidence


def varying(train, enabled=True):
    """Determine eligibility exclusively from the fitting partition."""
    mask = np.max(train, axis=0) != np.min(train, axis=0) if enabled else np.ones(train.shape[1], dtype=bool)
    if not mask.any():
        raise ValueError("No varying numeric predictors in the training partition")
    return mask


def scaled(train, validation, mask):
    """Use one fold's training statistics for both sides of that fold."""
    scaler = StandardScaler()
    fitted = scaler.fit_transform(train[:, mask])
    return fitted, scaler.transform(validation[:, mask])


def check_report(path, evidence):
    """Do not attach a new split receipt to historical or incompatible rows."""
    from utils import selection_evidence

    path = Path(path)
    selection_evidence.recover_publication(path, evidence)
    if path.exists() and not selection_evidence.matches(path, evidence):
        raise ValueError(f"Incompatible selection evidence at {path}. Use a separate --results_dir")
