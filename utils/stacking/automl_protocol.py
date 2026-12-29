"""Boundaries and evidence for training-only AutoML studies."""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np

from utils import provenance

_raw = ContextVar("automl_raw_split", default=False)
_seen: ContextVar[set | None] = ContextVar("automl_recorded_folds", default=None)


@contextmanager
def raw_split():
    """Defer the individual model's scaling until both search decisions are frozen."""
    token = _raw.set(True)
    try:
        yield
    finally:
        _raw.reset(token)


def defer_scaling():
    return _raw.get()


@contextmanager
def fold_scope():
    """Avoid rehashing identical seeded folds across the current dataset's trials."""
    token = _seen.set(set())
    try:
        yield
    finally:
        _seen.reset(token)


def _first(key):
    if not provenance.enabled():
        return False
    seen = _seen.get()
    if seen is None:
        return True
    if key in seen:
        return False
    seen.add(key)
    return True


def check_partition(train, validation, rows):
    """Reject overlapping or incomplete partitions before recording or fitting."""
    if not len(train) or not len(validation) or len(train) + len(validation) != rows:
        raise ValueError("Invalid AutoML fold sizes")
    membership = np.zeros(rows, dtype=bool)
    for indices in (train, validation):
        if np.min(indices) < 0 or np.max(indices) >= rows:
            raise ValueError("AutoML fold position outside training partition")
        membership[indices] = True
    if not membership.all():
        raise ValueError("AutoML fold overlap or duplicate positions")


def check_fold(train, validation, rows, seed, splits, index):
    """Validate every trial and record identical seeded partitions only once."""
    check_partition(train, validation, rows)
    if _first(("search", seed, splits, index)):
        provenance.record_split(train, validation, role="fold", seed=seed)


def record_oof(splitter, labels, outer=None, key=None):
    """Replay sklearn's deterministic OOF partitions in outer-training coordinates."""
    seed = splitter.random_state
    if not _first(("stack", seed, splitter.n_splits, key)):
        return
    for fit, validation in splitter.split(labels, labels):
        if outer is not None:
            fit, validation = outer[fit], outer[validation]
        provenance.record_split(fit, validation, role="fold", seed=seed)


def parameters(trial):
    """Recover the exact conditional parameter values used to fit the winning candidate."""
    values = {k: v for k, v in trial.params.items() if k != "model_name" and not k.endswith("_none")}
    for name, active in trial.params.items():
        if name.endswith("_none") and active:
            values[name.removesuffix("_none")] = None
    return values


def counts(study):
    trials = study.trials if study is not None else []
    return {
        "attempted": len(trials),
        **{state.lower(): sum(t.state.name == state for t in trials) for state in ("COMPLETE", "PRUNED", "FAIL")},
    }


def summary(config, model_study, stacking_study):
    seed = config.get("automl", {}).get("random_state", 42)
    return {
        "parameter_origin": "training-only Optuna weighted F1",
        "reuse": "fresh in-memory studies",
        "evaluation": "stratified holdout after all active searches",
        "search_split": "stratified folds of outer training rows",
        "stacking_split": "stratified out-of-fold predictions inside each fitting partition",
        "early_stopping": "estimator-internal training rows only where enabled",
        "trial_parallelism": 1,
        "estimator_jobs": config.get("evaluation", {}).get("n_jobs", 1),
        "experiment_run": config.get("stacking", {}).get("experiment_run", 1),
        "holdout_seed": config.get("evaluation", {}).get("random_state", 42),
        "model_search": {"sampler_seed": seed, **counts(model_study)},
        "stacking_search": {"sampler_seed": (seed + 1) % (2**32), **counts(stacking_study)},
    }
