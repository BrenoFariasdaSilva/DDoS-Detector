"""Fold-local transformations for AutoML search and Stacking base learners."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from threadpoolctl import threadpool_limits
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_training: ContextVar[list | None] = ContextVar("automl_training", default=None)


@contextmanager
def training_scope():
    """Keep pristine training rows available only during the current AutoML run."""
    token = _training.set([])
    try:
        yield
    finally:
        _training.reset(token)


def capture_training(values):
    """Snapshot before the outer scaler modifies its private array in place."""
    captured = _training.get()
    if captured is not None and not captured:
        captured.append(values.copy())


def search_input(values):
    """Use original units for fitting trial transformations, never the held-out partition."""
    captured = _training.get()
    if not captured:
        return values
    if captured[0].shape != values.shape:
        raise ValueError("AutoML search rows differ from the captured training partition")
    return captured[0]


def fold_estimator(model):
    """Expose the protocol through get_params so old ensemble fits remain distinct."""
    return Pipeline([("fold_scaler_v1", StandardScaler()), ("classifier", model)])


@dataclass(frozen=True)
class ProjectionSource:
    """Immutable references to a single live training partition, never serialized with a fitted model."""

    values: np.ndarray
    pca: object
    originals: int

    def __deepcopy__(self, memo):
        # sklearn clones one independent transformer per fold. Share read-only training storage.
        return self


_projection: ContextVar[ProjectionSource | None] = ContextVar("stacking_projection", default=None)


@contextmanager
def projection_scope(values, pca, originals):
    """Keep the pre-projection source alive only while the PCA feature set is yielded."""
    token = _projection.set(ProjectionSource(values, pca, len(values) if originals is None else originals))
    try:
        yield
    finally:
        _projection.reset(token)


@dataclass(frozen=True)
class TrainingMatrices:
    source: ProjectionSource
    projected: object

    def __deepcopy__(self, memo):
        return self


class _FoldProjection(TransformerMixin, BaseEstimator):
    """Fit inner transforms on original rows, keep the exact final projected model interface."""

    def __init__(self, matrices):
        self.matrices = matrices

    def fit(self, X, y=None):
        source = self.matrices.source
        positions = X[:, 0]
        self.full_ = len(positions) == len(source.values)
        if self.full_:
            if not np.array_equal(positions, np.arange(len(positions))):
                raise ValueError("Full projected training rows were reordered")
            return self
        original = positions[positions < source.originals]
        if len(original) < self.matrices.projected.shape[1]:
            raise ValueError("PCA component count exceeds the original training population in a Stacking fold")
        self.transformer_ = Pipeline([("scale", StandardScaler()), ("project", clone(source.pca))])
        with threadpool_limits(limits=1):
            self.transformer_.fit(source.values[original])
        return self

    def transform(self, X):
        if self.full_:
            return self.matrices.projected
        with threadpool_limits(limits=1):
            return self.transformer_.transform(self.matrices.source.values[X[:, 0]])


def fit_projected_ensemble(model, projected, labels, options):
    """Supply explicit row positions to sklearn's splitter, independent of pandas indexing.

    The complete fit consumes the same projected frame as individual models. Only
    out-of-fold predictions use independent PCA bases. Strip the temporary routing
    step before prediction or export, leaving the same fitted pipeline schema.
    """
    source = _projection.get()
    if source is None and not any(
        "fold_scaler_v1" in getattr(base, "named_steps", {}) for _, base in getattr(model, "estimators", ())
    ):
        # The public progress wrapper also accepts standalone, already-prepared estimators.
        return model.fit(projected, labels, **options)
    if source is None or len(projected) != len(source.values) or not 0 < source.originals <= len(projected):
        raise ValueError("PCA stacking requires the aligned pre-projection training partition")
    if model.passthrough:
        # The public builders never enable passthrough. Do not allow an injected
        # estimator to append temporary row positions to the meta-learner input.
        raise ValueError("PCA stacking cannot pass row positions through to the meta-learner")
    matrices = TrainingMatrices(source, projected)
    prototypes = model.estimators
    try:
        model.estimators = [
            (name, Pipeline([("fold_projection", _FoldProjection(matrices)), *base.steps])) for name, base in prototypes
        ]
        positions = np.arange(len(projected), dtype=np.int64)[:, None]
        model.fit(positions, labels, **options)
        for estimator in model.estimators_:
            estimator.steps.pop(0)
        return model
    finally:
        model.estimators = prototypes
