"""Exact, bounded within-stage multiclass Gradient Boosting fitting.

The native stage scheduler, loss, tree fitter and terminal-region update remain
in use. Only independent tree construction is scheduled concurrently. Private
sklearn contracts are version/source guarded; unsupported fits stay native.
"""

from typing import cast

from contextlib import AbstractContextManager

from concurrent.futures import ThreadPoolExecutor
import ast
import hashlib
import inspect
import json
from numbers import Integral
import textwrap
import threading

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.ensemble._gb import BaseGradientBoosting
from sklearn.ensemble import _gb

from sklearn._loss.loss import HalfMultinomialLoss
from sklearn.tree import DecisionTreeRegressor

from classifiers._knn_prediction import _resources
from utils.stacking.process_titles import base_title, thread_target

# The version/source guard below validates this private sklearn entry point.
_update_terminal_regions = getattr(_gb, "_update_terminal_regions")

# Reviewed sklearn 1.7.0 / 1.8.0 stage and update algorithms. The AST hashes
# are from the executable 1.8.0 installation; 1.7.0 must match at runtime.
_SUPPORTED = {'1.7.0', '1.8.0'}
_STAGE_HASH = 'd260b9de03a4b9bdc5967978eed8140ea2bee0cb808a08e36933938b0573f4fd'
_UPDATE_HASH = '35dc523722a7f4de1a1d246d99ab8855befbeb9cddde932966aa8b52f42bf840'
_GIB = 1024**3
_RAND_R_MAX = 2147483647


def validate_gradient_training_workers(value):
    """Normalize a requested cap; 0/1 native, auto up to four."""
    if value == 'auto':
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, Integral) and not isinstance(value, bool) and 0 <= int(value) <= 4:
        return int(value)
    raise ValueError('GB training workers must be auto or an integer from 0 to 4')


def _canonical_ast(node):
    """Ignore documentation and Python 3.12's empty type_params field."""
    if isinstance(node, ast.AST):
        fields = []
        for name, value in ast.iter_fields(node):
            if name == 'type_params' and not value:
                continue
            if (
                name == 'body'
                and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module))
                and value
                and isinstance(value[0], ast.Expr)
                and isinstance(value[0].value, ast.Constant)
                and isinstance(value[0].value.value, str)
            ):
                value = value[1:]
            fields.append((name, _canonical_ast(value)))
        return [type(node).__name__, fields]
    if isinstance(node, list):
        return [_canonical_ast(item) for item in node]
    return node


def _source_hash(fn):
    tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    encoded = json.dumps(_canonical_ast(tree), separators=(',', ':')).encode()
    return hashlib.sha256(encoded).hexdigest()


def _supported():
    try:
        return (
            sklearn.__version__ in _SUPPORTED
            and _source_hash(getattr(BaseGradientBoosting, "_fit_stage")) == _STAGE_HASH
            and _source_hash(_update_terminal_regions) == _UPDATE_HASH
        )
    except (OSError, TypeError, SyntaxError, ValueError):
        return False


def _eligible(model, config):
    evaluation = config.get('evaluation', {})
    feature_workers = evaluation.get('feature_set_workers') or {}
    return (
        type(model) is GradientBoostingClassifier
        and _supported()
        and threading.current_thread() is threading.main_thread()
        and evaluation.get('n_jobs', 1) == 1
        and evaluation.get('feature_extraction_n_jobs', 1) == 1
        and isinstance(feature_workers, dict)
        and not any(feature_workers.values())
        and config.get('stacking', {})
        .get('gradient_boosting_performance', {})
        .get('serialize_feature_workers_for_gb', True)
        is True
        and not getattr(model, "warm_start")
        and getattr(model, "init") in (None, 'zero')
        and isinstance(getattr(model, "random_state"), Integral)
        and not isinstance(getattr(model, "random_state"), bool)
        and getattr(model, "loss") == 'log_loss'
        and '_fit_stage' not in vars(model)
        and type(getattr(model, "max_depth")) is int
        and 1 <= getattr(model, "max_depth") <= 10
        and isinstance(getattr(model, "criterion"), str)
    )


def _worker_budget(X, classes, cap):
    # Check AFTER native input validation and allocation of raw predictions.
    # Conservative estimated headroom for gradient temporary, native loss/
    # update buffers and each independent splitter. Not a peak-RAM guarantee.
    resources = _resources()
    if resources is None:
        return 1
    cpu, available = resources
    n = len(X)
    for count in range(min(cpu, classes, cap), 1, -1):
        reserve = 2 * _GIB + n * (16 * classes + 128 + 96 * count)
        if available >= reserve:
            return count
    return 1


def _rng_equal(a, b):
    return a[0] == b[0] and np.array_equal(a[1], b[1]) and a[2:] == b[2:]


def _rng_plan(random_state, count):
    # Native splitter.init consumes one randint(0, RAND_R_MAX) from the
    # shared RNG; all further splitter draws use its private C rand state.
    planner = np.random.RandomState(0)
    planner.set_state(random_state.get_state())
    result = []
    for _ in range(count):
        local = np.random.RandomState(0)
        local.set_state(planner.get_state())
        planner.randint(0, _RAND_R_MAX)
        result.append((local, planner.get_state()))
    return result


def _new_tree(model, rng):
    names = (
        'criterion',
        'max_depth',
        'min_samples_split',
        'min_samples_leaf',
        'min_weight_fraction_leaf',
        'min_impurity_decrease',
        'max_features',
        'max_leaf_nodes',
        'ccp_alpha',
    )
    return DecisionTreeRegressor(splitter='best', random_state=rng, **{name: getattr(model, name) for name in names})


def _parallel_stage(
    model,
    native,
    cap,
    audit,
    i,
    X,
    y,
    raw_predictions,
    sample_weight,
    sample_mask,
    random_state,
    X_csc=None,
    X_csr=None,
):
    def fallback(reason):
        if audit is not None:
            audit.append({'stage': i, 'workers': 1, 'reason': reason})
        return native(i, X, y, raw_predictions, sample_weight, sample_mask, random_state, X_csc=X_csc, X_csr=X_csr)

    classes = model.n_trees_per_iteration_
    if (
        type(model._loss) is not HalfMultinomialLoss
        or classes < 3
        or type(X) not in (np.ndarray, np.memmap)
        or X.dtype != np.float32
        or X_csc is not None
        or X_csr is not None
        or type(random_state) is not np.random.RandomState
        or len(X) < 4096
        or not (X.flags.c_contiguous or X.flags.f_contiguous)
    ):
        return fallback('unsupported stage or small input')
    workers = _worker_budget(X, classes, cap)
    if workers < 2:
        return fallback('insufficient resource headroom')

    # All trees see the same pre-stage gradients. Masking is idempotent for
    # the finite validated float64 weights (including signed zero).
    gradient = -model._loss.gradient(y_true=y, raw_prediction=raw_predictions, sample_weight=None)
    weights = sample_weight * sample_mask.astype(np.float64) if model.subsample < 1.0 else sample_weight
    plan = _rng_plan(random_state, classes)
    sklearn_config = sklearn.get_config()

    def fit_tree(k):
        local_rng, expected = plan[k]
        tree = _new_tree(model, local_rng)
        with cast(AbstractContextManager, sklearn.config_context(**sklearn_config)):
            tree.fit(X, gradient[:, k], sample_weight=weights, check_input=False)
        return tree, _rng_equal(local_rng.get_state(), expected)

    # No raw prediction, fitted ensemble or real RNG mutation until ALL
    # tree constructions have joined and their RNG consumption is verified.
    fit = thread_target(fit_tree, "GB") if base_title() else fit_tree
    with ThreadPoolExecutor(max_workers=workers) as pool:
        try:
            fitted = list(pool.map(fit, range(classes)))
        except BaseException:
            pool.shutdown(wait=True, cancel_futures=True)
            raise
    if not all(matches for _, matches in fitted):
        del fitted, gradient, weights
        return fallback('unexpected splitter RNG consumption')

    # Commit using native class order, native terminal update, and the SAME
    # RNG object shared by all native trees. Never parallelize reductions.
    for k, (tree, _) in enumerate(fitted):
        random_state.set_state(plan[k][1])
        tree.random_state = random_state
        targets = np.array(y == k, dtype=np.float64)
        _update_terminal_regions(
            model._loss,
            tree.tree_,
            X,
            targets,
            gradient[:, k],
            raw_predictions,
            weights,
            sample_mask,
            learning_rate=model.learning_rate,
            k=k,
        )
        model.estimators_[i, k] = tree
    if audit is not None:
        audit.append({'stage': i, 'workers': workers, 'reason': 'parallel'})
    return raw_predictions


def fit_gradient_training(model, X, y, options, fit, config=None, *, audit=None):
    """Scope the candidate to one model/fit; preserve the public fit wrapper.

    ``fit`` accepts (model, X, y, options), e.g. the existing profile wrapper.
    No class/global monkeypatch; original estimator state is restored on exit.
    Automatic admission is the default; explicit 0/1 retains native fitting.
    """
    config = config or {}
    setting = validate_gradient_training_workers(
        config.get('stacking', {}).get('gradient_boosting_performance', {}).get('training_workers', 'auto')
    )
    cap = 4 if setting == 'auto' else setting
    if cap < 2 or not _eligible(model, config):
        if audit is not None:
            audit.append({'workers': 1, 'reason': 'disabled or unsupported fit'})
        return fit(model, X, y, options)
    native = model._fit_stage

    def stage(*args, **kwargs):
        return _parallel_stage(model, native, cap, audit, *args, **kwargs)

    # The monitor can inspect or persist the ordinary sklearn estimator, so
    # hide the temporary stage override during user/progress callbacks.
    scoped_options = dict(options)
    monitor = options.get('monitor')
    if monitor is not None:

        def scoped_monitor(*args):
            del model._fit_stage
            try:
                return monitor(*args)
            finally:
                model._fit_stage = stage

        scoped_options['monitor'] = scoped_monitor
    model._fit_stage = stage
    try:
        return fit(model, X, y, scoped_options)
    finally:
        vars(model).pop('_fit_stage', None)
