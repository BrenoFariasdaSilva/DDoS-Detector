"""Versioned fold-local search, durable trial recovery and fitted model publication."""

from typing import Any
from contextvars import ContextVar

import contextlib
import importlib.metadata
import inspect
import json
import math
import os
import platform
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import psutil
from filelock import FileLock
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from classifiers.gradient_boosting import hpo_stage_capacity
from classifiers.hpo_catalog import NEURAL_NAMES
from classifiers.execution import fit_pipeline, hpo_owner_config, predict_estimator
from utils.filesystem_sync import sync_directory
from utils.hpo_features import LABELS, PROTOCOL, canonical, digest, file_digest
from utils import hpo_protocol
from utils.hpo_reporting import Execution, TrialReporter, Unit, current_study, label
from utils.hpo_progress import ProgressCallback, SearchProgress, emit_progress
from utils.lstm_sequences import indexed_sequences
from utils.oom_supervisor import is_memory_exhaustion
from utils.runtime_progress import format_count_progress
from utils.run_metadata import current_hardware

VERSION = 1
cache_only: ContextVar[bool] = ContextVar('hpo_cache_only', default=False)
managed_worker: ContextVar[Any] = ContextVar('managed_hpo_worker', default=None)


def jsonable(value):
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise TypeError(f'Unsupported experiment identity value: {value!r}')


def parameter_identity(value):
    """Preserve nonfinite estimator defaults (e.g. XGBoost missing=np.nan)."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return {"__hpo_float__": str(value)}
    if isinstance(value, dict):
        return {str(k): parameter_identity(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [parameter_identity(v) for v in value]
    return jsonable(value)


def restore_parameters(value):
    if isinstance(value, dict):
        if set(value) == {"__hpo_float__"}:
            return float(value["__hpo_float__"])
        return {k: restore_parameters(v) for k, v in value.items()}
    if isinstance(value, list):
        return [restore_parameters(v) for v in value]
    return value


# The HPO v1 experiment ID includes these exact source digests. Recognize
# only the verified indexed implementation, by path AND bytes. Unknown
# edits keep their own digest and cannot resume the old namespace.
_INDEXED_LSTM_DIGESTS = {
    'classifiers/lstm_hpo.py': (
        '00f2f0b55cec62e64a56b4690c3ab0a30e8e529bef8632c4d9cea369d89dc1b6',
        '8729ecae60af48eb598865ead3e126393742e77133d152b180057aafc0b4875a',
    ),
    'utils/lstm_sequences.py': (
        'd68f52b39543f254c075480a0387fc2826877381111efd7d11ecb54c624cdfc5',
        'cb8a8a61ee366ddb41e2a5f44242768e5fbf1b59cb126cd471133e0a5c20f5cd',
    ),
    'lstm.py': (
        '0c50d8ebddaf68e4ef40071deb1f9e12996046343751303a60d1c305700ea3b2',
        '45816abf6cced52851540dd4db5c9625f69553c37a9213b40acfc4ad4cc7b7b2',
    ),
}


def lstm_scientific_digest(filename: str | Path) -> str:
    """Retain the verified eager HPO identity for byte-exact indexed implementations."""
    actual = file_digest(filename)
    source = Path(filename).resolve()
    root = Path(__file__).resolve().parents[1]
    if source.is_relative_to(root):
        pair = _INDEXED_LSTM_DIGESTS.get(source.relative_to(root).as_posix())
        if pair is not None and pair[0] == actual:
            return pair[1]
    return actual


def software_identity(model):
    packages = [
        'numpy',
        'pandas',
        'scikit-learn',
        'scipy',
        'joblib',
        'threadpoolctl',
        'xgboost',
        'lightgbm',
        'thundersvm',
    ]
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    identity = {
        'python': platform.python_version(),
        'packages': versions,
        'estimator': f'{type(model).__module__}.{type(model).__qualname__}',
    }
    # Do not modify the identity of established classical HPO artifacts.
    if type(model).__module__ in {'ft_transformer', 'tabular_resnet', 'resnet18', 'autoencoder', 'lstm'}:
        import torch

        device = model.resolve_device()
        versions['torch'] = importlib.metadata.version('torch')
        identity['neural_runtime'] = {
            'implementation_sha256': (lstm_scientific_digest if type(model).__module__ == 'lstm' else file_digest)(
                inspect.getfile(type(model))
            ),
            'device': str(device),
            'cuda': torch.version.cuda,
            'cudnn': torch.backends.cudnn.version(),
            'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.machine(),
        }
    return identity


def experiment_identity(dataset, representation, model_name, model, combinations, linear_substitution, svm_max_iter):
    params = model.get_params(deep=False).copy()
    # n_jobs is operational only for supported estimators. Other estimator settings are retained.
    params.pop('n_jobs', None)
    identity = {
        'version': VERSION,
        'dataset': dataset.identity,
        'representation': representation.identity(),
        'classifier': model_name,
        'estimator_params': parameter_identity(params),
        'ordered_grid': combinations,
        'scoring': 'mean_fold_weighted_f1',
        'software': software_identity(model),
        'linear_svc_substitution': linear_substitution,
        'svm_max_iter': svm_max_iter,
        'transformer': {
            'scaler': 'StandardScaler',
            'pca_solver': 'full',
            'pca_whiten': False,
            'fit': 'fold_train_then_outer_train',
        },
        'protocol': PROTOCOL,
    }
    if model_name == 'LSTM':
        from classifiers.lstm_hpo import sequence_identity

        if dataset.sequence_metadata is None:
            raise ValueError(
                'LSTM HPO requires sequence metadata; prepare the dataset with include_sequence_metadata=True'
            )
        identity['sequence'] = dict(sequence_identity(), metadata_mode=dataset.sequence_metadata_mode)
        identity['transformer']['fit'] = 'optimizer_rows_before_windows'
    return jsonable(identity)


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path):
        yield


def atomic_write(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.' + path.name + '.', dir=path.parent)
    os.close(fd)
    try:
        writer(Path(name))
        with open(name, 'rb') as stream:
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent, os_module=os)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def write_json(path, data):
    atomic_write(path, lambda temp: temp.write_text(canonical(data) + '\n', encoding='utf-8'))


def make_estimator(model, params, linear_substitution, svm_max_iter, jobs):
    if linear_substitution and params.get('kernel') == 'linear':
        return LinearSVC(
            C=float(params.get('C', 1.0)), max_iter=svm_max_iter if svm_max_iter >= 0 else 10000, random_state=42
        )
    estimator = clone(model)
    actual = params.copy()
    if type(model).__name__ == 'LogisticRegression' and actual.get('penalty') != 'elasticnet':
        actual.pop('l1_ratio', None)
    estimator.set_params(**actual)
    if 'n_jobs' in estimator.get_params(deep=False):
        estimator.set_params(n_jobs=jobs)
    return estimator


def pipeline_for(representation, estimator):
    steps: list[tuple[str, Any]] = [('scaler', StandardScaler())]
    if representation.components is not None:
        steps.append(('pca', PCA(n_components=representation.components, svd_solver='full', random_state=42)))
    steps.append(('model', estimator))
    return Pipeline(steps)


def evaluate_trial(
    X,
    y,
    folds,
    representation,
    model,
    params,
    metric_fn,
    linear_substitution,
    svm_max_iter,
    jobs,
    progress,
    *,
    performance_config=None,
    metric_uses_config=False,
    sequence_metadata=None,
    sequence_classes=None,
):
    start = time.monotonic()
    metrics = []
    for number, (train, val) in enumerate(folds, 1):
        estimator = make_estimator(model, params, linear_substitution, svm_max_iter, jobs)
        pipeline = pipeline_for(representation, estimator)
        if sequence_metadata is not None:
            from classifiers.lstm_hpo import fit_sequence_pipeline, scoring_windows

            fit_sequence_pipeline(pipeline, X[train], y[train], sequence_metadata.iloc[train], sequence_classes)
            with indexed_sequences():
                transformed, expected = scoring_windows(
                    pipeline,
                    X[val],
                    y[val],
                    sequence_metadata.iloc[val],
                    sequence_classes,
                )
        else:
            audit: list[Any] | None = [] if type(estimator) is GradientBoostingClassifier else None
            worker = managed_worker.get()
            if worker is not None:
                worker.verify(estimator)
            fit_pipeline(pipeline, X[train], y[train], performance_config, audit=audit)
            if worker is not None:
                # Keep tree probability accumulation in deterministic tree order.
                if type(estimator).__name__ in {"RandomForestClassifier", "ExtraTreesClassifier"}:
                    estimator.set_params(n_jobs=1)
            if audit:
                admitted = max(event['workers'] for event in audit)
                progress(f'fold {number}/{len(folds)} GB stage workers max={admitted}')
            transformed = pipeline[:-1].transform(X[val])
            if worker is not None and type(estimator).__module__ == "lightgbm.sklearn":
                # LightGBM assigns names even for ndarray training. Reuse these
                # names for both prediction methods without reordering features.
                transformed = pd.DataFrame(transformed, columns=estimator.feature_name_, copy=False)
            expected = y[val]
        pred = predict_estimator(estimator, transformed, performance_config)
        if metric_uses_config:
            result = metric_fn(estimator, expected, pred, transformed, performance_config=performance_config)
        else:
            result = metric_fn(estimator, expected, pred, transformed)
        result = jsonable(result)
        if result.get('f1_score') is None:
            raise ValueError('CV fold did not return finite F1')
        metrics.append(result)
        if isinstance(progress, TrialReporter):
            progress.measured(number, len(folds), result["f1_score"])
        else:
            progress(f'fold {number}/{len(folds)} F1={result["f1_score"]:.6f}')
    merged = {}
    for key in sorted(set().union(*(m.keys() for m in metrics))):
        values = [m[key] for m in metrics if m.get(key) is not None]
        merged[key] = float(np.mean(values)) if values else None
    return {'metrics': merged, 'elapsed': time.monotonic() - start, 'fold_count': len(folds)}


def available_jobs(requested):
    cpu = joblib.cpu_count()  # Accounts for affinity and cgroup quotas.
    if requested == 0:
        raise ValueError('n_jobs cannot be zero')
    return max(1, min(cpu, requested if requested > 0 else cpu + 1 + requested))


def valid_trials(cache, experiment, combinations, fold_count):
    """Stream the same validated trial records for previews and locked recovery."""
    for i, params in enumerate(combinations):
        path = cache / f'{i:06d}.json'
        if path.exists():
            record = json.loads(path.read_text())
            if (
                record.get('experiment') != experiment
                or record.get('index') != i
                or record.get('params') != jsonable(params)
                or record.get('fold_count') != fold_count
                or type(record.get('metrics', {}).get('f1_score')) not in (float, int)
                or not math.isfinite(record['metrics']['f1_score'])
                or not 0 <= record['metrics']['f1_score'] <= 1
            ):
                raise ValueError(f'Invalid recovered trial: {path}')
            yield i, record


def preview(dataset, representation, name, model, combinations, cache_root, linear, svm_max_iter):
    """Read at most one record at a time without creating files or taking a writer lock."""
    identity = experiment_identity(dataset, representation, name, model, combinations, linear, svm_max_iter)
    experiment = digest(identity)
    cache = cache_root / experiment
    try:
        saved = json.loads((cache / "identity.json").read_text())
    except FileNotFoundError:
        return None if cache.exists() else 0
    if saved != identity:
        return None
    return sum(1 for _ in valid_trials(cache, experiment, combinations, len(dataset.folds)))


class NeedsWorker(Exception):
    """A previewed cache needs computation after authoritative validation."""


def _verified_export(manifest, bundle, experiment, winner, identity):
    if not manifest.exists() or not bundle.exists():
        return False
    meta = json.loads(manifest.read_text())
    return (
        meta.get('experiment') == experiment
        and meta.get('winner') == winner
        and meta.get('bundle_sha256') == file_digest(bundle)
        and meta.get('identity') == identity
    )


def _winner(trials, combinations):
    # Grid order is the deterministic tie breaker, including recovered trials.
    return max(range(len(combinations)), key=lambda i: (trials[i]['metrics']['f1_score'], -i))


def run_search(
    dataset,
    representation,
    model_name,
    model,
    combinations,
    metric_fn,
    cache_root,
    export_root,
    results_path,
    dataset_name,
    *,
    linear_substitution=False,
    svm_max_iter=-1,
    n_jobs=1,
    parallel_trials=False,
    trial_limit=1,
    adaptive_trials=False,
    skip_existing=False,
    progress=print,
    hardware=None,
    performance_config=None,
    metric_uses_config=False,
    progress_callback: ProgressCallback | None = None,
):
    """Resume verified trial records and publish the winner after the entire grid succeeds.

    In a managed classifier process, trial_limit caps concurrent fits (default one).
    With adaptive_trials, renew while siblings run instead of waiting for a batch. Only this
    calling thread commits records, including successful siblings of a failed fit.
    Scheduling never changes trial indices, folds, selection order or cache identity.
    """
    started = time.monotonic()
    if hardware is None:
        hardware = current_hardware()
    sequence_mode = model_name == 'LSTM'
    if sequence_mode and type(model).__module__ != 'lstm':
        raise ValueError('LSTM HPO requires the canonical shared LSTM estimator')
    if model_name in NEURAL_NAMES:
        parallel_trials = False  # Torch seed/thread settings are process-global.
    if not combinations:
        raise ValueError(f'{model_name}: no valid parameter combinations')
    identity = experiment_identity(
        dataset, representation, model_name, model, combinations, linear_substitution, svm_max_iter
    )
    folds = hpo_protocol.verify_search(dataset, representation)
    experiment = digest(identity)
    cache = Path(cache_root) / experiment
    bundle = Path(export_root) / experiment / 'pipeline.joblib'
    manifest = bundle.with_name('manifest.json')
    context = current_study.get()
    legacy = context is None and progress is not print
    if context is None:
        execution = (
            Execution(started, "standalone", write=progress, legacy_sink=True)
            if legacy
            else Execution(started, "standalone")
        )
        unit = Unit.from_dataset(dataset_name, dataset.path, dataset.identity)
        execution.plan([unit], [representation.strategy], {model_name: len(combinations)})
        position = 0
    else:
        execution, position = context
    study = execution.studies[position]
    study.width = len(representation.outputs)
    worker = managed_worker.get()
    # Managed workers never hold a CPU lease while waiting for a competing invocation.
    lock = cache / '.lock'
    managed = worker is not None or cache_only.get()
    if managed:
        cache.mkdir(parents=True, exist_ok=True)
    with FileLock(lock, timeout=0) if managed else locked(lock):
        try:
            identity_path = cache / 'identity.json'
            if identity_path.exists():
                if json.loads(identity_path.read_text()) != identity:
                    raise ValueError(f'Experiment identity mismatch: {identity_path}')
            else:
                write_json(identity_path, identity)
            trials = dict(valid_trials(cache, experiment, combinations, len(dataset.folds)))
        except Exception:
            execution.reconcile(study, None)
            raise
        reusable = False
        if cache_only.get():
            reusable = (
                skip_existing
                and len(trials) == len(combinations)
                and _verified_export(manifest, bundle, experiment, _winner(trials, combinations), identity)
            )
            if not reusable:
                raise NeedsWorker
        execution.begin(position, experiment, trials)
        recovered_count = len(trials)
        from utils import provenance

        if provenance.enabled():
            provenance.record_hpo(dataset.identity, experiment)
            provenance.record_features(list(representation.outputs))
            if recovered_count:
                provenance.record_cache_hit(count=recovered_count)
        pending = [i for i in range(len(combinations)) if i not in trials]
        prefix = (
            f'{label(dataset.path.name)} | {label(representation.strategy)} | {label(model_name)} | {experiment[:12]}'
        )
        start = time.monotonic()
        jobs = available_jobs(n_jobs)
        if legacy:
            initial_progress = format_count_progress(
                recovered_count, len(combinations), elapsed=0.0, recovered=recovered_count, unit='trials'
            )
            recovery_eta = 'ETA unknown' if pending else 'trial ETA 0s'
            progress(
                f'{prefix}: recovered {len(trials)}/{len(combinations)}, '
                f'pending {len(pending)}, {recovery_eta} | {initial_progress}'
            )
        notify = emit_progress if worker is None else lambda callback, event: callback(event)
        notify(progress_callback, SearchProgress('recovered', len(trials), len(combinations), 0.0))
        if pending:
            if worker is None:
                X = dataset.X.iloc[dataset.sample].loc[:, list(representation.inputs)].to_numpy()
                y = dataset.y[dataset.sample]
            else:
                X, y = worker.sample, worker.labels
            X.setflags(write=False)
            # Reserve substantial headroom for fold copies and estimator allocations.
            memory = psutil.virtual_memory().available
            try:
                maximum = Path('/sys/fs/cgroup/memory.max').read_text().strip()
                if maximum != 'max':
                    memory = min(memory, max(0, int(maximum) - int(Path('/sys/fs/cgroup/memory.current').read_text())))
            except (OSError, ValueError):
                pass
            workers = (
                min(jobs, len(pending), max(1, memory // max(256 * 1024**2, X.nbytes * 12))) if parallel_trials else 1
            )
            if type(model) is GradientBoostingClassifier and workers > 1:
                stage_config = hpo_owner_config(performance_config, exclusive=True)
                capacity = hpo_stage_capacity(model, X, len(dataset.identity['classes']), stage_config)
                if capacity > 1:
                    progress(
                        f'{prefix}: choosing one GB trial; admitted stage workers={capacity}, '
                        f'previous trial-worker cap={workers}'
                    )
                    workers = 1
            execution.workers = workers
            inner_jobs = 1 if workers > 1 else jobs
            execution_config = hpo_owner_config(performance_config, exclusive=workers == 1 and worker is None)
            if worker is None:
                progress(
                    f'{prefix}: trial workers={workers}, estimator jobs={inner_jobs}, available'
                    f' memory={memory // 1024**2} MiB'
                )
            sequence_metadata = dataset.sequence_metadata.iloc[dataset.sample] if sequence_mode else None
            sequence_classes = np.arange(len(dataset.identity['classes'])) if sequence_mode else None

            batch_mode = worker is not None and trial_limit > 1

            def evaluate(i):
                """Fit a pending index under its own lease or one slot of a preleased batch."""
                if batch_mode:
                    # These threads belong only to this batch. ContextVars are not inherited.
                    managed_worker.set(worker)
                    trial_jobs = 1
                else:
                    trial_jobs = inner_jobs if worker is None else worker.acquire("trial", i)
                return evaluate_trial(
                    X,
                    y,
                    dataset.folds,
                    representation,
                    model,
                    combinations[i],
                    metric_fn,
                    linear_substitution,
                    svm_max_iter,
                    trial_jobs,
                    TrialReporter(
                        execution, i, lambda msg: progress(f'{prefix} trial {i+1}/{len(combinations)} {msg}')
                    ),
                    performance_config=execution_config,
                    metric_uses_config=metric_uses_config,
                    sequence_metadata=sequence_metadata,
                    sequence_classes=sequence_classes,
                )

            def persist(i, record):
                """Commit the indexed record before publishing completion to observers."""
                record.update(experiment=experiment, index=i, params=jsonable(combinations[i]), Hardware=hardware)
                write_json(cache / f'{i:06d}.json', record)
                trials[i] = record
                execution.persisted(i, record["elapsed"])
                elapsed = time.monotonic() - start
                if legacy:
                    snapshot = format_count_progress(
                        len(trials), len(combinations), elapsed=elapsed, recovered=recovered_count, unit='trials'
                    )
                    progress(
                        f'{prefix}: durable {len(trials)}/{len(combinations)} trials, '
                        f'elapsed={elapsed:.1f}s | [HPO][PROGRESS] {snapshot}'
                    )
                notify(
                    progress_callback,
                    SearchProgress('durable', len(trials), len(combinations), time.monotonic() - start),
                )

            # A failed trial is not completion. Parallel successes are persisted even if another fails.
            failures = []
            memory_failures = []
            with threadpool_limits(limits=1):
                if adaptive_trials and batch_mode:
                    from utils import hpo_titles
                    from utils.hpo_adaptive import run_window
                    from utils.stacking.process_titles import base_title

                    def report_window(message):
                        """Identify each rolling lease in the per-study log."""
                        progress(f"{prefix}: {message}")

                    run_window(
                        pending,
                        trial_limit,
                        worker.acquire,
                        hpo_titles.thread(base_title(), "Trial", model_name)(evaluate),
                        persist,
                        execution.failure,
                        report_window,
                        is_memory_exhaustion,
                    )
                elif workers == 1 and not batch_mode:
                    for i in pending:
                        try:
                            persist(i, evaluate(i))
                        except Exception as exc:
                            execution.failure(i)
                            if worker is not None or is_memory_exhaustion(exc):
                                raise
                            failures.append((i, repr(exc)))
                else:
                    from utils import hpo_titles
                    from utils.stacking.process_titles import base_title

                    trial = hpo_titles.thread(base_title(), "Trial", model_name)(evaluate)
                    offset = 0
                    while offset < len(pending):
                        batch = pending
                        if batch_mode:
                            slots = worker.acquire("batch", pending[offset])
                            workers = min(slots, trial_limit, len(pending) - offset)
                            batch = pending[offset : offset + workers]
                            progress(f"{prefix}: trial workers={workers}, estimator jobs=1, leased slots={slots}")
                        offset += len(batch)
                        failed_indices = []
                        with ThreadPoolExecutor(max_workers=workers) as pool:
                            futures = {pool.submit(trial, i): i for i in batch}
                            for future in as_completed(futures):
                                i = futures[future]
                                try:
                                    persist(i, future.result())
                                except Exception as exc:
                                    if batch_mode:
                                        failed_indices.append(i)
                                    else:
                                        execution.failure(i)
                                    if is_memory_exhaustion(exc):
                                        memory_failures.append(exc)
                                        continue
                                    failures.append((i, repr(exc)))
                        # The coordinator starts a timed shutdown on the first failure.
                        # Let successful siblings commit before starting that countdown.
                        for i in failed_indices:
                            execution.failure(i)
                        if failures or memory_failures:
                            break
            if memory_failures:
                raise memory_failures[0]
            if failures:
                raise RuntimeError(f'{prefix}: failed trials (not complete): {failures}')
            del X, y
        winner = _winner(trials, combinations)
        best = trials[winner]
        scores = [float(trials[i]["metrics"]["f1_score"]) for i in range(len(combinations))]
        proof = hpo_protocol.selection(experiment, folds, scores)
        proof_path = hpo_protocol.receipt_path(results_path, experiment)
        with locked(proof_path.with_suffix(".lock")):
            if proof_path.exists():
                if canonical(json.loads(proof_path.read_text(encoding="utf-8"))) != canonical(proof):
                    raise ValueError("HPO trial scores conflict with the recorded winner")
            else:
                write_json(proof_path, proof)
        valid_export = (
            reusable
            if cache_only.get()
            else (skip_existing and _verified_export(manifest, bundle, experiment, winner, identity))
        )
        phase = 'Reusing verified model export' if valid_export else 'Refitting winning model'
        progress(f'[HPO] {prefix} | Phase: {phase} | Trials saved: {len(trials)}/{len(combinations)}')
        notify(
            progress_callback,
            SearchProgress(
                'reuse' if valid_export else 'refit', len(trials), len(combinations), time.monotonic() - start
            ),
        )
        if not valid_export:
            if worker is not None:
                jobs = worker.acquire("refit", winner)
            X_train = dataset.X.iloc[dataset.train].loc[:, list(representation.inputs)]
            estimator = make_estimator(model, combinations[winner], linear_substitution, svm_max_iter, jobs)
            if worker is not None:
                worker.verify(estimator)
            pipeline = pipeline_for(representation, estimator)
            with threadpool_limits(limits=1):
                if sequence_mode:
                    from classifiers.lstm_hpo import fit_sequence_pipeline

                    evidence = fit_sequence_pipeline(
                        pipeline,
                        X_train,
                        dataset.y[dataset.train],
                        dataset.sequence_metadata.iloc[dataset.train],
                        np.arange(len(dataset.identity['classes'])),
                    )
                else:
                    fit_pipeline(
                        pipeline,
                        X_train,
                        dataset.y[dataset.train],
                        hpo_owner_config(performance_config, exclusive=worker is None),
                    )
            if worker is not None and model_name in {"Random Forest", "Extra Trees"}:
                estimator.set_params(n_jobs=1)
            artifact = {
                'pipeline': pipeline,
                'input_features': list(representation.inputs),
                'output_features': list(representation.outputs),
                'classes': dataset.identity['classes'],
                'identity': identity,
                'experiment': experiment,
            }
            if sequence_mode:
                artifact.update(sequence_metadata_mode=dataset.sequence_metadata_mode, sequence_evidence=evidence)
            atomic_write(bundle, lambda temp: joblib.dump(artifact, temp, compress=3))
            write_json(
                manifest,
                {
                    'experiment': experiment,
                    'identity': identity,
                    'winner': winner,
                    'bundle_sha256': file_digest(bundle),
                },
            )
        metrics = best['metrics']
        row = {
            'dataset_name': dataset_name,
            'dataset_path': str(dataset.path.parent),
            'base_csv': dataset.path.name,
            'model': model_name,
            'best_params': canonical(best['params']),
            'best_cv_f1_score': metrics['f1_score'],
            'n_features': len(representation.outputs),
            'feature_selection_method': LABELS[representation.strategy],
            'dataset': dataset.path.name,
            'elapsed_time_s': best['elapsed'],
            'total_trial_elapsed_s': sum(t['elapsed'] for t in trials.values()),
            'best_trial_elapsed_s': best['elapsed'],
            'strategy': representation.strategy,
            'requested_strategy': representation.strategy,
            'ordered_features': canonical(list(representation.outputs)),
            'input_features': canonical(list(representation.inputs)),
            'feature_set_identity': digest({'dataset': dataset.identity, 'representation': representation.identity()}),
            'experiment_id': experiment,
            'identity_version': VERSION,
            'experiment_identity': canonical(identity),
            'dataset_scope': dataset.identity['scope'],
            'source_sha256': dataset.identity['source_sha256'],
            'cv_protocol': identity['sequence']['protocol'] if sequence_mode else PROTOCOL,
            'n_trials': len(trials),
            'n_samples_train': len(dataset.train),
            'n_samples_test': len(dataset.test),
            'n_samples_cv': len(dataset.sample),
            'Hardware': best.get('Hardware'),
        }
        for output, key in [
            ('accuracy', 'accuracy'),
            ('precision', 'precision'),
            ('recall', 'recall'),
            ('fpr', 'false_positive_rate'),
            ('fnr', 'false_negative_rate'),
            ('tpr', 'true_positive_rate'),
            ('tnr', 'true_negative_rate'),
            ('matthews_corrcoef', 'matthews_corrcoef'),
            ('roc_auc_score', 'roc_auc_score'),
            ('cohen_kappa', 'cohen_kappa'),
        ]:
            row[output] = metrics.get(key)
        upsert_results(results_path, row)
        if provenance.enabled():
            provenance.record_selection(row, recovered_count, valid_export)
            provenance.record_study(reused=valid_export and not pending)
        execution.event("END", f'Winner: {winner+1} | F1: {metrics["f1_score"]:.6f}')
        return row


def upsert_results(path, row):
    path = Path(path)
    with locked(path.with_suffix(path.suffix + '.lock')):
        # Read all columns as strings to preserve legacy text and numeric precision.
        old = pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()
        if 'experiment_id' in old:
            if row.get('Hardware') is None and {'Hardware', 'best_params'}.issubset(old.columns):
                # Legacy trials lack hardware evidence; retain a previously recorded
                # label for the same winning parameters instead of inventing a host.
                matching = old[(old.experiment_id == row['experiment_id']) & (old.best_params == row['best_params'])]
                recorded = {value for value in matching.Hardware if value.strip()}
                if len(recorded) == 1:
                    row['Hardware'] = recorded.pop()
            old = old[old.experiment_id != row['experiment_id']]
        incoming = pd.DataFrame([row])

        # Explicitly preserve the legacy floating-point dtype selection
        # without discarding the historical empty-frame schema.
        if old.empty:
            for column in old.columns.intersection(incoming.columns):
                values = incoming[column]
                if values.dtype.kind == "f" and values.notna().any():
                    old[column] = old[column].astype(values.dtype)

        merged = pd.concat([old, incoming], ignore_index=True, sort=False)
        # Legacy rows retain their order; modern rows have deterministic identity order.
        ids = merged.experiment_id.fillna('')
        merged = pd.concat([merged[ids == ''], merged[ids != ''].sort_values('experiment_id', kind='stable')])
        atomic_write(path, lambda temp: merged.to_csv(temp, index=False))
        from utils import provenance

        if provenance.enabled():
            provenance.record_output(path)


def predict_raw(bundle, frame, *, labels=None):
    """Predict from a trusted local bundle and raw, already parsed CSV columns."""
    if 'sequence' in bundle.get('identity', {}):
        from classifiers.lstm_hpo import predict_sequence_raw

        return predict_sequence_raw(bundle, frame, labels=labels)
    from utils.hpo_features import sanitize

    frame = frame.copy()
    frame.columns = [sanitize(c) for c in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError('Colliding inference column names')
    X = frame.loc[:, bundle['input_features']]
    encoded = bundle['pipeline'].predict(X)
    return np.asarray(bundle['classes'])[np.asarray(encoded, dtype=int)]
