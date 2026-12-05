"""Paired, isolated benchmark of the actual ResNet18 baseline and candidate.

Run outside production workers. The baseline must be the unmodified source
file from the supplied revision; the benchmark never loads production caches.
"""

from typing import Any

import argparse
import contextlib
import hashlib
import importlib.util
import json
import platform
import statistics
import sys
import time
from unittest.mock import patch
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import resnet18  # noqa: E402


def load_baseline(path):
    spec = importlib.util.spec_from_file_location('resnet18_original', path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def digest(array):
    array = np.asarray(array)
    h = hashlib.sha256()
    h.update(str(array.dtype).encode())
    h.update(str(array.shape).encode())
    h.update(array.tobytes())
    return h.hexdigest()


def baseline_encode(labels):
    classes = np.unique(labels)
    contiguous = np.array_equal(classes, np.arange(len(classes)))
    encoded = (
        np.asarray(labels, dtype=np.int64)
        if contiguous
        else np.searchsorted(classes, labels).astype(np.int64, copy=False)
    )
    return classes, encoded, np.bincount(encoded, minlength=len(classes))


def paired(functions, repeats):
    """One separate warmup per implementation, then alternate paired order."""
    for function in functions:
        function()
    timings: list[Any] = [[], []]
    results: list[Any] = [[], []]
    for repeat in range(repeats):
        for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            started = time.perf_counter()
            result = functions[index]()
            timings[index].append(time.perf_counter() - started)
            results[index].append(result)
    exact = all(item == results[0][0] for group in results for item in group)
    old, new = map(statistics.median, timings)
    return {
        'baseline_seconds': timings[0],
        'candidate_seconds': timings[1],
        'baseline_median_seconds': old,
        'candidate_median_seconds': new,
        'speedup': old / new,
        'reduction_fraction': 1 - new / old,
        'exact_and_repeatable': exact,
        'result_digest_or_state': results[0][0],
    }


def primitive_benchmarks(rng, repeats, label_rows, gather_rows, width):
    labels = rng.integers(12, size=label_rows, dtype=np.int64)

    def encode(function, values):
        # Avoid hashing the full label vector inside the timed region. Exact
        # equality is verified independently before timing.
        classes, encoded, counts = function(values)
        return (digest(classes), int(encoded.size), digest(counts))

    for expected, actual in zip(baseline_encode(labels), resnet18.encode_training_labels(labels)):
        if expected.dtype != actual.dtype or expected.tobytes() != actual.tobytes():
            raise RuntimeError('Label encoding differs from reference')
    encoding = paired(
        [
            lambda labels=labels: encode(baseline_encode, labels),
            lambda labels=labels: encode(resnet18.encode_training_labels, labels),
        ],
        repeats,
    )
    del labels
    # Generate one dataset and identical fixed batch indices for both paths.
    features = rng.random((gather_rows, width), dtype=np.float32)
    indices = rng.integers(gather_rows, size=(300, 1024), dtype=np.int64)

    def reference(index):
        return features[index]

    def candidate(index):
        return resnet18.gather_feature_rows(features, index)

    for index in indices:
        if reference(index).tobytes() != candidate(index).tobytes():
            raise RuntimeError('Gather differs from reference')

    def gather(function):
        # Avoid retaining all batches, as the real estimator streams them.
        last = None
        for index in indices:
            last = function(index)
        return digest(last)

    gathering = paired([lambda: gather(reference), lambda: gather(candidate)], repeats)
    return {'encoding': encoding, 'gathering': gathering}


def fit_trial(estimator_class, x, y, test, truth, parameters):
    estimator = estimator_class(**parameters)
    # Each actual fit seeds Torch internally. Preserve baseline behavior.
    if parameters['device'] == 'cuda':
        torch.cuda.synchronize()
    elif parameters['device'] == 'mps':
        torch.mps.synchronize()
    started = time.perf_counter()
    with contextlib.redirect_stdout(sys.stderr):
        estimator.fit(x, y)
    if parameters['device'] == 'cuda':
        torch.cuda.synchronize()
    elif parameters['device'] == 'mps':
        torch.mps.synchronize()
    fit_seconds = time.perf_counter() - started
    rng = {'cpu': digest(torch.get_rng_state().numpy())}
    if parameters['device'] == 'cuda':
        rng['cuda'] = [digest(state.cpu().numpy()) for state in torch.cuda.get_rng_state_all()]
    elif parameters['device'] == 'mps':
        rng['mps'] = digest(torch.mps.get_rng_state().cpu().numpy())
    state = {name: digest(tensor.detach().cpu().numpy()) for name, tensor in estimator.model_.state_dict().items()}
    logits = estimator.predict_logits(test)
    proba = estimator.predict_proba(test)
    prediction = estimator.predict(test)
    scientific = {
        'state': state,
        'rng': rng,
        'classes': digest(estimator.classes_),
        'logits': digest(logits),
        'probabilities': digest(proba),
        'predictions': digest(prediction),
        'training_config': estimator.training_config_,
        'accuracy': accuracy_score(truth, prediction),
        'macro_f1': f1_score(truth, prediction, average='macro', zero_division=0),
        'confusion_matrix': confusion_matrix(truth, prediction).tolist(),
    }
    return fit_seconds, scientific


def fit_benchmark(baseline, rng, args):
    x = rng.normal(size=(args.fit_rows, args.width)).astype(np.float32)
    y = np.arange(args.fit_rows, dtype=np.int64) % args.classes
    test = rng.normal(size=(min(257, len(x)), args.width)).astype(np.float32)
    truth = np.arange(len(test), dtype=np.int64) % args.classes
    widths = (32, 64, 128, 256) if args.production_architecture else (4, 8, 8, 8)
    parameters = dict(
        device=args.device,
        allow_device_fallback=False,
        epochs=args.epochs,
        batch_size=args.batch_size,
        initial_channels=widths[0],
        stage_widths=widths,
        random_state=args.seed,
        torch_threads=args.threads,
        class_weight=args.class_weight,
    )
    implementations = [baseline.ResNet18Classifier, resnet18.ResNet18Classifier]
    for implementation in implementations:
        fit_trial(implementation, x, y, test, truth, parameters)
    times: list[Any]
    outcomes: list[Any]
    times, outcomes = [[], []], [[], []]
    for repeat in range(args.repeats):
        for index in ((0, 1) if repeat % 2 == 0 else (1, 0)):
            elapsed, scientific = fit_trial(implementations[index], x, y, test, truth, parameters)
            times[index].append(elapsed)
            outcomes[index].append(scientific)
    old, new = map(statistics.median, times)
    repeatable = all(item == outcomes[0][0] for item in outcomes[0])
    exact = repeatable and all(item == outcomes[0][0] for item in outcomes[1])
    return {
        'baseline_seconds': times[0],
        'candidate_seconds': times[1],
        'baseline_median_seconds': old,
        'candidate_median_seconds': new,
        'speedup': old / new,
        'reduction_fraction': 1 - new / old,
        'baseline_repeatable': repeatable,
        'exact_and_repeatable': exact,
        'parameters': parameters,
        'input_digest': digest(x),
        'target_digest': digest(y),
        'test_input_digest': digest(test),
        'test_target_digest': digest(truth),
        'outcomes': outcomes,
    }


def profile_candidate(args, parameters):
    """Record a separate synthetic fit with named host stages and Torch ops."""
    rng = np.random.default_rng(args.seed)
    x = rng.normal(size=(args.fit_rows, args.width)).astype(np.float32)
    y = np.arange(args.fit_rows, dtype=np.int64) % args.classes
    activities = [torch.profiler.ProfilerActivity.CPU]
    if args.device == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    def named(function, name):
        def wrapped(*values, **kwargs):
            with torch.profiler.record_function(name):
                return function(*values, **kwargs)

        return wrapped

    with contextlib.ExitStack() as stack:
        for name in ('encode_training_labels', 'gather_feature_rows', 'train_test_split'):
            stack.enter_context(patch.object(resnet18, name, named(getattr(resnet18, name), 'resnet18.' + name)))
        stack.enter_context(
            patch.object(
                resnet18.ResNet18Classifier,
                'format_features',
                named(resnet18.ResNet18Classifier.format_features, 'resnet18.format_features'),
            )
        )
        with torch.profiler.profile(activities=activities, profile_memory=True) as profiler:
            resnet18.ResNet18Classifier(**parameters).fit(x, y)
        profiler.export_chrome_trace(str(args.profile_output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda', 'mps'), default='cpu')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--label-rows', type=int, default=5_000_000)
    parser.add_argument('--gather-rows', type=int, default=500_000)
    parser.add_argument('--fit-rows', type=int, default=512)
    parser.add_argument('--width', type=int, default=48)
    parser.add_argument('--classes', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=2)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--class-weight', choices=('none', 'balanced'), default='none')
    parser.add_argument('--production-architecture', action='store_true')
    parser.add_argument(
        '--profile-output', type=Path, help='Optional isolated Chrome trace; never included in benchmark timings'
    )
    args = parser.parse_args()
    if (
        args.repeats < 3
        or min(args.label_rows, args.gather_rows, args.fit_rows, args.width, args.epochs, args.batch_size, args.threads)
        < 1
    ):
        parser.error('At least three repeats and positive sizes are required')
    if args.classes < 2 or args.fit_rows < args.classes * 10:
        parser.error('Need at least ten rows per class for validation')
    baseline = load_baseline(args.baseline)
    rng = np.random.default_rng(args.seed)
    report: dict[str, Any] = {
        'environment': {
            'python': platform.python_version(),
            'platform': platform.platform(),
            'numpy': np.__version__,
            'sklearn': sklearn.__version__,
            'torch': str(torch.__version__),
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda,
        },
        'baseline_sha256': hashlib.sha256(args.baseline.read_bytes()).hexdigest(),
        'candidate_sha256': hashlib.sha256(Path(resnet18.__file__).read_bytes()).hexdigest(),
        'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    report['primitives'] = primitive_benchmarks(rng, args.repeats, args.label_rows, args.gather_rows, args.width)
    report['fit'] = fit_benchmark(baseline, rng, args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    if args.profile_output is not None:
        profile_candidate(args, report['fit']['parameters'])
    for key, value in (*report['primitives'].items(), ('fit', report['fit'])):
        print(f'{key}: {value["speedup"]:.3f}x; exact={value["exact_and_repeatable"]}')
    if not report['fit']['exact_and_repeatable']:
        raise SystemExit('Exactness or baseline repeatability gate failed')


if __name__ == '__main__':
    main()
