#!/usr/bin/env python3
"""Isolated WGAN-GP exact-comparison benchmark; never writes production outputs.

Source mode uses the real CSV preprocessing and balanced sampler. Fixture mode
is deliberately small and is not a substitute for LATAM or production GPUs.
"""

from typing import TYPE_CHECKING

import argparse
import copy
import gc
import hashlib
import importlib.util
import itertools
import json
import os
import pickle
import random
import statistics
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    import psutil
    import torch
    import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.wgangp_benchmark_resources import bounded_cpu_budget  # noqa: E402 - direct-script path bootstrap
from utils.wgangp_experimental import CANDIDATES, experiments  # noqa: E402 - direct-script path bootstrap

TRAIN = {'host_labels', 'critic_metrics', 'finite_singleton', 'reference_cache', 'batch_indices'}
GEN = {
    'inference_transfers',
    'decode_support',
    'canonical_hash',
    'journal_selection',
    'audit_parallel',
    'audit_reference',
}
LATAM = 'TotPkts TotBytes Seq Dur Mean Sum Min Max SrcPkts DstPkts SrcBytes DstBytes Rate SrcRate DstRate'.split()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def synchronize(device):
    if device.type == 'cuda':
        for index in range(torch.cuda.device_count()):
            torch.cuda.synchronize(index)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(value):
    """True tensor-byte equality (includes signed zero, dtype, shape, NaN payload)."""
    if torch.is_tensor(value):
        tensor = value.detach().cpu().contiguous()
        return [
            'tensor',
            str(tensor.dtype),
            list(tensor.shape),
            digest(tensor.reshape(-1).view(torch.uint8).numpy().tobytes()),
        ]
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            return ['array-object', list(value.shape), fingerprint(value.tolist())]
        return ['array', value.dtype.str, list(value.shape), digest(value.tobytes())]
    if isinstance(value, dict):
        return ['dict', [[repr(key), fingerprint(item)] for key, item in value.items()]]
    if isinstance(value, (list, tuple)):
        return [type(value).__name__, [fingerprint(item) for item in value]]
    if isinstance(value, (float, np.floating)):
        return ['float', digest(pickle.dumps(value, protocol=4))]
    return value


def rng_state(device):
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if device.type == 'cuda' else [],
    )


def restore_rng(state, device):
    random.setstate(state[0])
    np.random.set_state(state[1])
    torch.set_rng_state(state[2])
    if device.type == 'cuda':
        torch.cuda.set_rng_state_all(state[3])


class Progress:
    def __init__(self, loader, steps):
        self.loader, self.steps = loader, steps

    def __iter__(self):
        return itertools.islice(self.loader, self.steps)

    def set_description(self, *args, **kwargs):
        pass


def config_for(module, ns, source, work):
    config = module.get_default_config()
    if ns.config:
        config = module.deep_merge(config, yaml.safe_load(ns.config.read_text()))
    config['wgangp'].update(
        csv_path=str(source),
        label_col=ns.label_col,
        feature_cols=ns.feature_cols,
        force_cpu=ns.device == 'cpu',
        gpu=None,
        mode='train',
    )
    config['paths']['out_dir'] = str(work / 'model-scratch')
    if not ns.source:
        config['training'].update(batch_size=32, batch_size_cli_override=True, log_interval=1)
        config['generator'].update(latent_dim=12, hidden_dims=[24, 32], embed_dim=8, n_resblocks=1)
        config['discriminator']['hidden_dims'] = [32, 16]
    if (
        config['training'].get('use_amp')
        or config['training'].get('compile')
        or config['training'].get('coalesce_critic_forwards')
        or config['training'].get('critic_execution', 'legacy') != 'legacy'
    ):
        raise ValueError('Exact benchmark requires legacy FP32, no compilation/coalescing')
    if not config['dataloader'].get('fast_in_memory_batches', True) or (
        config['dataloader'].get('num_workers_cli_override') and config['dataloader'].get('num_workers', 8) != 0
    ):
        raise ValueError('Exact benchmark currently requires the zero-worker vectorized path')
    module.CONFIG = config
    args = module.ConfigNamespace(config)
    args.out_file = str(work / 'isolated.csv')
    args.epochs = ns.epochs
    return config, args


def cfg_get(config, section, key):
    return config[section].get(key)


def setup(module, ns, source, work, seed):
    config, args = config_for(module, ns, source, work)
    args.seed = seed
    device, *_ = module.normalize_args_and_setup_hardware(args, config)
    if ns.deterministic and device.type == "cuda":
        torch.backends.cudnn.benchmark = False
    if ns.target_latam:
        expected = {
            'batch_size': 256,
            'critic_steps': 5,
            'lr': 0.0001,
            'beta1': 0.5,
            'beta2': 0.9,
            'lambda_gp': 10.0,
            'latent_dim': 100,
            'embed_dim': 32,
            'n_resblocks': 3,
            'g_hidden': [256, 512],
            'd_hidden': [512, 256, 128],
            'gen_batch_size': 256,
            'save_every': 5,
        }
        mismatch = {key: (getattr(args, key), value) for key, value in expected.items() if getattr(args, key) != value}
        if (
            mismatch
            or cfg_get(config, 'training', 'epochs') != 60
            or cfg_get(config, 'generator', 'leaky_relu_alpha') != 0.2
            or cfg_get(config, 'discriminator', 'leaky_relu_alpha') != 0.2
        ):
            raise ValueError(f'Target LATAM training configuration mismatch: {mismatch}')
    ds, loader = module.create_dataset_and_dataloader(args, config, device)
    if loader.num_workers != 0 or len(loader) < ns.steps:
        raise ValueError('Insufficient full batches or unexpected DataLoader workers')
    if ns.target_latam and (
        getattr(ds, '_gpu_cached_features', None) is None
        or module.resolve_training_class_sampler_policy(config) != 'balanced_batch'
        or len(loader) != 9256
        or len(ds.label_encoder.classes_) != 2
    ):
        raise ValueError('Target benchmark requires GPU-resident balanced batches, two classes and 9256 batches')
    nclasses = len(ds.label_encoder.classes_)
    width = ds.X.shape[1]
    models = module.create_models_and_optimizers(args, config, device, width, nclasses)
    metadata = {
        'encoded_width': width,
        'numeric_width': len(ds.scaler.numeric_indices),
        'categorical_groups': ds.scaler.categorical_groups,
        'source_rows': len(ds),
        'classes': list(map(str, ds.label_encoder.classes_)),
        'batch_size': args.batch_size,
        'inference_batch_size': args.gen_batch_size,
        'loader_batches': len(loader),
        'gpu_resident': getattr(ds, '_gpu_cached_features', None) is not None,
        'sampler': module.resolve_training_class_sampler_policy(config),
        'training': {
            key: config['training'].get(key)
            for key in (
                'critic_steps',
                'lr',
                'beta1',
                'beta2',
                'lambda_gp',
                'moment_fidelity_weight',
                'correlation_fidelity_weight',
                'quantile_fidelity_weight',
                'optimizer_state_check_interval',
                'log_interval',
            )
        },
        'generator': config['generator'],
        'discriminator': config['discriminator'],
    }
    return config, args, device, ds, loader, models, metadata


@contextmanager
def profiling(module, device, trace):
    if trace is None:
        yield
        return
    activities = [torch.profiler.ProfilerActivity.CPU]
    if device.type == 'cuda':
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    names = (
        'execute_discriminator_training_steps',
        'execute_generator_training_step',
        'gradient_penalty',
        'prepare_fidelity_class_rows',
        'prepare_fidelity_reference_cache',
        'class_reference_moment_loss',
        'class_reference_correlation_loss',
        'class_reference_numeric_quantile_loss',
        'all_finite_tensor_values',
        'require_finite_optimizer_state',
        'record_training_step_metrics',
        'generate_batches_and_collect_results',
        'hash_canonical_decoded_rows',
        'assess_generated_flow_quality',
    )

    def wrap(function, name):
        def measured(*args, **kwargs):
            with torch.profiler.record_function('wgangp::' + name):
                return function(*args, **kwargs)

        return measured

    with ExitStack() as stack:
        for name in names:
            stack.enter_context(patch.object(module, name, wrap(getattr(module, name), name)))
        for cls, name in (
            (module.CSVFlowDataset, '__getitems__'),
            (module.ClassConditionalFlowScaler, 'inverse_transform'),
            (module.GenerationJournal, 'select'),
            (module.GenerationJournal, 'commit'),
        ):
            stack.enter_context(patch.object(cls, name, wrap(getattr(cls, name), cls.__name__ + '.' + name)))
        with torch.profiler.profile(activities=activities, record_shapes=True, profile_memory=True) as prof:
            yield
            synchronize(device)
    prof.export_chrome_trace(str(trace))


def usage_start(device):
    proc = psutil.Process()
    if device.type == 'cuda':
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
    return proc, proc.cpu_times(), time.perf_counter()


def usage_finish(start, device):
    proc, before, clock = start
    after = proc.cpu_times()
    elapsed = time.perf_counter() - clock
    return {
        'seconds': elapsed,
        'process_cpu_seconds': after.user + after.system - before.user - before.system,
        'rss_end_bytes': proc.memory_info().rss,
        'system_ram_used_end_bytes': psutil.virtual_memory().used,
        'cuda_peak_allocated_bytes': (
            [torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())]
            if device.type == 'cuda'
            else []
        ),
        'cuda_peak_reserved_bytes': (
            [torch.cuda.max_memory_reserved(i) for i in range(torch.cuda.device_count())]
            if device.type == 'cuda'
            else []
        ),
    }


def train_trial(module, ns, source, work, flags, seed, trace_inputs=False, profile=None):
    with experiments(flags, cpu_workers=ns.cpu_budget):
        cfg, args, device, ds, loader, models, metadata = setup(module, ns, source, work, seed)
        G, D, optD, optG, scaler, _, _, _, _, history = models
        if ns.target_latam and not (isinstance(G, torch.nn.DataParallel) and isinstance(D, torch.nn.DataParallel)):
            raise ValueError('Target requires two-device DataParallel for both models')
        initial: tuple | None = (
            copy.deepcopy(G.state_dict()),
            copy.deepcopy(D.state_dict()),
            copy.deepcopy(optG.state_dict()),
            copy.deepcopy(optD.state_dict()),
            rng_state(device),
        )

        def run(steps, epoch, step):
            loader.sampler.epoch = epoch
            return module.run_batch_training_loop(
                G,
                D,
                optG,
                optD,
                scaler,
                device,
                args,
                cfg,
                len(ds.label_encoder.classes_),
                Progress(loader, steps),
                step,
                history,
                steps,
                epoch,
                module.training_elapsed_clock(),
                '',
            )

        if ns.warmup:
            assert initial is not None
            run(min(ns.warmup, len(loader)), 0, 0)
            G.load_state_dict(initial[0])
            D.load_state_dict(initial[1])
            optG.load_state_dict(initial[2])
            optD.load_state_dict(initial[3])
            restore_rng(initial[4], device)
            for model in (G, D):
                for param in model.parameters():
                    param.grad = None
            for key in history:
                history[key].clear()
        initial = None
        source_trace = []
        forwards = []
        with ExitStack() as stack:
            if trace_inputs:
                original = module.CSVFlowDataset.__getitems__

                def capture(dataset, indices):
                    out = original(dataset, indices)
                    source_trace.append(fingerprint((np.asarray(indices, dtype=np.int64), out[:2])))
                    return out

                stack.enter_context(patch.object(module.CSVFlowDataset, '__getitems__', capture))
                for name, model in [('G', G), ('D', D)]:

                    def hook(_model, args, name=name):
                        forwards.append((name, fingerprint(args)))

                    handle = model.register_forward_pre_hook(hook)
                    stack.callback(handle.remove)
            synchronize(device)
            start = usage_start(device)
            with profiling(module, device, profile):
                step = 0
                for epoch in range(ns.epochs):
                    step = run(ns.steps, epoch, step)
            synchronize(device)
            usage = usage_finish(start, device)
        state = {
            'models': fingerprint((G.state_dict(), D.state_dict())),
            'gradients': fingerprint([[p.grad for p in model.parameters()] for model in (G, D)]),
            'optimizers': fingerprint((optG.state_dict(), optD.state_dict())),
            'metrics': fingerprint(history),
            'rng': fingerprint(rng_state(device)),
            'source_batches': source_trace,
            'forward_inputs': forwards,
            'sampler_epoch': loader.sampler.epoch,
        }
        usage['batches_per_second'] = ns.steps * ns.epochs / usage['seconds']
        return metadata, state, usage


def generation_trial(module, ns, source, work, flags, seed, profile=None):
    # Validate and load trusted checkpoint only on the legacy path, before experiments.
    with experiments([]):
        if ns.checkpoint:
            cfg, args = config_for(module, ns, source, work)
            args.mode = 'gen'
            args.checkpoint = str(ns.checkpoint)
            # Legacy CLI checkpoints can pickle the scaler under __main__.
            main = sys.modules['__main__']
            missing = object()
            old = getattr(main, 'ClassConditionalFlowScaler', missing)
            setattr(main, 'ClassConditionalFlowScaler', module.ClassConditionalFlowScaler)
            try:
                with patch.dict(sys.modules, {'wgangp': module}):
                    ckpt, _, scaler, encoder, features, _, device, _ = module.normalize_args_and_load_checkpoint(
                        args, cfg
                    )
            finally:
                if old is missing:
                    delattr(main, 'ClassConditionalFlowScaler')
                else:
                    setattr(main, 'ClassConditionalFlowScaler', old)
            if scaler is None or encoder is None or features is None:
                raise ValueError('Checkpoint lacks fitted preprocessing')
            args._mixed_categorical_groups = list(scaler.categorical_groups)
            args._mixed_categorical_class_masks = scaler.categorical_class_masks
            width, nclasses = module.determine_feature_dim_and_n_classes(args, scaler, encoder)
            G = module.build_and_load_generator(args, cfg, ckpt, device, width, nclasses)
            del ckpt
        else:
            cfg, args, device, ds, _, models, _ = setup(module, ns, source, work, seed)
            G = module.unwrap_flow_model(models[0])
            scaler = ds.scaler
            encoder = ds.label_encoder
            features = ds.feature_cols
        metadata = {
            'encoded_width': int(scaler.model_feature_dim),
            'features': list(features),
            'classes': list(map(str, encoder.classes_)),
            'gen_batch_size': args.gen_batch_size,
            'checkpoint': bool(ns.checkpoint),
        }
    labels = np.arange(ns.rows, dtype=np.int64) % len(encoder.classes_)
    module.set_seed(seed)
    with experiments(flags, cpu_workers=ns.cpu_budget):
        synchronize(device)
        start = usage_start(device)
        phases = {}

        def timed(name, fn):
            synchronize(device)
            t = time.perf_counter()
            result = fn()
            synchronize(device)
            phases[name] = time.perf_counter() - t
            return result

        with profiling(module, device, profile):
            raw, y, _ = timed(
                'inference', lambda: module.generate_batches_and_collect_results(args, G, device, labels, len(labels))
            )
            decoded = timed('inverse_transform', lambda: scaler.inverse_transform(raw, y))
            frame = pd.DataFrame(decoded, columns=features)
            frame[args.label_col] = encoder.inverse_transform(y)
            hashes = timed(
                'canonical_hash', lambda: module.hash_canonical_decoded_rows(frame, features + [args.label_col])
            )
            j = module.GenerationJournal(work / 'isolated.csv', {'benchmark': True}, True)
            selected, signatures = timed('journal_selection', lambda: j.select(frame, hashes))
            counts = {str(k): int(v) for k, v in selected[args.label_col].value_counts().items()}
            timed(
                'journal_commit', lambda: j.commit(selected, signatures, {'counts': counts, 'rng': rng_state(device)})
            )
            j = module.GenerationJournal(work / 'isolated.csv', {'benchmark': True}, True)
            resumed = timed('journal_reopen', lambda: j.materialize(features + [args.label_col]))
            report = timed(
                'quality_audit',
                lambda: module.assess_generated_flow_quality(
                    args, cfg, resumed, scaler, encoder, persist_report=False, enforce=False
                ),
            )
            repeated = timed(
                'repeated_quality_audit',
                lambda: module.assess_generated_flow_quality(
                    args, cfg, resumed, scaler, encoder, persist_report=False, enforce=False
                ),
            )
            csv = timed('csv_serialization', lambda: resumed.to_csv(index=False).encode())
        usage = usage_finish(start, device)
        usage.update(
            phases=phases,
            drawn_rows=len(frame),
            unique_rows=len(resumed),
            rows_per_second=len(frame) / usage['seconds'],
            unique_rows_per_second=len(resumed) / usage['seconds'],
        )
        state = {
            'raw': fingerprint(raw),
            'decoded': fingerprint(decoded),
            'labels': fingerprint(y),
            'hashes': fingerprint(hashes),
            'selected': fingerprint(signatures),
            'class_counts': counts,
            'csv_sha256': digest(csv),
            'quality': report,
            'repeated_quality': repeated,
            'rng': fingerprint(rng_state(device)),
        }
        return metadata, state, usage


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['train', 'generation'])
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, default=ROOT / 'wgangp.py')
    p.add_argument('--source', type=Path)
    p.add_argument('--config', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--label-col', default='Category')
    p.add_argument('--feature-cols', nargs='+')
    p.add_argument('--target-latam', action='store_true')
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--steps', type=int, default=5)
    p.add_argument('--epochs', type=int, default=2)
    p.add_argument('--warmup', type=int, default=2)
    p.add_argument('--rows', type=int, default=2048)
    p.add_argument('--repetitions', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--cpu-budget', type=int, default=2)
    p.add_argument('--candidates', default='all', help='comma-separated candidates, all, or none (control)')
    p.add_argument('--profile-dir', type=Path)
    p.add_argument(
        '--deterministic', action='store_true', help='Separate deterministic test condition, not production settings'
    )
    p.add_argument('--min-speedup', type=float, default=0.0)
    ns = p.parse_args()
    ns.cpu_budget = bounded_cpu_budget(ns.cpu_budget)
    if min(ns.steps, ns.epochs, ns.rows, ns.repetitions) < 1 or ns.warmup < 0:
        p.error('invalid workload')
    allowed = TRAIN if ns.mode == 'train' else GEN
    flags = allowed if ns.candidates == 'all' else set() if ns.candidates == 'none' else set(ns.candidates.split(','))
    if not flags <= allowed or not flags <= CANDIDATES:
        p.error('unknown or wrong-mode candidates')
    if ns.checkpoint and (ns.mode != 'generation' or not ns.source or not ns.config):
        p.error('checkpoint mode needs generation, source and config')
    if ns.target_latam and (not ns.source or not ns.config or ns.device != 'cuda'):
        p.error('target LATAM needs real source, config and CUDA')
    if ns.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    # Cap native worker pools before importing scientific libraries; reserve CPU for GA.
    for key in (
        'OMP_NUM_THREADS',
        'MKL_NUM_THREADS',
        'OPENBLAS_NUM_THREADS',
        'BLIS_NUM_THREADS',
        'NUMEXPR_NUM_THREADS',
    ):
        os.environ[key] = '1'
    global torch, np, pd, yaml, psutil
    import torch
    import numpy as np
    import pandas as pd
    import yaml
    import psutil
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if ns.device == 'cuda' and not torch.cuda.is_available():
        p.error('CUDA unavailable')
    if ns.target_latam and torch.cuda.device_count() != 2:
        p.error('exactly two visible CUDA devices required')
    if ns.deterministic:
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.deterministic = True
    if ns.device == 'cuda':
        torch.cuda.set_device(0)
    if ns.source:
        ns.source = ns.source.resolve(strict=True)
        if ns.target_latam:
            if list(pd.read_csv(ns.source, nrows=0).columns) != LATAM + ['Category']:
                p.error('LATAM schema/order mismatch')
            ns.feature_cols = LATAM
            ns.label_col = 'Category'
    baseline = load_module(ns.baseline, 'wgangp_exact_baseline')
    candidate = load_module(ns.candidate, 'wgangp_exact_candidate')
    with tempfile.TemporaryDirectory(prefix='wgangp-exact-') as tmp, threadpool_limits(limits=1):
        root = Path(tmp)
        if not ns.source:
            rng = np.random.default_rng(989)
            source = root / 'fixture.csv'
            n = 512
            ns.feature_cols = ['x', 'y', 'Total Fwd Packets']
            ns.label_col = 'Category'
            pd.DataFrame(
                {
                    'x': rng.random(n),
                    'y': rng.random(n),
                    'Total Fwd Packets': rng.integers(0, 5, n),
                    'Category': np.where(np.arange(n) % 2, 'B', 'A'),
                }
            ).to_csv(source, index=False)
        else:
            source = ns.source
        trial = train_trial if ns.mode == 'train' else generation_trial

        def run(module, flags, seed, suffix, **kwargs):
            work = root / suffix
            work.mkdir()
            with redirect_stdout(sys.stderr):
                result = trial(module, ns, source, work, flags, seed, **kwargs)
            gc.collect()
            if ns.device == 'cuda':
                torch.cuda.empty_cache()
            return result

        results = []
        for i in range(ns.repetitions):
            seed = ns.seed + i
            if i % 2:
                b = run(candidate, flags, seed, f'c{i}')
                a = run(baseline, [], seed, f'b{i}')
            else:
                a = run(baseline, [], seed, f'b{i}')
                b = run(candidate, flags, seed, f'c{i}')
            different = [key for key in a[1] if a[1][key] != b[1][key]]
            results.append(
                {
                    'seed': seed,
                    'metadata_equal': a[0] == b[0],
                    'baseline_workload': a[0],
                    'candidate_workload': b[0],
                    'different': different,
                    'baseline': a[2],
                    'candidate': b[2],
                    'speedup': a[2]['seconds'] / b[2]['seconds'],
                }
            )
        trace_equal = None
        trace_different = []
        if ns.mode == 'train':
            a = run(baseline, [], ns.seed, 'trace-baseline', trace_inputs=True)
            b = run(candidate, flags, ns.seed, 'trace-candidate', trace_inputs=True)
            trace_different = [key for key in a[1] if a[1][key] != b[1][key]]
            trace_equal = not trace_different and a[0] == b[0]
        if ns.profile_dir:
            ns.profile_dir.mkdir(parents=True, exist_ok=True)
            run(baseline, [], ns.seed, 'profile-baseline', profile=ns.profile_dir / 'baseline.json')
            run(candidate, flags, ns.seed, 'profile-candidate', profile=ns.profile_dir / 'candidate.json')
        speed = statistics.median(r['speedup'] for r in results)
        exact = all(r['metadata_equal'] and not r['different'] for r in results) and trace_equal is not False
        print(
            json.dumps(
                {
                    'mode': ns.mode,
                    'baseline_sha256': digest(ns.baseline.read_bytes()),
                    'candidate_sha256': digest(ns.candidate.read_bytes()),
                    'candidates': sorted(flags),
                    'source': str(source) if ns.source else 'synthetic fixture',
                    'torch': str(torch.__version__),
                    'numpy': np.__version__,
                    'pandas': pd.__version__,
                    'device': ns.device,
                    'gpu_names': (
                        [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
                        if ns.device == 'cuda'
                        else []
                    ),
                    'native_threads': 1,
                    'audit_worker_budget': ns.cpu_budget,
                    'ga_coload': 'not measured by this tool; record separately',
                    'config_sha256': digest(ns.config.read_bytes()) if ns.config else None,
                    'deterministic_test_condition': ns.deterministic,
                    'epochs_are_prefixes': ns.mode == 'train',
                    'results': results,
                    'median_speedup': speed,
                    'speedup_range': [min(r['speedup'] for r in results), max(r['speedup'] for r in results)],
                    'trace_equal': trace_equal,
                    'trace_different': trace_different,
                    'exact': exact,
                    'activation_authorized': False,
                },
                indent=2,
                default=str,
            )
        )
        return 1 if not exact else 2 if speed < ns.min_speedup else 0


if __name__ == '__main__':
    raise SystemExit(main())
