"""Capture immutable, non-secret inputs for guarded experiment replay.

This module never imports an experiment, rewrites an argument or restores a
checkout. Native checkpoints remain responsible for their own serialization
contracts. Changes to code, dependencies, configuration or input bytes block
replay instead of silently selecting a different scientific experiment.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import json
import os
import re
from pathlib import Path
import shutil
import stat
import subprocess
import sys
from typing import Any

from utils.descriptor_inputs import configured_paths, input_rules, iter_csv_files
from utils.selection_evidence import receipt, training_directory

SCHEMA_VERSION = 1
TELEGRAM_PROVIDER_ENV = 'DDOS_TELEGRAM_ENV_FILE'
SCRIPT_NAMES = {
    'stacking',
    'main',
    'wgangp',
    'genetic_algorithm',
    'hyperparameters_optimization',
    'dataset_converter',
    'dataset_descriptor',
    'extra_trees',
    'pca',
    'rfe',
}
CPU_ONLY_SCRIPTS = {'dataset_converter', 'dataset_descriptor', 'extra_trees', 'genetic_algorithm', 'pca', 'rfe'}


def _environment_keys(script_name: str) -> set[str]:
    """Keep scheduler ceilings on HPO replay without changing unrelated launches."""
    if script_name == 'hyperparameters_optimization':
        return ENVIRONMENT_KEYS | {
            'LOKY_MAX_CPU_COUNT',
            'SLURM_CPUS_PER_TASK',
            'SLURM_CPUS_ON_NODE',
            'NSLOTS',
            'PBS_NP',
        }
    return ENVIRONMENT_KEYS


ENVIRONMENT_KEYS = {
    'DDOS_NOTIFICATIONS_DISABLED',
    'DDOS_DETECTOR_OOM_EXECUTION_ID',
    'DDOS_DETECTOR_RECOVERY_NOTICE_CONTEXT',
    'HOME',
    'PATH',
    'USER',
    'LOGNAME',
    'XDG_CACHE_HOME',
    'XDG_CONFIG_HOME',
    'XDG_STATE_HOME',
    TELEGRAM_PROVIDER_ENV,
    'TORCH_HOME',
    'HF_HOME',
    'MPLCONFIGDIR',
    'TMPDIR',
    'JOBLIB_TEMP_FOLDER',
    'CUDA_VISIBLE_DEVICES',
    'CUDA_DEVICE_ORDER',
    'CUBLAS_WORKSPACE_CONFIG',
    'NVIDIA_TF32_OVERRIDE',
    'OMP_NUM_THREADS',
    'OMP_THREAD_LIMIT',
    'OMP_DYNAMIC',
    'MKL_NUM_THREADS',
    'MKL_DYNAMIC',
    'OPENBLAS_NUM_THREADS',
    'NUMEXPR_NUM_THREADS',
    'VECLIB_MAXIMUM_THREADS',
    'PYTHONHASHSEED',
    'PYTHONUTF8',
    'PYTHONIOENCODING',
    'PYTHONWARNINGS',
    'PYTHONPATH',
    'LANG',
    'LC_ALL',
    'LC_NUMERIC',
    'TZ',
    'MPLBACKEND',
    'VIRTUAL_ENV',
    'CONDA_PREFIX',
    'DD_DESCRIPTOR_VERBOSE',
    'DDOS_GB_PREDICTION_BLOCK_ROWS',
    'DDOS_KNN_NATIVE_THREADS',
    'DDOS_KNN_PROFILE',
    'DDOS_GB_DETAILED_PROFILE',
    'DDOS_GB_PROFILE_DIR',
}
DATA_SUFFIXES = {'.csv', '.arff', '.parquet', '.txt', '.pcap', '.pcapng'}
GENERATED_DIRS = {
    '.git',
    '__pycache__',
    '.ddos-oom-work',
    '.oom_recovery',
    'ga_progress',
    'Logs',
    'Feature_Analysis',
    'Results',
    'Stacking',
    'Converted',
    'Dataset_Description',
    'Data_Separability',
    'Data_Augmentation',
    'Classifiers',
    'Classifiers_Hyperparameters',
}
UNSAFE_FLAGS = {
    '--no-resume',
    '--from-scratch',
    '--force',
    '--rebuild',
    '--force-regenerate-samples',
    '--force-new-samples',
    '--no-resume-unique-generation',
    '--rerun-cached-experiments',
    '--prune-completed-models',
    '--cache-statistics-only',
}


class ContextError(ValueError):
    """A stored replay would differ from the original experiment or is unsafe."""


class ContextNotReady(ContextError):
    """A required path or device may become available during bounded readiness."""


def _notification_provider_snapshot() -> dict[str, str]:
    """Record provider identities, never their private notification values."""
    selected = os.environ.get(TELEGRAM_PROVIDER_ENV)
    if selected is None:
        return {}
    try:
        from utils.service_setup import provider_snapshot

        values, manifest = provider_snapshot(Path(selected))
        if not values.get('TELEGRAM_API_KEY') or not values.get('CHAT_ID'):
            raise ValueError('incomplete notification credentials')
        if any(os.environ.get(key) != value for key, value in values.items()):
            raise ValueError('notification provider differs from the enrolled process')
        actual_keys = {key for key in os.environ if key == 'CHAT_ID' or key.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_'))}
        if actual_keys.difference(values):
            raise ValueError('notification routing is outside its private provider')
        return manifest
    except FileNotFoundError as error:
        raise ContextNotReady('private notification provider is unavailable') from error
    except (OSError, ValueError) as error:
        raise ContextError('private notification provider cannot be authenticated') from error


def replay_environment(context: dict[str, Any]) -> dict[str, str]:
    """Restore a frozen private provider without exposing values in the recovery record."""
    original = context.get('environment', {})
    if not isinstance(original, dict) or any(
        not isinstance(key, str) or not isinstance(value, str) for key, value in original.items()
    ):
        raise ContextError('malformed replay environment')
    base = dict(original)
    selected = base.get(TELEGRAM_PROVIDER_ENV)
    if selected is None:
        return base
    manifest = context.get('provider_manifest')
    if not isinstance(manifest, dict) or selected not in manifest:
        raise ContextError('private notification provider has no frozen manifest')
    try:
        from utils.service_setup import load_provider_environment

        restored = load_provider_environment(Path(selected), base=base, expected_manifest=manifest)
        if not restored.get('TELEGRAM_API_KEY') or not restored.get('CHAT_ID'):
            raise ValueError('incomplete notification credentials')
        return restored
    except FileNotFoundError as error:
        raise ContextNotReady('private notification provider is unavailable') from error
    except (OSError, ValueError) as error:
        raise ContextError('private notification provider changed or cannot be authenticated') from error


def _path(value: str | Path, cwd: Path) -> Path:
    result = Path(value).expanduser()
    return (result if result.is_absolute() else cwd / result).absolute()


def _sha256(path: Path) -> str:
    try:
        return _stable_file_digest(path)
    except FileNotFoundError as error:
        raise ContextNotReady(f'enrolled file is unavailable: {path}') from error
    except PermissionError as error:
        raise ContextError(f'enrolled file is not readable by its owner: {path}') from error


def _stable_file_digest(path: Path) -> str:
    with path.open('rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ContextError(f'input must be a regular file: {path}')
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        after = os.fstat(stream.fileno())
    if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
        after.st_size,
        after.st_mtime_ns,
        after.st_ctime_ns,
    ):
        raise ContextError(f'input changed during fingerprinting: {path}')
    if path.stat() != after:
        raise ContextError(f'input was replaced during fingerprinting: {path}')
    return digest


def _git(repo: Path, *arguments: str) -> str:
    try:
        return subprocess.check_output(
            ['git', '-C', str(repo), *arguments], text=True, stderr=subprocess.PIPE, timeout=15
        ).strip('\n')
    except (OSError, subprocess.SubprocessError) as error:
        raise ContextError('cannot verify the original Git checkout') from error


def _code_manifest(repo: Path) -> dict[str, str]:
    paths = _git(repo, 'ls-files', '-z').split('\0')
    result = {}
    for relative in paths:
        if not relative:
            continue
        path = repo / relative
        if (
            path.suffix == '.py'
            or (path.name.startswith('requirements') and path.suffix == '.txt')
            or path.name in {'pyproject.toml', 'setup.cfg', 'setup.py', 'uv.lock', 'poetry.lock'}
        ):
            if path.resolve().is_relative_to(repo):
                result[relative] = _sha256(path)
            else:
                raise ContextError('tracked source resolves outside the enrolled checkout')
    if not result:
        raise ContextError('Git source inventory is empty')
    return result


def _dependencies() -> dict[str, str]:
    return {
        distribution.metadata['Name'].lower(): distribution.version
        for distribution in importlib.metadata.distributions()
    }


def _interpreter_dependencies(interpreter: str, environment: dict[str, str]) -> dict[str, str]:
    if Path(interpreter) == Path(sys.executable):
        return _dependencies()
    code = (
        'import importlib.metadata,json; '
        'print(json.dumps({d.metadata["Name"].lower():d.version for d in importlib.metadata.distributions()}))'
    )
    safe_environment = {'HOME': str(Path.home()), 'PATH': os.defpath, **environment}
    try:
        result = subprocess.run(
            [interpreter, '-c', code], env=safe_environment, capture_output=True, text=True, check=True, timeout=30
        )
        return json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ContextNotReady('cannot inspect the enrolled interpreter dependencies') from error


def _arguments(argv: list[str], script: Path, cwd: Path, environment: dict[str, str] | None = None) -> list[str]:
    if not isinstance(argv, list) or not argv or not all(isinstance(item, str) and '\0' not in item for item in argv):
        raise ContextError('invocation must be an argv array without NUL characters')
    if not Path(argv[0]).is_absolute():
        raise ContextError('the original interpreter must be absolute')
    index = 1
    while index < len(argv):
        value = argv[index]
        if value == '-m':
            if index + 1 >= len(argv) or argv[index + 1] != script.stem:
                raise ContextError('module invocation does not resolve to the enrolled entry point')
            source_environment = os.environ if environment is None else environment
            search_roots = [
                cwd,
                *[_path(value or '.', cwd) for value in source_environment.get('PYTHONPATH', '').split(os.pathsep)],
            ]
            resolved_module = next(
                (root / (script.stem + '.py') for root in search_roots if (root / (script.stem + '.py')).is_file()),
                None,
            )
            if resolved_module is None or resolved_module.resolve() != script:
                raise ContextError('module resolution does not match the enrolled checkout')
            return argv[index + 2 :]
        if value in {'-u', '-B', '-E', '-I', '-O', '-OO', '-s', '-S', '-q', '-v'}:
            index += 1
            continue
        if value == '-W':
            if index + 1 >= len(argv):
                raise ContextError('missing Python warning option')
            index += 2
            continue
        if value.startswith('-W') and len(value) > 2:
            index += 1
            continue
        if value.startswith('-'):
            raise ContextError(f'unsupported Python launcher option: {value}')
        if _path(value, cwd).resolve() != script:
            raise ContextError('invocation does not execute the enrolled entry point')
        return argv[index + 1 :]
    raise ContextError('invocation has no experiment entry point')


def _options(arguments: list[str]) -> dict[str, str | bool]:
    result: dict[str, str | bool] = {}
    for index, argument in enumerate(arguments):
        if not argument.startswith('-'):
            continue
        option, separator, value = argument.partition('=')
        option = option.replace('_', '-')
        if option == '--force-new-samples':
            option = '--force-regenerate-samples'
        if not separator:
            value = (
                arguments[index + 1] if index + 1 < len(arguments) and not arguments[index + 1].startswith('-') else ''
            )
        result.pop(option, None)
        result[option] = value if value else True
    return result


def _value(options: dict, *keys: str) -> str | None:
    for key in keys:
        value = options.get(key)
        if isinstance(value, str):
            return value
    return None


def _enabled(options: dict, positive: str, negative: str, default: bool) -> bool:
    for option in reversed(options):
        if option == positive:
            return True
        if option == negative:
            return False
    return default


def _flatten_paths(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, dict):
        return [path for item in value.values() for path in _flatten_paths(item)]
    if isinstance(value, list):
        return [path for item in value for path in _flatten_paths(item)]
    return []


def _literal_datasets(script: Path) -> dict:
    for node in ast.parse(script.read_text(encoding='utf-8')).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == 'DATASETS' for target in node.targets
        ):
            value = ast.literal_eval(node.value)
            if isinstance(value, dict):
                return value
    raise ContextError('cannot safely inspect the entry point DATASETS declaration')


def _ga_default_input(script: Path) -> str:
    tree = ast.parse(script.read_text(encoding='utf-8'))
    function = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'initialize_run_ga_config'),
        None,
    )
    if function is not None:
        for node in ast.walk(function):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'csv_path' for target in node.targets
            ):
                if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    return node.value.value
    raise ContextError('cannot safely resolve the default GA dataset')


def _layout(
    script: Path, name: str, config: dict, options: dict, cwd: Path
) -> tuple[list[Path], list[Path], list[Path]]:
    section = config.get(name, {})
    execution = config.get('execution', {})
    paths = config.get('paths', {})
    override = _value(options, '--csv', '--dataset-path', '--csv-path', '--input', '-i')
    extra_inputs: list[Path] = []
    if name == 'main':
        datasets = _literal_datasets(script)
        roots = [_path(value, cwd) for value in _flatten_paths(datasets)]
        parents = {_path(item['train'], cwd).parent for item in datasets.values()}
        return roots, [parent / 'Results' for parent in parents] + [cwd / 'Results'], []
    if name in {'pca', 'rfe', 'extra_trees'}:
        fallback = execution.get('dataset_path') if name == 'extra_trees' else None
        selected = override or section.get('execution', {}).get('dataset_path', fallback)
        sources = [selected] if selected else []
    elif name == 'genetic_algorithm':
        sources = [override or paths.get('csv_path') or _ga_default_input(script)]
    elif name == 'dataset_converter':
        sources = [override] if override else _flatten_paths(section.get('datasets', {}))
    elif name == 'dataset_descriptor':
        sources = [
            value.strip()
            for value in _flatten_paths(section.get('datasets') or config.get('datasets', {}))
            if value.strip()
        ]
    elif name == 'hyperparameters_optimization':
        sources = [override] if override else _flatten_paths(section.get('datasets', {}))
        extra_inputs = [_path(value, cwd) for value in _flatten_paths(section.get('artifact_paths', {}))]
    else:
        selected = override or execution.get('dataset_path') or execution.get('csv_file')
        if name == 'wgangp':
            selected = override or config.get('wgangp', {}).get('csv_path')
        sources = [selected] if selected else _flatten_paths(config.get('dataset', {}).get('datasets', {}))
    if not sources:
        raise ContextError('input discovery requires explicit dataset paths in configuration or CLI')
    roots = [_path(value, cwd) for value in sources]
    if name == 'dataset_descriptor':
        roots = [Path(value) for value in configured_paths(roots, input_rules(config))]
        if not roots:
            raise ContextError('no immutable descriptor input roots remain after excluding generated artifacts')
    parents = {
        path if path.is_dir() or (name == 'dataset_descriptor' and not path.exists()) else path.parent for path in roots
    }
    output_override = _value(options, '--results-dir', '--stacking-results-dir')
    defaults = {
        'genetic_algorithm': 'Feature_Analysis/Genetic_Algorithm',
        'pca': 'Feature_Analysis/PCA',
        'rfe': 'Feature_Analysis/RFE',
        'extra_trees': 'Feature_Analysis/Extra_Trees',
        'stacking': 'Stacking',
        'hyperparameters_optimization': 'Hyperparameter_Optimization',
        'dataset_descriptor': paths.get('dataset_description_subdir', 'Dataset_Description'),
    }
    if name == 'dataset_converter':
        output = _value(options, '--output', '-o') or section.get('output_directory', './Output')
        if str(output).strip().lower() == 'in-place':
            raise ContextError('in-place conversion can mutate enrolled input bytes; automatic replay is blocked')
    elif name == 'wgangp':
        output = paths.get('data_augmentation_dir', 'Data_Augmentation')
    elif name == 'stacking':
        output = output_override or section.get('results_dir', defaults[name])
    else:
        output = output_override or section.get('export', {}).get('results_dir') or defaults[name]
    claims = [_path(output, parent) for parent in parents]
    if name == 'stacking':
        model_base = section.get('model_export_base', 'Feature_Analysis/Stacking/Models')
        claims.extend(_path(model_base, parent) for parent in parents)
    if name == 'wgangp':
        claims.append(_path(_value(options, '--out-dir') or paths.get('out_dir', 'outputs'), cwd))
    if name == 'hyperparameters_optimization':
        model_base = _value(options, '--model-export-base-dir') or section.get('export', {}).get(
            'model_export_base_dir', 'Hyperparameter_Optimization/Models'
        )
        claims.extend(_path(model_base, parent) for parent in parents)
    checkpoint = _value(options, '--checkpoint') or config.get('wgangp', {}).get('checkpoint')
    if checkpoint:
        # A checkpoint explicitly selected as scientific input is immutable. Native
        # discovery of the run's own changing checkpoints is deliberately separate.
        extra_inputs.append(_path(checkpoint, cwd))
    return roots, claims, extra_inputs


def _selected_stacking_inputs(
    config: dict, options: dict, manifest: dict[str, str], parents: set[Path], selectors: dict, cwd: Path
) -> set[Path]:
    """Bind optional scientific inputs that live outside ordinary dataset discovery."""
    from utils.stacking.dataset_metadata import resolve_format_extension
    from utils.stacking.run_selection import parse_workers, selected_run_ids

    override = _value(options, '--experiment-run-workers')
    selected = any(parse_workers(override).values()) if override is not None else bool(selected_run_ids(config))
    if not selected:
        return set()
    stack = config.get('stacking', {})
    methods = stack.get('methods', {})
    paths = config.get('paths', {})
    inputs: set[Path] = set()
    if _enabled(
        options,
        '--enable-hyperparameters',
        '--disable-hyperparameters',
        methods.get('hyperparameter_optimization', True),
    ):
        # Disabled feature modes can still supply validated parameter transfers.
        configured = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
        for parent in parents:
            for key, relative in selectors.items():
                path = _path(configured.get(key, parent / 'Feature_Analysis' / relative), cwd)
                inputs.update((path, receipt(path), path.with_suffix(path.suffix + '.hpo-provenance.json')))
    if _enabled(
        options, '--enable-augmentation', '--disable-augmentation', methods.get('augmentation', True)
    ) and _enabled(
        options,
        '--test-augmentation',
        '--no-test-augmentation',
        config.get('execution', {}).get('test_data_augmentation', False),
    ):
        folder = Path(paths.get('data_augmentation_dir', 'Data_Augmentation')) / paths.get(
            'data_augmentation_sample_dir', 'Samples'
        )
        extension = resolve_format_extension(
            _value(options, '--augmentation-file-format') or stack.get('augmentation_file_format', 'csv')
        )
        suffix = stack.get('data_augmentation_suffix', '_data_augmented')
        for filename in manifest:
            if '#symlink-target' not in filename:
                source = Path(filename)
                sample = source.parent / folder / f'{source.stem}{suffix}{extension}'
                inputs.update((sample, sample.with_suffix('.provenance.json'), sample.with_suffix('.quality.json')))
    return inputs


def _selector_locations(parent: Path, key: str, relative: str, config: dict) -> set[Path]:
    """Return producer bases and filenames before adding source-specific subdirectories."""
    local = parent / 'Feature_Analysis' / relative
    section = 'genetic_algorithm' if key == 'ga' else key
    export = config.get(section, {}).get('export', {})
    filename = export.get('results_filename', 'RFE_Results.csv' if key == 'rfe' else local.name)
    if not filename or Path(filename).name != filename or filename == '..':
        raise ContextError('selector results_filename must be a filename')
    locations = {_path(export.get('results_dir', local.parent), parent) / filename}
    if key == 'extra_trees':
        # Mirror the partition and canonical ancestors in extra_trees_resolution._locations.
        locations.add(local)
        for ancestor in parent.parents:
            if ancestor.name == 'Datasets' or ancestor == ancestor.parent:
                break
            if 'Datasets' not in parent.parts and ancestor != parent.parent:
                break
            locations.add(ancestor / 'Feature_Analysis' / relative)
    return locations


def _selector_sources(
    name: str, config: dict, roots: list[Path], manifest: dict[str, str], options: dict, cwd: Path
) -> tuple[dict[str, str | None], list[dict]]:
    """Bind native selector lookup candidates, including currently absent files.

    Stacking searches ancestors and the dataset tree. Recording only the selected
    file misses a newly appearing candidate with higher native lookup precedence.
    The search inventory contains CSV metadata, never deserialized estimators.
    """
    if name == 'wgangp':
        mode = _value(options, '--mode') or config.get('wgangp', {}).get('mode', 'both')
        policy = config.get('generation', {}).get('selection_validation')
        if mode != 'train' and policy is not None:
            keys = ('real_training', 'real_validation')
            if not isinstance(policy, dict) or any(not policy.get(key) for key in keys):
                raise ContextError('candidate selection requires immutable training and validation sources')
            references = {_path(policy[key], cwd) for key in keys}
            return {str(path): _sha256(path) if path.exists() else None for path in references}, []
    if name not in {'stacking', 'hyperparameters_optimization'}:
        return {}, []
    relative = {
        'ga': 'Genetic_Algorithm/Genetic_Algorithm_Results.csv',
        'rfe': 'RFE/RFE_Run_Results.csv',
        'pca': 'PCA/PCA_Results.csv',
        'extra_trees': (
            'Extra_Trees/'
            + config.get('extra_trees', {}).get('export', {}).get('results_filename', 'Extra_Trees_Results.csv')
        ),
    }
    if name == 'stacking':
        flags = config.get('stacking', {}).get('feature_sets_config', {})
        enabled = {key for key in relative if flags.get('use_' + key, True)}
    else:
        enabled = set(config.get(name, {}).get('feature_sets', ['full']))
    if _value(options, '--feature-sets') is not None:
        enabled = {item.strip().lower() for item in str(_value(options, '--feature-sets')).split(',')}
    parents = {root if root.is_dir() else root.parent for root in roots}
    sources: dict[Path, set[Path]] = {}
    for value in manifest:
        if '#symlink-target' not in value:
            source = Path(value)
            parents.add(source.parent)
            sources.setdefault(source.parent, set()).add(source)
    selectors: set[Path] = set()
    rankings: list[dict] = []
    tuning_tables: set[Path] = set()
    candidates: set[Path] = set()
    if name == 'stacking':
        candidates.update(_selected_stacking_inputs(config, options, manifest, parents, relative, cwd))
    relative = {key: value for key, value in relative.items() if key in enabled}
    search_roots: set[Path] = set()
    hpo_paths = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
    for parent in parents:
        for key, value in relative.items():
            if name == 'hyperparameters_optimization':
                selectors.add(_path(hpo_paths.get(key, parent / 'Feature_Analysis' / value), cwd))
            else:
                selectors.update(ancestor / 'Feature_Analysis' / value for ancestor in [parent, *parent.parents])
                locations = _selector_locations(parent, key, value, config)
                if key == 'extra_trees':
                    # Combined runs look under the partition name. A member ranking
                    # may also be selected, even when the CLI named just one file.
                    selectors.update(locations)
                    selectors.update(training_directory(path.parent, parent) / path.name for path in locations)
                    rankings.append(
                        {'path': str(parent), 'kind': 'ranking-search', 'locations': sorted(map(str, locations))}
                    )
                for source in sources.get(parent, set()):
                    selectors.update(training_directory(path.parent, source) / path.name for path in locations)
                if 'Datasets' in parent.parts:
                    index = parent.parts.index('Datasets')
                    if index + 1 < len(parent.parts):
                        search_roots.add(Path(*parent.parts[: index + 2]))
        if name == 'stacking':
            stack = config.get('stacking', {})
            export = config.get('hyperparameters_optimization', {}).get('export', {})
            filename = stack.get('hyperparameters_filename', 'Hyperparameter_Optimization_Results.csv')
            selected = stack.get('hpo_results_path') or str(
                Path(export.get('results_dir', 'Hyperparameter_Optimization'))
                / export.get('results_filename', 'Hyperparameter_Optimization_Results.csv')
            )
            current = _path(selected, parent)
            historical = parent / 'Classifiers_Hyperparameters' / filename
            candidates.update({current, historical})
            if _enabled(
                options,
                '--enable-hyperparameters',
                '--disable-hyperparameters',
                stack.get('methods', {}).get('hyperparameter_optimization', True),
            ):
                tuning_tables.add(current)
                if not stack.get('hpo_results_path'):
                    tuning_tables.add(historical)
    candidates.update(selectors)
    candidates.update(receipt(path) for path in selectors)
    providers = {str(path): _sha256(path) if path.exists() else None for path in candidates}
    suffixes = set(relative.values()) | {str(receipt(path)) for path in relative.values()}
    specifications = [
        {
            'path': str(root),
            'kind': 'selector-search',
            'suffixes': sorted(suffixes),
            'ignore_dirs': ['.git', '__pycache__'],
            'ignore_files': [],
        }
        for root in search_roots
    ]
    for table in sorted(tuning_tables):
        if table.is_file():
            specifications.append({'path': str(table), 'kind': 'hpo-receipts'})
    return providers, specifications + rankings


def _input_manifest(
    specifications: list[dict], claims: list[str], known: dict[str, str] | None = None
) -> dict[str, str]:
    output_paths = [Path(value) for value in claims]
    result = dict(known or {})
    for specification in specifications:
        root = Path(specification['path'])
        if specification['kind'] == 'descriptor-absent':
            try:
                root.lstat()
            except FileNotFoundError:
                continue
            raise ContextError(f'previously absent descriptor input appeared: {root}')
        if not root.exists():
            raise ContextNotReady(f'enrolled input is unavailable: {root}')
        if specification['kind'] == 'descriptor-input':
            candidates = [Path(name) for name in iter_csv_files(root, specification)]
        elif specification['kind'] == 'file':
            candidates = [root]
        elif specification['kind'] == 'hpo-receipts':
            # Missing legacy evidence is admissible. Changes in evidence alter the
            # import decision even when the tuning table itself has not changed.
            receipts = root.with_name(root.name + '.selection')
            if receipts.is_symlink() or (receipts.exists() and not receipts.is_dir()):
                raise ContextError('unsafe HPO selection receipt directory')
            candidates = []
            if receipts.is_dir():
                for path in receipts.iterdir():
                    if re.fullmatch(r'[0-9a-f]{64}\.json', path.name):
                        if path.is_symlink() or not path.is_file():
                            raise ContextError('unsafe HPO selection receipt')
                        candidates.append(path)
        elif specification['kind'] == 'ranking-search':
            # Rediscover sibling exports on replay, including files for inputs
            # that did not yet exist at enrollment. Never walk model archives.
            candidates = []
            for member in root.glob('*.csv'):
                if not member.is_file():
                    continue
                for location in map(Path, specification['locations']):
                    ranked = training_directory(location.parent, member) / location.name
                    for path in (ranked, receipt(ranked)):
                        if path.exists():
                            candidates.extend([path, member])
        else:
            candidates = []
            for directory, names, files in os.walk(root, followlinks=False):
                base = Path(directory)
                names[:] = [
                    name
                    for name in names
                    if name not in specification['ignore_dirs']
                    and not (base / name).is_symlink()
                    and not any((base / name).resolve().is_relative_to(path) for path in output_paths)
                ]
                for filename in files:
                    path = base / filename
                    matches = (
                        any(
                            path.as_posix().endswith('/Feature_Analysis/' + value)
                            for value in specification['suffixes']
                        )
                        if specification['kind'] == 'selector-search'
                        else path.suffix.lower() in specification['suffixes']
                    )
                    if matches and not any(value and value in filename for value in specification['ignore_files']):
                        candidates.append(path)
        for candidate in candidates:
            resolved = candidate.resolve()
            if any(resolved.is_relative_to(path) for path in output_paths):
                raise ContextError('an immutable input overlaps a mutable output claim')
            if str(resolved) not in result:
                result[str(resolved)] = _sha256(candidate)
            if candidate.is_symlink():
                result[str(candidate.absolute()) + '#symlink-target'] = str(resolved)
    if not result:
        raise ContextError('no immutable scientific input files were discovered')
    return result


def _gpu_inventory(environment: dict[str, str] | None = None) -> list[str]:
    executable = shutil.which('nvidia-smi', path=None if environment is None else environment.get('PATH', os.defpath))
    if executable is None:
        if Path('/dev/nvidiactl').exists():
            raise ContextNotReady('NVIDIA device exists but nvidia-smi cannot verify device UUIDs')
        return []
    try:
        result = subprocess.run(
            [executable, '--query-gpu=uuid', '--format=csv,noheader'],
            env=environment,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise ContextNotReady('cannot verify NVIDIA device UUIDs') from error
    values = result.stdout.splitlines()
    if any(not value.strip().startswith(('GPU-', 'MIG-')) for value in values):
        raise ContextError('unrecognized NVIDIA device UUID response')
    return [value.strip() for value in values]


def _gpu_runtime(interpreter: str, environment: dict[str, str]) -> dict:
    """Check the enrolled CUDA runtime in an isolated process, preserving RNG state."""
    code = """import importlib.util, json
result = {'torch_installed': importlib.util.find_spec('torch') is not None, 'cuda_available': False, 'device_count': 0}
if result['torch_installed']:
    import torch
    available = torch.cuda.is_available()
    result.update(cuda_available=available, device_count=torch.cuda.device_count(), cuda_version=torch.version.cuda,
                  cudnn_version=torch.backends.cudnn.version() if available else None,
                  devices=([torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
                           if available else []))
print(json.dumps(result))
"""
    try:
        result = subprocess.run(
            [interpreter, '-c', code], env=environment, capture_output=True, text=True, check=True, timeout=45
        )
        value = json.loads(result.stdout)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise ContextNotReady('enrolled interpreter cannot verify the CUDA runtime') from error
    if (
        not isinstance(value, dict)
        or type(value.get('cuda_available')) is not bool
        or type(value.get('device_count')) is not int
    ):
        raise ContextError('malformed CUDA runtime capability response')
    return value


def capture_context(
    repo: Path, script_path: Path, script_name: str, config_path: Path, config: dict, argv: list[str], cwd: Path
) -> dict:
    """Capture exact argv and immutable evidence without copying configuration secrets.

    Unsafe scientific modes return a durable unsafe_reason for truthful enrollment
    diagnostics. Missing resources and malformed invocations raise ContextError.
    Only the caller decides whether an unsafe original launch may proceed.
    """
    repo, cwd = repo.resolve(), cwd.resolve()
    script = script_path.resolve()
    expected_entry = 'extratrees.py' if script_name == 'extra_trees' else f'{script_name}.py'
    if script_name not in SCRIPT_NAMES or script.parent != repo or script.name != expected_entry:
        raise ContextError('unsupported or foreign experiment entry point')
    if not cwd.is_dir():
        raise ContextNotReady('original working directory is unavailable')
    arguments = _arguments(argv, script, cwd)
    options = _options(arguments)
    unsafe_reason = None
    unsafe_flags = UNSAFE_FLAGS
    if script_name == 'wgangp':
        unsafe_flags = unsafe_flags - {
            '--from-scratch',
            '--force-regenerate-samples',
            '--force-new-samples',
            '--no-resume-unique-generation',
        }
    unsafe = sorted(unsafe_flags.intersection(options))
    if unsafe:
        unsafe_reason = 'automatic replay is unsafe for ' + ', '.join(unsafe)
    if any(re.search(r'(token|secret|password|credential|api-key)', option) for option in options):
        raise ContextError('sensitive CLI values cannot be persisted for automatic replay')
    section = config.get(script_name, {})
    if script_name == 'genetic_algorithm' and config.get('execution', {}).get('resume_progress', True) is not True:
        unsafe_reason = 'GA progress resumption is disabled'
    if script_name == 'wgangp':
        mode = _value(options, '--mode') or section.get('mode', 'both')
        generation = config.get('generation', {})
        if mode not in {'train', 'gen', 'both'}:
            unsafe_reason = 'configured WGAN mode is invalid'
        elif mode in {'train', 'both'} and ('--from-scratch' in options or section.get('from_scratch', False)):
            unsafe_reason = 'WGAN training from scratch does not preserve replayable progress'
        elif mode in {'gen', 'both'} and (
            _enabled(
                options,
                '--force-regenerate-samples',
                '--no-force-regenerate-samples',
                generation.get('force_regenerate_samples', generation.get('force_new_samples', False)),
            )
            or not _enabled(
                options,
                '--resume-unique-generation',
                '--no-resume-unique-generation',
                generation.get('resume_unique_generation', True),
            )
        ):
            unsafe_reason = 'WGAN generation settings do not preserve replayable progress'
    if script_name == 'stacking' and section.get('rerun_cached_experiments', 0):
        unsafe_reason = 'cached rerun allocation is not replayable automatically'
    if any(os.environ.get(key) for key in ('PYTHONHOME', 'PYTHONSTARTUP', 'PYTHONINSPECT')):
        unsafe_reason = 'unsupported inherited Python startup environment'
    environment = {key: os.environ[key] for key in sorted(_environment_keys(script_name)) if key in os.environ}
    if environment.get('DDOS_NOTIFICATIONS_DISABLED') != '1':
        environment.pop('DDOS_NOTIFICATIONS_DISABLED', None)
    environment.setdefault('HOME', str(Path.home()))
    environment.setdefault('PATH', os.defpath)
    if any(
        os.environ.get(key) for key in ('LD_PRELOAD', 'LD_LIBRARY_PATH', 'DYLD_INSERT_LIBRARIES', 'DYLD_LIBRARY_PATH')
    ):
        unsafe_reason = 'unfingerprinted inherited native-library environment'
    if 'PYTHONPATH' in environment:
        if any(_path(value or '.', cwd) not in {repo, cwd} for value in environment['PYTHONPATH'].split(os.pathsep)):
            unsafe_reason = 'PYTHONPATH contains code outside the enrolled checkout'
    interpreter = argv[0]
    if not Path(interpreter).is_file() or not os.access(interpreter, os.X_OK):
        raise ContextNotReady('original Python interpreter is unavailable or not executable')
    roots: list[Path] = []
    claims: list[Path] = []
    extras: list[Path] = []
    try:
        roots, claims, extras = _layout(script, script_name, config, options, cwd)
    except ContextError as error:
        unsafe_reason = str(error)
    specifications = []
    ignore_dirs = set(GENERATED_DIRS)
    ignore_files = []
    for source in (config.get('execution', {}), section, section.get('dataset_processing', {})):
        ignore_dirs.update(source.get('ignore_dirs', []))
        ignore_files.extend(source.get('ignore_files', []))
    if script_name == 'wgangp':
        ignore_files.append(section.get('results_suffix', '_data_augmented'))
    for index, root in enumerate(roots + extras):
        kind = 'directory' if root.is_dir() else 'file'
        if script_name == 'dataset_descriptor' and index < len(roots):
            # Match descriptor discovery only at admission. Never downgrade a missing
            # enrolled input during replay or make explicit checkpoints optional.
            try:
                root.lstat()
            except FileNotFoundError:
                kind = 'descriptor-absent'
            else:
                # Persist only the descriptor filters. Replay runs the same CSV
                # traversal even if its process starts in another directory.
                specifications.append({'path': str(root), 'kind': 'descriptor-input', **input_rules(config)})
                continue
        specifications.append(
            {
                'path': str(root),
                'kind': kind,
                'suffixes': sorted(DATA_SUFFIXES),
                'ignore_dirs': sorted(ignore_dirs),
                'ignore_files': ignore_files,
            }
        )
    output_claims = sorted({str(path.resolve()) for path in claims})
    input_manifest = _input_manifest(specifications, output_claims) if specifications else {}
    if script_name not in {'main', 'dataset_converter'}:
        # Recursive batch entry points publish relative to each source directory,
        # not only the initially configured dataset root.
        for filename in input_manifest:
            if '#symlink-target' in filename:
                continue
            if Path(filename) in extras:
                continue
            selected = dict(options)
            selected['--csv'] = filename
            _, discovered_claims, _ = _layout(script, script_name, config, selected, cwd)
            output_claims.extend(str(path.resolve()) for path in discovered_claims)
        output_claims = sorted(set(output_claims))
        if specifications:
            input_manifest = _input_manifest(specifications, output_claims)
    auxiliary_providers, auxiliary_specifications = _selector_sources(
        script_name, config, roots, input_manifest, options, cwd
    )
    claimed = set(map(Path, output_claims))
    for provider in auxiliary_providers:
        resolved = Path(provider).resolve()
        if resolved in claimed or claimed.intersection(resolved.parents):
            raise ContextError('an immutable selector or auxiliary input overlaps a mutable output claim')
    specifications.extend(auxiliary_specifications)
    if auxiliary_specifications:
        input_manifest = _input_manifest(auxiliary_specifications, output_claims, input_manifest)
    providers = {
        _path('.env', cwd),
        repo / '.env',
        _path(config_path, cwd),
        Path(interpreter).parent.parent / 'pyvenv.cfg',
    }
    provider_manifest = {str(path): _sha256(path) if path.exists() else None for path in providers}
    provider_manifest.update(auxiliary_providers)
    provider_manifest.update(_notification_provider_snapshot())
    if TELEGRAM_PROVIDER_ENV not in environment:
        from utils.service_setup import ROUTING_VARIABLES

        if (ROUTING_VARIABLES | {'DDOS_TELEGRAM_CONTROL_API_KEY'}).intersection(os.environ):
            # Replay strips transient credentials. Losing this selection could start a local poller.
            unsafe_reason = 'Telegram routing requires a private provider for boot replay'
    config_file = _path(config_path, cwd)
    untracked = _git(repo, 'ls-files', '--others', '--exclude-standard', '-z', '--', '*.py')
    if untracked:
        unsafe_reason = 'untracked Python source cannot be authenticated by the checkout inventory'
    guard_gpu = script_name not in CPU_ONLY_SCRIPTS and not (
        script_name == 'wgangp' and ('--force-cpu' in options or section.get('force_cpu', False))
    )
    return {
        'schema_version': SCHEMA_VERSION,
        'repo': str(repo),
        'git_revision': _git(repo, 'rev-parse', 'HEAD'),
        'script_name': script_name,
        'entry': str(script),
        'argv': list(argv),
        'cwd': str(cwd),
        'interpreter': interpreter,
        'interpreter_sha256': _sha256(Path(interpreter)),
        'dependencies': _interpreter_dependencies(interpreter, environment),
        'code_manifest': _code_manifest(repo),
        'config_file': str(config_file),
        'provider_manifest': provider_manifest,
        'data_roots': specifications,
        'input_manifest': input_manifest,
        'output_claims': output_claims,
        'environment': environment,
        'gpu_uuids': _gpu_inventory(environment) if guard_gpu else [],
        'gpu_runtime': _gpu_runtime(interpreter, environment) if guard_gpu else {'required': False},
        'unsafe_reason': unsafe_reason,
    }


def validate_context(context: dict, repo: Path) -> None:
    """Refuse altered scientific inputs before any native checkpoint is opened."""
    repo = repo.resolve()
    required = {
        'schema_version',
        'repo',
        'git_revision',
        'script_name',
        'entry',
        'argv',
        'cwd',
        'interpreter',
        'interpreter_sha256',
        'dependencies',
        'code_manifest',
        'config_file',
        'provider_manifest',
        'data_roots',
        'input_manifest',
        'output_claims',
        'environment',
        'gpu_uuids',
        'gpu_runtime',
        'unsafe_reason',
    }
    if not isinstance(context, dict) or set(context) != required or context.get('schema_version') != SCHEMA_VERSION:
        raise ContextError('unknown or malformed replay context schema')
    string_fields = (
        'repo',
        'git_revision',
        'script_name',
        'entry',
        'cwd',
        'interpreter',
        'interpreter_sha256',
        'config_file',
    )
    mapping_fields = (
        'dependencies',
        'code_manifest',
        'provider_manifest',
        'input_manifest',
        'environment',
        'gpu_runtime',
    )
    if any(
        not isinstance(context[field], str) or not context[field] or '\0' in context[field] for field in string_fields
    ):
        raise ContextError('malformed replay context strings')
    if any(not isinstance(context[field], dict) for field in mapping_fields):
        raise ContextError('malformed replay context manifests')
    if any(not isinstance(context[field], list) for field in ('argv', 'data_roots', 'output_claims', 'gpu_uuids')):
        raise ContextError('malformed replay context lists')
    for field in ('dependencies', 'code_manifest', 'input_manifest', 'environment'):
        if any(
            not isinstance(key, str) or not isinstance(value, str) or '\0' in value
            for key, value in context[field].items()
        ):
            raise ContextError('malformed replay context manifest values')
    if (
        not context['code_manifest']
        or not context['input_manifest']
        or not context['data_roots']
        or not context['output_claims']
    ):
        raise ContextError('replay context lacks immutable inputs or output ownership')
    for value in context['output_claims']:
        if not isinstance(value, str) or not Path(value).is_absolute() or str(Path(value).resolve()) != value:
            raise ContextError('output claim is not an unchanged canonical absolute path')
    for specification in context['data_roots']:
        if not isinstance(specification, dict) or not isinstance(specification.get('kind'), str):
            raise ContextError('malformed data discovery specification')
        kinds = {'file', 'directory', 'selector-search'}
        if context['script_name'] == 'stacking':
            kinds.update({'ranking-search', 'hpo-receipts'})
        if context['script_name'] == 'dataset_descriptor':
            kinds.update({'descriptor-absent', 'descriptor-input'})
        filters = (
            {'dirs', 'outputs', 'files', 'substrings', 'suffixes'}
            if specification['kind'] == 'descriptor-input'
            else {'suffixes', 'ignore_dirs', 'ignore_files'}
        )
        if specification['kind'] == 'ranking-search':
            filters = {'locations'}
        elif specification['kind'] == 'hpo-receipts':
            filters = set()
        if set(specification) != {'path', 'kind', *filters}:
            raise ContextError('malformed data discovery specification')
        if (
            specification['kind'] not in kinds
            or not isinstance(specification['path'], str)
            or not Path(specification['path']).is_absolute()
        ):
            raise ContextError('malformed data discovery path')
        for field in filters:
            if not isinstance(specification[field], list) or any(
                not isinstance(item, str) for item in specification[field]
            ):
                raise ContextError('malformed data discovery filter')
        if specification['kind'] == 'ranking-search' and (
            not specification['locations'] or not all(Path(item).is_absolute() for item in specification['locations'])
        ):
            raise ContextError('malformed ranking discovery locations')
    for value, expected in context['provider_manifest'].items():
        if (
            not isinstance(value, str)
            or not Path(value).is_absolute()
            or (expected is not None and not isinstance(expected, str))
        ):
            raise ContextError('malformed private provider manifest')
    if any(not isinstance(value, str) for value in context['gpu_uuids']):
        raise ContextError('malformed GPU inventory')
    if context['repo'] != str(repo) or context['script_name'] not in SCRIPT_NAMES:
        raise ContextError('replay context belongs to another checkout or unsupported script')
    if context['unsafe_reason'] is not None:
        raise ContextError(str(context['unsafe_reason']))
    script = Path(context['entry'])
    cwd = Path(context['cwd'])
    if script.parent != repo or not script.is_absolute() or not cwd.is_absolute():
        raise ContextError('replay paths are not canonical paths for this checkout')
    if not cwd.is_dir():
        raise ContextNotReady('original working directory is unavailable')
    expected_entry = 'extratrees.py' if context['script_name'] == 'extra_trees' else f"{context['script_name']}.py"
    if script.name != expected_entry:
        raise ContextError('entry point differs from the enrolled workload')
    _arguments(context['argv'], script, cwd, context['environment'])
    if context['argv'][0] != context['interpreter']:
        raise ContextError('interpreter differs from the enrolled argv')
    interpreter = Path(context['interpreter'])
    if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
        raise ContextNotReady('original Python interpreter is unavailable or not executable')
    if _sha256(interpreter) != context['interpreter_sha256']:
        raise ContextError('enrolled Python interpreter changed')
    if _git(repo, 'rev-parse', 'HEAD') != context['git_revision'] or _code_manifest(repo) != context['code_manifest']:
        raise ContextError('enrolled source code or dependency specifications changed')
    replay_environment(context)  # Authenticate private routing before any recovered child or notice can use it.
    for value, expected in context['provider_manifest'].items():
        path = Path(value)
        actual = _sha256(path) if path.exists() else None
        if actual != expected:
            raise ContextError('configuration or private environment provider changed')
    environment = context['environment']
    if not isinstance(environment, dict) or set(environment).difference(_environment_keys(context['script_name'])):
        raise ContextError('replay environment contains unsupported keys')
    if _interpreter_dependencies(str(interpreter), environment) != context['dependencies']:
        raise ContextError('enrolled Python dependency versions changed')
    if _input_manifest(context['data_roots'], context['output_claims']) != context['input_manifest']:
        raise ContextError('enrolled scientific input bytes or discovered input files changed')
    if context['gpu_runtime'] == {'required': False}:
        if context['gpu_uuids'] or context['script_name'] not in CPU_ONLY_SCRIPTS | {'wgangp'}:
            raise ContextError('invalid CPU-only device capability record')
        return
    runtime = _gpu_runtime(str(interpreter), environment)
    if runtime != context['gpu_runtime']:
        if context['gpu_runtime'].get('cuda_available') and not runtime.get('cuda_available'):
            raise ContextNotReady('enrolled CUDA runtime is not ready; CPU fallback is forbidden')
        raise ContextError('enrolled CUDA runtime or visible device selection changed')
    gpu_uuids = _gpu_inventory(environment)
    if gpu_uuids != context['gpu_uuids']:
        if context['gpu_uuids'] and not gpu_uuids:
            raise ContextNotReady('enrolled NVIDIA devices are not ready')
        raise ContextError('NVIDIA device UUIDs or ordering changed; device substitution is forbidden')
