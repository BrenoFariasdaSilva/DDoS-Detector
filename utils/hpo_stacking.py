"""Exact HPO-to-stacking contract. No application globals or model loading."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from utils.hpo_features import ARTIFACTS, PROTOCOL, digest, file_digest, indices_digest
from utils.hpo_search import restore_parameters, software_identity

SCOPED = '__hpo_by_feature__'
MODE = {'full': 'Full Features', 'ga': 'GA Features', 'rfe': 'RFE Features',
        'pca': 'PCA Components', 'extra_trees': 'Extra Trees Features', 'explicit': 'Explicit Features'}


def result_path(file, config):
    stack = config.get('stacking', {})
    export = config.get('hyperparameters_optimization', {}).get('export', {})
    return Path(file).parent / (stack.get('hpo_results_path') or str(Path(export.get('results_dir', 'Hyperparameter_Optimization')) / export.get('results_filename', 'Hyperparameter_Optimization_Results.csv')))


def read_rows(file, config):
    path = result_path(file, config)
    if not path.is_file():
        return []
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if 'experiment_id' not in frame or 'experiment_identity' not in frame:
        return []  # Legacy has no exact identity; never treat it as v1.
    return [row for row in frame.to_dict('records') if row.get('experiment_id') and row.get('base_csv') == Path(file).name]


def selector_paths(file, config):
    paths = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
    return {strategy: Path(paths.get(strategy, Path(file).parent / 'Feature_Analysis' / relative))
            for strategy, relative in ARTIFACTS.items()}


def audited_pca_count(file, frame, feature_names, rows, config, models):
    counts = set()
    for row in rows:
        identity = json.loads(row['experiment_identity'])
        rep = identity.get('representation', {})
        if rep.get('strategy') != 'pca':
            continue
        selected, _, _, _ = select_scoped_rows(file, frame, feature_names,
            {'PCA Components': rep['outputs']}, [row], config, models)
        if selected:
            counts.add(rep['components'])
    if len(counts) > 1:
        raise ValueError('Ambiguous HPO PCA component specifications; select experiment IDs')
    return next(iter(counts), None)


def active_context(file, config, rows):
    """Isolate new optimized runs from legacy cache families; do not alter default-only runs."""
    if not rows:
        return None
    selected = config.get('stacking', {}).get('hpo_experiment_ids', [])
    if not isinstance(selected, list) or any(not isinstance(v, str) for v in selected):
        raise ValueError('stacking.hpo_experiment_ids must be a list of experiment IDs')
    rows = [r for r in rows if not selected or r['experiment_id'] in selected]
    if not rows:
        return None
    # Include row contents, not just names: changing best params or timing cannot reuse an old cache.
    return digest({'source': file_digest(file), 'rows': sorted(rows, key=lambda r: r['experiment_id']),
                   'feature_config': config.get('stacking', {}).get('feature_sets_config', {}),
                   'models': config.get('models', {}), 'protocol': PROTOCOL,
                   'selector_files': {strategy: [file_digest(p) if p.is_file() else None for p in (path, path.with_suffix(path.suffix + '.hpo-provenance.json'))]
                       for strategy, path in selector_paths(file, config).items()}})


def select_scoped_rows(file, frame, feature_names, features_by_mode, rows, config, models):
    """Validate a row against the actual cleaned data, split, feature artifact and classifier."""
    if not rows:
        return {}, {}, {}, {}
    seed = config.get('evaluation', {}).get('random_state', 42)
    if seed != 42:
        print('HPO optimized branch skipped: stacking split differs from HPO outer split (seed 42)')
        return {}, {}, {}, {}
    if config.get('stacking', {}).get('combined_files_evaluation', True):
        raise ValueError('Per-file HPO results are not combined-scope experiments')
    source = file_digest(file)
    target = str(frame.columns[-1])
    labels = frame.iloc[:, -1].to_numpy()
    train, test = train_test_split(np.arange(len(frame)), test_size=.2, random_state=42, stratify=labels)
    le = LabelEncoder().fit(labels[train])
    row_ids = frame.index.to_numpy()
    expected = {'scope': 'separate_files', 'source_sha256': source, 'target': target,
                'classes': le.classes_.tolist(), 'clean_rows_sha256': indices_digest(row_ids),
                'train_rows_sha256': indices_digest(row_ids[train]), 'test_rows_sha256': indices_digest(row_ids[test]),
                'protocol': PROTOCOL, 'seed': 42, 'test_size': .2, 'fold_count': 10}
    parts = Path(file).parts
    expected['logical_source'] = '/'.join(parts[parts.index('Datasets')+1:]) if 'Datasets' in parts else '/'.join(parts[-2:])
    allowed = config.get('stacking', {}).get('hpo_experiment_ids', [])
    scoped_models, scoped_params, timing, ids = {}, {}, {}, {}
    for row in rows:
        exp = row['experiment_id']
        if allowed and exp not in allowed:
            continue
        identity = json.loads(row['experiment_identity'])
        if digest(identity) != exp or identity.get('version') != 1 or identity.get('protocol') != PROTOCOL:
            raise ValueError(f'Invalid HPO experiment identity: {exp}')
        data = identity['dataset']
        if any(data.get(k) != v for k,v in expected.items()):
            print(f'HPO row skipped: incompatible dataset/split {exp}')
            continue
        rep = identity['representation']
        strategy = rep['strategy']
        mode = MODE.get(strategy)
        name = identity['classifier']
        if (row.get('source_sha256') != source or row.get('dataset_scope') != 'separate_files' or
            row.get('feature_set_identity') != digest({'dataset': data, 'representation': rep}) or
            row.get('cv_protocol') != PROTOCOL):
            raise ValueError(f'HPO row scope/representation metadata conflicts with identity: {exp}')
        if row.get('strategy') != strategy or row.get('model') != name or row.get('requested_strategy') != strategy:
            raise ValueError(f'HPO row metadata conflicts with identity: {exp}')
        if mode not in features_by_mode or name not in models:
            continue
        if list(features_by_mode[mode]) != rep['outputs'] or json.loads(row['ordered_features']) != rep['outputs'] or json.loads(row['input_features']) != rep['inputs']:
            print(f'HPO row skipped: ordered representation mismatch {mode}/{name} {exp}')
            continue
        if strategy != 'pca' and rep['inputs'] != rep['outputs']:
            raise ValueError(f'Unexpected non-PCA projection: {exp}')
        if strategy in {'full', 'pca'} and list(feature_names) != rep['inputs']:
            print(f'HPO row skipped: full input schema mismatch {mode}/{name} {exp}')
            continue
        if strategy in ARTIFACTS:
            paths = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
            path = Path(paths.get(strategy, Path(file).parent / 'Feature_Analysis' / ARTIFACTS[strategy]))
            proof = rep.get('provenance') or {}
            sidecar = path.with_suffix(path.suffix + '.hpo-provenance.json')
            if (not path.is_file() or not sidecar.is_file() or file_digest(path) != proof.get('artifact_sha256') or
                json.loads(sidecar.read_text()) != proof or proof.get('held_out_test_used') is not False or
                proof.get('dataset_sha256') != source or proof.get('train_rows_sha256') != expected['train_rows_sha256']):
                print(f'HPO row skipped: selector provenance changed or missing {mode}/{name} {exp}')
                continue
        if identity['software'] != software_identity(models[name]):
            print(f'HPO row skipped: estimator or dependency mismatch {mode}/{name} {exp}')
            continue
        params = json.loads(row['best_params'])
        if params not in identity['ordered_grid'] or int(row['n_trials']) != len(identity['ordered_grid']):
            raise ValueError(f'HPO row does not describe a completed grid: {exp}')
        if identity['linear_svc_substitution'] and params.get('kernel') == 'linear':
            print(f'HPO row skipped: LinearSVC substitution cannot be applied to stacking SVC {exp}')
            continue
        if name in scoped_models.get(mode, {}):
            raise ValueError(f'Ambiguous exact HPO experiments for {mode}/{name}; configure stacking.hpo_experiment_ids')
        effective = restore_parameters(identity['estimator_params'])
        effective.update(params)
        if name == 'Logistic Regression' and effective.get('penalty') != 'elasticnet':
            effective.pop('l1_ratio', None)
        model = clone(models[name])
        # Preserve stacking's operational job limit, not its differing scientific defaults.
        model.set_params(**effective)
        scoped_models.setdefault(mode, {})[name] = model
        scoped_params.setdefault(mode, {})[name] = effective
        timing.setdefault(mode, {})[name] = float(row['elapsed_time_s'])
        ids.setdefault(mode, {})[name] = exp
    return scoped_models, scoped_params, timing, ids


def for_feature(mapping, feature):
    return mapping[SCOPED].get(feature, {}) if SCOPED in mapping else mapping
