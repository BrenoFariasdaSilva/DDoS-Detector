"""Validated HPO-to-stacking selection and explicit parameter transfer."""

from utils.stacking.run_artifacts import read_artifact
from typing import Any

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from utils.hpo_features import ARTIFACTS, PROTOCOL, EXCLUDED, column_key, digest, file_digest, indices_digest
from utils.hpo_search import restore_parameters, software_identity
from utils.hpo_protocol import check_legacy, membership, verify_import

SCOPED = '__hpo_by_feature__'
DEFAULT_POLICY = 'exact_or_single'
SCOPED_POLICIES = {'exact', DEFAULT_POLICY}
POLICIES = SCOPED_POLICIES | {'legacy_single'}
TRANSFER_VERSION = 'hpo-parameter-transfer-v1'
LEGACY_METHODS = {
    'all features': 'full',
    'full features': 'full',
    'full': 'full',
    'genetic algorithm': 'ga',
    'ga features': 'ga',
    'ga': 'ga',
    'pca components': 'pca',
    'pca': 'pca',
    'principal component analysis': 'pca',
    'rfe features': 'rfe',
    'rfe': 'rfe',
    'recursive feature elimination': 'rfe',
    'extra trees features': 'extra_trees',
    'extra trees': 'extra_trees',
    'extra_trees': 'extra_trees',
    'explicit features': 'explicit',
    'explicit': 'explicit',
}
MODE = {
    'full': 'Full Features',
    'ga': 'GA Features',
    'rfe': 'RFE Features',
    'pca': 'PCA Components',
    'extra_trees': 'Extra Trees Features',
    'explicit': 'Explicit Features',
}


def result_path(file, config):
    stack = config.get('stacking', {})
    export = config.get('hyperparameters_optimization', {}).get('export', {})
    return Path(file).parent / (
        stack.get('hpo_results_path')
        or str(
            Path(export.get('results_dir', 'Hyperparameter_Optimization'))
            / export.get('results_filename', 'Hyperparameter_Optimization_Results.csv')
        )
    )


def read_rows(file, config):
    path = result_path(file, config)
    if not path.is_file():
        return []
    frame = read_artifact(pd.read_csv, path, dtype=str, keep_default_na=False)
    if 'experiment_id' not in frame or 'experiment_identity' not in frame:
        return []  # Legacy has no exact identity; never treat it as v1.
    return [
        row for row in frame.to_dict('records') if row.get('experiment_id') and row.get('base_csv') == Path(file).name
    ]


def legacy_result_path(file, config):
    """Explicit override wins; otherwise prefer the original legacy directory."""
    stack = config.get('stacking', {})
    if stack.get('hpo_results_path'):
        return result_path(file, config)
    legacy = (
        Path(file).parent
        / 'Classifiers_Hyperparameters'
        / stack.get('hyperparameters_filename', 'Hyperparameter_Optimization_Results.csv')
    )
    return legacy if legacy.is_file() else result_path(file, config)


def read_legacy_rows(file, config, match_dataset):
    """Single historical method only, never modern rows or combined-scope results."""
    path = legacy_result_path(file, config)
    if config.get('stacking', {}).get('combined_files_evaluation', True) or not path.is_file():
        return path, [], None
    frame = read_artifact(pd.read_csv, path, dtype=str, keep_default_na=False)
    frame.columns = frame.columns.str.strip()
    if not {'base_csv', 'dataset_path', 'model', 'feature_selection_method'}.issubset(frame.columns):
        return path, [], None
    frame = frame[frame['base_csv'] == Path(file).name]
    for field in ('experiment_id', 'experiment_identity'):
        if field in frame:
            frame = frame[frame[field].str.strip() == '']
    if 'dataset_scope' in frame:
        frame = frame[frame['dataset_scope'].str.strip().isin(('', 'separate_files'))]
    frame = match_dataset(frame, file, config)
    if frame.empty:
        return path, [], None
    strategies = {LEGACY_METHODS.get(str(value).strip().lower()) for value in frame['feature_selection_method']}
    if len(strategies) != 1 or None in strategies:
        raise ValueError(
            'Legacy HPO requires one recognized source feature method per dataset; configure a verified source CSV'
        )
    keys = frame['model'].map(lambda value: ''.join(c for c in value.lower() if c.isalnum()))
    if (keys == '').any() or keys.duplicated().any():
        raise ValueError('Ambiguous legacy HPO results; refusing model-only overwrite')
    strategy = next(iter(strategies))
    assert strategy is not None
    rows = frame.to_dict('records')
    for row in rows:
        check_legacy(row, config, file)
    return path, rows, MODE[strategy]


def legacy_context(file, config, sources):
    """Never reuse legacy optimized caches created before cross-feature transfer."""
    return digest(
        {
            'version': 'legacy-single-transfer-v1',
            'source': file_digest(file),
            'sources': sources,
            'feature_config': config.get('stacking', {}).get('feature_sets_config', {}),
            'models': config.get('models', {}),
            'evaluation': config.get('evaluation', {}),
            'selectors': {
                strategy: file_digest(path) if path.is_file() else None
                for strategy, path in selector_paths(file, config).items()
            },
        }
    )


def transferable_parameters(params, width):
    """Reject known feature-position-specific settings and invalid feature widths."""
    constraints = (
        'monotonic_cst',
        'monotone_constraints',
        'interaction_cst',
        'interaction_constraints',
        'feature_weights',
    )

    def absent(value):
        return value is None or (isinstance(value, (str, tuple, list, dict)) and len(value) == 0)

    if any(not absent(params.get(key)) for key in constraints):
        return False
    max_features = params.get('max_features')
    return not (isinstance(max_features, (int, np.integer)) and max_features > width)


def scope_legacy_models(features_by_mode, models, params, sources):
    scoped_models: dict[Any, Any]
    scoped_params: dict[Any, Any]
    timing: dict[Any, Any]
    scoped_sources: dict[Any, Any]
    scoped_models, scoped_params, timing, scoped_sources = {}, {}, {}, {}
    for target, names in features_by_mode.items():
        if not names:
            continue
        for name, model in models.items():
            source = sources.get(name)
            if source is None:
                continue  # Never publish a legacy optimized row without its source.
            # Legacy ordered columns are unverified even when the method name agrees.
            if not transferable_parameters(model.get_params(deep=False), len(names)):
                print(f'Legacy HPO transfer skipped: feature-specific parameters {target}/{name}')
                continue
            selection = 'legacy_same_method' if source['source_feature_set'] == target else 'legacy_fallback'
            scoped_models.setdefault(target, {})[name] = clone(model)
            scoped_params.setdefault(target, {})[name] = params[name].copy()
            timing.setdefault(target, {})[name] = source.get('elapsed_time_s')
            scoped_sources.setdefault(target, {})[name] = dict(source, selection=selection)
            print(f'Legacy HPO {selection}: {target}/{name} <- {source["source_feature_set"]}; provenance unverified')
    return scoped_models, scoped_params, timing, scoped_sources


def selector_paths(file, config):
    paths = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
    return {
        strategy: Path(paths.get(strategy, Path(file).parent / 'Feature_Analysis' / relative))
        for strategy, relative in ARTIFACTS.items()
    }


def audited_pca_count(file, frame, feature_names, rows, config, models):
    counts = set()
    for row in rows:
        identity = json.loads(row['experiment_identity'])
        rep = identity.get('representation', {})
        if rep.get('strategy') != 'pca':
            continue
        selected, _, _, _ = select_scoped_rows(
            file, frame, feature_names, {'PCA Components': rep['outputs']}, [row], config, models, allow_transfer=False
        )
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
    return digest(
        {
            'source': file_digest(file),
            'rows': sorted(rows, key=lambda r: r['experiment_id']),
            'feature_config': config.get('stacking', {}).get('feature_sets_config', {}),
            'models': config.get('models', {}),
            'protocol': PROTOCOL,
            'transfer_policy': TRANSFER_VERSION,
            'selection_policy': config.get('stacking', {}).get('hpo_artifact_policy', DEFAULT_POLICY),
            'feature_selection': config.get('stacking', {}).get('methods', {}).get('feature_selection', True),
            'selector_files': {
                strategy: [
                    file_digest(p) if p.is_file() else None
                    for p in (path, path.with_suffix(path.suffix + '.hpo-provenance.json'))
                ]
                for strategy, path in selector_paths(file, config).items()
            },
        }
    )


def select_scoped_rows(
    file, frame, feature_names, features_by_mode, rows, config, models, *, allow_transfer=None, results_path=None
):
    """Resolve exact matches first; transfer only a sole validated experiment per classifier.

    Source validation is independent of the scheduled feature modes. A disabled
    feature mode can be the source of parameters, never of training data.
    """
    policy = config.get('stacking', {}).get('hpo_artifact_policy', DEFAULT_POLICY)
    if policy not in SCOPED_POLICIES:
        raise ValueError(f'Unsupported scoped HPO policy: {policy}')
    if allow_transfer is None:
        allow_transfer = policy == DEFAULT_POLICY
    if not rows:
        return {}, {}, {}, {}
    seed = config.get('evaluation', {}).get('random_state', 42)
    if seed != 42 or config.get('evaluation', {}).get('test_size', 0.2) != 0.2:
        print('HPO optimized branch skipped: stacking split differs from HPO outer split (seed 42, test size 0.2)')
        return {}, {}, {}, {}
    if config.get('stacking', {}).get('combined_files_evaluation', True):
        raise ValueError('Per-file HPO results are not combined-scope experiments')
    source = file_digest(file)
    target = str(frame.columns[-1])
    labels = frame.iloc[:, -1].to_numpy()
    train, test = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=42, stratify=labels)
    le = LabelEncoder().fit(labels[train])
    row_ids = frame.index.to_numpy()
    expected = {
        'scope': 'separate_files',
        'source_sha256': source,
        'target': target,
        'classes': le.classes_.tolist(),
        'clean_rows_sha256': indices_digest(row_ids),
        'train_rows_sha256': indices_digest(row_ids[train]),
        'test_rows_sha256': indices_digest(row_ids[test]),
        'protocol': PROTOCOL,
        'seed': 42,
        'test_size': 0.2,
        'fold_count': 10,
    }
    parts = Path(file).parts
    expected['logical_source'] = (
        '/'.join(parts[parts.index('Datasets') + 1 :]) if 'Datasets' in parts else '/'.join(parts[-2:])
    )
    allowed = config.get('stacking', {}).get('hpo_experiment_ids', [])
    scoped_models: dict[Any, Any]
    scoped_params: dict[Any, Any]
    timing: dict[Any, Any]
    ids: dict[Any, Any]
    scoped_models, scoped_params, timing, ids = {}, {}, {}, {}
    candidates: dict[Any, Any] = {}
    # Stacking can retain metadata or columns constant on the outer train.
    # Derive the HPO predictor schema from the same cleaned population without
    # copying the entire training matrix; verify it once for every source row.
    predictors = [c for c in feature_names if column_key(c) not in EXCLUDED and not column_key(c).startswith('unnamed')]
    # Most runs have no outer-train-only constant columns. Only compute the
    # per-column training variance when the claimed predictor schema differs.
    verified_predictors = None
    splits = {}
    for row in rows:
        exp = row['experiment_id']
        if allowed and exp not in allowed:
            continue
        identity = json.loads(row['experiment_identity'])
        if digest(identity) != exp or identity.get('version') != 1 or identity.get('protocol') != PROTOCOL:
            raise ValueError(f'Invalid HPO experiment identity: {exp}')
        data = identity['dataset']
        if any(data.get(k) != v for k, v in expected.items()):
            print(f'HPO row skipped: incompatible dataset/split {exp}')
            continue
        rep = identity['representation']
        strategy = rep['strategy']
        mode = MODE.get(strategy)
        name = identity['classifier']
        expected_protocol = PROTOCOL
        if name == 'LSTM':
            from classifiers.lstm_hpo import metadata_from_frame, sequence_identity

            _, metadata_mode = metadata_from_frame(frame, str(file))
            expected_sequence = dict(sequence_identity(), metadata_mode=metadata_mode)
            if identity.get('sequence') != expected_sequence:
                print(f'HPO row skipped: incompatible LSTM sequence protocol {exp}')
                continue
            expected_protocol = expected_sequence['protocol']
        elif 'sequence' in identity:
            raise ValueError(f'Unexpected sequence identity for tabular HPO: {exp}')
        if (
            row.get('source_sha256') != source
            or row.get('dataset_scope') != 'separate_files'
            or row.get('feature_set_identity') != digest({'dataset': data, 'representation': rep})
            or row.get('cv_protocol') != expected_protocol
        ):
            raise ValueError(f'HPO row scope/representation metadata conflicts with identity: {exp}')
        if row.get('strategy') != strategy or row.get('model') != name or row.get('requested_strategy') != strategy:
            raise ValueError(f'HPO row metadata conflicts with identity: {exp}')
        if mode is None or name not in models:
            continue
        if not allow_transfer and mode not in features_by_mode:
            continue
        if data.get('predictors') != predictors:
            if verified_predictors is None:
                verified_predictors = [c for c in predictors if frame[c].iloc[train].var(ddof=0) > 0]
            if data.get('predictors') != verified_predictors:
                print(f'HPO row skipped: source predictor schema mismatch {mode}/{name} {exp}')
                continue
        inputs, outputs = rep['inputs'], rep['outputs']
        if (
            not inputs
            or len(set(inputs)) != len(inputs)
            or not set(inputs).issubset(data['predictors'])
            or not outputs
            or len(set(outputs)) != len(outputs)
            or json.loads(row['ordered_features']) != outputs
            or json.loads(row['input_features']) != inputs
        ):
            raise ValueError(f'Invalid HPO ordered representation metadata: {exp}')
        if strategy != 'pca' and (inputs != outputs or rep.get('components') is not None):
            raise ValueError(f'Unexpected non-PCA projection: {exp}')
        if strategy in {'full', 'pca'} and inputs != data['predictors']:
            raise ValueError(f'Invalid full input schema: {exp}')
        if strategy == 'pca':
            count = rep.get('components')
            if type(count) is not int or not 1 <= count <= len(inputs) or outputs != [f'PC{i+1}' for i in range(count)]:
                raise ValueError(f'Invalid HPO PCA projection: {exp}')
        if strategy in ARTIFACTS:
            paths = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
            path = Path(paths.get(strategy, Path(file).parent / 'Feature_Analysis' / ARTIFACTS[strategy]))
            proof = rep.get('provenance') or {}
            sidecar = path.with_suffix(path.suffix + '.hpo-provenance.json')
            if (
                not path.is_file()
                or not sidecar.is_file()
                or file_digest(path) != proof.get('artifact_sha256')
                or json.loads(sidecar.read_text()) != proof
                or proof.get('held_out_test_used') is not False
                or proof.get('dataset_sha256') != source
                or proof.get('train_rows_sha256') != expected['train_rows_sha256']
                or proof.get('strategy') != strategy
                or proof.get('scope') != expected['scope']
                or proof.get('logical_source') != expected['logical_source']
                or proof.get('classes') != expected['classes']
                or proof.get('predictors') != data['predictors']
                or proof.get('protocol') != PROTOCOL
                or (
                    proof.get('n_components') != rep['components']
                    if strategy == 'pca'
                    else proof.get('selected_features') != inputs
                )
            ):
                print(f'HPO row skipped: selector provenance changed or missing {mode}/{name} {exp}')
                continue
        if identity['software'] != software_identity(models[name]):
            print(f'HPO row skipped: estimator or dependency mismatch {mode}/{name} {exp}')
            continue
        split_key = digest(data)
        if split_key not in splits:
            splits[split_key] = membership(data, row_ids, le.transform(labels), train, test)
        folds, sampled = splits[split_key]
        if any(
            int(row[key]) != expected_size
            for key, expected_size in (
                ("n_samples_train", len(train)),
                ("n_samples_test", len(test)),
                ("n_samples_cv", sampled),
            )
        ):
            raise ValueError(f'HPO population counts differ from the tuning protocol: {exp}')
        verify_import(row, identity, folds, results_path or result_path(file, config), config)
        params = json.loads(row['best_params'])
        if params not in identity['ordered_grid'] or int(row['n_trials']) != len(identity['ordered_grid']):
            raise ValueError(f'HPO row does not describe a completed grid: {exp}')
        if identity['linear_svc_substitution'] and params.get('kernel') == 'linear':
            print(f'HPO row skipped: LinearSVC substitution cannot be applied to stacking SVC {exp}')
            continue
        effective = restore_parameters(identity['estimator_params'])
        effective.update(params)
        effective.pop('n_jobs', None)  # Preserve stacking's configured resource limit.
        if name == 'Logistic Regression' and effective.get('penalty') != 'elasticnet':
            effective.pop('l1_ratio', None)
        elapsed = float(row['elapsed_time_s'])
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f'Invalid HPO timing: {exp}')
        # Validate parameters against the actual estimator before admitting the source.
        clone(models[name]).set_params(**effective)
        candidates.setdefault(name, []).append((mode, outputs, inputs, effective, elapsed, exp))

    for target_mode, target_features in features_by_mode.items():
        if not target_features:
            continue
        for name in models:  # Preserve configured classifier ordering.
            available = candidates.get(name, [])
            exact = [
                c
                for c in available
                if c[0] == target_mode
                and c[1] == list(target_features)
                and (target_mode != 'PCA Components' or c[2] == list(feature_names))
            ]
            if len(exact) > 1:
                raise ValueError(
                    f'Ambiguous exact HPO experiments for {target_mode}/{name}; configure stacking.hpo_experiment_ids'
                )
            if exact:
                chosen = exact[0]
            elif allow_transfer and len(available) == 1 and available[0][0] != target_mode:
                chosen = available[0]
                if not transferable_parameters(chosen[3], len(target_features)):
                    print(f'HPO transfer skipped: feature-specific parameters {target_mode}/{name}')
                    continue
                print(
                    f'HPO parameter fallback: {target_mode}/{name} <- {chosen[0]} ({chosen[5]}); not tuned on target'
                    ' features'
                )
            else:
                if available:
                    print(
                        'HPO optimized combination skipped: no exact or unique transferable experiment for'
                        f' {target_mode}/{name}'
                    )
                continue
            _, _, _, effective, elapsed, exp = chosen
            scoped_models.setdefault(target_mode, {})[name] = clone(models[name]).set_params(**effective)
            scoped_params.setdefault(target_mode, {})[name] = effective.copy()
            timing.setdefault(target_mode, {})[name] = elapsed
            ids.setdefault(target_mode, {})[name] = exp
    return scoped_models, scoped_params, timing, ids


def parameter_sources(ids, rows):
    """Persist actual source provenance for each target/classifier, including transfers."""
    selected = {exp for per_model in ids.values() for exp in per_model.values()}
    representations = {
        row['experiment_id']: json.loads(row['experiment_identity'])['representation']
        for row in rows
        if row['experiment_id'] in selected
    }
    return {
        target: {
            name: {
                'experiment_id': exp,
                'source_feature_set': MODE[representations[exp]['strategy']],
                'source_ordered_features': representations[exp]['outputs'],
                'selection': 'exact' if MODE[representations[exp]['strategy']] == target else 'fallback',
            }
            for name, exp in per_model.items()
        }
        for target, per_model in ids.items()
    }


def for_feature(mapping, feature):
    return mapping[SCOPED].get(feature, {}) if SCOPED in mapping else mapping
