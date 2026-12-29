"""Deterministic same-dataset HPO selection for combined-files evaluation.

Historical rows carry incomplete scientific provenance. They are parameter
transfers, never evidence of optimization on the combined population. Modern
identities remain validated; contradictory metadata is never a fallback.
"""

from utils.stacking.run_artifacts import read_artifact, read_constituent
from utils.stacking import hpo_destination
from typing import Any

import ast
import json
import math
import os
from pathlib import Path

import pandas as pd
from sklearn.base import clone

from utils.hpo_features import ARTIFACTS, PROTOCOL, digest, file_digest, sanitize
from utils import dataset_preprocessing
import numpy as np
from utils.hpo_search import restore_parameters, software_identity
from utils.hpo_stacking import (
    DEFAULT_POLICY,
    POLICIES,
    LEGACY_METHODS,
    MODE,
    SCOPED,
    result_path,
    transferable_parameters,
)


def dataset_key(value):
    """Use complete components below Datasets to tolerate repository relocation."""
    path = Path(os.path.normpath(str(value).strip())).expanduser()
    if path.suffix.lower() in ('.csv', '.parquet', '.arff'):
        path = path.parent
    parts = path.parts
    if 'Datasets' in parts:
        return tuple(parts[parts.index('Datasets') + 1 :])
    return tuple(path.resolve().parts)


def artifact_paths(reference, config):
    """An explicit path is exclusive; otherwise inspect both supported locations."""
    reference = Path(reference)
    file = reference / 'metadata.csv' if reference.is_dir() else reference
    current = result_path(file, config)
    if config.get('stacking', {}).get('hpo_results_path'):
        return [current]
    historical = (
        file.parent
        / 'Classifiers_Hyperparameters'
        / config.get('stacking', {}).get('hyperparameters_filename', 'Hyperparameter_Optimization_Results.csv')
    )
    return sorted({current, historical}, key=str)


def _decode(value):
    try:
        return json.loads(value)
    except ValueError:
        return ast.literal_eval(value)


def _candidate(row, path, reference, config, models, source_frames, feature_map, deferred=None):
    """Validate source identity before admitting a parameter-transfer candidate."""
    name = row.get('model', '')

    def normalize(value):
        return ''.join(c for c in value.lower() if c.isalnum())

    names = [key for key in models if normalize(key) == normalize(name)]
    if len(names) != 1:
        return None
    name = names[0]
    allowed = config.get('stacking', {}).get('hpo_experiment_ids', [])
    if allowed and row.get('experiment_id') not in allowed:
        return None
    requested = dataset_key(reference)
    source_path = row.get('dataset_path', '')
    if not source_path or dataset_key(source_path) != requested:
        return None
    source_file = row.get('base_csv', '')
    scope = row.get('dataset_scope', '') or ('separate_files' if source_file else 'dataset')
    if scope in ('combined_files', 'dataset') and source_file:
        return None
    if scope not in ('separate_files', 'combined_files', 'dataset'):
        return None
    if scope == 'separate_files' and (not source_file or Path(source_file).name != source_file):
        return None
    # A second path or file identifier must agree with the primary dataset identity.
    secondary = row.get('dataset', '')
    if secondary:
        if Path(secondary).name == secondary and Path(secondary).suffix:
            if secondary != source_file:
                return None
        elif dataset_key(secondary) != requested:
            return None
    family = row.get('dataset_name', '').removesuffix('-Dataset')
    if not row.get('experiment_id') and family and family not in (requested[0], requested[-1], '/'.join(requested)):
        return None
    params = _decode(row.get('best_params', '{}'))
    if not isinstance(params, dict):
        return None
    strategy = LEGACY_METHODS.get(row.get('feature_selection_method', '').strip().lower())
    ordered = _decode(row['ordered_features']) if row.get('ordered_features') else None
    experiment = row.get('experiment_id') or None
    if bool(experiment) != bool(row.get('experiment_identity')):
        return None
    destination = 'unknown'
    if experiment:
        identity = json.loads(row['experiment_identity'])
        if digest(identity) != experiment or identity.get('version') != 1 or identity.get('protocol') != PROTOCOL:
            raise ValueError(f'Invalid HPO experiment identity: {experiment}')
        data = identity['dataset']
        requested_target = config.get('dataset', {}).get('target_column')
        if requested_target and data.get('target') not in (None, sanitize(requested_target)):
            return None
        rep = identity['representation']
        logical = data.get('logical_source', '')
        logical_path = Path('Datasets') / logical
        logical_matches = dataset_key(logical_path) == requested
        if 'Datasets' not in Path(reference).parts and scope == 'separate_files':
            root = Path(reference) if Path(reference).is_dir() else Path(reference).parent
            logical_matches = logical == '/'.join((root / source_file).parts[-2:])
        if not logical or not logical_matches or data.get('scope') != scope:
            return None
        if identity['classifier'] != row['model'] or identity['software'] != software_identity(models[name]):
            return None
        if data.get('protocol') != PROTOCOL or data.get('seed') != 42 or data.get('test_size') != 0.2:
            return None
        if params not in identity['ordered_grid'] or int(row['n_trials']) != len(identity['ordered_grid']):
            return None
        if row.get('feature_set_identity') != digest({'dataset': data, 'representation': rep}):
            return None
        if ordered != rep['outputs'] or json.loads(row['input_features']) != rep['inputs']:
            return None
        if row.get('strategy') != rep['strategy'] or row.get('requested_strategy') != rep['strategy']:
            return None
        inputs, outputs = rep['inputs'], rep['outputs']
        predictors = data.get('predictors', inputs)
        strategy = rep['strategy']
        if (
            not inputs
            or not outputs
            or len(set(inputs)) != len(inputs)
            or len(set(outputs)) != len(outputs)
            or not set(inputs).issubset(predictors)
        ):
            return None
        if strategy != 'pca' and (inputs != outputs or rep.get('components') is not None):
            return None
        if strategy in ('full', 'pca') and inputs != predictors:
            return None
        if strategy == 'pca':
            count = rep.get('components')
            if type(count) is not int or not 1 <= count <= len(inputs) or outputs != [f'PC{i+1}' for i in range(count)]:
                return None
        expected_protocol = PROTOCOL
        if name == 'LSTM':
            from classifiers.lstm_hpo import sequence_identity

            sequence = identity.get('sequence', {})
            if any(sequence.get(key) != value for key, value in sequence_identity().items()):
                return None
            if sequence.get('metadata_mode') not in ('reserved_columns', 'csv_row_order'):
                return None
            expected_protocol = sequence_identity()['protocol']
        elif 'sequence' in identity:
            return None
        if row.get('cv_protocol') != expected_protocol:
            return None
        if strategy in ARTIFACTS:
            root = Path(reference) if Path(reference).is_dir() else Path(reference).parent
            configured = config.get('hyperparameters_optimization', {}).get('artifact_paths', {})
            selector = Path(configured.get(strategy, root / 'Feature_Analysis' / ARTIFACTS[strategy]))
            sidecar = selector.with_suffix(selector.suffix + '.hpo-provenance.json')
            proof = rep.get('provenance') or {}
            if (
                not selector.is_file()
                or not sidecar.is_file()
                or file_digest(selector) != proof.get('artifact_sha256')
                or json.loads(read_artifact(Path.read_text, sidecar)) != proof
                or proof.get('held_out_test_used') is not False
            ):
                return None
            for field, expected in {
                'dataset_sha256': data.get('source_sha256'),
                'train_rows_sha256': data.get('train_rows_sha256'),
                'strategy': strategy,
                'scope': scope,
                'logical_source': logical,
                'classes': data.get('classes'),
                'predictors': predictors,
                'protocol': PROTOCOL,
            }.items():
                if proof.get(field) != expected:
                    return None
            if (
                proof.get('n_components') != rep['components']
                if strategy == 'pca'
                else proof.get('selected_features') != inputs
            ):
                return None
        if scope == 'separate_files':
            source = Path(reference)
            source = (source if source.is_dir() else source.parent) / source_file
            if deferred is not None:
                observed = config.get('stacking', {}).get('_cache_original_sources') or []
                known = {item['sha256'] for item in observed if item['name'] == source_file}
                claimed = data.get('source_sha256')
                if (
                    (
                        config.get('execution', {}).get('execution_mode') == 'separate_files'
                        or config.get('stacking', {}).get('hpo_artifact_policy', DEFAULT_POLICY) != 'exact'
                    )
                    and Path(logical).name == source_file
                    and source.is_file()
                    and claimed
                    and row.get('source_sha256') == claimed
                    and (not known or claimed in known)
                ):
                    deferred.add((name, strategy, rep.get('components')))
                return None
            if (
                Path(logical).name != source_file
                or not source.is_file()
                or file_digest(source) != data.get('source_sha256')
                or row.get('source_sha256') != data.get('source_sha256')
            ):
                return None
            # Reuse the production per-file validator, including independent split,
            # ordered predictors, selector and sequence evidence. No fit or prediction.
            from utils.hpo_stacking import select_scoped_rows

            if source not in source_frames:
                source_frames.clear()  # Retain at most one constituent matrix during validation.
                from utils.stacking.target_resolution import target_last

                frame = target_last(read_constituent(pd.read_csv, source), config)
                columns = [sanitize(column) for column in frame.columns]
                if len(columns) < 2 or len(set(columns)) != len(columns) or any(not column for column in columns):
                    return None
                frame.columns = columns
                source_frames[source] = dataset_preprocessing.drop_nonfinite_rows(frame, infinity=np.inf, nan=np.nan)
            frame = source_frames[source]
            source_config = {
                **config,
                'evaluation': {**config.get('evaluation', {}), 'random_state': 42, 'test_size': 0.2},
                'stacking': {**config.get('stacking', {}), 'combined_files_evaluation': False},
            }
            validated, _, _, _ = select_scoped_rows(
                source,
                frame,
                list(frame.iloc[:, :-1].select_dtypes(include=np.number)),
                {MODE[strategy]: outputs},
                [row],
                source_config,
                models,
                allow_transfer=False,
                results_path=path,
            )
            if name not in validated.get(MODE[strategy], {}):
                return None
            destination = hpo_destination.check_constituent(source, frame, data, config)
        else:
            # No combined HPO producer currently exists. Require explicit population
            # and scientific context evidence rather than interpreting a scope label as proof.

            if data.get('predictors') != feature_map.get('Full Features'):
                return None
            expected = _artifact_context(
                config,
                {'experiment_mode': 'original_only', 'feature_set': MODE.get(strategy), 'n_features': len(outputs)},
            )
            if strategy == 'pca':
                transformer = identity.get('transformer') or {}
                policy = expected['pca_policy']
                if (
                    transformer.get('pca_solver') != policy['svd_solver']
                    or transformer.get('pca_whiten') != policy['whiten']
                ):
                    return None
                if (
                    transformer.get('scaler') != 'StandardScaler'
                    or transformer.get('fit') != 'fold_train_then_outer_train'
                ):
                    return None
            if not expected.get('original') or data.get('scientific_context') != expected:
                return None
            if any(
                str(item.get('held_out_test_used', '')).strip().lower() not in ('', 'false', '0')
                for item in (data, identity, row)
            ):
                raise ValueError('Combined HPO may have used the final holdout')
            if data.get('test_rows_sha256') and data['test_rows_sha256'] in (
                data.get('train_rows_sha256'),
                data.get('sample_rows_sha256'),
            ):
                raise ValueError('Combined HPO holdout overlaps tuning')
            destination = hpo_destination.unknown(config, 'no verifiable combined HPO producer')
        if identity.get('linear_svc_substitution') and params.get('kernel') == 'linear':
            return None
        effective = restore_parameters(identity['estimator_params'])
        effective.update(params)
        params = effective
        strategy = rep['strategy']
    elif scope == 'combined_files':
        return None  # A label alone cannot prove combined-dataset optimization.
    elif config.get('stacking', {}).get('hpo_artifact_policy') == 'exact':
        return None  # An incomplete historical row cannot establish an exact scientific match.
    else:
        from utils.hpo_protocol import check_legacy

        root = Path(reference)
        legacy_source = (root if root.is_dir() else root.parent) / source_file if source_file else None
        if deferred is not None and row.get("source_sha256"):
            deferred.add((name, strategy, None))
            return None
        check_legacy(row, config, legacy_source)
    # Honor known split evidence in old exports; absence remains explicitly unverified.
    for field, expected in (('test_size', config.get('evaluation', {}).get('test_size', 0.2)),):
        if row.get(field) and float(row[field]) != expected:
            return None
    if strategy not in MODE or (ordered is not None and (not ordered or len(set(ordered)) != len(ordered))):
        return None
    elapsed = float(row['elapsed_time_s']) if row.get('elapsed_time_s') else None
    if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0):
        return None
    params.pop('n_jobs', None)  # Retain the execution resource policy.
    run = config.get('stacking', {}).get('experiment_run', 1)
    if 'random_state' in params and params['random_state'] is not None:
        params['random_state'] = int(params['random_state']) + int(run) - 1
    clone(models[name]).set_params(**params)
    provenance = {
        'source_artifact': str(path),
        'destination_holdout': destination,
        'source_row_sha256': digest(row),
        'source_dataset': '/'.join(requested),
        'source_file': source_file or None,
        'source_scope': scope,
        'source_feature_set': MODE[strategy],
        'source_ordered_features': ordered,
        'source_input_features': rep['inputs'] if experiment else None,
        'experiment_id': experiment,
        'parameters': params,
        'parameter_digest': digest(params),
        'selection_policy': 'combined-dataset-file-v1',
        'historical_provenance': 'unverified' if not experiment else 'recorded_identity',
    }
    return name, params, elapsed, provenance


def _candidates(rows, path, reference, config, models, source_frames, feature_map, deferred):
    for row in rows:
        try:
            candidate = _candidate(row, path, reference, config, models, source_frames, feature_map, deferred)
        except (ValueError, TypeError, KeyError, SyntaxError) as error:
            print(f'[HPO - REJECTED] {row.get("model", "unknown")} | {path} | {error}')
            continue
        if candidate is not None:
            yield candidate


def deferred_scoped_candidates(reference, config, models, feature_map, rows):
    """Check compact HPO identity before reporting file-specific work as unresolved."""
    deferred: set[tuple[str, str, int | None]] = set()
    # The separate-files path already selected source rows for this file only.
    list(_candidates(rows, result_path(reference, config), reference, config, models, {}, feature_map, deferred))
    return deferred


def build_models(reference, config, models, feature_map):
    """Prefer scope, then matching ordered representation; never rank cross-file CV scores."""
    policy = config.get('stacking', {}).get('hpo_artifact_policy', DEFAULT_POLICY)
    if policy not in POLICIES:
        raise ValueError('stacking.hpo_artifact_policy must be exact_or_single, exact or legacy_single')
    allowed = config.get('stacking', {}).get('hpo_experiment_ids', [])
    if not isinstance(allowed, list) or any(not isinstance(value, str) for value in allowed):
        raise ValueError('stacking.hpo_experiment_ids must be a list of experiment IDs')
    source_frames: dict[Path, pd.DataFrame] = {}
    deferred: set[tuple[str, str, int | None]] | None = (
        set() if config.get('execution', {}).get('cache_recovery_only', False) else None
    )
    candidates = []
    for path in artifact_paths(reference, config):
        if not path.is_file():
            continue
        frame = read_artifact(pd.read_csv, path, dtype=str, keep_default_na=False)
        frame.columns = frame.columns.str.strip()
        candidates.extend(
            _candidates(frame.to_dict('records'), path, reference, config, models, source_frames, feature_map, deferred)
        )
    deferred_names = {name for name, _, _ in deferred or ()}
    scoped: dict[str, dict[str, Any]] = {}
    parameters: dict[str, dict[str, Any]] = {}
    times: dict[str, dict[str, Any]] = {}
    sources: dict[str, dict[str, Any]] = {}
    priority = {'combined_files': 0, 'dataset': 1, 'separate_files': 2}
    unresolved: dict[str, list[str]] = {}
    requested_modes = config.get('stacking', {}).get('_hpo_feature_modes', list(feature_map))
    for target, features in feature_map.items():
        if target not in requested_modes or not features:
            continue
        for name in models:
            available = []
            for model, params, elapsed, proof in candidates:
                if model != name:
                    continue
                exact_rep = (
                    proof['source_feature_set'] == target
                    and proof['source_ordered_features'] == features
                    and (
                        target != 'PCA Components' or proof['source_input_features'] == feature_map.get('Full Features')
                    )
                )
                if not (exact_rep and proof['source_scope'] == 'combined_files') and not transferable_parameters(
                    params, len(features)
                ):
                    continue
                if config.get('stacking', {}).get('hpo_artifact_policy') == 'exact' and not (
                    proof['source_scope'] == 'combined_files' and exact_rep
                ):
                    continue
                rank = (priority[proof['source_scope']], 0 if exact_rep else 1)
                available.append((rank, params, elapsed, proof))
            if name in deferred_names and not any(item[0][0] < priority['separate_files'] for item in available):
                unresolved.setdefault(target, []).append(name)
                continue
            if not available:
                print(f'[HPO - UNAVAILABLE] {name} | {target} | No compatible HPO artifact')
                continue
            best_rank = min(item[0] for item in available)
            best = [item for item in available if item[0] == best_rank]
            if len({item[3]['parameter_digest'] for item in best}) != 1:
                raise ValueError(
                    f'Ambiguous same-dataset HPO candidates for {target}/{name}; select an explicit artifact'
                )
            _, params, elapsed, proof = min(
                best,
                key=lambda item: (
                    item[3]['source_file'] or '',
                    item[3]['source_artifact'],
                    item[3]['source_row_sha256'],
                ),
            )
            selection = 'exact' if best_rank == (0, 0) else 'dataset' if best_rank[0] < 2 else 'same_dataset_file'
            proof = dict(proof, selection=selection)
            scoped.setdefault(target, {})[name] = clone(models[name]).set_params(**params)
            parameters.setdefault(target, {})[name] = params.copy()
            times.setdefault(target, {})[name] = elapsed
            sources.setdefault(target, {})[name] = proof
            print(
                f'[HPO - {"EXACT" if selection == "exact" else "FALLBACK"}] {name} | {target} | '
                f'{proof["source_scope"]} | {proof["source_file"] or proof["source_dataset"]}'
            )
    hpo_destination.record_sources(sources, parameters, config)
    config.setdefault('stacking', {})['hpo_sources_by_feature'] = sources
    config['stacking']['hpo_runtime_by_feature'] = times
    if deferred is not None:
        config['stacking']['_cache_hpo_unresolved'] = unresolved
    return ({SCOPED: scoped}, {SCOPED: parameters}) if scoped else ({}, {})


def _artifact_context(config, row):
    """Describe available scientific inputs, excluding operational settings."""
    settings = config.get("stacking", {})
    identity = settings.get("_synthetic_identity", {})
    evaluation = config.get("evaluation", {})
    result = {
        "contract": "stacking-evaluation-v1",
        "original": identity.get("original", settings.get("_cache_original_sources")),
        "seed": evaluation.get("random_state", 42),
        "preprocessing": {
            "numeric_only": True,
            "drop_nonfinite": True,
            "remove_zero_variance": True,
            "scaler": "StandardScaler",
            "test_size": 0.2,
            "stratified": True,
            "target": "last_column",
        },
        "evaluation": {"random_state": evaluation.get("random_state", 42)},
    }
    if row.get("experiment_mode") != "original_only":
        result.update(
            synthetic=identity.get("synthetic"),
            allocation=identity.get(
                "allocation", {"policy": "proportional", **settings.get("augmentation_allocation", {})}
            ),
            selection=identity.get("selection", settings.get("augmentation_selection", "legacy")),
        )
    if row.get("feature_set") == "PCA Components":
        optimized_basis = bool(settings.get("hpo_context") or settings.get("_cache_scoped_hpo_active"))
        result["pca_policy"] = {
            "n_components": row.get("n_features"),
            "whiten": False,
            "svd_solver": "full" if optimized_basis else "auto",
            "random_state": 42 if optimized_basis else None,
        }
    basis = identity.get("features", [])
    indices = {"GA Features": 0, "PCA Components": 1, "RFE Features": 2, "Extra Trees Features": 3}
    index = indices.get(row.get("feature_set"))
    if isinstance(basis, list) and index is not None and len(basis) > index:
        result["feature_basis"] = basis[index]
    return result
