"""Verify cache identity, metric aggregation and active search orchestration."""

from typing import Any

import hashlib
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from utils import hpo_evaluation as evaluation
from utils import hpo_orchestration as orchestration
from utils import hpo_trial_cache as cache


def test_search_import_does_not_require_posix_fcntl():
    # Load the platform lock backend first, then model the absent Windows module.
    result = subprocess.run(
        [
            sys.executable,
            '-W',
            'error',
            '-c',
            'import filelock; import Logger; import sys; sys.modules["fcntl"] = None; import utils.hpo_search',
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_search_lock_excludes_competitors_and_releases_after_failure(tmp_path):
    from filelock import FileLock, Timeout
    from utils.hpo_search import locked

    path = tmp_path / 'search' / '.lock'
    with pytest.raises(RuntimeError, match='interrupted search'):
        with locked(path):
            with pytest.raises(Timeout):
                with FileLock(path, timeout=0):
                    pytest.fail('a concurrent search acquired the active lock')
            raise RuntimeError('interrupted search')
    with FileLock(path, timeout=0):
        pass


def test_trial_hash_and_partial_cache(tmp_path):
    rt = SimpleNamespace(
        os=os,
        pd=pd,
        hashlib=hashlib,
        log_hpo_exception=Mock(),
        PARTIAL_TRIAL_CACHE_PREFIX='partial_',
        BackgroundColors=SimpleNamespace(GREEN='', YELLOW='', CYAN=''),
        Style=SimpleNamespace(RESET_ALL=''),
        verbose_output=Mock(),
        verify_filepath_exists=os.path.isfile,
        publish_trial_observation=Mock(),
    )
    rt.get_partial_trial_cache_path = lambda path: cache.get_partial_trial_cache_path(
        path,
        _runtime=rt,
    )
    raw = 'RF|{"a":1}|dataset|data.csv|full'
    assert (
        cache.compute_trial_hash('RF', '{"a":1}', 'dataset', 'data.csv', 'full', _runtime=rt)
        == hashlib.sha256(raw.encode()).hexdigest()[:16]
    )
    source = str(tmp_path / 'data.csv')
    row = {
        'dataset_name': 'dataset',
        'file_name': 'data.csv',
        'classifier_name': 'RF',
        'feature_set': 'full',
        'params': '{"a":1}',
        'f1_score': 0.5,
    }
    for score in (0.5, 0.75):
        row['f1_score'] = score
        cache.persist_partial_trial_result(source, dict(row), metrics=None, _runtime=rt)
    lookup = cache.load_partial_trial_cache(source, _runtime=rt)
    assert lookup[('dataset', 'data.csv', 'RF', 'full', '{"a":1}')]['f1_score'] == 0.75
    assert rt.publish_trial_observation.call_count == 2
    assert len(pd.read_csv(rt.get_partial_trial_cache_path(source))) == 2


def test_confusion_rates_keep_macro_not_support_weighting():
    rt = SimpleNamespace(np=np, log_hpo_exception=Mock())
    matrix = np.array([[9, 1], [2, 3]])
    assert evaluation.compute_confusion_rates(matrix, _runtime=rt) == pytest.approx(
        ((2 / 5 + 1 / 10) / 2, (1 / 10 + 2 / 5) / 2, (9 / 10 + 3 / 5) / 2, (3 / 5 + 9 / 10) / 2),
    )


def test_active_search_preflights_then_preserves_order_and_paths(tmp_path):
    events = []
    source = tmp_path / 'data.csv'
    model = object()
    dataset = object()
    rt = SimpleNamespace(
        Path=Path,
        time=time,
        HYPERPARAMETER_OPTIMIZATION_SAMPLE_FRACTION=None,
        LOW_MEMORY=False,
        ENABLED_MODELS=['RF'],
        HPO_FEATURE_SETS=['full', 'pca'],
        HPO_EXPLICIT_FEATURES=[],
        HPO_ARTIFACT_PATHS={},
        HPO_RESULTS_DIR='results',
        RESULTS_FILENAME='result.csv',
        CACHE_PREFIX='cache_',
        MODEL_EXPORT_BASE='models',
        HPO_RUNTIME_CONFIG={},
        USE_LINEAR_SVC_FOR_LINEAR_KERNEL=False,
        SVM_MAX_ITER=-1,
        N_JOBS=2,
        ENABLE_PARALLEL_FOR_NON_N_JOBS_CLASSIFIERS=True,
        NON_N_JOBS_CLASSIFIERS=set(),
        SKIP_TRAIN_IF_MODEL_EXISTS=True,
        TELEGRAM_BOT=None,
        prepare_dataset=Mock(return_value=dataset),
        get_models_and_param_grids=lambda: {'RF': (model, {'depth': [1, 2]})},
        expand_parameter_grid=lambda _grid: (['depth'], [(1,), (2,)], 2),
        is_valid_combination=lambda _name, params: params['depth'] == 2,
        get_hardware_specifications=lambda: {'cpu_model': 'cpu', 'cores': 2, 'ram_gb': 4, 'os': 'test'},
        TelegramSettings=SimpleNamespace(from_config=lambda _cfg: SimpleNamespace(progress_pct=10)),
        SearchNotifier=Mock(),
        notify_hpo=Mock(),
        compute_metrics_from_predictions=Mock(),
    )

    def resolve(_dataset, strategy, *_args):
        events.append(('resolve', strategy))
        return SimpleNamespace(strategy=strategy, outputs=['a'], provenance='test')

    def search(*args, **kwargs):
        events.append(('search', args[1].strategy))
        assert args[0] is dataset
        assert args[4] == [{'depth': 2}]
        assert args[6] == tmp_path / 'results' / 'cache_HPO_v1'
        assert args[7] == tmp_path / 'models' / 'HPO_v1'
        assert args[8] == tmp_path / 'results' / 'result.csv'
        assert kwargs['n_jobs'] == 2 and kwargs['skip_existing'] is True
        assert kwargs['progress_callback'] is None
        return {'best_cv_f1_score': 0.8, 'n_trials': 1}

    rt.resolve_representation = resolve
    rt.run_search = search
    results: list[Any] = []
    orchestration.process_single_csv_file(str(source), results, 'dataset', str(tmp_path), _runtime=rt)
    assert events == [('resolve', 'full'), ('resolve', 'pca'), ('search', 'full'), ('search', 'pca')]
    assert len(results) == 2
