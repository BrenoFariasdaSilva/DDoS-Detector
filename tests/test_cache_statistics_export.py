"""Integration tests for read-only cache reports and atomic publication."""

from contextlib import nullcontext
import csv
import json
from pathlib import Path
import pickle

import pandas as pd
import pytest

from utils.stacking import run_metrics, statistics_export as export


def read_csv(path):
    """Read CSV data without guessing pandas dtypes."""
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def cache_row(run, ratio, score, model='RF'):
    """Create one minimal normalized row."""
    mode = 'original_training_augmented_training' if ratio else 'original_only'
    source = f'TrainingAugmented@{int(ratio * 100)}%' if ratio else 'Original'
    identity = ['separate_files', source, mode, str(ratio), 'None', 'default', 'Full Features', model]
    return dict(
        experiment_run=run,
        identity=json.dumps(identity),
        dataset='dataset',
        execution_mode='separate_files',
        cv_method='split',
        n_samples_test=100,
        model_name=model,
        model=model,
        classifier_type='Individual',
        feature_set='Full Features',
        experiment_mode=mode,
        augmentation_ratio=ratio,
        hyperparameter_mode='Default Hyperparameters',
        Hardware='CPU | Cores: 12 | RAM: 62 GB | OS: Linux',
        weighted_f1_score=score,
        accuracy=score,
        elapsed_time_s=10,
    )


def callbacks():
    """Use explicit collaborators to exercise real discovery, report and file output."""

    def reader(path, **kwargs):
        frame = pd.read_csv(path)
        if not (frame.experiment_run == kwargs['expected_experiment_run']).all():
            raise ValueError('foreign run')
        return frame, {}

    def merge(primary, backup, **kwargs):
        return pd.concat([backup, primary]).drop_duplicates('identity', keep='last'), {}

    return lambda row: tuple(json.loads(row['identity'])), reader, merge, lambda *a, **kw: nullcontext()


def test_reports_use_all_cached_runs_and_do_not_touch_cache(tmp_path):
    cache = tmp_path / 'Stacking' / 'Cache_Results'
    cache.mkdir(parents=True)
    for run in (1, 7):
        path = cache / f'CACHE-data_Run_{run}.csv'
        pd.DataFrame([cache_row(run, 0.0, 0.8), cache_row(run, 0.5, 0.9)]).to_csv(path, index=False)
    # Another cache family, including an invalid primary with a recoverable backup.
    path = cache / 'CACHE-other_Run_2.csv'
    path.write_text('invalid')
    pd.DataFrame([cache_row(2, 0.0, 0.7, 'LR')]).to_csv(str(path) + '.bak', index=False)
    before = {p.name: p.read_bytes() for p in cache.iterdir()}
    result = export.refresh_cache_statistics(str(path), {}, *callbacks())
    root = Path(result['path'])
    assert root == cache.parent / 'Statistics'
    assert result['rows'] == 5 and result['configurations'] == 3
    assert result['pairs']['Augmentation'] == 2
    assert result["files"] == 35
    assert {p.name: p.read_bytes() for p in cache.iterdir()} == before
    rows = read_csv(root / 'Within_Runs' / 'Observations.csv')
    from Dashboards.catalog import discover
    from Dashboards.provenance import verified_member
    from Dashboards.readers import parse_artifact_table
    from Dashboards.research.identity import canonical_observations
    from Dashboards.research.runtime_coverage import runtime_coverage
    from Dashboards.research.hardware import normalize_hardware

    observations = next(
        item for item in discover(tmp_path).artifacts if item.path.endswith("/Within_Runs/Observations.csv")
    )
    manifest = "Stacking/Statistics/Manifest.csv"
    table = parse_artifact_table(verified_member(tmp_path, manifest, observations.path), observations.path)
    frame = pd.DataFrame(table.rows, columns=table.columns)
    assert len(canonical_observations(frame)) == 5
    record = rows[0]
    identity = json.loads(record["cache_identity"])
    plan_record = dict(
        cache_family=record["cache_family"], experiment_run=int(record["experiment_run"]), cache_identity=identity
    )
    plan = dict(
        schema_version=1,
        plan_kind="runtime_stacking_plan",
        cache_family=record["cache_family"],
        experiment_run=int(record["experiment_run"]),
        execution_mode=identity[0],
        records=[plan_record],
    )
    assert runtime_coverage(
        plan, frame, "Stacking/Dashboard_Plans/p.plan_meta.json", observations.path
    ).status.tolist() == ["completed"]
    assert normalize_hardware("CPU | Cores: 12 | RAM: 62 GB | OS: Linux")["cores"] == 12
    assert {row['experiment_run'] for row in rows} == {'1', '2', '7'}
    assert len(read_csv(root / 'Across_Runs' / 'Run_Metrics.csv')) == 3
    assert len(read_csv(root / 'Across_Runs' / 'Run_Deltas.csv')) == 2
    pairs = read_csv(root / 'Augmentation' / 'Matched_Pairs.csv')
    assert {r['experiment_run'] for r in pairs} == {'1', '7'}
    assert all(float(r['delta_weighted_f1_score']) == pytest.approx(0.1) for r in pairs)
    sources = read_csv(root / 'Coverage' / 'Sources.csv')
    assert any(r['status'] == 'invalid' for r in sources)
    manifest = read_csv(root / 'Manifest.csv')
    assert len(manifest) == result['files'] - 1
    for entry in manifest:
        artifact = root / entry['file']
        assert entry['status'] == 'complete'
        assert export.file_digest(artifact) == entry['sha256']
        if artifact.suffix == '.png':
            assert artifact.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
    assert not list(root.rglob('*.tmp'))


def test_legacy_run_metrics_entry_point_publishes_the_same_report(tmp_path):
    """Historical imports and pickles still resolve to the reporting API."""
    cache = tmp_path / 'Cache_Results'
    cache.mkdir()
    first = cache / 'CACHE-data.csv'
    second = cache / 'CACHE-data_Run_2.csv'
    pd.DataFrame([cache_row(1, 0.0, 0.8)]).to_csv(first, index=False)
    pd.DataFrame([cache_row(2, 0.0, 0.9)]).to_csv(second, index=False)
    before = {path.name: path.read_bytes() for path in cache.iterdir()}
    modern = export.refresh_cache_statistics(str(second), {}, *callbacks())
    root = Path(modern['path'])

    def reports():
        return {
            path.relative_to(root): path.read_bytes()
            for path in root.rglob('*')
            if path.suffix in {'.csv', '.png'} and path.name != 'Manifest.csv'
        }

    expected_reports = reports()
    summary_path = root / 'Across_Runs' / 'Run_Metrics.csv'
    legacy_writer = pickle.loads(b'cutils.stacking.run_metrics\nwrite_run_metrics_summary\n.')
    assert legacy_writer is run_metrics.write_run_metrics_summary
    legacy_calculator = pickle.loads(b'cutils.stacking.run_metrics\ncalculate_metric_statistics\n.')
    assert legacy_calculator is run_metrics.calculate_metric_statistics
    assert legacy_writer(str(second), {}, *callbacks()) == {
        'path': str(summary_path),
        'rows': 1,
        'logical_runs': 2,
    }
    assert {path.name: path.read_bytes() for path in cache.iterdir()} == before
    assert reports() == expected_reports


def test_failed_export_marks_snapshot_incomplete(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('plot failed')

    monkeypatch.setattr(export, 'plot_metrics', fail)
    with pytest.raises(RuntimeError, match='plot failed'):
        export.publish_statistics(tmp_path, {}, [])
    assert read_csv(tmp_path / 'Manifest.csv')[0]['status'] == 'incomplete'


def test_symlinked_output_rejected(tmp_path):
    destination = tmp_path / 'outside'
    destination.mkdir()
    root = tmp_path / 'Statistics'
    root.mkdir()
    (root / 'Within_Runs').symlink_to(destination, target_is_directory=True)
    with pytest.raises(ValueError, match='Unsafe statistics directory'):
        export.publish_statistics(root, {}, [])
    assert not list(destination.iterdir())


def test_reports_preserve_population_context_columns(tmp_path):
    cache = tmp_path / "Stacking" / "Cache_Results"
    cache.mkdir(parents=True)
    path = cache / "CACHE-A_Run_1.csv"
    rows = [cache_row(1, 0.0, 0.7), cache_row(1, 0.25, 0.8), cache_row(1, 0.25, 0.9)]
    for row, population in zip(rows, (None, "a", "b"), strict=True):
        context = {"original": ["source"], "seed": 42}
        if population is not None:
            context.update(synthetic=[population], allocation={"policy": "proportional"}, selection="legacy")
        row["cache_provenance"] = json.dumps(
            {"version": 1, "status": "verified", "identity": "fixture", "context": context}
        )
    pd.DataFrame(rows).to_csv(path, index=False)
    result = export.refresh_cache_statistics(str(path), {}, *callbacks())
    assert result is not None
    root = tmp_path / "Stacking" / "Statistics"
    pairs = read_csv(root / "Augmentation" / "Matched_Pairs.csv")
    assert len(pairs) == 2
    assert len({row["candidate_scientific_context"] for row in pairs}) == 2
    summaries = read_csv(root / "Augmentation" / "Matched_Run_Summary.csv")
    assert len({row["candidate_scientific_context"] for row in summaries}) == 2
