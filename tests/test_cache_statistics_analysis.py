"""Characterize cache discovery and matched descriptive analysis."""

from typing import Any

from contextlib import nullcontext
import json

import pandas as pd
import pytest

from utils.stacking import run_metrics, statistics_analysis as analysis


def row(
    run=1,
    *,
    family='CACHE-A.csv',
    model='RF',
    feature='Full Features',
    hp='default',
    ratio=0.0,
    f1=0.8,
    accuracy=0.9,
    dataset='A',
    test_count=100,
    attack='["DDoS"]',
    mode=None,
):
    """Build one normalized cache row with a production-shaped identity."""
    mode = mode or (analysis.AUGMENTED if ratio else analysis.ORIGINAL)
    source = 'Original' if not ratio else f'TrainingAugmented@{int(ratio * 100)}%'
    identity = ('separate_files', source, mode, str(ratio), attack, hp, feature, model)
    return dict(
        cache_family=family,
        experiment_run=run,
        cache_identity=json.dumps(identity),
        dataset=dataset,
        execution_mode='separate_files',
        cv_method='split',
        n_samples_test=test_count,
        model_name=model,
        model=model,
        classifier_type='Individual',
        feature_set=feature,
        hyperparameter_mode=hp,
        experiment_mode=mode,
        augmentation_ratio=ratio,
        weighted_f1_score=f1,
        accuracy=accuracy,
        elapsed_time_s=10 + ratio,
    )


@pytest.mark.parametrize(
    'dimension,changes,count',
    [
        ('Augmentation', {'ratio': 0.5}, 1),
        ('Augmentation_Ratios', {'ratio': 0.75}, 0),
        ('Hyperparameters', {'hp': 'optimized'}, 1),
        ('Feature_Selection', {'feature': 'GA Features'}, 1),
        ('Classifiers', {'model': 'LR'}, 1),
    ],
)
def test_one_factor(dimension, changes, count):
    pairs = analysis.matched_pairs([row(), row(f1=0.9, **changes)], dimension)
    assert len(pairs) == count
    if pairs:
        assert abs(pairs[0]['delta_weighted_f1_score']) == pytest.approx(0.1)


def test_augmented_ratios_and_historical_test_exclusion():
    pairs = analysis.matched_pairs(
        [row(ratio=0.75), row(ratio=0.25), row(ratio=1, mode='augmented_testing')], 'Augmentation_Ratios'
    )
    assert len(pairs) == 1
    assert pairs[0]['baseline'] == 'Augmented 0.25'
    assert pairs[0]['candidate'] == 'Augmented 0.75'


@pytest.mark.parametrize(
    'change',
    [
        dict(run=2),
        dict(dataset='B'),
        dict(family='CACHE-B.csv'),
        dict(test_count=101),
        dict(attack='["other"]'),
        dict(hp='optimized'),
        dict(feature='PCA Components'),
        dict(model='LR'),
    ],
)
def test_augmentation_does_not_cross_context(change):
    assert not analysis.matched_pairs([row(), row(ratio=0.5, **change)], 'Augmentation')


@pytest.mark.parametrize('bad', [float('nan'), float('inf'), -1, 2, None, 'bad'])
def test_invalid_scores_not_imputed(bad):
    pair = analysis.matched_pairs([row(f1=bad), row(ratio=0.5)], 'Augmentation')[0]
    assert pair['delta_weighted_f1_score'] is None
    assert pair['delta_accuracy'] == 0


def test_matched_summary_uses_only_paired_runs():
    rows = [row(1), row(1, ratio=0.5, f1=0.9), row(2), row(2, ratio=0.5, f1=0.7), row(3)]
    pairs = analysis.matched_pairs(rows, 'Augmentation')
    summary = next(item for item in analysis.paired_summary(pairs) if item['metric'] == 'weighted_f1_score')
    assert summary['matched_runs'] == '1,2'
    assert summary['Sample Count'] == 2
    assert summary['Mean'] == pytest.approx(0)
    assert summary['Standard Deviation'] == pytest.approx(0.141421356)


def test_rankings_are_run_local_and_missing_last():
    rows = [row(model='A'), row(model='B', f1=0.9), row(model='C', f1=None), row(2, model='A')]
    ranked = analysis.rankings(rows)
    assert [(r['experiment_run'], r['model_name'], r['cohort_rank']) for r in ranked] == [
        (1, 'B', 1),
        (1, 'A', 2),
        (1, 'C', None),
        (2, 'A', 1),
    ]


def test_numbered_primary_and_backup_union(tmp_path):
    cache = tmp_path / 'Cache_Results'
    cache.mkdir()
    primary = cache / 'CACHE-A_Run_1.csv'
    for path, models in (
        (primary, ['same', 'new']),
        (cache / (primary.name + '.bak'), ['backup', 'same']),
    ):
        pd.DataFrame({'model_name': models, 'source': path.name}).to_csv(path, index=False)
    (cache / (primary.name + '.lock')).touch()
    records = run_metrics.discover_logical_cache_runs(cache)
    assert len(records) == 1 and records[0]['primary'] == primary

    def read(path, **kwargs):
        assert kwargs['expected_experiment_run'] == 1
        return pd.read_csv(path), {}

    def merge(current, previous, **kwargs):
        return pd.concat([previous, current]).drop_duplicates('model_name', keep='last'), {}

    statuses: list[Any] = []
    snapshot = run_metrics.read_logical_cache_dataframe(
        records[0],
        {},
        read,
        merge,
        lambda *args, **kwargs: nullcontext(),
        on_source=statuses.append,
    )
    assert snapshot is not None
    assert set(snapshot.model_name) == {'same', 'backup', 'new'}
    assert snapshot.loc[snapshot.model_name == 'same', 'source'].item() == primary.name
    assert len([s for s in statuses if s['status'] == 'valid']) == 2


def test_statistics_root_outside_nested_cache(tmp_path):
    root = tmp_path / 'Stacking'
    cache = root / 'internal' / 'Cache_Results'
    cache.mkdir(parents=True)
    config = {'stacking': {'cache_results_subdir': 'internal/Cache_Results'}}
    assert run_metrics.statistics_root(cache, config) == root / 'Statistics'
    with pytest.raises(ValueError):
        run_metrics.statistics_root(root / 'Statistics', {'stacking': {'cache_results_subdir': 'Statistics'}})


def test_single_run_summary_is_available_without_fabricated_uncertainty():
    raw = row()
    key = (raw['cache_family'], tuple(json.loads(raw['cache_identity'])))
    groups = {key: {'representative': raw, 'runs': {1}, 'run_rows': {1: raw}}}
    assert run_metrics.build_summary_rows(groups) == []
    summary = run_metrics.build_summary_rows(groups, minimum_runs=1, include_family=True)[0]
    assert summary['cache_family'] == raw['cache_family']
    assert summary['Weighted F1-Score Mean'] == 0.8
    assert summary['Weighted F1-Score Standard Deviation'] == ''


def test_cross_run_context_changes_are_not_pooled():
    rows = [row(1), row(2, f1=0.9), row(3, test_count=101), row(4, dataset='B'), row(5, dataset='')]
    groups = analysis.repeated_groups(rows)
    assert sorted(len(group['runs']) for group in groups.values()) == [1, 1, 1, 2]
    pairs = analysis.run_deltas(groups)
    assert len(pairs) == 1
    assert pairs[0]['baseline_run'] == 1 and pairs[0]['experiment_run'] == 2
    assert pairs[0]['delta_weighted_f1_score'] == pytest.approx(0.1)


def test_equivalent_observations_are_counted_once():
    from Dashboards.research.identity import canonical_observations

    first = row(ratio=0.25)
    second = dict(first)
    observations = canonical_observations(pd.DataFrame([first, second]))
    assert len(observations) == 1
    assert len(analysis.repeated_groups(observations)) == 1


def test_conflicting_same_configuration_is_rejected_by_dashboard():
    from Dashboards.research.identity import canonical_observations

    assert canonical_observations(pd.DataFrame([row(ratio=0.25), row(ratio=0.25, f1=0.95)])) == []


def test_scientific_observations_allow_run_seeds_and_worker_controls():
    from utils.stacking.statistics_identity import observation_variant

    first = row(run=1, ratio=0.25)
    second = row(run=2, ratio=0.25)
    for item, seed, jobs in ((first, 42, 1), (second, 43, 4)):
        item["features_list"] = '["x", "y"]'
        item["hyperparameters"] = json.dumps({"random_state": seed, "n_jobs": jobs, "n_estimators": 10})
    assert observation_variant(first) == observation_variant(second)
    groups = analysis.repeated_groups([first, second])
    assert len(groups) == 1
    assert next(iter(groups.values()))["runs"] == {1, 2}


def test_statistics_grouping_preserves_distinct_populations(tmp_path):
    from utils.stacking.statistics_cache import group_logical_cache_runs

    records = []
    for population in ("a", "b"):
        observation = row()
        observation["features_list"] = json.dumps([population])
        records.append(observation)
    pd.DataFrame(records).to_csv(tmp_path / "CACHE-A_Run_1.csv", index=False)

    def read(path, **kwargs):
        return pd.read_csv(path), {}

    groups = group_logical_cache_runs(
        tmp_path,
        {},
        lambda r: tuple(json.loads(r["cache_identity"])),
        read,
        lambda *args, **kw: (_ for _ in ()).throw(AssertionError("unexpected merge")),
        lambda *args, **kw: nullcontext(),
    )
    assert len(groups) == 2
    assert len(analysis.observations(groups)) == 2


def test_same_run_seed_variants_remain_distinct_observations():
    from Dashboards.research.identity import canonical_observations
    from utils.stacking.statistics_identity import observation_variant

    first, second = row(), row(f1=0.9)
    for observation, seed in ((first, 42), (second, 50)):
        observation["hyperparameters"] = json.dumps({"random_state": seed})
    assert observation_variant(first) != observation_variant(second)
    observations = canonical_observations(pd.DataFrame([first, second]))
    assert len(observations) == 2
    assert len(analysis.repeated_groups(observations)) == 2
    candidate = row(ratio=0.25)
    candidate["hyperparameters"] = second["hyperparameters"]
    assert analysis.matched_pairs([first, candidate], "Augmentation") == []


def test_pca_fixed_seed_remains_fixed_across_logical_runs():
    from utils.stacking.statistics_identity import observation_variant

    first, second = row(run=1), row(run=2)
    for observation, seed in ((first, 42), (second, 43)):
        observation["hyperparameters"] = json.dumps({"random_state": seed, "pca_policy": {"random_state": 42}})
    assert observation_variant(first) == observation_variant(second)


def test_ablation_preserves_pair_identity_and_metric_specific_support():
    """Keep contrast coverage distinct from valid measurement counts across sparse runs."""
    reference = row(7, f1=0.875, accuracy=0.75)
    candidate = row(7, ratio=0.125, f1=0.625, accuracy=0.875)
    rows = [
        candidate,
        row(19, ratio=0.125, f1=None, accuracy=0.625),
        row(13, f1=1.0),
        row(19, f1=0.5, accuracy=0.875),
        reference,
    ]
    pairs = analysis.matched_pairs(rows, "Augmentation")
    assert len(pairs) == 2
    for pair in pairs:
        assert pair["baseline_identity"] == reference["cache_identity"]
        assert pair["candidate_identity"] == candidate["cache_identity"]
    summary = {entry["metric"]: entry for entry in analysis.paired_summary(pairs)}
    score = summary["weighted_f1_score"]
    assert score["matched_runs"] == "7,19"
    assert score["Sample Count"] == 1
    assert score["Mean"] == -0.25
    assert summary["accuracy"]["Sample Count"] == 2
    assert summary["accuracy"]["Mean"] == -0.0625
