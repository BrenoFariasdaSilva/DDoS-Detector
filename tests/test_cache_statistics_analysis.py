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


def test_legacy_and_backup_union_primary_wins(tmp_path):
    cache = tmp_path / 'Cache_Results'
    cache.mkdir()
    legacy = cache / 'CACHE-A.csv'
    primary = cache / 'CACHE-A_Run_1.csv'
    for path, models in (
        (legacy, ['legacy', 'same']),
        (primary, ['same', 'new']),
        (cache / (primary.name + '.bak'), ['backup', 'same']),
    ):
        pd.DataFrame({'model_name': models, 'source': path.name}).to_csv(path, index=False)
    (cache / (primary.name + '.lock')).touch()
    records = run_metrics.discover_logical_cache_runs(cache)
    assert len(records) == 1 and records[0]['legacy'] == legacy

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
    assert set(snapshot.model_name) == {'legacy', 'same', 'backup', 'new'}
    assert snapshot.loc[snapshot.model_name == 'same', 'source'].item() == primary.name
    assert len([s for s in statuses if s['status'] == 'valid']) == 3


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


def test_provenance_variants_remain_visible_and_separate():
    from Dashboards.research.identity import canonical_observations

    first = row(ratio=0.25)
    second = row(ratio=0.25, f1=0.95)
    for item, population in ((first, "population-a"), (second, "population-b")):
        item["cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "verified",
                "identity": "fixture",
                "context": {"original": ["source"], "synthetic": [population], "seed": 42},
            }
        )
    observations = canonical_observations(pd.DataFrame([first, second]))
    assert len(observations) == 2
    assert len(analysis.repeated_groups(observations)) == 2
    classifier = {**second, "model_name": "Other", "model": "Other"}
    identity = json.loads(classifier["cache_identity"])
    identity[-1] = "Other"
    classifier["cache_identity"] = json.dumps(identity)
    assert analysis.matched_pairs([first, classifier], "Classifiers") == []


def test_provenance_contrasts_do_not_pool_synthetic_populations():
    baseline = row()
    first = row(ratio=0.25)
    second = row(ratio=0.25, f1=0.95)
    for item, population in ((baseline, None), (first, ["a"]), (second, ["b"])):
        context = {"original": ["source"], "seed": 42}
        if population is not None:
            context.update(synthetic=population, allocation={"policy": "proportional"}, selection="legacy")
        item["cache_provenance"] = json.dumps(
            {"version": 1, "status": "verified", "identity": "fixture", "context": context}
        )
    pairs = analysis.matched_pairs([baseline, first, second], "Augmentation")
    assert len(pairs) == 2
    assert len({p["candidate_scientific_context"] for p in pairs}) == 2
    assert len(analysis.paired_summary(pairs)) == 2 * len(analysis.METRICS)


def test_scientific_observations_allow_run_seeds_and_worker_controls():
    from utils.stacking.statistics_provenance import observation_variant

    first = row(run=1, ratio=0.25)
    second = row(run=2, ratio=0.25)
    for item, seed, jobs in ((first, 42, 1), (second, 43, 4)):
        item["features_list"] = '["x", "y"]'
        item["hyperparameters"] = json.dumps({"random_state": seed, "n_jobs": jobs, "n_estimators": 10})
        item["cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "verified",
                "identity": "fixture",
                "context": {
                    "original": ["source"],
                    "synthetic": ["population"],
                    "seed": seed,
                    "evaluation": {"random_state": seed},
                },
            }
        )
    assert observation_variant(first) == observation_variant(second)
    groups = analysis.repeated_groups([first, second])
    assert len(groups) == 1
    assert next(iter(groups.values()))["runs"] == {1, 2}


def test_historical_available_evidence_remains_analyzable():
    from Dashboards.research.identity import canonical_observations

    historical = row()
    historical["cache_provenance"] = json.dumps(
        {"version": 1, "status": "historical", "identity": "fixture", "available_evidence": {"seed": 42}}
    )
    observed = canonical_observations(pd.DataFrame([historical]))
    assert len(observed) == 1
    assert len(analysis.repeated_groups(observed)) == 1


def test_statistics_grouping_preserves_distinct_populations(tmp_path):
    from utils.stacking.statistics_cache import group_logical_cache_runs

    records = []
    for population in ("a", "b"):
        observation = row()
        observation["cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "verified",
                "identity": "fixture",
                "context": {"original": [population], "seed": 42},
            }
        )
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
    from utils.stacking.statistics_provenance import observation_variant

    first, second = row(), row(f1=0.9)
    for observation, seed in ((first, 42), (second, 50)):
        observation["cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "verified",
                "identity": "fixture",
                "context": {"seed": seed, "original": ["source"], "pca_policy": {"random_state": 42}},
            }
        )
        observation["hyperparameters"] = json.dumps({"random_state": seed})
    assert observation_variant(first) != observation_variant(second)
    observations = canonical_observations(pd.DataFrame([first, second]))
    assert len(observations) == 2
    assert len(analysis.repeated_groups(observations)) == 2
    candidate = row(ratio=0.25)
    candidate["cache_provenance"] = second["cache_provenance"]
    candidate["hyperparameters"] = second["hyperparameters"]
    assert analysis.matched_pairs([first, candidate], "Augmentation") == []


def test_pca_fixed_seed_remains_fixed_across_logical_runs():
    from utils.stacking.statistics_provenance import observation_variant

    first, second = row(run=1), row(run=2)
    for observation, seed in ((first, 42), (second, 43)):
        observation["cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "verified",
                "identity": "fixture",
                "context": {"seed": seed, "pca_policy": {"random_state": 42}},
            }
        )
    assert observation_variant(first) == observation_variant(second)


def test_migrated_results_keep_authorized_populations_and_verification_distinct():
    from Dashboards.research.identity import canonical_observations
    from utils.stacking.cache_migration import migrate_row
    from utils.stacking.canonical_cache import computed_provenance, metadata, scientific_context

    records = []
    for status, population, score in (("migrated", "a", 0.8), ("migrated", "b", 0.95), ("verified", "a", 0.8)):
        observation = row(ratio=0.25, f1=score)
        config = {"stacking": {"_synthetic_identity": {"original": ["source"], "synthetic": [population]}}}
        historical = {
            **observation,
            "cache_provenance": {
                "version": 1,
                "status": "historical",
                "available_evidence": scientific_context(config, observation),
            },
        }
        migrated, decision = migrate_row(historical, config)
        assert decision == "migratable"
        proof = metadata(migrated)
        if status == "verified":
            proof = computed_provenance(observation, config)
        observation["cache_schema_version"] = 2
        observation["cache_provenance"] = json.dumps(proof)
        records.append(observation)
    observations = canonical_observations(pd.DataFrame(records))
    assert len(observations) == 3
    assert len(analysis.repeated_groups(observations)) == 3
    assert sorted(item["weighted_f1_score"] for item in observations) == [0.8, 0.8, 0.95]
