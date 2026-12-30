"""Verify observed factorial designs and descriptive evidence."""

from utils.ablation.observations import Result, reconcile
from utils.ablation.readers import Artifact
from utils.ablation.studies import STUDIES, analyze


def sample(score: float, *, subset=False, augmented=False, dataset="d", run=1, **changes) -> Result:
    """Create a miniature observed design with explicit measurement fields."""
    row = dict(
        dataset=dataset,
        experiment_run=run,
        task="binary",
        execution_mode="separate_files",
        model="Custom",
        model_name="M",
        classifier_type="Individual",
        feature_set="subset" if subset else "Full Features",
        features_list=["a"] if subset else ["a", "b"],
        n_features=1 if subset else 2,
        experiment_mode="original_training_augmented_training" if augmented else "original_only",
        data_source="TrainingAugmented@25%" if augmented else "Original",
        augmentation_ratio=0.25 if augmented else 0,
        cv_method="split",
        n_samples_test=10,
        n_samples_train=25 if augmented else 20,
        hardware="cpu",
        accuracy=score,
        training_time_s=10,
        hyperparameter_mode="default",
        per_class_f1_scores=[dict(class_label="attack", f1_score=score)],
    )
    row.update(changes)
    observations, audit = reconcile([Artifact(dataset, "results.csv", "consolidated", "digest", ((2, row),))])
    assert not audit
    return observations[0]


def test_factorial_and_missing_cells() -> None:
    """Measure 0.875 - 0.625 - 0.5 + 0.375, with no imputed cell."""
    rows = [
        sample(0.375),
        sample(0.625, subset=True),
        sample(0.5, augmented=True),
        sample(0.875, subset=True, augmented=True),
    ]
    report = analyze(rows)
    assert len(report.tables) == len(STUDIES) == 22
    assert report.tables["interactions"][0]["deltas"]["accuracy"] == 0.125
    assert len(report.tables["per_class"]) == 4
    assert report.tables["feature_reduction"][0]["reduction"] == 0.5
    assert sum(entry["efficient"] for entry in report.tables["pareto"]) == 1
    assert report.availability["stacking"] == "insufficient evidence"
    assert not analyze(rows[:-1]).tables["interactions"]
    assert not analyze(rows, strict=True).tables["interactions"]


def test_stability_cross_dataset_and_histories() -> None:
    """Keep repeated runs within dataset and evaluation context."""
    rows = [
        sample(0.5),
        sample(0.75, run=2),
        sample(0.75, subset=True),
        sample(0.5, dataset="x"),
        sample(0.625, subset=True, dataset="x"),
    ]
    history = Artifact("x", "history.json", "generator_history", "h", ((1, dict(steps=[1, 2], loss_G=[2, 1])),))
    trial = Artifact("d", "trial.json", "trial", "t", ((1, dict(index=2, experiment="e", metrics={"accuracy": 0.6})),))
    tables = analyze(rows, [history, trial]).tables
    assert next(r for r in tables["stability"] if r["metric"] == "accuracy")["mean"] == 0.625
    assert next(r for r in tables["cross_dataset"] if r["metric"] == "accuracy")["means"] == {"d": 0.25, "x": 0.125}
    assert tables["generator_convergence"][0]["points"] == [(1, 2), (2, 1)]
    assert tables["optimization_convergence"][0]["value"] == 0.6


def test_removal_needs_explicit_composition_and_linked_importance() -> None:
    """A group removal is eligible only if its membership is observed."""
    full = sample(0.75, feature_groups=["a", "b"])
    subset = sample(0.5, subset=True, feature_groups=["a"])
    evidence = Artifact(
        "d",
        "importance.csv",
        "importance",
        "s",
        ((2, dict(observation_identity=full.identity, feature_group="b", importance=0.6)),),
    )
    tables = analyze([subset, full], [evidence]).tables
    assert tables["xai_agreement"][0]["deltas"]["accuracy"] == -0.25
    assert not analyze([sample(0.5), sample(0.7, subset=True)]).tables["feature_groups"]


def test_population_boundaries_and_independent_class_support() -> None:
    """Keep distinct splits, population roles and implementations apart."""
    first = sample(0.5, split_id="a")
    other = sample(0.25, split_id="b")
    repeat = sample(0.75, run=2, split_id="a")
    for rows in ([first, other, repeat], [other, first, repeat]):
        tables = analyze(rows).tables
        assert not tables["pareto"]
        assert next(r for r in tables["stability"] if r["metric"] == "accuracy")["mean"] == 0.625
    for change in (dict(evaluation_population="real_validation"), dict(model="different")):
        rows = [
            sample(0.5),
            sample(0.6, subset=True),
            sample(0.7, dataset="other", **change),
            sample(0.8, subset=True, dataset="other", **change),
        ]
        assert not analyze(rows).tables["cross_dataset"]
    rows = [
        sample(0.5, accuracy=None, training_time_s=None),
        sample(0.75, subset=True, accuracy=None, training_time_s=None),
    ]
    assert analyze(rows).tables["per_class"][0]["deltas"] == {"f1_score": 0.25}
    assert not analyze(rows, strict=True).tables["per_class"]


def test_filtered_cross_dataset_cli(monkeypatch, tmp_path, capsys) -> None:
    """Compare selected design contrasts once even when component output is disabled."""
    import json
    import ablation
    from utils.ablation import runner

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Datasets").mkdir()
    monkeypatch.setattr(runner, "sources", lambda options: [(name, []) for name in ("d", "other")])
    for_cli = iter([[sample(0.5, dataset=name), sample(0.75, subset=True, dataset=name)] for name in ("d", "other")])
    monkeypatch.setattr(runner, "reconcile", lambda *a, **kw: (next(for_cli), []))
    assert ablation.main(["--verbose", "--studies", "cross-dataset,per-class", "--metrics", "accuracy"]) == 0
    reports = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(reports) == 2
    assert all(report["studies"] == {"cross_dataset": 1, "per_class": 0} for report in reports)


def test_classifier_reference(monkeypatch, tmp_path) -> None:
    """Resolve one display name without collapsing competing implementations."""
    import pytest
    from utils.ablation import runner
    from utils.ablation.configuration import resolve

    monkeypatch.chdir(tmp_path)
    (tmp_path / "config.yaml").write_text("ablation: {references: {classifier: M}}")
    options = resolve(["--studies", "classifiers"])
    rows = [sample(0.5), sample(0.75, model_name="A", model="Another")]
    monkeypatch.setattr(runner, "reconcile", lambda *a, **kw: (rows, []))
    pairs = runner.process("d", [], options).analysis.tables["classifiers"]
    assert len(pairs) == 1 and pairs[0]["reference"] == rows[0].identity
    rows.append(sample(0.625, model="Other"))
    with pytest.raises(ValueError, match="Ambiguous"):
        runner.process("d", [], options)


def test_cross_dataset_only_exports(tmp_path, monkeypatch) -> None:
    """Retain contributing pairs and support counts without publishing unselected studies."""
    import json
    import ablation
    from utils.ablation import runner

    monkeypatch.chdir(tmp_path)
    (tmp_path / "Datasets").mkdir()
    monkeypatch.setattr(runner, "sources", lambda options: [(name, []) for name in ("d", "other")])
    rows = iter([[sample(0.5, dataset=name), sample(0.75, subset=True, dataset=name)] for name in ("d", "other")])
    monkeypatch.setattr(runner, "reconcile", lambda *a, **kw: (next(rows), []))
    assert ablation.main(["--studies", "cross-dataset", "--no-plots"]) == 0
    joint = next((tmp_path / "Datasets/ablation").glob("*s-*"))
    (shared,) = json.loads((joint / "cross_dataset.json").read_text())
    assert shared["sample_counts"] == {"d": 1, "other": 1}
    assert shared["means"] == {"d": 0.25, "other": 0.25}
    effects = json.loads((joint / "Effects.json").read_text())
    assert len(effects) == 2
    for row in effects:
        (pair,) = shared["pairs"][row["dataset"]]
        assert pair["delta"] == row["Mean"] == 0.25
        assert row["pairs"] == [{k: v for k, v in pair.items() if k != "delta"}]
        assert row["Sample Count"] == 1
    assert not list(tmp_path.rglob("pipeline_components.json"))
