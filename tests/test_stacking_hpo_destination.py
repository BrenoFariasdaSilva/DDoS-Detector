"""Small, local fixtures for transfer to combined holdouts and ensemble planning."""

from inspect import signature
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from utils import provenance
from utils.hpo_features import prepare_dataset, resolve_representation
from utils.hpo_search import run_search
from utils.stacking import classifier_execution, hpo_destination
from utils.stacking.dataset_hpo import build_models
from utils.stacking.grid_planning import select_configured_grid
from utils.stacking.selection_validation import split


@pytest.fixture
def population(tmp_path):
    """Preserve source row gaps that differ from the reset combined index."""
    path = tmp_path / "source.csv"
    frame = pd.DataFrame({"sensor": np.arange(60, dtype=float), "Label": [0, 1] * 30})
    frame.loc[2, "sensor"] = np.inf
    frame.to_csv(path, index=False)
    frame = frame.drop(index=2)
    combined = pd.DataFrame(
        {
            "__stacking_lstm_source_file": str(path),
            "__stacking_lstm_row_order": frame.index.to_numpy(),
            "attack_type": frame.Label.to_numpy(),
        }
    )
    return path, frame, combined, prepare_dataset(path)


@pytest.mark.parametrize("policy", ["compatibility", "strict"])
def test_combined_transfer_intersection_and_reseeding(population, policy):
    path, frame, combined, dataset = population
    cfg = {"provenance": {"policy": policy}, "evaluation": {"random_state": 42}}
    reads = []

    def load():
        reads.append(True)
        return combined

    with hpo_destination.destination_scope(load, cfg):
        assert not reads
        for _ in range(2):
            assert hpo_destination.check_constituent(path, frame, dataset.identity, cfg) == "source_rows_disjoint"
        assert len(reads) == 1
    cfg["evaluation"]["random_state"] = 43
    with hpo_destination.destination_scope(lambda: combined, cfg), pytest.raises(ValueError, match="overlap"):
        hpo_destination.check_constituent(path, frame, dataset.identity, cfg)


def test_alias_of_source_cannot_conceal_overlap(population):
    path, frame, combined, dataset = population
    copied = path.with_name("duplicate.csv")
    copied.write_bytes(path.read_bytes())
    combined["__stacking_lstm_source_file"] = str(copied)
    train, test = split(combined, {})
    combined.loc[test[0], "__stacking_lstm_row_order"] = frame.index[train[0]]
    with hpo_destination.destination_scope(lambda: combined, {}), pytest.raises(ValueError, match="overlap"):
        hpo_destination.check_constituent(path, frame, dataset.identity, {})


def test_unknown_is_qualified_without_optional_manifests(population, capsys):
    path, frame, _, dataset = population
    cfg = {"provenance": {"enabled": False, "policy": "compatibility"}}
    assert hpo_destination.check_constituent(path, frame, dataset.identity, cfg) == "unknown"
    assert "overlap unknown" in capsys.readouterr().out
    cfg["provenance"]["policy"] = "strict"
    with pytest.raises(ValueError, match="Unverified"):
        hpo_destination.check_constituent(path, frame, dataset.identity, cfg)


def test_combined_import_checks_membership_before_ranking(population, capsys, monkeypatch):
    path, _, combined, dataset = population
    models = {"Decision Tree": DecisionTreeClassifier(random_state=42)}
    root = path.parent
    run_search(
        dataset,
        resolve_representation(dataset, "full"),
        "Decision Tree",
        models["Decision Tree"],
        [{"max_depth": 2}],
        lambda model, y, pred, x: {"f1_score": f1_score(y, pred, average='weighted')},
        root / "cache",
        root / "models",
        root / "Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv",
        "fixture",
        n_jobs=1,
        parallel_trials=False,
        skip_existing=False,
        progress=lambda *_: None,
    )
    cfg: dict = {"stacking": {"combined_files_evaluation": True}, "evaluation": {"random_state": 42}}
    features = {"Full Features": ["sensor"]}
    with hpo_destination.destination_scope(lambda: combined, cfg):
        assert build_models(root, cfg, models, features)[0]
    sources = cfg["stacking"]["hpo_sources_by_feature"]
    assert sources["Full Features"]["Decision Tree"]["destination_holdout"] == "source_rows_disjoint"
    with hpo_destination.destination_scope(lambda: pd.concat([combined, combined], ignore_index=True), cfg):
        assert not build_models(root, cfg, models, features)[0]
    assert not cfg["stacking"]["hpo_sources_by_feature"]
    assert "overlap the combined final holdout" in capsys.readouterr().out
    cfg["execution"] = {"cache_recovery_only": True}
    monkeypatch.setattr("utils.stacking.dataset_hpo.read_constituent", lambda *_: pytest.fail("raw input read"))
    with hpo_destination.destination_scope(lambda: pytest.fail("holdout read"), cfg):
        assert not build_models(root, cfg, models, features)[0]
    assert cfg["stacking"]["_cache_hpo_unresolved"] == {"Full Features": ["Decision Tree"]}


def test_legacy_combined_policy(tmp_path):
    artifact = tmp_path / "legacy.csv"
    pd.DataFrame(
        [
            {
                "dataset_path": str(tmp_path),
                "base_csv": "source.csv",
                "feature_selection_method": "full",
                "model": "Decision Tree",
                "best_params": '{"max_depth": 1}',
            }
        ]
    ).to_csv(artifact, index=False)
    cfg = {"stacking": {"hpo_results_path": str(artifact)}, "provenance": {"policy": "strict"}}
    models = {"Decision Tree": DecisionTreeClassifier()}
    features = {"Full Features": ["sensor"]}
    assert not build_models(tmp_path, cfg, models, features)[0]
    cfg["provenance"]["policy"] = "compatibility"
    assert build_models(tmp_path, cfg, models, features)[0]
    pd.read_csv(artifact).assign(held_out_test_used=True).to_csv(artifact, index=False)
    assert not build_models(tmp_path, cfg, models, features)[0]


def test_tuned_ensemble_only_guarded_if_scheduled(capsys):
    def grid(optimized=True, skip=False, policy="strict"):
        return select_configured_grid(
            [],
            [],
            [],
            True,
            {"provenance": {"policy": policy}},
            build_plan=lambda *args: [("Full Features", optimized, None, "StackingClassifier")],
            retain_ensemble=lambda plan, _: plan,
            apply_only=lambda plan, *_: (plan, {}),
            format_only_summary=str,
            apply_skip=lambda plan, *_: ([] if skip else plan, {}),
            get_run=lambda _: 1,
            warn=print,
        )

    with pytest.raises(ValueError, match="previously tuned"):
        grid()
    assert not grid(skip=True).plan
    assert grid(optimized=False).plan
    assert grid(policy="compatibility").plan
    assert "not nested CV" in capsys.readouterr().out


@pytest.mark.parametrize("warm", [True, False])
def test_strict_rejects_tuned_ensemble_before_cache_or_fit(warm):
    cfg = {"provenance": {"policy": "strict"}}
    for fn in (
        classifier_execution.run_stacking_evaluation_for_feature_set,
        classifier_execution.fit_classifier_with_progress,
    ):
        kwargs: dict = {key: None for key, param in signature(fn).parameters.items() if param.default == param.empty}
        kwargs.update(config=cfg, hyperparameters_enabled=True, _runtime=SimpleNamespace())
        if "name" in kwargs:
            kwargs.update(name="Full Features", cache_dict={"hit": 1} if warm else {})
        else:
            kwargs.update(classifier_name="StackingClassifier", feature_set="Full Features")
        with pytest.raises(ValueError, match="previously tuned"):
            fn(**kwargs)


def test_record_sources_hashes_origin_and_effective_parameters(monkeypatch):
    events = []
    monkeypatch.setattr(provenance, "enabled", lambda: True)
    monkeypatch.setattr(provenance, "record_digest", lambda role, sha, size: events.append((role, sha, size)))
    sources = {"full": {"tree": {"source_row_sha256": "a" * 64, "selection": "fallback"}}}
    for depth in (1, 2):
        hpo_destination.record_sources(sources, {"full": {"tree": {"max_depth": depth, "missing": np.nan}}}, {})
    assert len(set(events)) == 2
    assert all(role == "input" and len(sha) == 64 and size > 0 for role, sha, size in events)


def test_source_evidence_verifies_under_strict_policy(tmp_path, monkeypatch):
    from pathlib import Path
    from utils.provenance_store import verify

    root = tmp_path / "attempt"
    run = provenance.Attempt(root, "stacking", Path(__file__), [], {})
    monkeypatch.setattr(provenance, "_active", run)
    sources = {"full": {"tree": {"experiment_id": "a" * 64, "selection": "exact"}}}
    hpo_destination.record_sources(sources, {"full": {"tree": {"max_depth": 2}}}, {})
    provenance.record_digest("output", "b" * 64, size=10)
    run.outcome = "completed"
    run.finish()
    assert verify(root, "strict")["status"] == "verified"
