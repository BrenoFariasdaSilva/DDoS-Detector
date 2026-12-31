"""Exercise synthetic source and selected-row boundaries without training any models."""

from collections import Counter
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from utils.stacking import synthetic_lineage as lineage
from utils.stacking.artifact_inputs import describe_synthetic_source
from utils.stacking.selection_validation import split
from utils.wgangp_training_identity import training_coordinates

STRICT = {"provenance": {"policy": "strict"}}


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def population(tmp_path):
    frame = pd.DataFrame({"x": np.arange(50), "y": np.arange(50) * 2, "Label": ["a", "b"] * 25})
    original = tmp_path / "original.csv"
    training = tmp_path / "training.csv"
    generated = tmp_path / "generated.csv"
    frame.to_csv(original, index=False)
    train, _ = split(frame, {})
    frame.iloc[train].to_csv(training, index=False)
    generated.write_text("x,y,Label\n100,101,a\n110,111,b\n")
    generated.with_suffix(".quality.json").write_text('{"accepted": true}')

    def bind():
        identity = {"source_path": str(training), "settings": {"seed": 42}}
        data = pd.read_csv(training)
        data = data.dropna()
        return {
            "identity": identity,
            "sha256": sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
            "generation_output_label_col": "Label",
            "generation_uniqueness": {"verified": True},
            "training_population_has_legacy_history": False,
            "training_input_population": {
                **training_coordinates(data.index, len(pd.read_csv(training))),
                "version": 1,
                "target": "Label",
                "source_sha256": _digest(training),
                "encoded_sha256": "e" * 64,
                "rows": len(data),
                "predictors": ["x", "y"],
                "class_counts": Counter(data.Label),
            },
            "population": {
                "version": 1,
                "sha256": _digest(generated),
                "generator_sha256": "c" * 64,
                "generator_identity_kind": "checkpoint_bytes",
                "generation_source_sha256": _digest(training),
                "rows": 2,
                "predictors": ["x", "y"],
                "class_counts": {"a": 1, "b": 1},
                "quality_report_sha256": _digest(generated.with_suffix(".quality.json")),
            },
        }

    def verify(manifest, config=STRICT):
        if manifest is not None:
            generated.with_suffix(".provenance.json").write_text(json.dumps(manifest))
        return lineage.check_sources([generated], [original], lambda: frame, ["x", "y"], config)

    return frame, original, training, generated, bind, verify


def test_source_conditioning_and_tamper(population, monkeypatch):
    frame, _, training, generated, bind, verify = population
    monkeypatch.setattr(lineage, "_CHUNK", 7)
    with training.open("a") as stream:
        stream.write("99,,a\n")
    manifest = bind()
    snapshots = verify(manifest)
    lineage.assert_sources([generated], snapshots)
    manifest["training_input_population"]["train_rows_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="membership"):
        verify(manifest, {})
    training.write_text("x,y,Label\n-3,-3,a\n")
    with pytest.raises(ValueError, match="digest"):
        verify(manifest, {})
    assert len(frame) == 50


@pytest.mark.parametrize("policy", [{}, STRICT, {"provenance": {"enabled": False}}])
def test_reject_full_copy_and_partial_training_overlap(population, policy):
    frame, original, training, _, bind, verify = population
    training.write_bytes(original.read_bytes())
    with pytest.raises(ValueError, match="complete classification"):
        verify(bind(), policy)
    train, test = split(frame, policy)
    frame.iloc[np.append(train, test[:1])].to_csv(training, index=False)
    with pytest.raises(ValueError, match="independence"):
        verify(bind(), policy)


def test_validate_against_actual_run(population):
    *_, bind, verify = population
    verify(bind())
    with pytest.raises(ValueError, match="independence"):
        verify(bind(), {"evaluation": {"random_state": 2}})


def test_adaptive_validation_sources(population, capsys):
    _, original, _, _, bind, verify = population
    manifest = bind()
    manifest["validation_source_sha256"] = _digest(original)
    with pytest.raises(ValueError, match="Adaptive"):
        verify(manifest, {})
    manifest["validation_source_sha256"] = "b" * 64
    verify(manifest, {})
    assert "isolation is unknown" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Adaptive"):
        verify(manifest)
    manifest["generation_quality_recovery"] = {
        "validation_selection": {"policy_identity": {"validation_sha256": "a" * 64}}
    }
    with pytest.raises(ValueError, match="conflicting"):
        verify(manifest, {})


def test_legacy_absence_and_contradiction(population, capsys):
    *_, generated, bind, verify = population
    verify(None, {})
    assert "unknown" in capsys.readouterr().out
    with pytest.raises(ValueError, match="unknown"):
        verify(None)
    manifest = bind()
    report = generated.with_suffix(".quality.json")
    report.write_text('{"accepted": false}')
    with pytest.raises(ValueError, match="rejected"):
        describe_synthetic_source(generated)
    with pytest.raises(ValueError, match="quality"):
        verify(manifest, {})


def test_untrusted_manifest_path(population, tmp_path):
    *_, bind, verify = population
    manifest = bind()
    manifest["identity"]["source_path"] = str(tmp_path.parent / "outside.csv")
    manifest["sha256"] = sha256(json.dumps(manifest["identity"], sort_keys=True).encode()).hexdigest()
    with pytest.raises(ValueError, match="unavailable"):
        verify(manifest)


def test_natural_duplicates_and_generated_coincidences(capsys):
    train = np.array([[1, 2], [2, 3]])
    test = np.array([[1, 2], [3, 4], [5, 6]])
    test.flags.writeable = False
    lineage.check_selected(train, test, test[:1], STRICT)
    assert "also present in training" in capsys.readouterr().out
    lineage.check_selected(train, test, test[1:2], {})
    assert "origin is unknown" in capsys.readouterr().out
    with pytest.raises(ValueError, match="origin is unknown"):
        lineage.check_selected(train, test, test[1:2], STRICT)
    with pytest.raises(ValueError, match="complete holdout"):
        lineage.check_selected(train, test, test, {})
    with pytest.raises(ValueError, match="Invalid"):
        lineage.check_selected(train, test, [[np.nan, 0]], {})


def test_worker_checks_before_projection():
    train = np.array([[1, 2], [2, 3]])
    test = np.array([[3, 4], [5, 6]])
    resources = {"X_test": test[:, :1], "X_train": train[:, :1], "X_test_source": test, "X_train_source": train}
    audit = lineage.worker_audit(resources)
    audit.observe(np.array([[3, 9], [5, 9]]))
    lineage.finish_worker(audit, resources, STRICT)
    audit.observe(test)
    with pytest.raises(ValueError, match="complete holdout"):
        lineage.finish_worker(audit, resources, {})


def test_fixed_augmentation_ensemble_scope(capsys):
    lineage.check_ensemble(False, STRICT)
    lineage.check_ensemble(True, {})
    assert "inner folds" in capsys.readouterr().out
    with pytest.raises(ValueError, match="inner folds"):
        lineage.check_ensemble(True, STRICT)


def test_sidecar_races_do_not_change_persisted_keys(population):
    *_, generated, bind, verify = population
    manifest = bind()
    snapshots = verify(manifest)
    normal = describe_synthetic_source(generated)
    assert "_sidecars" not in normal
    manifest["validation_source_sha256"] = "e" * 64
    generated.with_suffix(".provenance.json").write_text(json.dumps(manifest))
    assert describe_synthetic_source(generated) == normal
    with pytest.raises(RuntimeError, match="changed"):
        lineage.assert_sources([generated], snapshots)


def test_label_inference_across_chunks():
    assert lineage._same_counts(Counter(["001", "a"]), {"001": 1, "a": 1})
    assert lineage._same_counts(Counter(["001", "2"]), {"1": 1, "2": 1})
    assert not lineage._same_counts(Counter(["1", "a"]), {"1": 2})


def test_combined_sources_share_destination_index(population):
    frame, original, _, generated, bind, _ = population
    generated.with_suffix(".provenance.json").write_text(json.dumps(bind()))
    loaded = []

    def load():
        loaded.append(True)
        return frame

    lineage.check_sources([generated, generated], [original], load, ["x", "y"], STRICT)
    assert loaded == [True]


def _cached_grid(config, original, generated):
    from utils.stacking import synthetic_cache
    from utils.stacking.cache_identity import ResumeCache, scientific_parameters, select_result

    config = synthetic_cache.bind(config, [original], [generated])
    row = {
        "experiment_mode": "original_training_augmented_training",
        "hyperparameters": '{"depth":4}',
        "n_features": 2,
        "features_list": ["x", "y"],
        **dict.fromkeys(["accuracy", "weighted_precision", "weighted_recall", "weighted_f1_score", "fpr", "fnr"], 0.5),
    }
    cache = ResumeCache({("key",): row})
    task = {
        "classifier_name": "Tree",
        "expected_n_features": 2,
        "expected_feature_names": ["x", "y"],
        "augmentation_ratio": 0.25,
    }

    def replay(policy):
        cache.synthetic_scope = synthetic_cache.scope(policy, [original], [generated])
        assert scientific_parameters(row["hyperparameters"]) == {"depth": 4}
        return select_result(cache, ("key",), task)

    return row, replay, config


def test_cached_legacy_and_qualified_replay(population, capsys):
    from utils.stacking import synthetic_cache

    _, original, _, generated, bind, verify = population
    row, replay, config = _cached_grid({}, original, generated)
    assert replay({}) is row
    assert "lacks verified" in capsys.readouterr().out
    with pytest.raises(ValueError, match="lacks verified"):
        replay(STRICT)
    verify(bind(), config)
    synthetic_cache.attach(row, config)
    with pytest.raises(ValueError, match="lacks verified"):
        replay(STRICT)
    assert replay({}) is row


def test_verified_cache_only_sidecar_evidence(population, monkeypatch):
    from utils.stacking import synthetic_cache

    _, original, _, generated, bind, verify = population
    config = dict(STRICT)
    row, replay, config = _cached_grid(config, original, generated)
    manifest = bind()
    verify(manifest, config)
    synthetic_cache.attach(row, config)
    assert replay(STRICT) is row
    manifest["generation_hardware"] = "unrelated"
    path = generated.with_suffix(".provenance.json")
    path.write_text(json.dumps(manifest))
    assert replay(STRICT) is row
    diagnostic = {**STRICT, "execution": {"cache_recovery_only": True}}
    monkeypatch.setattr(synthetic_cache, "describe_source_bytes", lambda *_: pytest.fail("opened raw input"))
    monkeypatch.setattr(lineage, "describe_source_bytes", lambda *_: pytest.fail("opened raw input"))
    assert replay(diagnostic) is row
    manifest["training_input_population"]["train_rows_sha256"] = "a" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="evidence changed"):
        replay({"execution": {"cache_recovery_only": True}})
    manifest["training_input_population"] = bind()["training_input_population"]
    manifest["validation_source_sha256"] = "b" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="evidence changed"):
        replay(diagnostic)


def test_cached_rejected_quality_always_fails(population):
    _, original, _, generated, _, _ = population
    _, replay, _ = _cached_grid({}, original, generated)
    generated.with_suffix(".quality.json").write_text('{"accepted": false}')
    with pytest.raises(ValueError, match="quality"):
        replay({})


def test_scope_is_not_a_training_parameter_or_snapshot(tmp_path):
    import pickle
    from copy import deepcopy
    from utils.stacking import synthetic_cache

    config = {"evaluation": {"random_state": 7}}
    scoped = synthetic_cache.bind(config, [tmp_path / "input.csv"], [tmp_path / "synthetic.csv"])
    assert json.dumps(scoped) == json.dumps(config)
    assert not hasattr(deepcopy(scoped), "synthetic_scope")
    assert pickle.loads(pickle.dumps(scoped)) == config
    assert b"input.csv" not in pickle.dumps(scoped)


@pytest.mark.parametrize("metadata_only", [True, False])
def test_cached_target_and_uniqueness_are_bound(population, metadata_only):
    from utils.stacking import synthetic_cache

    _, original, _, generated, bind, verify = population
    row, replay, config = _cached_grid(STRICT, original, generated)
    manifest = bind()
    verify(manifest, config)
    synthetic_cache.attach(row, config)
    policy = {**STRICT, "execution": {"cache_recovery_only": metadata_only}}
    assert replay(policy) is row
    path = generated.with_suffix(".provenance.json")
    path.write_text(json.dumps(dict(manifest, generation_output_label_col="other")))
    with pytest.raises(ValueError, match="evidence changed"):
        replay(policy)
    path.write_text(json.dumps(dict(manifest, generation_uniqueness={"verified": False})))
    with pytest.raises(ValueError, match="uniqueness"):
        replay(policy)


def test_cached_legacy_class_rejection(population):
    _, original, _, generated, _, _ = population
    _, replay, _ = _cached_grid({}, original, generated)
    generated.with_suffix(".quality.json").write_text('{"accepted":true,"classes":[{"accepted":false}]}')
    with pytest.raises(ValueError, match="quality"):
        replay({"execution": {"cache_recovery_only": True}})


def test_strict_generator_requires_identity_and_uniqueness(population):
    *_, bind, verify = population
    manifest = bind()
    manifest.pop("generation_uniqueness")
    with pytest.raises(ValueError, match="uniqueness"):
        verify(manifest)
    manifest = bind()
    manifest["population"].pop("generator_identity_kind")
    with pytest.raises(ValueError, match="identity"):
        verify(manifest)
    manifest["population"]["generator_sha256"] = "invalid"
    with pytest.raises(ValueError, match="digest"):
        verify(manifest, {})


def test_generator_holdout_opt_in_is_cli_only(monkeypatch, capsys):
    """Only an explicit compatibility invocation may use the exploratory output tree."""
    import stacking

    monkeypatch.setattr("sys.argv", ["stacking.py", "--allow-generator-holdout", "--stacking-results-dir", "Custom"])
    args = stacking.parse_cli_args()
    config = stacking.merge_configs(stacking.get_default_config(), {}, args)
    settings = config["stacking"]
    printed = capsys.readouterr()
    assert "Exploratory results only" in printed.err
    assert "Exploratory results only" not in printed.out
    assert settings["_allow_generator_holdout"] is True
    assert settings["results_dir"] == "Custom/GeneratorHoldout"
    assert settings["augmentation_comparison_filename"].startswith("GeneratorHoldout-")
    monkeypatch.setattr("sys.argv", ["stacking.py"])
    ordinary = stacking.merge_configs(
        stacking.get_default_config(), {"stacking": {"_allow_generator_holdout": True}}, stacking.parse_cli_args()
    )
    assert "_allow_generator_holdout" not in ordinary["stacking"]
    assert ordinary["stacking"]["results_dir"] == "Stacking"
    monkeypatch.setattr("sys.argv", ["stacking.py", "--allow-generator"])
    with pytest.raises(SystemExit, match="2"):
        stacking.parse_cli_args()


def test_generator_holdout_legacy_replay(population, capsys):
    """Legacy full-source training requires renewed consent even after a sidecar disappears."""
    from utils.stacking import synthetic_cache

    _, original, _, generated, _, verify = population
    identity = {"source_path": str(original), "settings": {"seed": 42}}
    manifest = {"identity": identity, "sha256": sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()}
    with pytest.raises(ValueError, match="includes the classification holdout"):
        verify(manifest, {})
    with pytest.raises(ValueError, match="strict provenance"):
        synthetic_cache.configure_exploration({**STRICT, "stacking": {}})
    config: dict[str, dict[str, str | bool]] = {"stacking": {}}
    synthetic_cache.configure_exploration(config)
    row, replay, scoped = _cached_grid(config, original, generated)
    verify(manifest, scoped)
    synthetic_cache.attach(row, scoped)
    audit = json.loads(row["hyperparameters"])["effective_training_configuration"]
    assert audit["generator_holdout_allowed"] is True
    assert replay(config) is row
    assert "Exploratory use only" in capsys.readouterr().out
    generated.with_suffix(".provenance.json").unlink()
    for policy in ({}, STRICT):
        with pytest.raises(ValueError, match="holdout policy"):
            replay(policy)


def test_generator_holdout_keeps_integrity_guards(population):
    """Explicit consent cannot waive modern evidence, corruption or selected-row checks."""
    from utils.stacking import synthetic_cache

    _, original, training, _, bind, verify = population
    config: dict[str, dict[str, str | bool]] = {"stacking": {}}
    synthetic_cache.configure_exploration(config)
    training.write_bytes(original.read_bytes())
    with pytest.raises(ValueError, match="complete classification"):
        verify(bind(), config)
    with pytest.raises(ValueError, match="descriptor"):
        verify({"identity": {"source_path": str(original)}, "sha256": "0" * 64}, config)
    test = np.arange(10).reshape(5, 2)
    with pytest.raises(ValueError, match="complete holdout"):
        lineage.check_selected(test + 10, test, test, config)
