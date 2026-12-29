"""Exercise HPO training and import boundaries without any external data."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from utils import hpo_protocol as protocol
from utils.hpo_features import canonical, digest, prepare_dataset, resolve_representation
from utils.hpo_search import run_search
from utils.hpo_stacking import select_scoped_rows


@pytest.fixture
def study(tmp_path):
    """Include a gap in source coordinates and a legitimate numerical y."""
    path = tmp_path / "table.csv"
    data = pd.DataFrame({"x": range(201), "y": np.arange(201) % 7, "label": np.arange(201) % 2})
    data.loc[12, "x"] = np.nan
    data.to_csv(path, index=False)
    return prepare_dataset(path, 0.75)


def search(data, *, parallel=False, reuse=False):
    root = data.path.parent
    return run_search(
        data,
        resolve_representation(data, "full"),
        "Decision Tree",
        DecisionTreeClassifier(random_state=42),
        [{"max_depth": n} for n in (1, 2)],
        lambda model, y, pred, x: {"f1_score": f1_score(y, pred, average="weighted")},
        root / "cache",
        root / "models",
        root / "scores.csv",
        "fixture",
        n_jobs=2,
        parallel_trials=parallel,
        skip_existing=reuse,
        progress=lambda _: None,
    )


def consume(data, row, policy="strict"):
    features = list(data.X)
    return select_scoped_rows(
        data.path,
        pd.read_csv(data.path).dropna(),
        features,
        {"Full Features": features},
        [row],
        {"stacking": {"combined_files_evaluation": False}, "provenance": {"policy": policy}},
        {"Decision Tree": DecisionTreeClassifier(random_state=42)},
        results_path=data.path.parent / "scores.csv",
    )[0]


def receipt(data, row):
    return protocol.receipt_path(data.path.parent / "scores.csv", row["experiment_id"])


def test_untouched_holdout_and_seeded_parallel_equivalence(study, monkeypatch):
    monkeypatch.setattr("utils.hpo_search.available_jobs", lambda _: 2)
    assert list(study.X) == ["x", "y"]
    first = search(study)
    assert consume(study, first)
    proof = json.loads(receipt(study, first).read_text())
    assert proof["budget"] == 2 and len(proof["folds"]) == 10
    assert proof["held_out_test_used"] is False
    # Preserve a fixed partition, change only held-out observations and use an independent cache.
    other = study.path.parent / "perturb"
    other.mkdir()
    frame = pd.read_csv(study.path)
    frame.loc[study.X.index[study.test], ["x", "y"]] = -100000
    frame.to_csv(other / study.path.name, index=False)
    changed = prepare_dataset(other / study.path.name, 0.75)
    np.testing.assert_array_equal(changed.train, study.train)
    second = search(changed, parallel=True)
    again = json.loads(receipt(changed, second).read_text())
    assert second["experiment_id"] != first["experiment_id"]
    assert second["best_params"] == first["best_params"]
    for key in ("folds", "scores", "winner"):
        assert again[key] == proof[key]


@pytest.mark.parametrize("role", ["sample", "train", "test", "fold"])
def test_overlapping_rows_are_rejected_before_recovery(study, role):
    row = search(study)
    original = receipt(study, row).read_bytes()
    if role == "fold":
        folds = list(study.folds)
        a, b = folds[0]
        a[0] = b[0]
        study.folds = folds
    else:
        values = getattr(study, role).copy()
        values[0] = study.train[0] if role == "test" else study.test[0]
        setattr(study, role, values)
    with pytest.raises(ValueError, match="membership"):
        search(study, reuse=True)
    assert receipt(study, row).read_bytes() == original


@pytest.mark.parametrize("policy", ["compatibility", "strict"])
@pytest.mark.parametrize("change", ["winner", "score", "sample_rows_sha256", "folds_sha256", "holdout", "budget"])
def test_contradictions_never_become_historical_unknowns(study, policy, change):
    row = search(study)
    if change == "winner":
        row["best_params"] = canonical({"max_depth": 3 - json.loads(row["best_params"])["max_depth"]})
    elif change == "score":
        row["best_cv_f1_score"] = -1
    elif change == "holdout":
        row["held_out_test_used"] = "true"
    elif change == "budget":
        row["n_trials"] += 1
    else:
        identity = json.loads(row["experiment_identity"])
        identity["dataset"][change] = "a" * 64
        row.update(
            experiment_id=digest(identity),
            experiment_identity=canonical(identity),
            feature_set_identity=digest({k: identity[k] for k in ("dataset", "representation")}),
        )
    with pytest.raises(ValueError, match="HPO"):
        consume(study, row, policy)


def test_previous_table_and_trial_reuse(study, capsys, monkeypatch):
    row = search(study)
    path = receipt(study, row)
    previous = path.read_bytes()
    path.unlink()
    assert consume(study, row, "compatibility")
    assert "winning trial unverified" in capsys.readouterr().out
    with pytest.raises(ValueError, match="Strict"):
        consume(study, row)
    monkeypatch.setattr("utils.hpo_search.fit_pipeline", lambda *_a, **_kw: pytest.fail("unexpected fit"))
    assert search(study, reuse=True)["experiment_id"] == row["experiment_id"]
    assert path.read_bytes() == previous
    path.write_text("{}")
    with pytest.raises(ValueError, match="receipt"):
        consume(study, row, "compatibility")
    with pytest.raises(ValueError, match="conflict"):
        search(study, reuse=True)
    assert path.read_text() == "{}"


def test_legacy_policy(capsys):
    protocol.check_legacy({}, {})
    assert "unverified" in capsys.readouterr().out
    for field, value in (("held_out_test_used", "True"), ("random_state", "17"), ("test_size", "0.1")):
        with pytest.raises(ValueError):
            protocol.check_legacy({field: value}, {})
    with pytest.raises(ValueError, match="Strict"):
        protocol.check_legacy({}, {"provenance": {"policy": "strict"}})


def test_target_contract_and_configuration(tmp_path, capsys):
    import hyperparameters_optimization as hpo

    path = Path(tmp_path) / "sensors.csv"
    pd.DataFrame({"state": ["up", "down"] * 60, "x": range(120), "y": np.arange(120) % 5}).to_csv(path, index=False)
    parser = hpo.build_cli_parser()
    cfg = {"dataset": {"target_column": "missing"}}
    with pytest.raises(ValueError, match="missing"):
        prepare_dataset(path, config=cfg)
    parsed = parser.parse_args(["--target-column", "state", "--target-column", "state"])
    effective = hpo.apply_cli_overrides_to_cfg(cfg, parsed)
    data = prepare_dataset(path, config=effective)
    assert list(data.X) == ["x", "y"] and data.identity["target"] == "state"
    assert "method=CLI fallback=False" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        parser.parse_args(["--target-column", "x", "--target-column", "state"])
    yaml_data = prepare_dataset(path, config={"dataset": {"target_column": "state"}})
    assert yaml_data.identity == data.identity
    assert "method=YAML" in capsys.readouterr().out


@pytest.mark.parametrize("invalid", [-1, 2, "nan", "inf", True])
def test_missing_receipt_cannot_hide_invalid_score(study, invalid):
    row = search(study)
    receipt(study, row).unlink()
    with pytest.raises(ValueError, match="HPO validation score"):
        consume(study, dict(row, best_cv_f1_score=invalid), "compatibility")


def test_legacy_conflicting_role_and_source(study):
    with pytest.raises(ValueError, match="overlaps"):
        protocol.check_legacy({"train_rows_sha256": "a" * 64, "test_rows_sha256": "a" * 64}, {})
    with pytest.raises(ValueError, match="digest mismatch"):
        protocol.check_legacy({"source_sha256": "c" * 64}, {}, study.path)


def test_symlinked_receipt_directory_cannot_receive_lock_or_proof(study, tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    (tmp_path / "scores.csv.selection").symlink_to(external, target_is_directory=True)
    with pytest.raises(ValueError, match="receipt path"):
        search(study)
    assert list(external.iterdir()) == []
