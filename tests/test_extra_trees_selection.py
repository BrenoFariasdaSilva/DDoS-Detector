"""Regression coverage for Extra Trees ranked artifacts across request sizes."""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

import extratrees
import stacking
from utils.hpo_features import select_extra_trees
from utils.stacking.cache_identity import select_result
from utils.stacking.planning import build_feature_process_metadata


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(stacking, "send_exception_via_telegram", lambda *args: None)


def ranking(width, count):
    names = [f"x{i}" for i in reversed(range(width))]
    return pd.DataFrame(
        {
            "feature_name": names,
            "importance_rank": np.arange(1, width + 1),
            "extra_trees_importance": np.arange(width, 0, -1) / (width * (width + 1) / 2),
            "selected": np.arange(width) < count,
            "original_feature_index": list(reversed(range(width))),
            "actual_selected_feature_count": count,
            "configured_selected_feature_count": count,
            "eligible_feature_count": width,
            "source_feature_count": width,
            "best_features": json.dumps(names[:count]),
        }
    )


def load(tmp_path, frame, combined=False):
    source = tmp_path / "data.csv"
    source.touch()
    path = tmp_path / "Feature_Analysis/Extra_Trees/Extra_Trees_Results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    cfg = {
        "stacking": {"combined_files_evaluation": combined},
        "extra_trees": {"selection": {"n_features_to_select": 20}},
    }
    return stacking.extract_extra_trees_features(str(source), config=cfg)


@pytest.mark.parametrize("width,count", [(80, 20), (40, 20), (15, 10), (15, 15), (8, 8), (5, 3), (1, 1), (32, 25)])
@pytest.mark.parametrize("combined", [False, True])
def test_evaluation(tmp_path, width, count, combined):
    frame = ranking(width, count).iloc[::-1].copy()
    frame["dataset_path"] = str(tmp_path if combined else tmp_path / "data.csv")
    frame["dataset"] = Path(frame.dataset_path.iloc[0]).stem
    selected = load(tmp_path, frame, combined)
    schema = [f"x{i}" for i in range(width)]
    assert selected == schema[::-1][:count] == select_extra_trees(frame, {})
    ga, rfe, names = stacking.sanitize_and_verify_feature_selections(["x0"], ["x0"], selected, schema, config={})
    assert ga == rfe == ["x0"]
    worker = build_feature_process_metadata(schema, ga, 1, rfe, names)["Extra Trees Features"]
    data = np.arange(24 * width).reshape(24, width)
    matrix, columns = stacking.get_feature_subset(data, names, schema)
    assert columns == worker["feature_names"] == selected
    assert matrix.shape == (24, count)
    np.testing.assert_array_equal(matrix, data[:, worker["indices"]])
    model = DecisionTreeClassifier(random_state=42).fit(matrix, np.arange(24) % 2)
    assert model.n_features_in_ == worker["feature_count"] == count
    mode = "combined_files" if combined else "separate_files"
    row = stacking.build_classifier_result_entry(
        type(model).__name__,
        str(tmp_path / "data.csv"),
        mode,
        None,
        "Extra Trees Features",
        "Individual",
        "Decision Tree",
        "Original",
        "selection",
        "Original",
        0.0,
        matrix.shape[1],
        24,
        0,
        (0.5,) * 7 + (None, 0.5, None),
        columns,
        effective_hyperparameters=stacking.serialize_effective_estimator_parameters(model),
    )
    assert row["execution_mode"] == mode
    assert row["n_features"] == count and row["features_list"] == selected
    key = ("Extra Trees Features",)
    task = dict(expected_n_features=count, expected_feature_names=names, classifier_name="Decision Tree")
    assert select_result({key: row}, key, task) is row
    assert select_result({key: row}, key, dict(task, expected_feature_names=["other", *names[1:]])) is None


@pytest.mark.parametrize("count", [3, 25])
def test_legacy(tmp_path, count):
    frame = ranking(30, count).iloc[:, :4]
    assert load(tmp_path, frame) == frame.feature_name.tolist()[:count]


@pytest.mark.parametrize("width,requested", [(1, 20), (8, 20), (15, 20), (25, 20), (30, 25), (15, 3)])
def test_generation(tmp_path, width, requested):
    cfg = extratrees.get_default_config()
    cfg["extra_trees"]["selection"]["n_features_to_select"] = requested
    cfg["extra_trees"]["model"]["n_estimators"] = 3
    data = pd.DataFrame({f"x{i}": np.arange(40) + i for i in range(width)})
    data["Timestamp"] = np.arange(40)
    data["__stacking_lstm_row_order"] = np.arange(40)
    data["Source_IP"] = np.arange(40)
    data["Label"] = np.arange(40) % 2
    train, y, _, _, columns, metadata = extratrees.prepare_training_data(data, cfg)
    assert columns == [f"x{i}" for i in range(width)]
    ranked, elapsed, params, _ = extratrees.fit_extra_trees_rankings(train, y, columns, cfg)
    now = datetime.datetime.now(datetime.timezone.utc)
    result = extratrees.build_results_dataframe(
        ranked, cfg, str(tmp_path / "data.csv"), params, elapsed, 0, {}, {}, "cv", metadata, now, now
    )
    assert result.configured_selected_feature_count.eq(requested).all()
    assert result.actual_selected_feature_count.eq(min(width, requested)).all()
    assert load(tmp_path, result) == ranked.feature_name.tolist()[:requested]


@pytest.mark.parametrize(
    "column,value",
    [
        ("feature_name", "x1"),
        ("feature_name", " "),
        ("feature_name", "Label"),
        ("feature_name", "Flow ID"),
        ("feature_name", "__stacking_lstm_row_order"),
        ("selected", "maybe"),
        ("importance_rank", 1),
        ("importance_rank", 1.5),
        ("extra_trees_importance", float("inf")),
        ("actual_selected_feature_count", 4),
        ("configured_selected_feature_count", 4),
        ("source_feature_count", 2),
        ("eligible_feature_count", 6),
        ("original_feature_index", 1),
        ("dataset", "wrong"),
        ("dataset_path", "wrong.csv"),
        ("best_features", "[]"),
        ("target_column", "x4"),
        ("excluded_columns", '["x4"]'),
    ],
)
def test_invalid(tmp_path, column, value):
    frame = ranking(5, 3).astype(object)
    if column in frame:
        frame.loc[1, column] = value
    else:
        frame[column] = value
    with pytest.raises(ValueError):
        load(tmp_path, frame)


def test_empty_or_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        stacking.extract_extra_trees_features(str(tmp_path / "data.csv"), config={})
    with pytest.raises(ValueError):
        load(tmp_path, ranking(3, 0))


@pytest.mark.parametrize("selected", [["x0", "missing"], ["missing"], ["x0", "x0"]])
def test_invalid_schema(selected):
    with pytest.raises(ValueError):
        stacking.sanitize_and_verify_feature_selections(None, None, selected, ["x0"], config={})
    with pytest.raises(ValueError):
        build_feature_process_metadata(["x0"], None, None, None, selected)


def test_legacy_flags_and_counts(tmp_path):
    frame = ranking(5, 3)
    frame["selected"] = ["yes", "selected", "1", "not selected", "no"]
    assert load(tmp_path, frame) == ["x4", "x3", "x2"]
    with pytest.raises(ValueError, match="flags"):
        select_extra_trees(frame, {})
    frame["configured_selected_feature_count"] = 20
    with pytest.raises(ValueError, match="counts"):
        load(tmp_path, frame)


def test_mixed_dataset_and_sibling(tmp_path):
    frame = ranking(5, 3)
    frame["dataset_path"] = str(tmp_path / "other.csv")
    with pytest.raises(ValueError, match="belong"):
        load(tmp_path, frame)
    frame.loc[0, "dataset_path"] = str(tmp_path / "data.csv")
    with pytest.raises(ValueError, match="inconsistent"):
        load(tmp_path, frame)


def test_corrupt_csv(tmp_path):
    path = tmp_path / "Feature_Analysis/Extra_Trees/Extra_Trees_Results.csv"
    path.parent.mkdir(parents=True)
    for data in (b"", b"feature_name,selected\n\"unfinished", b"\xff\xfe"):
        path.write_bytes(data)
        with pytest.raises(ValueError):
            stacking.extract_extra_trees_features(str(tmp_path / "data.csv"), config={})


def test_no_eligible_features():
    with pytest.raises(ValueError, match="eligible"):
        extratrees.prepare_training_data(pd.DataFrame({"Timestamp": [1, 2], "Label": [0, 1]}), {})


@pytest.mark.parametrize("value", [0, -1, 2.5, True])
def test_invalid_request(value):
    cfg = extratrees.get_default_config()
    cfg["extra_trees"]["selection"]["n_features_to_select"] = value
    with pytest.raises(ValueError):
        extratrees.validate_config(cfg)
    with pytest.raises(ValueError):
        stacking.extract_extra_trees_features("sample.csv", config=cfg)


def test_duplicate_headers_and_ambiguous_predictors(tmp_path):
    frame = ranking(3, 1)
    with pytest.raises(ValueError):
        load(tmp_path, pd.concat([frame, frame[["selected"]]], axis=1))
    with pytest.raises(ValueError, match="Ambiguous"):
        stacking.sanitize_and_verify_feature_selections(None, None, ["x0"], ["x0", "X0"], config={})
