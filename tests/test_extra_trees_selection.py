"""Regression coverage for Extra Trees ranked artifacts across request sizes."""

import datetime
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

import extratrees
import stacking
from utils.extra_trees_artifact import validate_dataset
from utils.stacking import cache_recovery
from utils.stacking.extra_trees_resolution import ranking_scope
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


@pytest.fixture
def partition(tmp_path):
    root = tmp_path / "checkout with spaces/Datasets/Traffic/Day A"
    root.mkdir(parents=True)
    for name in ("TFTP.csv", "DrDoS_DNS.csv", "Third.csv"):
        (root / name).write_text("x4,x3,x2,x1,Label\n0,1,2,3,A\n")
    return root


def export(directory, owner, count=2, **overrides):
    path = directory / "Feature_Analysis/Extra_Trees/Extra_Trees_Results.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = ranking(5, count).assign(dataset_path=str(owner), dataset=Path(owner).stem)
    frame.assign(**overrides).iloc[::-1].to_csv(path, index=False)
    return path


@pytest.mark.parametrize("order", list(permutations(["TFTP.csv", "DrDoS_DNS.csv", "Third.csv"])))
def test_combined_transfer_and_recovery(partition, order, monkeypatch):
    paths = [partition / name for name in order]
    export(partition, "Datasets/Traffic/Day A/DrDoS_DNS.csv")
    monkeypatch.chdir(partition.parent)
    cfg = {"stacking": {"feature_sets_config": dict(use_full=True, use_ga=False, use_pca=False, use_rfe=False)}}
    schema = ["x1", "x2", "x3", "x4"]
    with ranking_scope("combined_files", paths) as evidence:
        selected = stacking.load_feature_selection_results(str(paths[0]), config=cfg)[3]
    assert selected == ["x4", "x3"]
    assert evidence["source"] == "DrDoS_DNS.csv" and evidence["resolution"] == "individual-to-combined"
    for reference in (partition, paths[0]):
        with ranking_scope("combined_files", paths) as recovered:
            _, metadata, basis = cache_recovery._features(str(reference), cfg, schema, stacking)
        assert recovered == evidence
        assert metadata["Extra Trees Features"]["indices"] == [3, 2]
        assert basis[3] == selected
    data = np.arange(40).reshape(10, 4)
    sets = stacking.assemble_feature_sets(
        data[:7],
        data[7:],
        schema,
        None,
        None,
        None,
        selected,
        str(partition),
        cfg["stacking"]["feature_sets_config"],
        cfg,
    )
    train, test, names = sets["Extra Trees Features"]
    assert names == selected
    np.testing.assert_array_equal(train, data[:7, [3, 2]])
    np.testing.assert_array_equal(test, data[7:, [3, 2]])


def test_separate_transfer_and_strict_hpo(partition):
    target = partition / "TFTP.csv"
    path = export(partition, partition / "DrDoS_DNS.csv")
    with ranking_scope("separate_files") as evidence:
        assert stacking.extract_extra_trees_features(
            str(target), {"stacking": {"combined_files_evaluation": True}}
        ) == ["x4", "x3"]
    assert evidence["resolution"] == "sibling" and evidence["requested"] == target.name
    with pytest.raises(ValueError, match="belong"):
        validate_dataset(pd.read_csv(path), target)
    with ranking_scope("combined_files", [target]), pytest.raises(ValueError, match="belong"):
        stacking.extract_extra_trees_features(str(target), {})


@pytest.mark.parametrize("mode", ["combined_files", "separate_files"])
def test_precedence_and_invalid_exact(partition, mode):
    target = partition / "TFTP.csv"
    owner = partition if mode == "combined_files" else target
    export(partition, partition / "DrDoS_DNS.csv")
    exact = export(partition.parent, owner, 3)
    with ranking_scope(mode) as evidence:
        assert stacking.extract_extra_trees_features(str(target), {}) == ["x4", "x3", "x2"]
        assert evidence["resolution"] == "exact" and evidence["source"] == owner.name
        export(partition.parent, owner, 3, selected="invalid")
        with pytest.raises(ValueError, match="flags"):
            stacking.extract_extra_trees_features(str(target), {})
        exact.write_bytes(b'"unterminated')
        with pytest.raises(ValueError):
            stacking.extract_extra_trees_features(str(target), {})
        export(partition.parent, owner, 3)
        export(partition, owner, 2)
        with pytest.raises(ValueError, match="Conflicting"):
            stacking.extract_extra_trees_features(str(target), {})


@pytest.mark.parametrize("reverse", [True, False])
def test_source_identity_tie_break(partition, reverse):
    target = partition / "TFTP.csv"
    first, second = (partition, partition.parent) if reverse else (partition.parent, partition)
    export(first, partition / "Third.csv", 3)
    export(second, partition / "DrDoS_DNS.csv")
    for name in ("backup", "archive", "temp"):
        export(partition / name, target, 4)
    assert stacking.extract_extra_trees_features(str(target), {}) == ["x4", "x3"]


@pytest.mark.parametrize("location", ["Traffic/Day B", "Traffic/Day A extra", "Other/Day A", "Traffic"])
def test_unrelated_owner(partition, location):
    outside = partition.parent.parent / location / "TFTP.csv"
    outside.parent.mkdir(parents=True, exist_ok=True)
    outside.touch()
    export(partition, outside)
    with pytest.raises(ValueError, match="belong"):
        stacking.extract_extra_trees_features(str(partition / "TFTP.csv"), {})


@pytest.mark.parametrize("scenario", ["escape", "dangling", "traversal", "ignored", "filter", "mixed", "artifact"])
def test_unverified_members(partition, scenario):
    target = partition / "TFTP.csv"
    other = partition.parent / "outside.csv"
    other.touch()
    source = partition / "Third.csv"
    settings: dict = {}
    if scenario in ("escape", "dangling"):
        source.unlink()
        source.symlink_to(other if scenario == "escape" else partition / "absent.csv")
    if scenario == "traversal":
        source = partition / "../outside.csv"
    if scenario == "ignored":
        settings["ignore_files"] = [source.name]
    if scenario == "filter":
        settings["match_filenames_to_process"] = [target.name]
    path = export(partition, source)
    if scenario == "artifact":
        path.rename(other)
        path.symlink_to(other)
    inputs = [target, other] if scenario == "mixed" else None
    with ranking_scope("combined_files", inputs), pytest.raises(ValueError):
        stacking.extract_extra_trees_features(str(target), {"stacking": settings})


def test_transfer_requires_complete_schema(partition):
    export(partition, partition / "Third.csv")
    names = stacking.extract_extra_trees_features(str(partition / "TFTP.csv"), {})
    with pytest.raises(ValueError, match="Missing"):
        stacking.sanitize_and_verify_feature_selections(None, None, names, ["x4"], config={})


def test_configured_producer_location_and_redundant_paths(partition, monkeypatch):
    target = partition / "TFTP.csv"
    monkeypatch.chdir(partition.parent)
    configured = partition / "exports with spaces"
    configured.mkdir()
    export(partition, partition / "Third.csv").rename(configured / "ranking.csv")
    export(partition, "Day A/../Day A/TFTP.csv", 3).rename(partition / "Feature_Analysis/Extra_Trees/ranking.csv")
    cfg = {"extra_trees": {"export": {"results_dir": configured.name, "results_filename": "ranking.csv"}}}
    assert stacking.extract_extra_trees_features(str(target), cfg) == ["x4", "x3", "x2"]


@pytest.mark.parametrize("name", ["ranking.tmp.csv", "other.bak.csv", "test_data_augmented.csv", ".hidden.csv"])
def test_non_input_files(partition, name):
    source = partition / name
    source.touch()
    export(partition, source)
    with pytest.raises(ValueError, match="belong"):
        stacking.extract_extra_trees_features(str(partition / "TFTP.csv"), {})


def test_legacy_combined_skipped_source(partition, monkeypatch):
    def process(path, config):
        if Path(path).name == "Third.csv":
            return None
        return pd.read_csv(path), "Label", ["x4", "x3", "x2", "x1"]

    monkeypatch.setattr(stacking, "process_single_file", process)
    paths = [str(partition / name) for name in ("TFTP.csv", "DrDoS_DNS.csv", "Third.csv")]
    cfg = {"execution": {"process_entire_dataset": True}}
    frame, reference, files = stacking.combine_dataset_if_needed(paths, config=cfg)
    assert frame.attrs["combined_inputs"] == tuple(paths[:2])
    export(partition, partition / "Third.csv")
    with pytest.raises(ValueError, match="belong"):
        stacking.process_single_file_evaluation(files[0], frame, reference, config=cfg)


@pytest.mark.parametrize("mode", ["combined_files", "separate_files"])
@pytest.mark.parametrize("space", ["", " ", "\t"])
def test_duplicate_ownership_cannot_hide_exact(partition, mode, space):
    target = partition / "TFTP.csv"
    export(partition, partition / "Third.csv")
    exact = partition if mode == "combined_files" else target
    path = export(partition.parent, exact)
    path.write_text(f"dataset_path{space},dataset_path{space}\n{partition.parent / 'outside.csv'},{exact}\n")
    with ranking_scope(mode), pytest.raises(ValueError, match="Duplicate"):
        stacking.extract_extra_trees_features(str(target), {})


def test_linked_partition_and_manifest_escape(partition):
    alias = partition.parent / "Day B"
    alias.symlink_to(partition, target_is_directory=True)
    export(partition, partition / "Third.csv")
    with pytest.raises(ValueError, match="Unsafe"):
        stacking.extract_extra_trees_features(str(alias / "TFTP.csv"), {})
    with ranking_scope("combined_files", [alias / "Third.csv"]), pytest.raises(ValueError, match="Unsafe"):
        stacking.extract_extra_trees_features(str(partition / "TFTP.csv"), {})


def test_separate_rankings_do_not_share_timing(partition):
    first = partition / "TFTP.csv"
    second = partition / "Third.csv"
    export(partition, first, elapsed_run_time=160)
    export(partition.parent, second)
    config = {"stacking": {"feature_selection_runtime_s_by_feature_set": {"ga": 12}}}
    for source, expected in [(first, 160), (second, None)]:
        stacking.extract_extra_trees_features(str(source), config)
        assert stacking.read_feature_selection_runtime(config, "Extra Trees Features") == expected
        assert stacking.read_feature_selection_runtime(config, "GA Features") == 12
