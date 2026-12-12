"""Exercise read-only augmentation pairing through discovered canonical cache files."""

import csv
import json

import pytest

from Dashboards.catalog import discover
from Dashboards.research import augmentation_pairs
from Dashboards.research.augmentation_pairs import load_pairs
from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION


def _record(percent=0, **changes):
    """Model the producer's combined evaluation identity with a tiny training population."""
    record = {
        "experiment_run": 1,
        "experiment_mode": "original_training_augmented_training" if percent else "original_only",
        "execution_mode": "combined_files",
        "data_source": f"TrainingAugmented@{percent}%_CombinedFiles" if percent else "Original Combined Files",
        "dataset": "Example",
        "attack_types_combined": '["A","B"]',
        "augmentation_ratio": percent / 100,
        "feature_selection_enabled": True,
        "hyperparameters_enabled": False,
        "data_augmentation_enabled": bool(percent),
        "hyperparameter_mode": "Default Hyperparameters",
        "feature_set": "GA Features",
        "classifier_type": "Individual",
        "model_name": "RF",
        "model": "RandomForestClassifier",
        "n_features": 2,
        "n_samples_train": 100 + percent,
        "n_samples_test": 25,
        "features_list": '["a","b"]',
        "hyperparameters": '{"random_state":42,"n_jobs":1}',
        "cv_method": "StratifiedKFold(n_splits=10)",
        "accuracy": "0.9132456789123456",
        "weighted_f1_score": "0.8",
        "weighted_precision": "0.79",
        "weighted_recall": "0.8",
        "fpr": "0.2",
        "fnr": "0.2",
        "cache_schema_version": CACHE_SCHEMA_VERSION,
    }
    return {**record, **changes}


def _write(root, *records, run=1, dataset="Example"):
    directory = root / dataset / "Stacking" / "Cache_Results"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"Cache-{dataset}-Stacking_Classifiers_Results_Run_{run}.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CACHE_COLUMNS)
        writer.writeheader()
        writer.writerows(records)
    return path


def _read(root):
    return load_pairs(root, discover(root).artifacts)


def test_discovery_and_refresh_read_only(tmp_path):
    """Ignore exports and backups while preserving missing, zero and precise scores."""
    assert _read(tmp_path) == ([], [], [])
    path = _write(tmp_path, _record(augmentation_ratio=0))
    path.with_suffix(".csv.bak").write_bytes(path.read_bytes())
    path.with_name("Stacking_Classifiers_CombinedFiles_Results_Run_1.csv").write_bytes(path.read_bytes())
    rows, ratios, audit = _read(tmp_path)
    assert len(rows) == 1 and rows[0]["candidates"] == {} and ratios == audit == []
    _write(
        tmp_path,
        _record(),
        _record(100),
        _record(10, weighted_f1_score="0", accuracy=""),
        _record(75, augmentation_ratio="75%", hyperparameters='{"n_jobs":4,"random_state":42}'),
    )
    _write(tmp_path, _record(experiment_run=10), run=10)
    before = {file.name: file.read_bytes() for file in path.parent.iterdir()}
    rows, ratios, audit = _read(tmp_path)
    assert not audit and ratios == ["10%", "75%", "100%"]
    by_run = {row["baseline"]["experiment_run"]: row for row in rows}
    assert set(by_run) == {1, 10}
    assert by_run[10]["candidates"] == {}
    assert set(by_run[1]["candidates"]) == set(ratios)
    assert by_run[1]["baseline"]["accuracy"] == "0.9132456789123456"
    assert by_run[1]["candidates"]["10%"]["weighted_f1_score"] == "0"
    assert by_run[1]["candidates"]["10%"]["accuracy"] == ""
    assert before == {file.name: file.read_bytes() for file in path.parent.iterdir()}


@pytest.mark.parametrize(
    "changes",
    [
        {"dataset": "Other"},
        {"model": "AnotherEstimator"},
        {"experiment_run": 2},
        {"hyperparameters_enabled": True, "hyperparameter_mode": "Optimized Hyperparameters"},
        {"hyperparameters": '{"random_state":43}'},
        {"features_list": '["b","a"]'},
        {"attack_types_combined": '["A","C"]'},
        {"n_samples_train": 100},
        {"n_samples_train": 126},
        {"n_samples_test": 24},
        {"cv_method": "another split"},
        {"augmentation_ratio": "NaN"},
        {"augmentation_ratio": "inf"},
        {"augmentation_ratio": "-0.25"},
        {"experiment_mode": "original_training_augmented_testing"},
        {"data_source": "TrainingAugmented@50%_CombinedFiles"},
        {"per_class_f1_scores": '[{"class_label":"unrelated","f1_score":1}]'},
        {"features_list": "unparseable"},
        {"hyperparameters": "[]"},
        {"hyperparameters_enabled": "unknown"},
    ],
)
def test_reject_incompatible_candidates(tmp_path, changes):
    """Never let similar display labels override contradictory scientific evidence."""
    _write(tmp_path, _record(), _record(25, **changes))
    rows, _, audit = _read(tmp_path)
    assert len(rows) == 1 and rows[0]["candidates"] == {}
    assert len(audit) == 1 and "row 3" in audit[0]


def test_unmatched_and_conflicts(tmp_path):
    """Reject conflicts, including candidates compatible with multiple training populations."""
    _write(tmp_path, _record(25))
    rows, ratios, audit = _read(tmp_path)
    assert not rows and ratios == ["25%"] and "unmatched" in audit[0]
    _write(tmp_path, _record(), _record(25), _record(25, accuracy=0.85), _record(50))
    rows, _, audit = _read(tmp_path)
    assert len(rows) == 1 and set(rows[0]["candidates"]) == {"50%"} and "conflict" in audit[0]
    _write(tmp_path, _record(), _record(n_samples_train=101), _record(25))
    rows, _, audit = _read(tmp_path)
    assert len(rows) == 2 and all(not row["candidates"] for row in rows) and "ambiguous" in audit[0]
    _write(tmp_path, _record(), _record(25), _record(25, n_samples_train=123))
    rows, _, audit = _read(tmp_path)
    assert len(rows) == 1 and not rows[0]["candidates"] and "conflict" in audit[0]


def test_sequence_source_population(tmp_path):
    """Window counts can differ from source counts by distinct group boundaries."""

    def sequence(percent, count):
        params = {
            "sequence_source_row_count": 100 + percent,
            "mixed_label_windows": percent,
            "trusted_sequence_input": True,
            "chronological_field": "row_order",
            "group_fields": ["source_file"],
            "sequence_length": 8,
        }
        return _record(
            percent,
            model="LSTMClassifier",
            model_name="LSTM",
            n_samples_train=count,
            hyperparameters=json.dumps(params),
        )

    _write(tmp_path, sequence(0, 79), sequence(25, 100))
    rows, _, audit = _read(tmp_path)
    assert not audit and rows[0]["candidates"]["25%"]["n_samples_train"] == 100


def test_snapshot_change_and_invalid_schema(tmp_path, monkeypatch):
    """Discard partial files and snapshots replaced between open and display."""
    path = _write(tmp_path, _record(), _record(25, cache_schema_version=0))
    rows, _, audit = _read(tmp_path)
    assert not rows and "cache_schema_version" in audit[0]
    path.write_text("accuracy\n0.8\n")
    rows, _, audit = _read(tmp_path)
    assert not rows and "header" in audit[0]
    _write(tmp_path, _record())
    read = augmentation_pairs.read_bytes

    def replace(root, relative):
        data = read(root, relative)
        _write(root, _record(), _record(50))
        return data

    monkeypatch.setattr(augmentation_pairs, "read_bytes", replace)
    rows, _, audit = _read(tmp_path)
    assert not rows and "changed during reading" in audit[0]


def test_separate_file_class_labels_and_dataset_scope(tmp_path):
    """Hold named test classes fixed and never join across selected cache families."""

    def separate(percent, label):
        return _record(
            percent,
            execution_mode="separate_files",
            data_source=f"TrainingAugmented@{percent}%" if percent else "Original",
            attack_types_combined="",
            per_class_f1_scores=json.dumps([{"class_label": label, "f1_score": 0.8}]),
        )

    _write(tmp_path, separate(0, "A"), separate(25, "B"), separate(50, "A"))
    _write(tmp_path, separate(75, "A"), dataset="Other")
    rows, _, audit = _read(tmp_path)
    assert len(rows) == 1 and set(rows[0]["candidates"]) == {"50%"}
    assert len(audit) == 2 and all("unmatched" in notice for notice in audit)


def test_ambiguous_candidates_stay_blocked(tmp_path):
    """A conflicting candidate cannot be displaced by a different compatible size."""
    _write(tmp_path, _record(), _record(25), _record(25, accuracy=0.1), _record(25, n_samples_train=124))
    rows, _, audit = _read(tmp_path)
    assert len(rows) == 1 and not rows[0]["candidates"] and "conflict" in audit[0]


def test_sequence_policy_must_match(tmp_path):
    """Do not rewrite contradictory sequence policies to the producer defaults."""

    def observation(percent, order):
        params = dict(
            sequence_source_row_count=100 + percent,
            chronological_field=order,
            trusted_sequence_input=True,
            group_fields=["source_file"],
        )
        return _record(percent, model="LSTMClassifier", model_name="LSTM", hyperparameters=json.dumps(params))

    _write(tmp_path, observation(0, "timestamp"), observation(25, "row_order"))
    rows, _, audit = _read(tmp_path)
    assert not rows[0]["candidates"] and "unmatched" in audit[0]


def test_visible_metrics_and_missing_measurements(tmp_path):
    """Keep coverage separate from score validity and reject invalid measurement domains."""
    from Dashboards.research.augmentation_page import METRICS, grid_data, scalar

    _write(tmp_path, _record(accuracy="NaN", training_time_s=-1), _record(25, accuracy="0", training_time_s="inf"))
    rows, ratios, _ = _read(tmp_path)
    data = grid_data(rows, ratios, "Example")
    assert len(data["rows"]) == 1
    values = data["rows"][0]["scores"]
    assert values["0%"][1] is None and values["25%"][1] == 0
    fields = [m["field"] for m in data["metrics"]]
    assert fields[:2] == ["weighted_f1_score", "accuracy"]
    assert set(fields).issubset(CACHE_COLUMNS)
    assert "training_time_s" not in fields and "per_class_f1_scores" not in fields
    assert len({m.field for m in METRICS}) == len(METRICS)
    for invalid in ("", None, "N/A", "nan", "inf", -1, 1.01, True):
        assert scalar(invalid, METRICS[0]) is None
    assert scalar("0.00000000001", METRICS[0]) == 1e-11
    assert scalar("1.1", METRICS[-1]) is None


def test_duplicate_measurements_follow_producer_rules(tmp_path):
    """Equivalent repeats may supply optional evidence without adding another baseline."""
    _write(tmp_path, _record(), _record(experiment_id="repeat", macro_f1_score=0.7), _record(25))
    rows, _, audit = _read(tmp_path)
    assert not audit and len(rows) == 1
    assert rows[0]["baseline"]["macro_f1_score"] == "0.7" and "25%" in rows[0]["candidates"]
