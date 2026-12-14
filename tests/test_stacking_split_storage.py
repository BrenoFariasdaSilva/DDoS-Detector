"""Exercise exact column gathers, partition ownership and candidate dictionaries."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import stacking
from utils.stacking.augmentation_selection import CandidateLabels, compact_labels
from utils.stacking.combined_data import CombinedDatasetSession, CombinedRunSplits
from utils.stacking.run_resources import Dimensions
from utils.stacking.split_storage import Predictors, predictors


@pytest.mark.parametrize("dtype", ["float32", "float64", "int16", "mixed"])
def test_direct_gather_preserves_stratification_scaler_and_isolation(tmp_path, monkeypatch, dtype):
    rows = 129
    rng = np.random.default_rng(251)
    raw = rng.normal(size=(rows, 6))
    frame = pd.DataFrame(raw.astype("float32" if dtype == "mixed" else dtype), columns=list("zbacde"))
    if dtype == "mixed":
        frame["b"] = np.arange(rows, dtype=np.int64)
    frame["target"] = np.resize(["B", "A", "C"], rows)
    columns = list(frame.columns[:-1])
    y = frame.target.to_numpy()
    train, test = train_test_split(np.arange(rows), test_size=0.2, random_state=42, stratify=y)
    dense = frame[columns].to_numpy()
    scaler = StandardScaler().fit(dense[train])
    encoder = LabelEncoder().fit(y[train])
    cfg = {
        "stacking": {"memory_management": {"process_memmap_chunk_rows": 7, "spill_min_array_nbytes": 0}},
        "evaluation": {"random_state": 42},
    }
    path = tmp_path / "src.csv"
    frame.to_csv(path, index=False)
    session = CombinedDatasetSession(frame, [str(path)], tmp_path)
    owner = CombinedRunSplits(session, 6, 42, columns, False)
    monkeypatch.setattr(stacking, "write_memory_phase_event", lambda *a, **k: None)
    monkeypatch.setattr(stacking, "verbose_output", lambda *a, **k: None)
    expected = []
    assert Dimensions.original(frame, None).column_gather

    def prepare(owned, metadata):
        source = owned.pop()
        plan = predictors(source, columns, cfg)
        assert isinstance(plan, Predictors)
        assert all(
            np.shares_memory(vector, source[col].to_numpy()) for col, vector in zip(columns, plan.columns, strict=True)
        )
        return stacking.prepare_evaluation_data_splits(source, config=cfg)

    try:
        result = owner.get(prepare, False)
        for partition, idx in enumerate((train, test)):
            array = scaler.transform(dense[idx])
            expected.append(array)
            assert array.dtype == result[partition].dtype and result[partition].flags.c_contiguous
            assert array.tobytes() == result[partition].tobytes()
            np.testing.assert_array_equal(result[partition + 2], encoder.transform(y[idx]))
        for k in ("mean_", "scale_", "var_", "n_samples_seen_"):
            np.testing.assert_array_equal(getattr(scaler, k), getattr(result[4], k))
        assert owner.direct == (dtype != "int16")
        if owner.direct:
            assert sum(f.stat().st_size for f in owner.directory.glob("partition-*.dat")) == dense.nbytes
            assert result[0].mode == "c"
        result[0][0, 0] = 9876
        replay = owner.get(lambda *_: pytest.fail("unexpected second split"), False)
        np.testing.assert_array_equal(replay[0], expected[0])
        del result, replay
    finally:
        owner.close()
        session.close()
    assert not owner.directory.exists()


def test_interrupted_gather_releases_only_attempt_files(tmp_path):
    from utils.stacking.split_storage import SplitStorage

    storage = SplitStorage(tmp_path)
    unrelated = tmp_path / "other"
    unrelated.write_bytes(b"keep")
    with pytest.raises(KeyboardInterrupt), storage.preparing():
        storage.allocate((11, 2), np.dtype("float64"))
        raise KeyboardInterrupt
    assert list(tmp_path.iterdir()) == [unrelated]
    with storage.preparing():
        matrices = tuple(storage.allocate((10, 2), np.dtype("float32")) for _ in range(2))
        assert storage.mapped(matrices)
    assert len(storage.reopen()) == 2
    storage.discard()
    assert unrelated.read_bytes() == b"keep"


def test_candidate_dictionary_matches_original_class_order_and_unknowns():
    labels = np.array(["z", "z", "a", "?", "b", "あ", "z", "?", "あ"], dtype=object)
    dictionary = compact_labels(labels, np=np, pd=pd, chunk=2)
    assert isinstance(dictionary, CandidateLabels) and dictionary.codes.nbytes == 2 * len(labels)
    np.testing.assert_array_equal(dictionary[:], labels)
    names = np.asarray(["b", "z", "a", "あ"])
    actual = stacking.encode_known_synthetic_labels(dictionary, names)
    np.testing.assert_array_equal(actual, stacking.encode_known_synthetic_labels(labels, names))
    np.testing.assert_array_equal(actual, [1, 1, 2, -1, 0, 3, 1, -1, 3])
    for missing in (None, pd.NA, float("nan"), 1):
        invalid = labels.copy()
        invalid[4] = missing
        assert compact_labels(invalid, np=np, pd=pd, chunk=2) is invalid


def test_nonnative_frames_and_unknown_descriptors_keep_materialization_budget():
    from utils.stacking.run_demand import estimate_fit

    frame = pd.DataFrame(dict(x=pd.Series([3, None], dtype="Int64"), target=["a", "b"]))
    assert not Dimensions.original(frame, None).column_gather
    pd.testing.assert_frame_equal(predictors(frame, ["x"], {}), frame[["x"]])
    options: dict = dict(
        rows=48_699_876,
        width=68,
        classes=13,
        dtype="float64",
        synthetic_rows=50_063_112,
        disk_backed=True,
        include_metadata=True,
        metadata_bytes=48_699_876 * 72,
        config={},
    )
    task = dict(classifier_name="KNN", feature_set="RFE Features", expected_n_features=10, augmentation_ratio=None)
    baseline = estimate_fit(task, **options)
    planned = estimate_fit(task, **options, column_gather=True)
    assert baseline.details["phase_bytes"]["split"] == 63_602_791_296
    assert planned.details["phase_bytes"]["split"] == 63_602_791_296 - 48_699_876 * 68 * 8 + 100_000 * 8
    assert planned.preparation_bytes < baseline.preparation_bytes
    assert planned.details["phase_bytes"]["scale"] == baseline.details["phase_bytes"]["scale"]
    assert planned.resident_bytes == baseline.resident_bytes


@pytest.mark.parametrize("sequence", [False, True])
def test_positions_are_kept_only_for_a_sequence_consumer(tmp_path, sequence):
    from utils.stacking.disk_arrays import close_matrix

    rows = 36
    x = np.arange(rows, dtype=np.float64)
    frame = pd.DataFrame(
        {
            "x": x,
            stacking.LSTM_SOURCE_FILE_COLUMN: np.resize(["a", "b"], rows),
            stacking.LSTM_ROW_ORDER_COLUMN: np.arange(rows),
            "target": np.resize(["A", "B"], rows),
        }
    )
    path = tmp_path / "source.csv"
    frame.to_csv(path, index=False)
    owner = CombinedDatasetSession(frame, [path], tmp_path)
    source = owner.get_synthetic([path], lambda: frame, ["x"], 1, 5)
    splits = CombinedRunSplits(owner, 2, 42, ["x"], sequence)
    scaler = StandardScaler().fit(x[:30, None])
    args = (0.5, x[:30, None], x[30:, None], source, scaler)
    positions = np.arange(0, 30, 2)
    try:
        result = splits.get_disk_augmented(*args, lambda: (positions, positions % 2), 5)
        for value in result:
            close_matrix(value)
        assert (splits.ratio_directory / "synthetic-positions.joblib").is_file() == sequence
        reopened = splits.get_disk_augmented(
            *args, lambda: pytest.fail("selection repeated"), 5, include_positions=sequence
        )
        if sequence:
            np.testing.assert_array_equal(reopened[3], positions)
        for value in reopened:
            close_matrix(value)
    finally:
        splits.close()
        owner.close()
