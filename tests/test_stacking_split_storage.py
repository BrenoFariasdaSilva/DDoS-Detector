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


@pytest.mark.parametrize("dtype,width", [("float64", 68), ("float32", 17), ("float64", 9)])
def test_mapped_split_bounds_scaler_workspace_with_exact_training_statistics(tmp_path, monkeypatch, dtype, width):
    """Exercise noncontiguous tiles, missing values and a final singleton remainder."""
    rows = 16387
    raw = np.random.default_rng(207).normal(size=(rows, width)).astype(dtype)
    raw[:, 0] = 5
    raw[::29, 1] = np.nan
    raw[::2, -1] += 1e9
    frame = pd.DataFrame(raw, columns=[f"x{n}" for n in range(width)])
    frame["target"] = np.resize(["A", "B", "C"], rows)
    train, test = train_test_split(np.arange(rows), test_size=0.2, random_state=42, stratify=frame.target)
    expected = StandardScaler().fit(raw[train])
    fits = []
    fit = StandardScaler.fit

    def observed(self, values, *args, **kwargs):
        fits.append(values.shape)
        return fit(self, values, *args, **kwargs)

    monkeypatch.setattr(StandardScaler, "fit", observed)
    monkeypatch.setattr(stacking, "write_memory_phase_event", lambda *a, **k: None)
    monkeypatch.setattr(stacking, "verbose_output", lambda *a, **k: None)
    config = {"stacking": {"memory_management": {"spill_min_array_nbytes": 0}}, "evaluation": {"random_state": 42}}
    session = CombinedDatasetSession(frame, [], tmp_path)
    owner = CombinedRunSplits(session, 1, 42, frame.columns[:-1], False)
    try:
        result = owner.get(lambda data, _: stacking.prepare_evaluation_data_splits(data.pop(), config=config), False)
        actual = result[4]
        assert type(expected) is type(actual) and vars(expected).keys() == vars(actual).keys()
        for key in vars(expected):
            np.testing.assert_array_equal(getattr(actual, key), getattr(expected, key), strict=True)
        for matrix, indices in zip(result[:2], (train, test), strict=True):
            assert matrix.tobytes() == expected.transform(raw[indices]).tobytes()
        assert sum(columns for _, columns in fits) == width
        assert all(n == len(train) and 2 <= columns <= 8 for n, columns in fits)
    finally:
        owner.close()
        session.close()


@pytest.mark.parametrize("feature", ["GA Features", "Extra Trees Features"])
def test_sole_subset_releases_full_input_before_selected_spill(monkeypatch, feature):
    """An independent ordered subset no longer needs the full source mapping."""
    names = [f"x{i}" for i in range(68)]
    selected = names[50:10:-2]
    matrix = np.arange(12 * 68).reshape(12, 68)
    source = {"X_train_scaled": matrix[:9], "X_test_scaled": matrix[9:], "spilled_to_memmap": True}
    calls = []

    def spill(arrays, *args, **kwargs):
        calls.append((arrays["X_train_scaled"].shape, bool(source)))

    monkeypatch.setattr(stacking, "maybe_spill_feature_source_arrays", spill)
    outputs = list(
        stacking.iterate_feature_sets_sequentially(
            source, names, selected, None, None, selected, "fixture", {}, {}, target_feature_mode=feature
        )
    )
    assert len(outputs) == 1 and outputs[0][3] == selected
    np.testing.assert_array_equal(outputs[0][1], matrix[:9, 50:10:-2])
    np.testing.assert_array_equal(outputs[0][2], matrix[9:, 50:10:-2])
    assert calls[-1] == ((9, 20), False)


def test_staged_compact_target_cost_includes_sidecars_at_zero_ratio(tmp_path):
    """The dictionary and mapped codes remain available for later ratios."""
    from utils.stacking.run_demand import estimate_fit
    from utils.stacking.run_inputs import Population, RunView

    frame = pd.DataFrame(
        {
            "x": np.arange(20000, dtype=np.float64),
            stacking.LSTM_SOURCE_FILE_COLUMN: "source",
            stacking.LSTM_ROW_ORDER_COLUMN: np.arange(20000),
            "target": np.resize(["A", "B"], 20000),
        }
    )
    session = CombinedDatasetSession(frame, [], tmp_path)
    dimensions = Dimensions.original(frame, None).augmented(session.get_synthetic([], lambda: frame, ["x"], 1, 500))
    population = Population.publish(session)
    view = RunView(population, True)
    try:
        source = view.synthetic
        minimum = source.labels.codes.nbytes + source.source_codes.nbytes + source.row_order.nbytes
        observed = population.candidate_metadata_bytes
        assert observed is not None and minimum < observed < len(frame) * 72
        options = dict(vars(dimensions), candidate_metadata_bytes=observed)
        demand = estimate_fit({"classifier_name": "KNN"}, width=1, config={}, **options)
        assert demand.details["metadata_bytes"] == dimensions.metadata_bytes + observed
        assert demand.details["synthetic_quota"] == 0
    finally:
        view.close()
        session.close()


def test_numeric_provenance_cannot_qualify_a_smaller_split_for_tiled_scaling():
    """The split excludes the integer index that promotes the frame to float64."""
    frame = pd.DataFrame(
        {"x": np.arange(2, dtype=np.float32), stacking.LSTM_ROW_ORDER_COLUMN: np.arange(2), "target": ["A", "B"]}
    )
    observed = Dimensions.original(frame, None)
    assert observed.dtype == "float64" and not observed.column_gather


def test_original_metadata_counts_shared_objects_after_reopen(tmp_path):
    """Charge repeated pointers and distinct strings, including a long value beyond the first chunk."""
    import sys
    from utils.stacking.run_inputs import Population, RunView

    rows = 12000
    source = "source-" * 16
    labels = ["label-" * 10] * rows
    labels[-1] = "tail" * 10000
    frame = pd.DataFrame({"x": np.arange(rows), stacking.LSTM_SOURCE_FILE_COLUMN: source, "target": labels})
    session = CombinedDatasetSession(frame, [], tmp_path)
    view = RunView(Population.publish(session), False)
    try:
        reopened = view.load_original()
        assert frame.equals(reopened)
        objects = reopened.select_dtypes(include="object")
        distinct = {id(value): value for column in objects for value in objects[column]}
        assert len(distinct) == 3
        pointers = objects.memory_usage(index=False).sum()
        estimate = Dimensions.original(frame, None).metadata_bytes
        assert estimate == 3 * pointers + sum(map(sys.getsizeof, distinct.values()))
        assert estimate < objects.memory_usage(index=False, deep=True).sum()
    finally:
        view.close()
        session.close()


def test_original_metadata_never_deduplicates_equal_distinct_strings():
    """Equal labels from independent reads can require separate objects."""
    frame = pd.DataFrame({"x": range(5000), "target": [str(i % 10) * 100 for i in range(5000)]})
    assert Dimensions.original(frame, None).metadata_bytes >= frame.target.memory_usage(index=False, deep=True)
