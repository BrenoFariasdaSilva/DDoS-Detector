"""Prove the indexed LSTM path against an independent, tiny eager reference."""

import gc
import pickle
import weakref
from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from utils import lstm_sequences as sequences


def _reference(rows, y, metadata, length, stride, minimum, policy):
    """Reproduce the original group, stable ordering and label policy on a small fixture."""
    selected = []
    mixed = skipped = discarded = 0
    for _, group in metadata.reset_index(drop=True).groupby("source_file", sort=False):
        order = group.sort_values("row_order", kind="mergesort").index.to_numpy()
        if len(order) < minimum:
            skipped += 1
            discarded += len(order)
            continue
        for start in range(0, len(order) - length + 1, stride):
            positions = order[start : start + length]
            if not np.all(y[positions] == y[positions[-1]]):
                mixed += 1
                if policy == "drop":
                    continue
            selected.append(positions)
    ids = np.asarray(selected)
    return (
        rows[ids],
        y[ids[:, -1]],
        {
            "chronological_field": "row_order",
            "group_fields": ("source_file",),
            "sequence_source_row_count": len(rows),
            "discarded_prefix_rows": discarded,
            "mixed_label_windows": mixed,
            "skipped_groups": skipped,
            "generated_sequences": len(ids),
        },
    )


@pytest.mark.parametrize("width", [10, 20, 48, 68])
@pytest.mark.parametrize("ratio", [0, 25, 50, 75, 100])
def test_partition_exactness(width, ratio, monkeypatch):
    """Check all values, row IDs, ties, short sources, missing values and chunk boundaries."""
    monkeypatch.setattr(sequences, "_SCAN_CELLS", 13)
    rng = np.random.default_rng(41 + ratio)
    sources = ["a", "b"] * 40 + [None, "short", "short"] + ["synthetic:a"] * ratio
    n = len(sources)
    order = rng.integers(0, 20, n).astype(float)
    order[::11] = np.nan
    meta = pd.DataFrame({"source_file": sources, "row_order": order}, index=np.arange(n) // 2)
    dtype = np.float32 if width == 10 else np.float64
    rows = np.asfortranarray(rng.normal(size=(n, width)), dtype=dtype)
    rows[:, 0] = np.arange(n)
    rows[::4, -1] = np.nan
    y = np.where(order < 8, "first", "second")
    for length, stride, minimum, policy in [(3, 2, 5, "drop"), (4, 9, 4, "keep"), (8, 1, 8, "keep")]:
        args = rows, y, meta, length, stride, minimum
        expected, target, evidence = _reference(*args, policy)
        with sequences.indexed_sequences():
            views, labels, result = sequences.build_lstm_sequence_windows(*args, mixed_label_window_policy=policy)
        assert isinstance(views, sequences.SequenceWindows)
        assert np.shares_memory(views.rows, rows)
        assert rows.flags.writeable and not views.rows.flags.writeable
        assert not views.starts.flags.writeable and not views.positions.flags.writeable
        assert result == evidence
        assert views.shape == expected.shape and views.dtype == expected.dtype
        np.testing.assert_array_equal(labels, target)
        indices = np.append(rng.permutation(len(views)), [0, 0])
        for start in range(0, len(indices), 7):
            batch = indices[start : start + 7]
            np.testing.assert_array_equal(views[batch], expected[batch])
        with pytest.raises(TypeError, match="batch"):
            np.asarray(views)
        with pytest.raises(TypeError, match="owning partition"):
            pickle.dumps(views)


def test_sparse_sources_drop_reject_and_large_stride():
    """Exercise disjoint short groups where a single-source capacity estimate would overflow."""
    rows = np.arange(40).reshape(20, 2)
    labels = np.arange(20)
    meta = pd.DataFrame({"source_file": np.repeat(np.arange(5), 4), "row_order": labels})
    with sequences.indexed_sequences():
        windows, _, _ = sequences.build_lstm_sequence_windows(rows, labels, meta, 4, 2**80)
        assert len(windows) == 5
        for policy, text in [("drop", "no windows"), ("reject", "Mixed-label")]:
            with pytest.raises(sequences.LSTMSequenceMetadataError, match=text):
                sequences.build_lstm_sequence_windows(rows, labels, meta, 4, mixed_label_window_policy=policy)


def test_utility_retains_writable_array_and_mapping_lifetime(monkeypatch):
    """Keep external ndarray ownership, shuffle order and exact cleanup on cancellation."""
    rows = np.arange(256).reshape(128, 2)
    labels = np.arange(len(rows))
    meta = pd.DataFrame({"source_file": "one", "row_order": labels})
    expected = np.arange(124)[:, None] + np.arange(5)
    rng = np.random.default_rng(23)
    for group in expected:
        rng.shuffle(group[:-1])
    monkeypatch.setattr(sequences, "_WRITE_BYTES", 200)
    values, _, _ = sequences.build_lstm_sequence_windows(rows, labels, meta, 5, shuffle_history_seed=23)
    assert type(values) is np.ndarray and values.flags.writeable
    assert isinstance(values.base, np.memmap)
    mapping = weakref.ref(values.base)
    np.testing.assert_array_equal(values, rows[expected])
    child = values[1:3]
    del values
    gc.collect()
    assert mapping() is not None
    child[0, 0] = -1
    assert rows.min() == 0
    del child
    gc.collect()
    assert mapping() is None
    with patch.object(sequences.shutil, "disk_usage") as usage:
        usage.return_value.free = 1
        with pytest.raises(OSError, match="scratch"):
            sequences.build_lstm_sequence_windows(rows, labels, meta, 5)
    with patch.object(sequences.tempfile, "TemporaryFile") as create:
        stream = create.return_value.__enter__.return_value
        stream.write.side_effect = KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            sequences.build_lstm_sequence_windows(rows, labels, meta, 5)
        create.return_value.__exit__.assert_called_once()
    objects, _, _ = sequences.build_lstm_sequence_windows(rows.astype(object), labels, meta, 5)
    assert objects.dtype == object and objects.flags.writeable


@pytest.mark.parametrize("seed,explicit", [(42, False), (81, True)])
def test_training_trace_and_legacy_replay(tmp_path, seed, explicit):
    """Check training, validation, losses, optimizer, RNG, model replay and output ordering exactly."""
    torch = pytest.importorskip("torch")
    from lstm import LSTMClassifier, LSTMSequenceIndexDataset

    rng = np.random.default_rng(seed)
    data = np.memmap(tmp_path / "rows", shape=(193, 4), mode="w+", dtype=np.float64)
    data[:] = rng.normal(size=data.shape)
    y = np.arange(len(data)) % 3
    meta = pd.DataFrame({"source_file": "a", "row_order": np.arange(len(data))})
    eager = []
    indexed = []
    with sequences.indexed_sequences(), patch.object(sequences, "_array_output", side_effect=AssertionError):
        for subset in [slice(0, 151), slice(151, None)]:
            args = data[subset], y[subset], meta.iloc[subset], 4, 1, 4
            eager.append(_reference(*args, "keep")[:2])
            indexed.append(sequences.build_lstm_sequence_windows(*args)[:2])

    def run(parts):
        trace: list[object] = []
        model = LSTMClassifier(
            trusted_sequence_input=True,
            sequence_length=4,
            minimum_group_length=4,
            device="cpu",
            epochs=3,
            random_state=seed,
            hidden_size=5,
            classifier_hidden_dims=(4,),
            batch_size=13,
            prediction_batch_size=11,
            class_weight="balanced",
            patience=1,
            min_delta=20,
        )
        features = LSTMSequenceIndexDataset.batch_features
        optimizer = model.build_optimizer
        loss = model.build_loss_function

        def batch(dataset, indices, device):
            assert 0 < len(indices) <= 13
            tensor = features(dataset, indices, device)
            trace.append((indices.tobytes(), tensor.cpu().numpy().tobytes(), torch.get_rng_state().numpy().tobytes()))
            return tensor

        def build_optimizer(network):
            result = optimizer(network)

            def step(opt, args, kwargs):
                trace.append([v.cpu().numpy().tobytes() for state in opt.state.values() for v in state.values()])

            result.register_step_post_hook(step)
            return result

        def build_loss(*args):
            result = loss(*args)
            result.register_forward_hook(lambda module, args, value: trace.append((args[1].tolist(), value.item())))
            return result

        (train, targets), (test, expected) = parts
        with (
            patch.object(model, "progress_callback", trace.append, create=True),
            patch.object(LSTMSequenceIndexDataset, "batch_features", batch),
            patch.object(model, "build_optimizer", build_optimizer),
            patch.object(model, "build_loss_function", build_loss),
        ):
            model.fit(train, targets, validation_data=parts[1] if explicit else None)
            predicted = model.predict(test)
            trace.append((predicted.tolist(), model.predict_proba(test).tobytes()))
            trace.append(f1_score(expected, predicted, average="weighted"))
        return model, trace

    old, old_trace = run(eager)
    artifact = tmp_path / "model.joblib"
    joblib.dump(old, artifact)
    current, new_trace = run(indexed)
    assert old_trace == new_trace
    assert old.training_config_ == current.training_config_
    assert current.training_config_["epochs_completed"] == 2
    assert old.model_.state_dict().keys() == current.model_.state_dict().keys()
    for key, value in old.model_.state_dict().items():
        assert torch.equal(value, current.model_.state_dict()[key])
    np.testing.assert_array_equal(joblib.load(artifact).predict_proba(indexed[1][0]), old.predict_proba(eager[1][0]))


def test_compatible_hpo_identity_is_path_and_byte_exact(tmp_path):
    """Permit only verified source bytes and paths in the prior HPO namespace."""
    from utils import hpo_search

    root = Path(hpo_search.__file__).resolve().parents[1]
    for filename, (current, previous) in hpo_search._INDEXED_LSTM_DIGESTS.items():
        path = root / filename
        assert hpo_search.file_digest(path) == current
        assert hpo_search.lstm_scientific_digest(path) == previous
        other = tmp_path / path.name
        other.write_bytes(path.read_bytes())
        assert hpo_search.lstm_scientific_digest(other) == current
        with patch.object(hpo_search, "file_digest", return_value="changed"):
            assert hpo_search.lstm_scientific_digest(path) == "changed"


def test_cancelled_training_releases_borrowed_mapping(tmp_path):
    """An epoch interruption must not close the owner's map or leak a lazy scope."""
    pytest.importorskip("torch")
    from lstm import LSTMClassifier

    rows = np.memmap(tmp_path / "partition", dtype=np.float64, mode="w+", shape=(57, 2))
    rows[:] = np.arange(rows.size).reshape(rows.shape)
    original = rows.tobytes()
    labels = np.arange(len(rows)) % 2
    metadata = pd.DataFrame({"source_file": "original", "row_order": np.arange(len(rows))})
    args = rows, labels, metadata, 4
    model = LSTMClassifier(
        trusted_sequence_input=True,
        device="cpu",
        sequence_length=4,
        minimum_group_length=4,
        batch_size=9,
        epochs=2,
        hidden_size=4,
        classifier_hidden_dims=(4,),
    )

    def fit(args):
        with sequences.indexed_sequences():
            features, targets, _ = sequences.build_lstm_sequence_windows(*args)
            with patch.object(model, "progress_callback", side_effect=KeyboardInterrupt, create=True):
                model.fit(features, targets)

    with pytest.raises(KeyboardInterrupt):
        fit(args)
    assert rows.tobytes() == original
    assert type(sequences.build_lstm_sequence_windows(*args)[0]) is np.ndarray
    del args
    borrowed = weakref.ref(rows)
    del rows
    gc.collect()
    assert borrowed() is None
