"""Isolated regressions for the baseline evaluator's training boundary."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split


@pytest.fixture
def baseline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    log = tmp_path / "Logs/main.log"
    log.parent.mkdir(exist_ok=True)
    log.write_bytes(b"existing run")
    with patch("telegram_bot.setup_global_exception_hook"):
        import main

    assert main.logger is None
    assert log.read_bytes() == b"existing run"

    monkeypatch.setattr(main, "MAIN_CONFIG", {})
    monkeypatch.setattr(main, "MAIN_POLICY", "compatibility")
    monkeypatch.setattr(main, "send_telegram_message", lambda *args: None)
    monkeypatch.setattr(main, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.delenv(main.SUPERVISED_ENV, raising=False)
    return main


def ranking(path, names):
    path.write_text(
        "Best Feature Subset using RFE\n"
        + "".join(f"{i}. {name} (RFE ranking 1)\n" for i, name in enumerate(names, 1)),
        encoding="utf-8",
    )
    return str(path)


def test_legacy_lists_require_compatibility_and_preserve_order(baseline, tmp_path, capsys):
    first = ranking(tmp_path / "one.txt", ["b", "a"])
    second = ranking(tmp_path / "two.txt", ["a", "c"])
    config = tmp_path / "custom.yaml"
    config.write_text("provenance: {policy: strict}\ndataset: {target_column: a}\n")
    argv = ["--config", str(config)]
    baseline.configure_baseline(argv)
    frame = pd.DataFrame(columns=["a", "b", "c"])
    assert baseline.resolve_and_validate_label_column(frame, None) == "a"
    yaml_path = baseline._baseline_output("Results")
    with pytest.raises(ValueError, match="unknown training population"):
        baseline.load_and_merge_feature_files([first], True)
    baseline.configure_baseline([*argv, "--target-column", "b", "--provenance-policy", "compatibility"])
    assert baseline.resolve_and_validate_label_column(frame, None) == "b"
    assert Path(baseline._baseline_output(".")).parent == Path("Results")
    assert Path(baseline._baseline_output("Results")).name.startswith("Target-v1-")
    assert baseline._baseline_output("Results") != yaml_path
    assert baseline.load_and_merge_feature_files([first, second], True) == (["b", "a", "c"], second)
    assert "unknown training population" in capsys.readouterr().out
    with pytest.raises(ValueError, match="missing"):
        baseline.resolve_and_validate_label_column(frame.drop(columns="b"), None)


@pytest.mark.parametrize(
    "names,message", [(["a", "a"], "duplicate"), (["Label"], "exclude"), (["absent"], "not found"), ([], "No ranked")]
)
def test_invalid_rankings_fail_before_comparison(baseline, tmp_path, monkeypatch, names, message):
    source = tmp_path / "train.csv"
    source.write_text("a,Label\n1,0\n2,1\n")
    info = {"train": str(source), "test": str(source), "features": [ranking(tmp_path / "rank.txt", names)]}
    monkeypatch.setattr(baseline, "run_baseline_evaluation_for_dataset", lambda *a: pytest.fail("trained too early"))
    with pytest.raises(ValueError, match=message):
        baseline.process_single_dataset_entry(1, "sample", info, [info], True, True, False)


def test_ambiguous_legacy_and_duplicate_columns_fail_closed(baseline, tmp_path):
    for name in ("Label", "outcome"):
        with pytest.raises(ValueError, match="--target-column"):
            baseline.resolve_and_validate_label_column(pd.DataFrame(columns=[name, "predictor"]), None)
    path = tmp_path / "duplicate.csv"
    path.write_text("a,a,Label\n1,2,3\n")
    with pytest.raises(ValueError, match="unique"):
        baseline.load_file(str(path))
    with pytest.raises(ValueError, match="target"):
        baseline.resolve_and_validate_label_column(pd.DataFrame(columns=["a"]), "absent")


def test_ordinary_holdout_uses_training_only_and_final_fallback(baseline):
    df = pd.DataFrame({"y": np.arange(40), "response": ["a", "b"] * 20})
    train, test = train_test_split(df, test_size=0.25, random_state=42, stratify=df.response)
    X, holdout, y, other, columns = baseline.split_data(df, None, True)
    assert list(columns) == ["y"]
    assert X.index.equals(train.index) and holdout.index.equals(test.index)
    np.testing.assert_allclose(holdout.y, (test.y - train.y.mean()) / train.y.std(ddof=0))
    np.testing.assert_array_equal(y, (train.response == "b").astype(int))
    np.testing.assert_array_equal(other, (test.response == "b").astype(int))
    assert baseline._baseline_output(".") == "."


def test_cv_fits_each_fold_without_outer_scaling_or_unused_categories(baseline, monkeypatch, tmp_path):
    df = pd.DataFrame(
        {"x": np.arange(40), "kind": pd.Categorical([str(i) for i in range(40)]), "Label": ["a", "b"] * 20}
    )
    observed = []
    original = baseline.StandardScaler.fit

    def track(self, frame, *args, **kwargs):
        observed.append(frame.copy())
        return original(self, frame, *args, **kwargs)

    monkeypatch.setattr(baseline.StandardScaler, "fit", track)
    X, unused, y, unused_y, _ = baseline.split_data(df, None, True, use_cv=True)
    assert not observed and unused is unused_y is None and len(X) == 30
    model = DummyClassifier(strategy="most_frequent")
    baseline.cross_validate_model(model, X, y, cv=3)
    assert len(observed) == 3
    for (train, _), fit in zip(StratifiedKFold(3, shuffle=True, random_state=42).split(X, y), observed, strict=True):
        assert fit.index.equals(X.iloc[train].index)
        assert set(fit.columns) == {"x", *(f"kind_{i}" for i in fit.index)}
    monkeypatch.setenv(baseline.SUPERVISED_ENV, "1")
    monkeypatch.setattr(baseline, "MAIN_INPUT_IDENTITY", "fixture")
    args = (tmp_path, 1, "Toy", "", model, None)
    assert baseline._main_model_recovery(*args, True, False)[0].name == "01-Toy-cv-training-v1-oom-metrics.json"
    assert baseline._main_model_recovery(*args, False, False)[0].name == "01-Toy-evaluation-oom-metrics.json"


@pytest.mark.parametrize("link", ["hardlink_to", "symlink_to"])
def test_alias_requires_shared_holdout_and_new_recovery_scope(baseline, tmp_path, monkeypatch, link):
    source, alias = tmp_path / "input.csv", tmp_path / "alias.csv"
    pd.DataFrame({"x": range(40), "Label": [0, 1] * 20}).to_csv(source, index=False)
    getattr(alias, link)(source)
    original = baseline.split_data(*baseline.load_and_prepare_data(str(source), str(source)))
    partition = baseline.load_and_prepare_data(str(source), str(alias))
    assert partition[1] is None and partition[2]
    corrected = baseline.split_data(*partition)
    assert corrected[0].index.equals(original[0].index)
    assert not set(corrected[0].index).intersection(corrected[1].index)

    outputs = []
    monkeypatch.setattr(baseline, "MAIN_CORRECTED_SUMMARY", False)
    monkeypatch.setattr(baseline, "get_models", lambda: {})
    monkeypatch.setattr(
        baseline, "generate_overall_performance_summary", lambda *_args, **kw: outputs.append(Path(kw["output_path"]))
    )
    for data in (original, corrected, original):
        baseline.train_and_evaluate_models(*data[:4], tmp_path, "fixture", use_cv=False)
    legacy = tmp_path / "Results"
    assert outputs == [legacy, legacy / "Training-v1", legacy]
    assert baseline.MAIN_CORRECTED_SUMMARY


def test_independent_files_reject_identical_bytes_before_splitting(baseline, tmp_path):
    source, copy = tmp_path / "input.csv", tmp_path / "copy.csv"
    source.write_text("x,Label\n1,0\n2,1\n")
    copy.write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="identical contents"):
        baseline.load_and_prepare_data(str(source), str(copy))
    copy.write_text("x,Label\n3,0\n4,1\n")
    train, test, split = baseline.load_and_prepare_data(str(source), str(copy))
    assert not split and list(test.x) == [3, 4] and not train.attrs["corrected_split"]


def test_holdout_categories_never_expand_training_vocabulary(baseline):
    frame = pd.DataFrame({"kind": pd.Categorical([str(i) for i in range(40)]), "Label": [0, 1] * 20})
    X, holdout, _, _, columns = baseline.split_data(frame, None, True)
    assert len(columns) == 30
    assert set(columns) == {f"kind_{i}" for i in X.index}
    assert holdout.columns.equals(columns)
    assert X.attrs["corrected_training"]
    assert Path(baseline._baseline_output(".", corrected=X.attrs["corrected_training"])) == Path("Results/Training-v1")
    frame["kind"] = pd.Categorical(frame.Label)
    unchanged = baseline.split_data(frame, None, True)[0]
    assert not unchanged.attrs["corrected_training"]
