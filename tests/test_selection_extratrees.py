"""Exercise training-only selection with original positions and ordered sources."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

import extratrees as et
from utils import selection_evidence


@pytest.fixture
def config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(et.SUPERVISED_ENV, raising=False)
    monkeypatch.setattr(et, "send_telegram_notice", lambda *a, **k: None)
    monkeypatch.setattr(et, "set_runtime_process_name", lambda *a, **k: None)
    cfg = et.get_default_config()
    cfg["extra_trees"]["model"].update(n_estimators=3, n_jobs=1)
    cfg["extra_trees"]["cross_validation"]["n_folds"] = 2
    return cfg


def test_split_and_mask(config, monkeypatch):
    frame = pd.DataFrame({"x": range(40), "only_test": 0, "Timestamp": range(40), "Label": ["b", "a"] * 20})
    train, test = train_test_split(np.arange(40), stratify=frame.Label, test_size=0.2, random_state=42)
    frame.loc[test, "only_test"] = 4
    frame.to_csv("source.csv", index=False)
    _, legacy = et.resolve_output_paths(config, "source.csv")
    legacy.parent.mkdir(parents=True)
    legacy.write_text("archived")
    observed = []
    fit = et.ExtraTreesClassifier.fit

    def spy(self, x, y, *args, **kwargs):
        observed.append(x.shape)
        return fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(et.ExtraTreesClassifier, "fit", spy)
    result = et.run_extra_trees_feature_selection(config, "source.csv")
    assert observed == [(16, 1), (16, 1), (32, 1)]
    assert legacy.read_text() == "archived"
    assert pd.read_csv(result).feature_name.tolist() == ["x"]
    evidence = selection_evidence.read(result)
    assert evidence["predictors"] == et.stable_digest(["x", "only_test", "Timestamp"])
    membership = selection_evidence.membership(train, test)
    assert all(evidence[key] == value for key, value in membership.items())
    before = result.read_bytes()
    frame.loc[test, "only_test"] = 400
    frame.to_csv("source.csv", index=False)
    with pytest.raises(ValueError, match="results_dir|results-dir"):
        et.run_extra_trees_feature_selection(config, "source.csv")
    assert result.read_bytes() == before


def test_combined_order_and_gaps(config):
    config["execution"]["combined_files"] = True
    root = Path("sources")
    root.mkdir()
    for name, count in (("a", 20), ("z", 40)):
        frame = pd.DataFrame({"x": np.arange(count, dtype=float), "Label": ["a", "b"] * (count // 2)})
        frame.loc[3, "x"] = np.inf
        frame.to_csv(root / f"{name}.csv", index=False)
    combined = et.load_dataset(str(root), config)
    assert combined.index.tolist() == [i for i in range(60) if i not in (3, 43)]
    output = et.run_extra_trees_feature_selection(config, str(root))
    record = selection_evidence.read(output)
    assert record["sources"] == [et.file_sha256(root / name) for name in ("z.csv", "a.csv")]
    assert record["combined_target"] == et.stable_digest("Label")
    assert record["combined_predictors"] == et.stable_digest(["x"])
    assert record["train"]["count"] + record["test"]["count"] == 58


def test_target_overrides(config, monkeypatch):
    Path("data.csv").write_text("y,Label,x\n1,a,1\n2,b,2\n")
    Path("conf.yaml").write_text("dataset: {target_column: y}")
    monkeypatch.setattr(sys, "argv", ["extratrees.py", "--config", "conf.yaml"])
    assert et.load_dataset("data.csv", et.get_config(et.parse_cli_args())).columns[-1] == "y"
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--target-column", "Label"])
    assert list(et.load_dataset("data.csv", et.get_config(et.parse_cli_args()))) == ["y", "x", "Label"]
    with pytest.raises(ValueError, match="Ambiguous"):
        et.load_dataset("data.csv", config)


@pytest.mark.parametrize("supervised", [False, True])
def test_retry_recovers_before_ranking_receipt(config, monkeypatch, supervised):
    source = "source.csv"
    pd.DataFrame({"x": range(40), "Label": ["a", "b"] * 20}).to_csv(source, index=False)
    if supervised:
        monkeypatch.setenv(et.SUPERVISED_ENV, "1")
    _, output = et.resolve_training_paths(config, source)

    def fail(path, record):
        assert path == output and path.is_file()
        raise MemoryError("before receipt")

    with monkeypatch.context() as patch:
        patch.setattr(selection_evidence, "publish", fail)
        with pytest.raises(MemoryError, match="before receipt"):
            et.run_extra_trees_feature_selection(config, source)
    marker = selection_evidence.receipt(output).with_suffix(".pending")
    assert marker.exists()
    assert not et.completion_path(output).exists()
    if supervised:
        monkeypatch.setenv(et.AUTO_RESTART_ATTEMPT_ENV, "1")
    assert et.run_extra_trees_feature_selection(config, source) == output
    assert selection_evidence.read(output)["method"] == "extra_trees"
    assert et.completion_path(output).exists() == supervised
    assert not marker.exists()


def test_unsupervised_source_change_during_staging(config, monkeypatch):
    source = Path("source.csv")
    pd.DataFrame({"x": range(40), "Label": ["a", "b"] * 20}).to_csv(source, index=False)
    original = pd.DataFrame.to_csv

    def write_and_replace(frame, *args, **kwargs):
        original(frame, *args, **kwargs)
        changed = Path("replacement.csv")
        changed.write_bytes(source.read_bytes())
        changed.replace(source)

    monkeypatch.setattr(pd.DataFrame, "to_csv", write_and_replace)
    with pytest.raises(RuntimeError, match="source data changed"):
        et.run_extra_trees_feature_selection(config, str(source))
    _, output = et.resolve_training_paths(config, str(source))
    assert not output.exists()
    assert not selection_evidence.receipt(output).exists()
