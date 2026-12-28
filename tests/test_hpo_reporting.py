"""Execution-level HPO counts, estimates, recovery and one-line output."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from io import StringIO
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from Logger import Logger, SAO_PAULO_TIMEZONE_NAME
from utils import hpo_search
from utils.hpo_features import prepare_dataset, resolve_representation
from utils.hpo_reporting import Execution, Fold, Unit, count, current_study, duration
from utils.runtime_progress import emit_progress_record


def test_golden_fold_and_handoff(tmp_path, monkeypatch):
    """Exercise the actual timestamp writer with a fixed wall clock and injected estimate."""
    stream = StringIO()
    monkeypatch.setattr(sys, "__stdout__", stream)
    path = tmp_path / "run.log"
    logger = Logger(
        str(path),
        timestamp_timezone=SAO_PAULO_TIMEZONE_NAME,
        timestamp_now=lambda tz: datetime(2026, 12, 28, 3, 23, 4, tzinfo=tz),
    )
    report = Execution(0, "test", clock=lambda: 45868, write=lambda line: emit_progress_record(line, logger))
    try:
        grids = {"Random Forest": 324, "XGBoost": 324, **{str(i): 350 for i in range(5)}, "KNN": 456}
        report.plan([Unit("LATAM DDoS IoT", Path("balanced_dataset_ddos.csv"))], ["full"], grids)
        for study in report.studies:
            report.reconcile(study, 0)
        report.studies[0].width = 15
        report.begin(0, "first", range(289))
        for index in reversed(range(289, 321)):
            report.persisted(index, 1400)
        report.persisted(320, 1400)
        report.fold(Fold(321, 1, 10, 0.997980))
        assert report.completed == 321
        assert (
            stream.getvalue().splitlines()[-1]
            == "28/12/2026 - 03h23m04s: [HPO][FOLD] | Dataset: LATAM DDoS IoT | File: 1/1 - balanced_dataset_ddos.csv"
            " | Features: 1/1 - full (15) | Classifier: 1/8 - Random Forest | Global: 321/2854 (11.25%)"
            " | Local: 321/324 (99.07%) | Trial: 322/324 | Fold: 1/10 | F1: 0.997980 | Elapsed: 12h 44m 28s"
            " | Classifier ETA: ~1h 10m | Global ETA: unavailable | Next: XGBoost"
        )
        report.persisted(321, 1400)
        assert report.completed == 322
        report.persisted(322, 1400)
        report.persisted(323, 1400)
        assert "Global: 324/2854 (11.35%) | Local: 324/324 (100.00%)" in stream.getvalue()
        report.begin(1, "second", [])
        assert "Global: 324/2854 (11.35%) | Local: 0/324" in stream.getvalue().splitlines()[-1]
    finally:
        logger.close()
    assert path.read_text() == stream.getvalue()


def test_estimates_and_out_of_order_retries():
    """Exclude recovery and bad durations and use actual worker waves."""
    lines: list[str] = []
    report = Execution(0, "test", write=lines.append)
    report.plan([Unit("A", Path("a"))], ["full"], {"M": 14})
    report.begin(0, "id", range(3))
    report.workers = 2
    assert report.estimates() == (None, None)
    report.failure(5)
    report.persisted(5, 0)
    report.persisted(4, float("nan"))
    assert not report.failed
    report.persisted(3, 5)
    report.persisted(6, 6)
    assert report.estimates() == (None, None)
    report.persisted(7, 4)
    assert report.estimates() == (15, 15)
    report.persisted(8, 200)
    assert report.estimates() == (None, None)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: report.persisted(i, 5), list(reversed(range(14))) * 3))
    assert report.completed == 14
    assert report.estimates() == (0, 0)
    assert count(99999, 100000).endswith("(99.99%)")
    assert duration(None, estimate=True) == "unavailable"


def test_partial_and_combined_labels():
    """A logical group counts once, regardless of source count."""
    lines: list[str] = []
    report = Execution(0, "test", write=lines.append)
    report.plan(
        [Unit("A|\nB", Path("/private/x"), 1, 2, sources=3), Unit("C", Path("y"), 2, 2)],
        ["full", "explicit"],
        {"M": 1, "N": 2},
    )
    report.reconcile(report.studies[1], 2)
    report.begin(0, "id", [])
    report.fold(Fold(0, 1, 10, None))
    assert report.total == 12 and "2/12 (partial" in lines[-1]
    assert "Dataset: 1/2 - A¦ B | File: 1/1 - combined (3 sources)" in lines[-1]
    assert "F1: unavailable" in lines[-1] and "Next: unknown" in lines[-1]
    assert "/private" not in lines[-1] and "\n" not in lines[-1]
    for study in report.studies[2:4]:
        report.reconcile(study, study.total)
    report.reconcile(report.studies[4], 0)
    report.begin(0, "id", [])
    assert report.next_name.startswith("M (Dataset: 2/2 - C")
    report.reconcile(report.studies[1], None)
    assert report.invalidated == 2 and report.completed == 3
    assert count(0, 0) == "0/0 (empty)"


def test_preview_and_interrupted_publication(tmp_path, monkeypatch):
    """Count only validated JSON, then retry a failed publication without refitting cached trials."""
    csv = tmp_path / "tiny.csv"
    y = np.tile([0, 1], 50)
    pd.DataFrame({"a": y, "label": y}).to_csv(csv, index=False)
    data = prepare_dataset(csv)
    rep = resolve_representation(data, "full")
    model = DecisionTreeClassifier(random_state=42)
    params = [{"max_depth": 1}, {"max_depth": 2}]
    cache = tmp_path / "cache"
    args = (data, rep, "Decision Tree", model, params)

    def preview():
        return hpo_search.preview(*args, cache, False, -1)

    assert preview() == 0 and not cache.exists()
    lines: list[str] = []
    report = Execution(0, "test", write=lines.append)
    report.plan([Unit("test", csv)], ["full"], {"Decision Tree": 2})
    original = hpo_search.write_json

    def interrupt(path, record):
        if path.name == "000001.json":
            raise OSError("interrupted")
        original(path, record)

    def search():
        return hpo_search.run_search(
            *args,
            lambda *_: {"f1_score": 1.0},
            cache,
            tmp_path / "models",
            tmp_path / "out.csv",
            "test",
            hardware="fixture",
            skip_existing=True,
        )

    token = current_study.set((report, 0))
    try:
        monkeypatch.setattr(hpo_search, "write_json", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            search()
        assert report.completed == preview() == 1 and report.failed == {1}
        monkeypatch.setattr(hpo_search, "write_json", original)
        search()
        assert report.completed == preview() == 2 and not report.failed
        lines.clear()
        search()
        assert report.completed == 2 and not any("[FOLD]" in line for line in lines)
        assert "Global ETA: 0s | Next: none" in lines[-1]
        trial = next(cache.glob("*/000000.json"))
        record = json.loads(trial.read_text())
        trial.write_text(json.dumps(dict(record, experiment="wrong")))
        with pytest.raises(ValueError, match="Invalid recovered"):
            preview()
        trial.write_text("{")
        with pytest.raises(json.JSONDecodeError):
            search()
        assert "partial" in report.global_count()
    finally:
        current_study.reset(token)


def test_multi_file_execution(tmp_path, monkeypatch, capsys):
    """Count unequal grids, revisit a later cache, and reconcile separate datasets."""
    import hyperparameters_optimization as hpo

    first = tmp_path / "one"
    last = tmp_path / "two"
    first.mkdir()
    last.mkdir()
    for path in [first / "a.csv", first / "b.csv", last / "c.csv"]:
        y = np.tile([0, 1], 50)
        pd.DataFrame({"a": y, "b": np.arange(len(y)), "label": y}).to_csv(path, index=False)
    models = {
        "Tree": (DecisionTreeClassifier(random_state=42), {"max_depth": [1, 2]}),
        "Other": (DecisionTreeClassifier(random_state=42), {"max_depth": [1]}),
    }
    settings = dict(
        HPO_RUNTIME_CONFIG={"telegram": {"enabled": False}, "runtime": None},
        TELEGRAM_BOT=None,
        HPO_FEATURE_SETS=["full", "explicit"],
        HPO_EXPLICIT_FEATURES=["b"],
        HPO_ARTIFACT_PATHS={},
        HYPERPARAMETER_OPTIMIZATION_SAMPLE_FRACTION=None,
        HPO_RESULTS_DIR="results",
        MODEL_EXPORT_BASE="models",
        CACHE_PREFIX="Cache_",
        RESULTS_FILENAME="results.csv",
        ENABLED_MODELS=list(models),
        N_JOBS=1,
        SKIP_TRAIN_IF_MODEL_EXISTS=True,
        RUN_FUNCTIONS={"Play Sound": False},
        DATASETS={"First": [str(first)], "Second": [str(last)]},
        MATCH_FILENAMES_TO_PROCESS=[""],
        IGNORE_FILES=[],
        IGNORE_DIRS=[],
        get_models_and_param_grids=lambda: models,
        get_hardware_specifications=lambda: {"cpu_model": "fixture", "cores": 1, "ram_gb": 1, "os": "fixture"},
        compute_metrics_from_predictions=lambda *args, **kwargs: {"f1_score": 1.0},
    )
    for key, value in settings.items():
        monkeypatch.setattr(hpo, key, value)
    monkeypatch.setenv("DDOS_DETECTOR_OOM_EXECUTION_ID", "FIXTURE")
    hpo.run_optimization()
    lines = capsys.readouterr().out.splitlines()
    folds = [line for line in lines if "[HPO][FOLD]" in line]
    assert any("[PLAN] | Execution: FIXTURE" in line for line in lines)
    assert len(folds) == 180
    assert "Dataset: 1/2 - First | File: 1/2 - a.csv" in folds[0]
    assert "Features: 2/2 - explicit (1)" in folds[-1]
    assert "Global: 17/18" in folds[-1] and folds[-1].endswith("Next: none")
    records = list(tmp_path.glob("*/results/Cache_HPO_v1/*/0*.json"))
    assert len(records) == 18
    missing = next(
        p
        for p in records
        if p.parent.parent.parent.parent == first
        and json.loads((p.parent / "identity.json").read_text())["dataset"]["logical_source"].endswith("a.csv")
    )
    missing.unlink()
    hpo.run_optimization()
    replay = capsys.readouterr().out.splitlines()
    folds = [line for line in replay if "[HPO][FOLD]" in line]
    assert len(folds) == 10
    assert "Global: 5/18 (partial" in folds[0]
    assert any("[FINISHED]" in line and "Global: 18/18 (100.00%)" in line for line in replay)
    assert missing.exists()


def test_replanned_grid_and_repeated_selection():
    """Deduplicate repeated paths and keep offsets correct after a changed grid."""
    lines: list[str] = []
    report = Execution(0, "test", write=lines.append)
    first = Unit.from_dataset("A", Path("one"), {"scope": "combined_files", "scientific_context": {"original": [1, 2]}})
    second = Unit("B", Path("two"))
    assert "combined (2 sources)" in first.describe()
    report.plan([first, first, second], ["full"], {"M": 1})
    assert report.total == 2
    report.resolve_unit(first, ["full"], {"M": 2, "N": 3})
    assert report.total == 6
    assert report.resolve_unit(second, ["full"], {"M": 1}) == 2
    assert "filtered grids" in lines[-1]


def test_cache_namespace_aliases(tmp_path):
    """Count aliases only once when the cache root and logical source both agree."""
    data = tmp_path / "data"
    data.mkdir()
    first = Unit("A", data / "tiny.csv")
    alias = Unit("B", data / ".." / "data" / "tiny.csv")
    report = Execution(0, "test", write=lambda _: None)
    report.plan([first, alias], ["full"], {"M": 1})
    assert report.total == 1
    assert report.resolve_unit(alias, ["full"], {"M": 1}) == 0
    distinct = Unit("C", tmp_path / "Datasets" / "group" / ".." / ".." / "data" / "tiny.csv")
    other = Execution(0, "test", write=lambda _: None)
    other.plan([first, distinct], ["full"], {"M": 1})
    assert other.total == 2
