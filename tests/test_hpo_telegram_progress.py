"""Offline coverage of HPO progress, durable caching and Telegram formatting."""

from typing import Any

import json
import threading

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from sklearn.tree import DecisionTreeClassifier

from utils.hpo_features import prepare_dataset, resolve_representation
from utils.hpo_notifications import SearchNotifier, TelegramSettings, notify
from utils.hpo_progress import SearchProgress
from utils.hpo_search import run_search


def test_shared_settings():
    assert TelegramSettings.from_config({}) == TelegramSettings()
    assert TelegramSettings.from_config(
        {
            "telegram": {
                "enabled": False,
                "verify_env": False,
                "progress_pct": 0,
            }
        }
    ) == TelegramSettings(False, False, 0)
    for section in (
        None,
        {"enabled": "false"},
        {"verify_env": 1},
        {"progress_pct": -1},
        {"progress_pct": 101},
        {"progress_pct": True},
        {"progress_pct": 2.5},
    ):
        with pytest.raises(ValueError, match="telegram"):
            TelegramSettings.from_config({"telegram": section})


def test_resume_thresholds_and_no_duplicate_milestones():
    messages: list[Any] = []
    observer = SearchNotifier(messages.append, "LATAM | full | Random Forest", 10)
    observer(SearchProgress("recovered", 24, 100, 0))
    for count in (25, 29, 30, 30, 31, 65, 66, 100):
        observer(SearchProgress("durable", count, 100, 12))
    observer(SearchProgress("refit", 100, 100, 20))
    assert len(messages) == 5
    assert "Recovered 24/100" in messages[0]
    assert "Saved 30/100" in messages[1]
    assert "Saved 65/100" in messages[2]
    assert "Saved 100/100" in messages[3]
    assert "fitting and exporting" in messages[4]
    assert all("LATAM | full | Random Forest" in msg for msg in messages)


def test_zero_progress_keeps_lifecycle_and_reuse():
    messages: list[Any] = []
    observer = SearchNotifier(messages.append, "fixture", 0)
    observer(SearchProgress("recovered", 1, 2, 0))
    observer(SearchProgress("durable", 2, 2, 1))
    observer(SearchProgress("reuse", 2, 2, 1))
    assert len(messages) == 2
    assert "reusing verified model export" in messages[1]


def test_delivery_failure_is_nonfatal(caplog):
    def fail(_message):
        raise RuntimeError("network unavailable")

    notify(fail, "message")
    assert "notification failed" in caplog.text
    with pytest.raises(KeyboardInterrupt):
        notify(lambda _: (_ for _ in ()).throw(KeyboardInterrupt()), "message")


@pytest.fixture
def search_args(tmp_path):
    y = np.tile([0, 1], 100)
    rng = np.random.default_rng(42)
    path = tmp_path / "fixture.csv"
    pd.DataFrame({"A": y + rng.normal(size=len(y)), "B": rng.normal(size=len(y)), "Label": y}).to_csv(path, index=False)
    dataset = prepare_dataset(path)

    def metric(_model, labels, pred, _features):
        return {"f1_score": f1_score(labels, pred, average="weighted")}

    return (
        dataset,
        resolve_representation(dataset, "full"),
        "Decision Tree",
        DecisionTreeClassifier(random_state=42),
        [{"max_depth": 1}, {"max_depth": 2}],
        metric,
        tmp_path / "cache",
        tmp_path / "models",
        tmp_path / "results.csv",
        "fixture",
    )


@pytest.mark.parametrize("parallel", [False, True])
def test_real_search_events_are_coordinator_owned_and_durable(search_args, parallel, monkeypatch):
    monkeypatch.setattr("utils.hpo_search.available_jobs", lambda _: 2)
    events = []
    owner = threading.get_ident()
    cache = search_args[6]

    def observe(event):
        # Save observations rather than asserting in a best-effort callback.
        records = list(cache.glob("*/[0-9]*.json"))
        events.append((event, threading.get_ident(), len(records)))

    log: list[Any] = []
    kwargs = dict(n_jobs=2, parallel_trials=parallel, progress=log.append)
    row = run_search(*search_args, progress_callback=observe, **kwargs)
    assert [e.phase for e, _, _ in events] == ["recovered", "durable", "durable", "refit"]
    assert [e.completed for e, _, _ in events] == [0, 1, 2, 2]
    assert all(thread == owner and e.completed == count for e, thread, count in events)
    assert any("durable 1/2 trials" in line and "50.0%" in line for line in log)
    assert any("durable 2/2 trials" in line and "100.0%" in line for line in log)
    assert any("Phase: Refitting winning model" in line for line in log)
    baseline_params = json.loads(row["best_params"])
    events.clear()
    log.clear()
    replay = run_search(*search_args, progress_callback=observe, skip_existing=True, **kwargs)
    assert [e.phase for e, _, _ in events] == ["recovered", "reuse"]
    assert any("Phase: Reusing verified model export" in line for line in log)
    assert not any("durable 1/2 trials" in line for line in log)
    assert replay["experiment_id"] == row["experiment_id"]
    assert json.loads(replay["best_params"]) == baseline_params
    assert replay["best_cv_f1_score"] == row["best_cv_f1_score"]
    assert replay["n_trials"] == row["n_trials"] == 2


def test_observer_exception_does_not_change_result(search_args):
    def fail(_event):
        raise RuntimeError("offline")

    row = run_search(*search_args, progress=lambda _: None, progress_callback=fail)
    replay = run_search(*search_args, progress=lambda _: None, skip_existing=True)
    for key in ("experiment_id", "best_params", "best_cv_f1_score", "n_trials"):
        assert row[key] == replay[key]


def test_failed_trial_never_announces_refit_or_publication(search_args):
    args = list(search_args)
    args[4] = [{"max_depth": -1}, {"max_depth": 2}]
    events: list[Any] = []
    with pytest.raises(RuntimeError, match="failed trials"):
        run_search(*args, progress=lambda _: None, progress_callback=events.append)
    assert [event.phase for event in events] == ["recovered", "durable"]
    assert events[-1].completed == 1
    assert not args[8].exists()


@pytest.mark.parametrize('parallel', [False, True])
def test_memory_failure_retries_only_unfinished_trials(search_args, parallel, monkeypatch):
    from utils import hpo_search

    original = hpo_search.evaluate_trial
    monkeypatch.setattr(hpo_search, 'available_jobs', lambda _: 2)

    def fail_second(*args, **kwargs):
        if args[5]['max_depth'] == 2:
            raise MemoryError('simulated trial OOM')
        return original(*args, **kwargs)

    monkeypatch.setattr(hpo_search, 'evaluate_trial', fail_second)
    with pytest.raises(MemoryError, match='simulated trial OOM'):
        run_search(*search_args, n_jobs=2, parallel_trials=parallel, progress=lambda _: None)
    records = list(search_args[6].glob('*/[0-9]*.json'))
    assert len(records) == 1
    assert json.loads(records[0].read_text())['params']['max_depth'] == 1

    evaluated = []

    def finish_second(*args, **kwargs):
        evaluated.append(args[5]['max_depth'])
        return original(*args, **kwargs)

    monkeypatch.setattr(hpo_search, 'evaluate_trial', finish_second)
    result = run_search(*search_args, n_jobs=2, parallel_trials=parallel, progress=lambda _: None)
    assert evaluated == [2]
    assert result['n_trials'] == 2


def test_failed_acceptance_retains_original_milestone_for_retry():
    attempts = []
    accepted = []

    def send(message):
        attempts.append(message)
        if len(attempts) == 2:
            return False
        accepted.append(message)
        return True

    observer = SearchNotifier(send, "fixture", 10)
    observer(SearchProgress("recovered", 0, 100, 0))
    observer(SearchProgress("durable", 10, 100, 1))
    assert observer._last_block == 0
    observer(SearchProgress("durable", 20, 100, 2))
    assert attempts[1] == attempts[2]
    assert ["Saved 10/100" in text for text in accepted] == [False, True, False]
    assert "Saved 20/100" in accepted[-1]
    assert observer._last_block == 2


def test_notify_reports_explicit_acceptance_and_failure(caplog):
    assert notify(lambda _: True, "accepted") is True
    assert notify(lambda _: False, "rejected") is False
    assert "not accepted" in caplog.text
