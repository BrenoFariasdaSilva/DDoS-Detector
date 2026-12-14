"""Exercise the real progress/ETA and admission boundaries on isolated, bounded fixtures."""

from contextlib import redirect_stdout
from io import StringIO
import multiprocessing as mp
import os
import sys
from queue import Queue
from unittest.mock import patch

import pytest

from utils.stacking import memory_telemetry as mt
from utils.stacking import run_scheduler
from utils.stacking.run_budget import RunBudget, RunTask
from utils.stacking.run_context import scope
from utils.stacking.run_demand import FitDemand


def test_operator_fixture_reaches_local_progress_and_telegram_once():
    import stacking

    task: dict = {
        "experiment_run": 6,
        "feature_set": "Full Features",
        "classifier_name": "Gradient Boosting",
        "augmentation_ratio": 0.25,
        "hyperparameters_enabled": True,
        "global_id": 1,
        "feature_local_position": 1,
        "feature_local_total": 317,
    }
    events: Queue = Queue()

    def callback(label, seconds):
        stacking.publish_feature_process_training_eta_event(task, task, events, label, seconds, {})

    report = mt.sample_process(os.getpid())
    # Rounded operator values, deliberately separate from real kernel observations.
    report.update(
        mt.parse_rollup(
            "\n".join(
                f"{name}: {round(value * 2**20)} kB"
                for name, value in dict(
                    Rss=68.154,
                    Pss=68.148,
                    Anonymous=25.260,
                    Pss_File=42.888,
                    Private_Clean=43.025,
                    Private_Dirty=25.121,
                ).items()
            )
        )
    )
    out = StringIO()
    with (
        redirect_stdout(out),
        scope(execution_id="telemetry", run_id=6, phase="training"),
        patch.object(mt, "sample_process", return_value=report) as probe,
        patch.object(stacking, "build_feature_process_active_worker_status", return_value={}),
        patch.object(stacking, "accept_telegram_message", return_value=True) as send,
    ):
        with stacking.build_training_progress(
            task["feature_set"],
            task["classifier_name"],
            total_units=10,
            unit_label="Stage",
            config={"evaluation": {"training_progress_interval_minutes": 1}},
            eta_callback=callback,
        ) as progress:
            progress.report_unit(1)
            assert not probe.called
            progress.start_time -= 120
            progress.last_report_time -= 120
            progress.report_unit(2)
            progress.report_unit(3)
            progress.report_unit(10)
        event = events.get_nowait()
        assert events.empty()
        probe.assert_called_once()
        assert event["worker_resource_snapshot"]["memory"] is report
        notified: set[int] = set()
        for _ in range(2):
            stacking.send_feature_process_training_eta_notification(event, {1: task}, 317, notified, {1})
        send.assert_called_once()
        message = send.call_args.args[1]
        assert "[TRAINING ETA]" in message
        for body in (message, out.getvalue()):
            for label in (
                "Worker RAM: 68.2 GiB",
                "Process RSS: 68.154",
                "PSS: 68.148",
                "USS: 68.146",
                "Anonymous: 25.260",
                "File PSS: 42.888",
                "Host available:",
                report["sampled_at"],
            ):
                assert body.count(label) == 1
        stale = dict(report, sampled_monotonic=report["sampled_monotonic"] - 120)
        text = stacking.format_training_resource_suffix(dict(event["worker_resource_snapshot"], memory=stale))
        assert "stale" in text and "68.2 GiB" not in text


def _boundary(task):
    if task.payload is not None:
        task.payload.wait(timeout=15)
    run_scheduler.request_phase(("features",))
    if task.payload is not None:
        task.payload.wait(timeout=15)


@pytest.mark.skipif(sys.platform not in ("linux", "darwin"), reason="POSIX selected run scheduler")
@pytest.mark.parametrize("spawned", [False, True])
def test_scheduler_records_owned_process_identities_once(tmp_path, spawned):
    barrier = mp.get_context("spawn").Barrier(2) if spawned else None
    demand = FitDemand(1, 0, 0, 0, {}, 1, 0, 1, 0)
    events: list[dict] = []
    tasks = [RunTask(run, barrier, 1, phases={("features",): demand}) for run in (2, 6)]
    run_scheduler.execute_runs(
        tasks,
        _boundary,
        config={},
        scratch_dir=tmp_path,
        refresh=lambda task: task,
        on_event=events.append,
        budget=RunBudget(2 if spawned else 1, 1, 2),
    )
    grants = [event for event in events if event["state"] == "phase_granted"]
    assert sorted(event["run_id"] for event in grants) == [2, 6]
    for event in grants:
        claim = event["resources"]
        assert claim["required_memory_bytes"] == (2 if spawned else 1)
        report = claim["memory"]
        rows = report["processes"]
        assert len(rows) == report["aggregate"]["process_count"] == (3 if spawned else 1)
        assert len({row["tgid"] for row in rows}) == len(rows)
        assert rows[0]["tgid"] == os.getpid()
        assert rows[0]["role"] == ("Coordinator" if spawned else "Inline")
        assert rows[0]["run_id"] == (None if spawned else event["run_id"])
        if spawned:
            assert {row["run_id"] for row in rows[1:]} == {2, 6}
        assert report["aggregate"]["rss_sum_bytes"] == sum(row["rss_bytes"] for row in rows)
