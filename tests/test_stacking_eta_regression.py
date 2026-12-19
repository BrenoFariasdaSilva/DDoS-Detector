"""Regression coverage for display-only historical ETA and pending accounting."""

import datetime
import io
import queue
import multiprocessing as mp
import pickle
import unittest
from unittest.mock import patch

import stacking
from utils.stacking import run_eta

FILE = "Datasets/ETA/"
PAYLOAD = {
    "file": FILE,
    "execution_mode": "combined_files",
    "attack_types_combined": ["BENIGN", "TFTP"],
    "config": {"stacking": {"sort_pending_by_elapsed_time": True}},
}


def task(global_id, classifier, ratio=0.25, feature_set="Full Features"):
    """Build matrix-free task metadata matching the production plan."""
    return {
        "global_id": global_id,
        "classifier_name": classifier,
        "feature_set": feature_set,
        "execution_mode": "combined_files",
        "data_source_label": f"TrainingAugmented@{int(ratio * 100)}%_CombinedFiles",
        "experiment_mode": "original_training_augmented_training",
        "augmentation_ratio": ratio,
        "hyperparameters_enabled": False,
        "expected_n_features": 2,
        "expected_feature_names": ["a", "b"],
        "expected_n_samples_train": None,
        "expected_n_samples_test": 20,
    }


def row(item, seconds):
    """Build a timing row with the same semantic identity as a task."""
    return {
        "dataset": FILE,
        "model_name": item["classifier_name"],
        "feature_set": item["feature_set"],
        "execution_mode": item["execution_mode"],
        "data_source": item["data_source_label"],
        "experiment_mode": item["experiment_mode"],
        "augmentation_ratio": item["augmentation_ratio"],
        "hyperparameters_enabled": False,
        "attack_types_combined": PAYLOAD["attack_types_combined"],
        "n_features": 2,
        "features_list": ["a", "b"],
        "n_samples_train": 85,
        "n_samples_test": 20,
        "elapsed_time_s": seconds,
    }


class StackingETARegressionTests(unittest.TestCase):
    def test_lifecycle_scopes_and_overrun(self):
        item = dict(task(2, "KNN"), previous_run_duration_seconds=90, previous_run_duration_label="1m 30s")
        with (
            patch.object(run_eta, "monotonic", return_value=10) as clock,
            run_eta.experiment_progress(stacking, item, lambda: "3m 0s") as active,
        ):
            active.begin_fit()
            clock.return_value = 20
            fitted = active.snapshot("Training", "Completed")
            self.assertEqual((fitted["eta"], fitted["source"]), ("1m 20s", "previous run"))
            for phase, status in [
                ("Prediction", "Completed"),
                ("Training", "Failed"),
                ("Metrics", "Completed"),
                ("Model export", "Completed"),
                ("Explainability", "Scheduled"),
            ]:
                event = active.snapshot(phase, status)
                self.assertEqual(event["eta"], "unavailable")
                self.assertIn("Estimated Finish Time: unavailable", run_eta.fields(event))
                self.assertIn("ETA Pending Run Experiments: 3m 0s", run_eta.fields(event))
            clock.return_value = 99.5
            self.assertEqual(active.snapshot("Training", "Completed")["eta"], "<1s")
            clock.return_value = 100
            for value in [90, None, 0, -1, float("inf"), float("nan"), "bad"]:
                item["previous_run_duration_seconds"] = value
                self.assertEqual(active.snapshot("Training", "Completed")["eta"], "unavailable")
            recovered = active.snapshot("Cache persistence", "Recovered")
            self.assertEqual((recovered["eta"], recovered["elapsed"]), ("0s", "unavailable"))
            self.assertEqual(active.snapshot("Explainability", "Skipped")["eta"], "0s")
        self.assertIsNone(run_eta.progress.get())

    def test_queued_start_and_first_periodic_notification_keep_worker_snapshot(self):
        item = dict(
            task(2, "KNN"),
            experiment_run=2,
            feature_local_position=2,
            feature_local_total=3,
            eta_runtime_estimate_s=86460,
            eta_runtime_estimate_source="specific",
        )
        state = stacking.create_eta_pending_run_experiments_state(mp.get_context("spawn"), [item])
        payload = dict(feature_set=item["feature_set"], eta_pending_run_experiments_state=state)
        events: queue.Queue = queue.Queue()
        stream = io.StringIO()
        wall_clock = datetime.datetime
        with (
            patch.object(stacking, "build_feature_process_active_worker_status", return_value={}),
            patch.object(stacking, "datetime", wraps=datetime) as local,
            patch("utils.stacking.worker_events.worker_instant_snapshot", return_value={}),
            run_eta.experiment_progress(
                stacking, item, lambda: stacking.resolve_eta_pending_run_experiments_label(state)
            ) as active,
        ):
            local.timedelta = datetime.timedelta
            local.datetime.now.return_value = wall_clock(
                2026, 12, 31, 23, 59, tzinfo=stacking.ZoneInfo(stacking.SAO_PAULO_TIMEZONE_NAME)
            )
            stacking.publish_feature_process_training_start_event(item, payload, events, {})
            active.worker_state = state
            self.assertEqual(
                active.snapshot("Cache persistence", "Completed")["eta_pending_run_experiments_label"], "0s"
            )
            with patch("training_progress.time.monotonic", side_effect=[0, 10]):
                with stacking.TrainingProgress(
                    item["feature_set"],
                    "KNN",
                    stacking.calculate_execution_time,
                    total_units=3,
                    unit_label="Stage",
                    output_stream=stream,
                    report_interval_seconds=1,
                    estimated_finish_suffix_callback=stacking.format_estimated_finish_time_suffix,
                    eta_callback=lambda label, seconds: stacking.publish_feature_process_training_eta_event(
                        item, payload, events, label, seconds, {}
                    ),
                ) as reporter:
                    reporter.report_unit(1)
        stacking.finish_eta_pending_run_experiment(state, item)
        eligible: set = set()
        with (
            run_eta.experiment_progress(stacking, task(2, "SVM"), lambda: "another run"),
            patch.object(stacking, "accept_telegram_message", return_value=True) as send,
        ):
            stacking.send_feature_process_training_start_notification(
                events.get_nowait(), {2: item}, 3, set(), eligible, {}
            )
            update = events.get_nowait()
            notified: set = set()
            for _ in range(2):
                stacking.send_feature_process_training_eta_notification(update, {2: item}, 3, notified, eligible)
        start, periodic = [call.args[1] for call in send.call_args_list]
        self.assertIn("Initial ETA: 1d 0h 1m 0s", start)
        self.assertIn("Estimated Finish Time: 00h:00m-02/01/2027", start)
        self.assertIn("ETA scope: remaining experiment", start)
        for text in [periodic, stream.getvalue()]:
            self.assertIn("ETA: 20s", text)
            self.assertIn("ETA scope: active fit | ETA Source: completed units", text)
            self.assertIn("ETA Pending Run Experiments: 1d 0h 1m 0s", text)
            self.assertIn("Estimated Finish Time: 23h:59m-31/12/2026", text)

    def test_first_run_uses_current_cache_without_changing_previous_run_label(self):
        tasks = [task(1, "Gradient Boosting"), task(2, "KNN", 0.5)]
        cache = {
            "gb": row(tasks[0], 3600),
            "knn1": row(task(9, "KNN"), 100),
            "knn2": row(task(10, "KNN", 0.75), 300),
            "invalid": row(task(11, "KNN"), float("nan")),
        }
        with (
            patch.object(stacking, "get_current_experiment_run", return_value=1),
            patch.object(stacking, "discover_cache_artifact_run_numbers", return_value=[1]),
        ):
            stacking.annotate_previous_run_durations(tasks, FILE, {}, PAYLOAD["attack_types_combined"], cache)
        self.assertEqual([t["previous_run_duration_label"] for t in tasks], ["unavailable"] * 2)
        self.assertEqual([stacking.resolve_pending_task_duration(t) for t in tasks], [3600, 200])
        self.assertEqual([t["eta_runtime_estimate_source"] for t in tasks], ["specific", "classifier_average"])
        self.assertIn("1h 3m 20s", stacking.build_eta_pending_run_experiments_label(tasks))
        self.assertIsNone(stacking.feature_process_cache_result(tasks[0], cache, PAYLOAD["attack_types_combined"]))

    def test_sorting_and_eta_share_estimator_without_reordering_when_disabled(self):
        tasks = [task(1, "Gradient Boosting"), task(2, "KNN")]
        cache = {"gb": row(tasks[0], 100), "knn": row(tasks[1], 20)}
        stacking.annotate_pending_runtime_estimates(tasks, cache, PAYLOAD)
        self.assertEqual([t["global_id"] for t in tasks], [1, 2])
        pending = {"Full Features": tasks.copy()}
        stacking.sort_pending_feature_process_tasks_by_elapsed_time(pending, cache, PAYLOAD)
        self.assertEqual([t["global_id"] for t in pending["Full Features"]], [2, 1])
        for item in tasks:
            self.assertEqual(item["eta_runtime_estimate_s"], item["pending_elapsed_time_estimate_s"])

    def test_earlier_run_timing_is_available_even_without_current_cache(self):
        item = task(1, "Gradient Boosting")
        prior = {"gb": row(item, 120)}
        with (
            patch.object(stacking, "get_current_experiment_run", return_value=2),
            patch.object(stacking, "discover_cache_artifact_run_numbers", return_value=[1, 2]),
            patch.object(stacking, "build_experiment_run_config", return_value={}),
            patch.object(stacking, "load_cache_results", return_value=prior),
        ):
            stacking.annotate_previous_run_durations([item], FILE, {}, PAYLOAD["attack_types_combined"], {})
        self.assertEqual(stacking.resolve_pending_task_duration(item), 120)
        self.assertEqual(item["previous_run_duration_label"], "unavailable")

    def test_pending_state_counts_unknowns_and_removes_terminal_tasks_once(self):
        tasks = [task(1, "KNN"), task(2, "SVM"), task(3, "Gradient Boosting")]
        tasks[0]["eta_runtime_estimate_s"] = 50
        tasks[2].update(previous_run_duration_seconds=70, eta_runtime_estimate_s=10)
        state = stacking.create_eta_pending_run_experiments_state(mp.get_context("spawn"), tasks)
        self.assertEqual(
            stacking.resolve_eta_pending_run_experiments_label(state),
            stacking.build_eta_pending_run_experiments_label(tasks),
        )
        self.assertIn("1 without estimates", stacking.resolve_eta_pending_run_experiments_label(state))
        for item in [tasks[1], tasks[1], tasks[0]]:
            stacking.finish_eta_pending_run_experiment(state, item)
        self.assertIn("1m 10s", stacking.resolve_eta_pending_run_experiments_label(state))
        stacking.finish_eta_pending_run_experiment(state, tasks[2])
        self.assertEqual(stacking.resolve_eta_pending_run_experiments_label(state), "0s")
        self.assertIn("unavailable", stacking.build_eta_pending_run_experiments_label([task(4, "SVM")]))

    def test_pending_state_accepts_terminal_updates_from_spawned_worker(self):
        ctx = mp.get_context("spawn")
        known = dict(global_id=1, previous_run_duration_seconds="65", eta_runtime_estimate_s=20)
        unknown = dict(global_id=3, previous_run_duration_seconds="nan")
        state = stacking.create_eta_pending_run_experiments_state(ctx, [known, unknown])
        worker_callback = pickle.loads(b"cstacking\nfinish_eta_pending_run_experiment\n.")
        self.assertIs(worker_callback, stacking.finish_eta_pending_run_experiment)
        self.assertEqual(
            stacking.resolve_eta_pending_run_experiments_label(state),
            "1m 5s (partial estimated serial work; 1 without estimates)",
        )
        worker = ctx.Process(target=worker_callback, args=(state, unknown))
        try:
            worker.start()
            worker.join(timeout=30)
            self.assertFalse(worker.is_alive(), "Worker did not exit after marking its task terminal")
            self.assertEqual(worker.exitcode, 0)
        finally:
            if worker.is_alive():
                worker.terminate()
                worker.join()
            worker.close()
        self.assertEqual(
            stacking.resolve_eta_pending_run_experiments_label(state),
            "1m 5s (estimated serial work at snapshot)",
        )


if __name__ == "__main__":
    unittest.main()
