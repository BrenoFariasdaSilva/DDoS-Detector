"""Regression coverage for display-only historical ETA and pending accounting."""

import multiprocessing as mp
import pickle
import unittest
from unittest.mock import patch

import stacking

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
