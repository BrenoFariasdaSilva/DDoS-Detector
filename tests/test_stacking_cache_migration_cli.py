"""The standalone migration command and automatic integration share one safe engine."""

from contextlib import redirect_stdout
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from utils.stacking import cache_migration_cli, canonical_cache
from utils.stacking.cache_runtime import CacheRuntime

ROOT = Path(__file__).resolve().parents[1]


class MigrationCommandTests(unittest.TestCase):
    """Exercise the published arguments against real bounded canonical snapshots."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = cache_migration_cli.load_config(ROOT / "config.yaml")
        self.runtime = CacheRuntime(self.config)
        for run in (1, 3):
            config = copy.deepcopy(self.config)
            config.setdefault("stacking", {})["experiment_run"] = run
            path = canonical_cache.cache_path(str(self.root), config, self.runtime)
            path.parent.mkdir(parents=True, exist_ok=True)
            row = {
                "experiment_id": f"fixture-{run}",
                "experiment_run": run,
                "dataset": str(self.root) + "/",
                "execution_mode": "combined_files",
                "experiment_mode": "original_only",
                "data_source": "Original Combined Files",
                "augmentation_ratio": 0.0,
                "feature_set": "Full Features",
                "feature_selection_enabled": False,
                "model_name": "KNN",
                "model": "KNeighborsClassifier",
                "classifier_type": "Individual",
                "hyperparameters_enabled": False,
                "hyperparameter_mode": "Default Hyperparameters",
                "data_augmentation_enabled": False,
                "n_features": 2,
                "n_samples_train": 8,
                "n_samples_test": 2,
                "features_list": '["a", "b"]',
                "attack_types_combined": '["A", "B"]',
                "hyperparameters": '{"n_neighbors": 5}',
                "accuracy": 0.8,
                "weighted_precision": 0.7,
                "weighted_recall": 0.6,
                "weighted_f1_score": 0.65,
                "macro_f1_score": 0.65,
                "per_class_f1_scores": '[{"class_label":"A","f1_score":0.7},{"class_label":"B","f1_score":0.6}]',
                "fpr": 0.1,
                "fnr": 0.2,
                "elapsed_time_s": 123.4567,
                "cv_method": "StratifiedKFold",
            }
            output = io.StringIO()
            writer = csv.DictWriter(output, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            path.write_text(output.getvalue())
            Path(str(path) + ".bak").write_bytes(path.read_bytes())

    def snapshot(self):
        return {
            str(path.relative_to(self.root)): (hashlib.sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
            for path in self.root.rglob("*")
            if path.is_file()
        }

    def invoke(self, *options):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cache_migration_cli.main(
                ["--dataset-path", str(self.root), "--config", str(ROOT / "config.yaml"), "--format", "json", *options]
            )
        return code, json.loads(output.getvalue())

    def test_default_preview_and_selected_run_are_read_only(self):
        before = self.snapshot()
        code, report = self.invoke()
        self.assertEqual(code, 0)
        self.assertEqual(report["mode"], "preview")
        self.assertEqual([row["run"] for row in report["runs"]], [1, 3])
        self.assertEqual(report["summary"]["primary_records"], 2)
        self.assertEqual(report["summary"]["files_modified"], 0)
        self.assertEqual(before, self.snapshot())
        code, report = self.invoke("--experiment-runs", "3", "--dry-run")
        self.assertEqual(code, 0)
        self.assertEqual([row["run"] for row in report["runs"]], [3])
        self.assertEqual(before, self.snapshot())

    def test_apply_verify_and_second_application_are_idempotent(self):
        code, applied = self.invoke("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(applied["summary"]["migrated_records"], 2)
        self.assertEqual(applied["summary"]["files_modified"], 4)
        self.assertEqual(applied["summary"]["scientific_values_modified"], 0)
        before = self.snapshot()
        code, verified = self.invoke("--verify-only")
        self.assertEqual(code, 0)
        self.assertFalse(verified["summary"]["migration_required"])
        self.assertEqual(before, self.snapshot())
        code, second = self.invoke("--apply")
        self.assertEqual(code, 0)
        self.assertEqual(second["summary"]["migrated_records"], 0)
        self.assertEqual(second["summary"]["files_modified"], 0)
        self.assertEqual(before, self.snapshot())
        for row in applied["runs"]:
            for file in row["files"]:
                self.assertTrue(file["metrics_preserved"])
                self.assertTrue(file["backup_consistent"])
                self.assertEqual(file["before"]["rows"], file["after"]["rows"])
                self.assertNotEqual(file["before"]["sha256"], file["after"]["sha256"])
                self.assertIn("cache_schema_version", file["after"]["columns"])

    def test_repairable_primary_corruption_is_audited_without_failure(self):
        path = next(self.root.rglob("*_Run_1.csv"))
        path.write_text("broken\nmalformed snapshot\n")
        before = self.snapshot()
        code, preview = self.invoke("--dry-run")
        self.assertEqual(code, 0)
        self.assertGreater(preview["runs"][0]["corrupt"], 0)
        self.assertTrue(preview["summary"]["migration_required"])
        self.assertEqual(before, self.snapshot())
        code, applied = self.invoke("--apply")
        self.assertEqual(code, 0)
        self.assertTrue(applied["summary"]["metrics_preserved"])
        code, verified = self.invoke("--verify-only")
        self.assertEqual(code, 0)
        self.assertFalse(verified["summary"]["migration_required"])

    def test_verify_reports_outdated_schema_with_nonzero_status(self):
        before = self.snapshot()
        code, report = self.invoke("--verify-only")
        self.assertNotEqual(code, 0)
        self.assertTrue(report["summary"]["migration_required"])
        self.assertEqual(before, self.snapshot())

    def test_mode_conflicts_and_invalid_run_indices_are_parser_errors(self):
        for options in (
            ("--apply", "--verify-only"),
            ("--dry-run", "--apply"),
            ("--experiment-runs", "0"),
            ("--experiment-runs", "-1"),
            ("--experiment-runs", "x"),
        ):
            with self.subTest(options=options), redirect_stdout(io.StringIO()), mock.patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    cache_migration_cli.main(["--dataset-path", str(self.root), *options])
                self.assertEqual(caught.exception.code, 2)

    def test_summary_separates_primary_records_from_backup_audit(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = cache_migration_cli.main(["--dataset-path", str(self.root), "--config", str(ROOT / "config.yaml")])
        self.assertEqual(code, 0)
        self.assertIn("Total primary experiments: 2", output.getvalue())
        self.assertIn("BACKUP AND HISTORICAL SOURCE AUDIT", output.getvalue())
        self.assertIn("Files modified: 0", output.getvalue())
        self.assertIn("sha256=", output.getvalue())

    def test_startup_memoization_is_scoped_to_each_cache_family(self):
        config = copy.deepcopy(self.config)
        report = {
            "dataset": str(self.root),
            "mode": "apply",
            "schema_version": 2,
            "runs": [],
            "summary": {
                "primary_records": 0,
                "migration_required": False,
                "migrated_records": 0,
                "already_current": 0,
                "scientific_values_modified": 0,
                "files_would_change": 0,
                "files_modified": 0,
                "metrics_preserved": True,
            },
            "duration_seconds": 0.0,
        }
        first, second = str(self.root / "a.csv"), str(self.root / "b.csv")
        with (
            mock.patch("utils.stacking.cache_migration.migrate_dataset", return_value=report) as migrate,
            redirect_stdout(io.StringIO()),
        ):
            cache_migration_cli.ensure_startup_migration(first, config, self.runtime)
            cache_migration_cli.ensure_startup_migration(second, config, self.runtime)
            cache_migration_cli.ensure_startup_migration(first, config, self.runtime)
        self.assertEqual(migrate.call_count, 2)
        self.assertEqual([call.args[0] for call in migrate.call_args_list], [first, second])

    def test_cache_only_intent_never_applies_startup_migration(self):
        config = copy.deepcopy(self.config)
        config.setdefault("execution", {})["cache_recovery_only"] = True
        with mock.patch(
            "utils.stacking.cache_migration.migrate_dataset", side_effect=AssertionError("migration write")
        ):
            self.assertIsNone(cache_migration_cli.ensure_startup_migration(str(self.root), config, self.runtime))

    def test_standalone_preview_does_not_import_training_modules(self):
        script = '''
import importlib.abc, json, sys
class ForbiddenTraining(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {
            'stacking', 'classifiers', 'sklearn', 'torch', 'tensorflow',
            'xgboost', 'lightgbm', 'lstm', 'autoencoder',
        }:
            raise AssertionError('Unexpected training import '+fullname)
sys.meta_path.insert(0,ForbiddenTraining())
from utils.stacking.cache_migration_cli import main
raise SystemExit(main(sys.argv[1:]))
'''
        before = self.snapshot()
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-W",
                "error",
                "-c",
                script,
                "--dataset-path",
                str(self.root),
                "--config",
                str(ROOT / "config.yaml"),
                "--format",
                "json",
            ],
            cwd=ROOT,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
        self.assertEqual(json.loads(result.stdout)["summary"]["primary_records"], 2)
        self.assertEqual(before, self.snapshot())


if __name__ == "__main__":
    unittest.main()
