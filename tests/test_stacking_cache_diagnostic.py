"""Cache-only execution must share planning without entering the training lifecycle."""

from contextlib import ExitStack, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

import stacking
from utils.stacking import cache_recovery, canonical_cache


class CacheDiagnosticTests(unittest.TestCase):
    """Exercise the real CLI merge, cache reader, planner and matcher with bounded rows."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = str(self.root) + "/"
        self.config = stacking.get_default_config()
        self.config["execution"].update(
            dataset_path=self.dataset, execution_mode="combined_files", test_data_augmentation=True
        )
        self.config["stacking"].update(
            enabled_classifiers=["KNN"],
            experiment_runs=5,
            methods={
                "augmentation": True,
                "feature_selection": False,
                "hyperparameter_optimization": False,
                "stacking": False,
                "automl": False,
            },
        )
        for run in range(1, 6):
            config = stacking.build_experiment_run_config(self.config, run)
            parameters = json.loads(
                stacking.serialize_effective_estimator_parameters(stacking.get_models(config)["KNN"])
            )
            rows = []
            for ratio in (None, 0.25, 0.5, 0.75, 1.0):
                row = {
                    "experiment_id": f"fixture-{run}",
                    "classifier_type": "Individual",
                    "hyperparameters_enabled": False,
                    "hyperparameter_mode": "Default Hyperparameters",
                    "n_features": 2,
                    "n_samples_test": 2,
                    "accuracy": 0.9,
                    "precision": 0.8,
                    "recall": 0.7,
                    "f1_score": 0.75,
                    "fpr": 0.1,
                    "fnr": 0.2,
                    "elapsed_time_s": 1.0,
                    "cv_method": "StratifiedKFold",
                    "rfe_ranking": None,
                }
                row.update(
                    experiment_run=run,
                    dataset=self.dataset,
                    execution_mode="combined_files",
                    attack_types_combined=["A", "B"],
                    experiment_mode="original_only" if ratio is None else "original_training_augmented_training",
                    data_source=(
                        "Original Combined Files"
                        if ratio is None
                        else f"TrainingAugmented@{int(ratio * 100)}%_CombinedFiles"
                    ),
                    feature_set="Full Features",
                    feature_selection_enabled=False,
                    model_name="KNN",
                    model="KNeighborsClassifier",
                    features_list=["a", "b"],
                    hyperparameters=parameters,
                    augmentation_ratio=ratio or 0.0,
                    data_augmentation_enabled=ratio is not None,
                    n_samples_train=8 if ratio is None else 8 + round(8 * ratio),
                )
                rows.append(row)
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(stacking.flatten_and_serialize_results(rows))
            frame.to_csv(path, index=False)
            frame.to_csv(str(path) + ".bak", index=False)

    def snapshot(self):
        return {str(path.relative_to(self.root)): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}

    def forbidden_operations(self):
        stack = ExitStack()
        for name in (
            "fit_classifier_with_progress",
            "evaluate_individual_classifier",
            "evaluate_stacking_classifier",
            "load_dataset",
            "prepare_evaluation_data_splits",
            "initialize_logger",
            "send_telegram_message",
            "send_exception_via_telegram",
            "get_cache_file_path",
            "get_stacking_output_dir",
        ):
            stack.enter_context(mock.patch.object(stacking, name, side_effect=AssertionError(name)))
        stack.enter_context(mock.patch.object(KNeighborsClassifier, "fit", side_effect=AssertionError("fit")))
        stack.enter_context(mock.patch.object(KNeighborsClassifier, "predict", side_effect=AssertionError("predict")))
        stack.enter_context(mock.patch.object(Path, "mkdir", side_effect=AssertionError("mkdir")))
        return stack

    def test_recorded_optimized_variants_missing_source_and_current_pending_are_separate(self):
        self.config["stacking"]["experiment_runs"] = 1
        self.config["stacking"]["methods"]["hyperparameter_optimization"] = True
        path = canonical_cache.cache_path(self.dataset, self.config, stacking)
        frame = pd.read_csv(path)
        optimized = frame.copy()
        optimized["hyperparameters_enabled"] = True
        optimized["hyperparameter_mode"] = "Optimized Hyperparameters"
        optimized["hyperparameters"] = optimized["hyperparameters"].map(
            lambda value: json.dumps({**json.loads(value), "n_neighbors": 7})
        )
        for source in (path, Path(str(path) + ".bak")):
            pd.concat([frame, optimized]).to_csv(source, index=False)
        artifact = self.root / "Classifiers_Hyperparameters/Hyperparameter_Optimization_Results.csv"
        artifact.parent.mkdir()
        pd.DataFrame(
            [
                {
                    "dataset_path": self.dataset,
                    "base_csv": "source.csv",
                    "model": "KNN",
                    "feature_selection_method": "Full Features",
                    "best_params": '{"n_neighbors": 3}',
                }
            ]
        ).to_csv(artifact, index=False)
        for available in (True, False):
            if not available:
                artifact.unlink()
            before = self.snapshot()
            with self.forbidden_operations():
                report = cache_recovery.run(self.config, stacking, emit=False)
            self.assertEqual(report["totals"]["recovered"], 10)
            self.assertEqual(report["totals"]["planned_recovered"], 5)
            self.assertEqual(report["totals"]["historical_variants"], 5)
            self.assertEqual(report["totals"]["pending"], 5 if available else 0)
            self.assertEqual(report["totals"]["on_disk_recovered"], 0)
            self.assertEqual(before, self.snapshot())
            self.assertFalse(any(item["status"] == "rejected" for item in report["details"]))

    def test_exact_combined_hpo_and_normal_builder_use_identical_source(self):
        from utils.hpo_features import PROTOCOL, digest
        from utils.hpo_search import software_identity
        from utils.stacking.synthetic_provenance import describe_source_bytes

        self.config["stacking"]["experiment_runs"] = 1
        self.config["stacking"]["methods"]["hyperparameter_optimization"] = True
        source = self.root / "source.csv"
        source.write_text("a,b,Label\n" + "1,2,A\n" * 5 + "3,4,B\n" * 5)
        larger = self.root / "z_source.csv"
        larger.write_text(source.read_text() + "5,6,B\n" * 10)
        records = [
            describe_source_bytes(path) for path in stacking.order_files_by_size_descending([str(source), str(larger)])
        ]
        current = stacking.build_experiment_run_config(self.config, 1)
        current["stacking"]["_cache_original_sources"] = [
            {"name": name.name, "sha256": checksum} for name, _, checksum in records
        ]
        current["stacking"]["_hpo_target_features"] = {"Full Features": ["a", "b"]}
        data = {
            "scope": "combined_files",
            "logical_source": self.dataset,
            "predictors": ["a", "b"],
            "protocol": PROTOCOL,
            "seed": 42,
            "test_size": 0.2,
            "scientific_context": canonical_cache.scientific_context(current, {"experiment_mode": "original_only"}),
        }
        rep = {"strategy": "full", "inputs": ["a", "b"], "outputs": ["a", "b"], "components": None}
        identity = {
            "version": 1,
            "protocol": PROTOCOL,
            "dataset": data,
            "representation": rep,
            "classifier": "KNN",
            "software": software_identity(stacking.get_models(current)["KNN"]),
            "ordered_grid": [{"n_neighbors": 3}],
            "estimator_params": {},
            "linear_svc_substitution": False,
        }
        artifact = self.root / "Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv"
        artifact.parent.mkdir()
        pd.DataFrame(
            [
                {
                    "dataset_path": self.dataset,
                    "dataset_scope": "combined_files",
                    "base_csv": "",
                    "model": "KNN",
                    "feature_selection_method": "Full Features",
                    "best_params": '{"n_neighbors": 3}',
                    "experiment_id": digest(identity),
                    "experiment_identity": json.dumps(identity),
                    "n_trials": 1,
                    "feature_set_identity": digest({"dataset": data, "representation": rep}),
                    "strategy": "full",
                    "requested_strategy": "full",
                    "cv_protocol": PROTOCOL,
                    "ordered_features": '["a", "b"]',
                    "input_features": '["a", "b"]',
                }
            ]
        ).to_csv(artifact, index=False)
        before = self.snapshot()
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(before, self.snapshot())
        models, _ = stacking.build_optimized_hyperparameter_models(self.dataset, current)
        self.assertEqual(models["__hpo_by_feature__"]["Full Features"]["KNN"].n_neighbors, 3)
        self.assertEqual(result["runs"][0]["hpo_sources"], current["stacking"]["hpo_sources_by_feature"])
        self.assertEqual(result["runs"][0]["hpo_sources"]["Full Features"]["KNN"]["selection"], "exact")

    def test_all_five_runs_and_four_ratios_use_production_matches_read_only(self):
        before = self.snapshot()
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual([report["seed"] for report in result["runs"]], [42, 43, 44, 45, 46])
        self.assertEqual([report["recovered"] for report in result["runs"]], [5] * 5)
        self.assertEqual(result["totals"]["verified"], 0)
        self.assertEqual(result["totals"]["migrated"], 25)
        self.assertEqual(result["totals"]["on_disk_recovered"], 0)
        self.assertEqual(result["totals"]["after_migration_recovered"], 25)
        self.assertEqual(result["totals"]["duplicates"], 25)
        for report in result["runs"]:
            self.assertEqual(report["migrated"], 5)
            self.assertEqual(report["verified"], 0)
            self.assertEqual(report["on_disk_recovered"], 0)
            self.assertEqual(report["after_migration_recovered"], 5)
            self.assertTrue(report["migration_required"])
            self.assertEqual(report["eligible"], report["recovered"] + report["pending"] + report["unresolved"])
        self.assertEqual(before, self.snapshot())

    def test_cli_skip_rules_exclude_original_results_from_recovered_counts(self):
        args = [
            "stacking.py",
            "--skip-combination",
            "0",
            "--test-augmentation",
            "--enable-augmentation",
            "--combined-files",
            "--experiment-runs",
            "5",
        ]
        with mock.patch("sys.argv", args):
            config = stacking.merge_configs(stacking.get_default_config(), self.config, stacking.parse_cli_args())
        with self.forbidden_operations():
            result = cache_recovery.run(config, stacking, emit=False)
        self.assertEqual(result["totals"]["canonical"], 25)
        self.assertEqual(result["totals"]["skipped"], 5)
        self.assertEqual(result["totals"]["eligible"], 20)
        self.assertEqual(result["totals"]["migrated"], 20)
        self.assertEqual(result["totals"]["pending"], 0)

    def test_strict_policy_does_not_falsely_verify_historical_rows(self):
        before = self.snapshot()
        for alias in (None, False, True):
            with self.subTest(deprecated_alias=alias):
                self.config["stacking"].pop("trust_legacy_cache", None)
                if alias is not None:
                    self.config["stacking"]["trust_legacy_cache"] = alias
                with self.forbidden_operations():
                    result = cache_recovery.run(self.config, stacking, emit=False)
                self.assertEqual(result["totals"]["recovered"], 25)
                self.assertEqual(result["totals"]["migrated"], 25)
                self.assertEqual(result["totals"]["verified"], 0)
                self.assertEqual(result["totals"]["pending"], 0)
                self.assertEqual(before, self.snapshot())

    def test_wrong_dataset_metadata_is_not_used_for_population_inference(self):
        self.config["stacking"]["experiment_runs"] = 1
        path = canonical_cache.cache_path(self.dataset, self.config, stacking)
        for source in (path, Path(str(path) + ".bak")):
            frame = pd.read_csv(source)
            frame["dataset"] = "other-dataset/"
            frame.to_csv(source, index=False)
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        report = result["runs"][0]
        self.assertFalse(report["plan_complete"])
        self.assertEqual(report["recovered"], 0)
        self.assertEqual(report["eligible"], report["unresolved"])

    def test_main_dispatch_returns_before_training_lifecycle(self):
        self.config["execution"]["cache_recovery_only"] = True
        with self.forbidden_operations(), redirect_stdout(io.StringIO()):
            result = stacking.main(self.config)
        self.assertEqual(result["totals"]["recovered"], 25)

    def test_cli_uses_normal_arguments_and_errors_without_notifications(self):
        config = self.root / "settings.yaml"
        config.write_text(
            "stacking:\n  enabled_classifiers: [KNN]\n  methods:\n    feature_selection: false\n   "
            " hyperparameter_optimization: false\n    stacking: false\n    augmentation: true\n    automl: false\n"
        )
        args = [
            "stacking.py",
            "--config",
            str(config),
            "--dataset-path",
            self.dataset,
            "--combined-files",
            "--experiment-runs",
            "5",
            "--enable-augmentation",
            "--test-augmentation",
            "--cache-recovery-only",
            "--cache-recovery-format",
            "json",
        ]
        before = self.snapshot()
        output = io.StringIO()
        with self.forbidden_operations(), mock.patch("sys.argv", args), redirect_stdout(output):
            self.assertEqual(cache_recovery.cli(stacking), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["totals"]["migrated"], 25)
        self.assertEqual(result["totals"]["verified"], 0)
        alias_output = io.StringIO()
        with (
            self.forbidden_operations(),
            mock.patch("sys.argv", [*args, "--trust-legacy-cache"]),
            redirect_stdout(alias_output),
        ):
            self.assertEqual(cache_recovery.cli(stacking), 0)
        alias_result = json.loads(alias_output.getvalue())
        self.assertEqual(alias_result["totals"], result["totals"])
        self.assertEqual(alias_result["details"], result["details"])
        self.assertEqual(before, self.snapshot())
        args[args.index(self.dataset)] = str(self.root / "missing")
        with self.forbidden_operations(), mock.patch("sys.argv", args), mock.patch("sys.stderr", io.StringIO()):
            self.assertEqual(cache_recovery.cli(stacking), 2)

    def test_shared_prototype_filter_preserves_original_selection_and_order(self):
        models = {name: object() for name in ("KNN", "Random Forest", "LSTM", "FT-Transformer", "Extra Trees")}
        for enabled in (None, [], ["KNN", "KNN"], ["LSTM", "Extra Trees"], ["Unknown"]):
            with self.subTest(enabled=enabled):
                config = {"stacking": {"enabled_classifiers": enabled}}
                expected = {
                    name: model
                    for name, model in models.items()
                    if (
                        name not in ("FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM")
                        if enabled is None
                        else name in enabled
                    )
                }
                with mock.patch.object(
                    stacking.classifier_catalog, "stacking_prototypes", return_value=models
                ) as build:
                    actual = stacking.classifier_catalog.enabled_stacking_prototypes(config)
                build.assert_called_once_with(config)
                self.assertEqual(list(actual), list(expected))
                self.assertTrue(all(actual[name] is expected[name] for name in actual))

    def test_diagnostic_construction_errors_do_not_notify(self):
        args = ["stacking.py", "--cache-recovery-only", "--dataset-path", self.dataset, "--combined-files"]
        with (
            self.forbidden_operations(),
            mock.patch("sys.argv", args),
            mock.patch("sys.stderr", io.StringIO()),
            mock.patch.object(
                stacking.classifier_catalog,
                "stacking_prototypes",
                side_effect=ValueError("invalid estimator configuration"),
            ),
        ):
            self.assertEqual(cache_recovery.cli(stacking), 2)

    def test_invalid_yaml_trust_value_does_not_enable_authorization(self):
        path = self.root / "invalid.yaml"
        settings = "stacking:\n  enabled_classifiers: [KNN]\n"
        path.write_text(settings + "  trust_legacy_cache: 'yes'\n")
        args = [
            "stacking.py",
            "--cache-recovery-only",
            "--dataset-path",
            self.dataset,
            "--combined-files",
            "--experiment-runs",
            "5",
            "--disable-feature-selection",
            "--disable-hyperparameters",
            "--disable-stacking",
            "--disable-automl",
            "--enable-augmentation",
            "--test-augmentation",
            "--cache-recovery-format",
            "json",
            "--config",
            str(path),
        ]
        results = []
        for include_alias in (True, False):
            if not include_alias:
                path.write_text(settings)
            before = self.snapshot()
            with (
                self.forbidden_operations(),
                mock.patch("sys.argv", args),
                redirect_stdout(io.StringIO()) as output,
            ):
                self.assertEqual(cache_recovery.cli(stacking), 0)
            result = json.loads(output.getvalue())
            self.assertEqual(result["totals"]["migrated"], 25)
            self.assertEqual(result["totals"]["verified"], 0)
            self.assertEqual(before, self.snapshot())
            results.append(result)
        self.assertEqual(results[0]["totals"], results[1]["totals"])
        self.assertEqual(results[0]["details"], results[1]["details"])

    def test_yaml_inspection_is_detected_before_supervision(self):
        from utils.boot_recovery import stacking_recovery_requested, maybe_stacking_boot_launch

        config = self.root / "inspection.yaml"
        config.write_text("execution:\n  cache_recovery_only: true\n")
        arguments = ["--config", str(config)]
        self.assertTrue(stacking_recovery_requested(stacking.__file__, arguments))
        with (
            mock.patch("sys.argv", ["stacking.py", *arguments]),
            mock.patch("utils.oom_supervisor.maybe_supervise", side_effect=AssertionError("supervision")),
        ):
            maybe_stacking_boot_launch(stacking.__file__)

    def test_summary_and_detailed_csv_are_explicit_about_legacy_trust(self):
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        for format_name, expected in (("summary", "[CACHE - MIGRATED]"), ("csv", "production_cache_match")):
            with redirect_stdout(io.StringIO()) as output:
                cache_recovery.render(result, format_name)
            self.assertIn(expected, output.getvalue())

    def test_mixed_hpo_schema_and_skip_rules_are_read_only(self):
        config = stacking.build_experiment_run_config(self.config, 1)
        path = canonical_cache.cache_path(self.dataset, config, stacking)
        frame = pd.read_csv(path)
        sources = '{"KNN": {"source": "dataset", "path": "historical-hpo.csv"}}'
        frame['hpo_parameter_sources'] = sources
        for source in (path, Path(str(path) + '.bak')):
            frame.to_csv(source, index=False)
        before = self.snapshot()
        for expression, eligible in (('svm', 25), ('0||svm', 20)):
            with self.subTest(expression=expression):
                arguments = [
                    'stacking.py',
                    '--skip-combination',
                    expression,
                    '--test-augmentation',
                    '--enable-augmentation',
                    '--combined-files',
                    '--experiment-runs',
                    '5',
                ]
                with mock.patch('sys.argv', arguments):
                    settings = stacking.merge_configs(
                        stacking.get_default_config(), copy.deepcopy(self.config), stacking.parse_cli_args()
                    )
                with self.forbidden_operations():
                    report = cache_recovery.run(settings, stacking, emit=False)
                self.assertEqual(report['totals']['canonical'], 25)
                self.assertEqual(report['totals']['eligible'], eligible)
                self.assertEqual(report['totals']['recovered'], eligible)
                self.assertEqual(report['totals']['pending'], 0)
                self.assertEqual(before, self.snapshot())
        restored, _ = stacking.read_validated_cache_file(str(path), config=config)
        self.assertEqual(restored['hpo_parameter_sources'].tolist(), [sources] * 5)


if __name__ == "__main__":
    unittest.main()
