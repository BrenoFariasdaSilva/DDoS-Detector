"""Cache-only execution must share planning without entering the training lifecycle."""

from contextlib import ExitStack, redirect_stdout
import copy
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

import stacking
from utils.stacking import cache_recovery, canonical_cache


class ReadOnlyDiagnosticTestCase(unittest.TestCase):
    root: Path

    def snapshot(self):
        return {
            str(path.relative_to(self.root)): (path.stat().st_mtime_ns, path.read_bytes() if path.is_file() else None)
            for path in self.root.rglob("*")
        }

    def forbidden_operations(self):
        import builtins

        stack = ExitStack()
        for owner in (builtins, Path):
            original = owner.open

            def read_only(file, mode="r", *args, _open=original, **kwargs):
                if any(flag in mode for flag in ("w", "a", "x", "+")):
                    raise AssertionError(f"Unexpected write: {file}")
                return _open(file, mode, *args, **kwargs)

            stack.enter_context(mock.patch.object(owner, "open", read_only))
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


class CacheDiagnosticTests(ReadOnlyDiagnosticTestCase):
    """Exercise the real CLI merge, cache reader, planner and matcher with bounded rows."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = str(self.root) + "/"
        self.config = stacking.get_default_config()
        self.config["stacking"]["trust_legacy_cache"] = False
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
        from utils.stacking.synthetic_provenance import version_augmented_results

        source = self.root / "source.csv"
        source.write_text("a,b,Label\n1,2,A\n3,4,B\n")
        synthetic = self.root / "Data_Augmentation/Samples/source_data_augmented.csv"
        synthetic.parent.mkdir(parents=True)
        synthetic.write_text("a,b,Label\n1,3,A\n4,5,B\n")
        for run in range(1, 6):
            config = stacking.build_experiment_run_config(self.config, run)
            parameters = json.loads(
                stacking.serialize_effective_estimator_parameters(stacking.get_models(config)["KNN"])
            )
            historical = version_augmented_results(
                config, [source], [synthetic], feature_selection=[None] * 4, hyperparameters=[], namespace=False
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
                if ratio is not None:
                    row["cache_provenance"] = {
                        "version": 1,
                        "status": "historical",
                        "available_evidence": canonical_cache.scientific_context(historical, row),
                    }
                rows.append(row)
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(stacking.flatten_and_serialize_results(rows))
            frame.to_csv(path, index=False)
            frame.to_csv(str(path) + ".bak", index=False)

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
        self.config["stacking"]["trust_legacy_cache"] = True
        with self.forbidden_operations():
            trusted = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(trusted["totals"]["recovered"], 10)
        self.assertEqual(trusted["totals"]["historical_variants"], 5)
        self.assertGreater(trusted["totals"]["legacy_trusted"], 0)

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

        # A modern per-file fallback cannot establish its cleaned split with hashes alone.
        file_row = pd.read_csv(artifact, dtype=str, keep_default_na=False).iloc[0].to_dict()
        file_data = {
            **data,
            "scope": "separate_files",
            "logical_source": f"{self.root.name}/{source.name}",
            "source_sha256": next(checksum for name, _, checksum in records if name.name == source.name),
        }
        file_identity = {**identity, "dataset": file_data}
        file_row.update(
            dataset_scope="separate_files",
            base_csv=source.name,
            source_sha256=file_data["source_sha256"],
            experiment_id=digest(file_identity),
            experiment_identity=json.dumps(file_identity),
            feature_set_identity=digest({"dataset": file_data, "representation": rep}),
        )
        pd.DataFrame([file_row]).to_csv(artifact, index=False)
        read_csv = pd.read_csv

        def metadata_only(path, *args, **kwargs):
            if Path(path) in (source, larger) and kwargs.get("nrows") != 0:
                raise AssertionError(f"Full dataset read: {path}")
            return read_csv(path, *args, **kwargs)

        with self.forbidden_operations(), mock.patch.object(pd, "read_csv", side_effect=metadata_only):
            result = cache_recovery.run(self.config, stacking, emit=False)
            separate = copy.deepcopy(self.config)
            separate["execution"].update(execution_mode="separate_files", dataset_path=str(source))
            separate["stacking"]["experiment_runs"] = 2
            separate_result = cache_recovery.run(separate, stacking, emit=False)
        for report in (result, separate_result):
            self.assertEqual(report["runs"][0]["unresolved"], 5)
            self.assertEqual(report["runs"][0]["eligible"], 10)
            self.assertTrue(report["runs"][0]["configured_grid_upper_bound"])
            self.assertEqual(
                {row["reason"] for row in report["details"] if row["status"] == "unresolved"},
                {"per_file_hpo_requires_independent_cleaned_split_evidence"},
            )
        self.assertEqual(separate_result["runs"][1]["eligible"], 5)
        self.assertEqual(separate_result["runs"][1]["unresolved"], 0)

        incompatible_before = result["runs"][0]["incompatible_tasks"]
        cache_path = canonical_cache.cache_path(self.dataset, current, stacking)
        cached = pd.read_csv(cache_path)
        incompatible = cached[cached["augmentation_ratio"] == 0.25].copy()
        incompatible["hyperparameters_enabled"] = True
        incompatible["hyperparameter_mode"] = "Optimized Hyperparameters"
        proof = json.loads(incompatible["cache_provenance"].iloc[0])
        proof["available_evidence"]["seed"] = 99
        incompatible["cache_provenance"] = json.dumps(proof)
        pd.concat([cached, incompatible]).to_csv(cache_path, index=False)
        Path(str(cache_path) + ".bak").write_bytes(cache_path.read_bytes())
        with self.forbidden_operations(), mock.patch.object(pd, "read_csv", side_effect=metadata_only):
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(result["runs"][0]["unresolved"], 4)
        self.assertEqual(result["runs"][0]["incompatible_tasks"], incompatible_before + 1)

        pd.DataFrame([{**file_row, "experiment_identity": "{"}]).to_csv(artifact, index=False)
        with self.forbidden_operations(), mock.patch.object(pd, "read_csv", side_effect=metadata_only):
            result = cache_recovery.run(separate, stacking, emit=False)
        self.assertEqual(result["runs"][0]["eligible"], 5)
        self.assertTrue(any("[HPO - REJECTED]" in line for line in result["runs"][0]["hpo_diagnostics"]))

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
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(result["totals"]["recovered"], 25)
        self.assertEqual(result["totals"]["migrated"], 25)
        self.assertEqual(result["totals"]["legacy_trusted"], 0)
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
        self.assertEqual(result["totals"]["legacy_trusted"], 20)
        self.assertEqual(result["totals"]["migrated"], 5)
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
        before = self.snapshot()
        with self.forbidden_operations(), mock.patch("sys.argv", args), redirect_stdout(io.StringIO()):
            self.assertEqual(cache_recovery.cli(stacking), 2)
        self.assertEqual(before, self.snapshot())
        path.write_text(settings + "  trust_legacy_cache: false\n")
        with self.forbidden_operations(), mock.patch("sys.argv", args), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cache_recovery.cli(stacking), 0)
        result = json.loads(output.getvalue())
        self.assertEqual(result["totals"]["migrated"], 25)
        self.assertEqual(result["totals"]["verified"], 0)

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

    def test_fresh_processes_report_identical_cache_and_input_identities(self):
        config_path = self.root / "fixture-config.json"
        config_path.write_text(json.dumps(self.config))
        before = self.snapshot()
        command = [
            sys.executable,
            "-B",
            "-W",
            "error",
            stacking.__file__,
            "--config",
            str(config_path),
            "--cache-recovery-only",
            "--cache-recovery-format",
            "json",
            "--test-augmentation",
            "--combined-files",
        ]
        reports = [json.loads(subprocess.check_output(command, text=True)) for _ in range(2)]
        for key in ("totals", "details", "input_scans"):
            self.assertEqual(reports[0][key], reports[1][key])
        self.assertEqual(reports[0]["totals"]["recovered"], 25)
        self.assertEqual(before, self.snapshot())

    def test_relative_partition_survives_checkout_move_and_rejects_partition_rename(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        checkout = Path(directory.name) / "old"
        partition = "Datasets/CICDDoS2019/01-12"
        dataset = checkout / partition
        shutil.copytree(self.root, dataset)
        config = stacking.build_experiment_run_config(self.config, 1)
        source = canonical_cache.cache_path(self.dataset, config, stacking)
        cache_root = dataset / source.parent.relative_to(self.root.resolve())
        prefix = config["stacking"]["cache_prefix"].rstrip("_-")
        identity = stacking.build_filename_safe_dataset_identity(partition)
        relocated = cache_root / stacking.build_experiment_run_filename(
            f"{prefix}-{identity}-Stacking_Classifiers_Results.csv", 1
        )
        frame = pd.read_csv(source)
        frame["dataset"] = partition + "/"
        (cache_root / source.name).unlink()
        (cache_root / (source.name + ".bak")).unlink()
        frame.to_csv(relocated, index=False)
        Path(str(relocated) + ".bak").write_bytes(relocated.read_bytes())
        settings = checkout / "fixture-config.json"
        settings.write_text(json.dumps(self.config))
        command = [
            sys.executable,
            "-B",
            "-W",
            "error",
            stacking.__file__,
            "--config",
            "fixture-config.json",
            "--cache-recovery-only",
            "--cache-recovery-format",
            "json",
            "--test-augmentation",
            "--combined-files",
            "--experiment-runs",
            "1",
            "--dataset-path",
        ]

        def inspect(root, relative):
            return json.loads(subprocess.check_output([*command, relative], cwd=root, text=True))

        first = inspect(checkout, partition)
        new_checkout = Path(directory.name) / "new"
        checkout.rename(new_checkout)
        second = inspect(new_checkout, partition)
        self.assertEqual(first["totals"]["recovered"], 5)
        self.assertEqual(first["totals"], second["totals"])
        self.assertEqual(first["input_scans"], second["input_scans"])
        for left, right in zip(first["details"], second["details"], strict=True):
            self.assertEqual(left["result_identity_sha256"], right["result_identity_sha256"])

        wrong_partition = partition.replace("01-12", "03-11")
        (new_checkout / partition).rename(new_checkout / wrong_partition)
        for path in (new_checkout / wrong_partition).rglob("*Run_1.csv*"):
            path.rename(path.with_name(path.name.replace("01_12", "03_11")))
        self.assertEqual(inspect(new_checkout, wrong_partition)["totals"]["recovered"], 0)
        wrong_csv = subprocess.run(
            [*command, wrong_partition, "--csv", str(self.root / "source.csv")],
            cwd=new_checkout,
            text=True,
            capture_output=True,
        )
        self.assertEqual(wrong_csv.returncode, 2)
        self.assertIn("outside the requested dataset", wrong_csv.stderr)


class ProductionShapedDiagnosticTests(ReadOnlyDiagnosticTestCase):
    """Synthetic five-run inventory with the production grid and historical row counts."""

    def setUp(self):
        from utils.stacking.synthetic_provenance import version_augmented_results

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name) / "Datasets/CICDDoS2019/01-12"
        self.root.mkdir(parents=True)
        self.dataset = str(self.root) + "/"
        self.config = stacking.get_default_config()
        self.config["execution"].update(
            dataset_path=self.dataset, execution_mode="combined_files", test_data_augmentation=True
        )
        self.config["stacking"].update(
            enabled_classifiers=[
                "Random Forest",
                "SVM",
                "XGBoost",
                "Logistic Regression",
                "KNN",
                "Nearest Centroid",
                "Gradient Boosting",
                "LightGBM",
                "MLP (Neural Net)",
                "FT-Transformer",
                "Tabular ResNet",
                "ResNet18",
                "AutoEncoder",
                "LSTM",
            ],
            experiment_runs=5,
            augmentation_ratios=[0.25, 0.5, 0.75, 1.0],
            feature_sets_config=dict.fromkeys(("use_full", "use_ga", "use_pca", "use_rfe", "use_extra_trees"), True),
            methods={
                "augmentation": True,
                "feature_selection": True,
                "hyperparameter_optimization": True,
                "stacking": False,
                "automl": False,
            },
        )
        from hashlib import sha256

        originals = []
        for index in range(11):
            source = self.root / f"source{index:02}.csv"
            source.write_text("a,b,c,Label\n1,2,3,A\n3,4,5,B\n")
            originals.append(str(source))
        samples = self.root / "Data_Augmentation/Samples"
        samples.mkdir(parents=True)
        synthetic = samples / "source00_data_augmented.csv"
        synthetic.write_text("a,b,c,Label\n2,4,6,A\n")
        synthetic.with_suffix(".provenance.json").write_text(
            json.dumps(
                {
                    "population": {"version": 1, "sha256": sha256(synthetic.read_bytes()).hexdigest()},
                    "generation_selection": {"method": "fixture"},
                }
            )
        )
        self.synthetic = synthetic
        features = [["a"], 1, ["b"], ["a", "b"]]
        self.metadata = stacking.build_feature_process_metadata(["a", "b", "c"], *features)
        self.plans = []
        for run, original_count in enumerate((92, 95, 99, 99, 13), 1):
            config = stacking.build_experiment_run_config(self.config, run)
            models = stacking.get_models(config)
            optimized = {name: models[name] for name in list(models)[2:10]}
            self.assertEqual(len(models), 14)
            self.assertNotIn("SVM", optimized)
            hp: list[tuple[bool, dict, dict]] = [(False, models, {}), (True, optimized, {})]
            config = version_augmented_results(
                config, originals, [synthetic], feature_selection=features, hyperparameters=[{}, {}], namespace=False
            )
            self.plans.append((config, models, optimized))
            plan = stacking.build_evaluation_plan(hp, [None, 0.25, 0.5, 0.75, 1.0], list(self.metadata), False)
            rows: list[dict] = []
            for ratio, count in ((None, original_count), (0.25, 61 if run == 1 else 0), (0.5, 11 if run == 1 else 0)):
                group = [
                    item for item in plan if item[2] == ratio and item[3] != "SVM" and (ratio is None or not item[1])
                ][:count]
                self.assertEqual(len(group), count)
                for feature, optimized_mode, _, name in group:
                    model = models[name]
                    columns = self.metadata[feature]["feature_names"]
                    row = {
                        "experiment_run": run,
                        "experiment_id": f"fixture-{run}-{len(rows)}",
                        "dataset": self.dataset,
                        "execution_mode": "combined_files",
                        "attack_types_combined": '["A", "B"]',
                        "classifier_type": "Individual",
                        "hyperparameters_enabled": optimized_mode,
                        "hyperparameter_mode": (
                            "Optimized Hyperparameters" if optimized_mode else "Default Hyperparameters"
                        ),
                        "feature_set": feature,
                        "feature_selection_enabled": True,
                        "n_features": len(columns),
                        "features_list": columns,
                        "model_name": name,
                        "model": type(model).__name__,
                        "hyperparameters": json.loads(stacking.serialize_effective_estimator_parameters(model)),
                        "experiment_mode": "original_training_augmented_training" if ratio else "original_only",
                        "data_augmentation_enabled": bool(ratio),
                        "augmentation_ratio": ratio or 0.0,
                        "data_source": (
                            f"TrainingAugmented@{int(ratio * 100)}%_CombinedFiles"
                            if ratio
                            else "Original Combined Files"
                        ),
                        "n_samples_train": 38_959_900 + round(38_959_900 * (ratio or 0)),
                        "n_samples_test": 9_739_976,
                        "accuracy": 0.9,
                        "precision": 0.8,
                        "recall": 0.7,
                        "f1_score": 0.75,
                        "fpr": 0.1,
                        "fnr": 0.2,
                        "elapsed_time_s": 1.0,
                        "cv_method": "StratifiedKFold",
                        "cache_schema_version": 2,
                    }
                    context = canonical_cache.scientific_context(config, row)
                    if ratio is None:
                        context.pop("feature_basis", None)
                    if name == "LSTM":
                        row["hyperparameters"].update(
                            trusted_sequence_input=True, chronological_field="row_order", group_fields=["source_file"]
                        )
                    row["cache_provenance"] = {
                        "version": 1,
                        "status": "migrated",
                        "identity": canonical_cache.base_identity(row),
                        "scope": context,
                        "available_evidence": context if ratio is None else {"seed": context["seed"]},
                        "prior_provenance": {
                            "version": 1,
                            "status": "historical",
                            "available_evidence": context if ratio is None else {"seed": context["seed"]},
                        },
                        "unbound_inputs": [],
                        "association_kind": "owner_authorized_schema_migration",
                        "decision_id": canonical_cache.digest([canonical_cache.base_identity(row), context]),
                    }
                    rows.append(row)
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(stacking.flatten_and_serialize_results(rows))
            if run == 1:
                frame["hpo_parameter_sources"] = ['{"KNN":{"source":"dataset","path":"fixture.csv"}}'] + [""] * (
                    len(rows) - 1
                )
            frame = stacking.prepare_cache_dataframe(frame, config=config)
            self.assertEqual(len(frame.columns), 42 if run == 1 else 41)
            frame.to_csv(path, index=False)
            Path(str(path) + ".bak").write_bytes(path.read_bytes())

        quiet_runtime = cache_recovery._quiet_runtime

        def fixture_runtime(runtime):
            reader = quiet_runtime(runtime)
            reader.load_feature_selection_results = lambda *args, **kwargs: features
            reader.build_optimized_hyperparameter_models = lambda reference, config: (
                self.plans[stacking.get_current_experiment_run(config) - 1][2],
                {},
            )
            return reader

        patch = mock.patch.object(cache_recovery, "_quiet_runtime", side_effect=fixture_runtime)
        patch.start()
        self.addCleanup(patch.stop)

    def test_five_run_provenance_recovery(self):
        before = self.snapshot()
        for expression, counts in (
            (None, (470, 0, 2280, 2750, 0)),
            ("0||svm", (72, 0, 2028, 2100, 650)),
            ("svm", (470, 0, 2155, 2625, 125)),
        ):
            with self.subTest(expression=expression):
                arguments = [
                    "stacking.py",
                    "--test-augmentation",
                    *(["--skip-combination", expression] if expression else []),
                ]
                with mock.patch("sys.argv", arguments):
                    config = stacking.merge_configs(
                        stacking.get_default_config(), copy.deepcopy(self.config), stacking.parse_cli_args()
                    )
                with self.forbidden_operations():
                    result = cache_recovery.run(config, stacking, emit=False)
                totals = result["totals"]
                self.assertEqual(
                    [totals[field] for field in ("recovered", "unresolved", "pending", "eligible", "skipped")],
                    list(counts),
                    [(r["recovered"], r["historical_candidates"]) for r in result["runs"]]
                    + list(
                        {
                            (d["reason"], d["model_name"])
                            for d in result["details"]
                            if d["status"] in ("unresolved", "pending")
                            and d["reason"] != "no_matching_completed_result"
                        }
                    ),
                )
                self.assertEqual(
                    [r["recovered"] for r in result["runs"]],
                    [72, 0, 0, 0, 0] if expression == "0||svm" else [164, 95, 99, 99, 13],
                )
                self.assertFalse(any(run["migration_required"] for run in result["runs"]))
                self.assertEqual(totals["on_disk_recovered"], totals["recovered"])
                self.assertEqual(totals["legacy_trusted"], totals["recovered"])
                self.assertEqual(totals["verified"], 0)
                hits = [
                    item for item in result["details"] if item["status"] in ("verified", "migrated", "legacy_trusted")
                ]
                self.assertEqual(sum(item["augmentation_ratio"] == 0.25 for item in hits), 61)
                self.assertEqual(sum(item["augmentation_ratio"] == 0.50 for item in hits), 11)
                self.assertEqual(len({item["result_identity_sha256"] for item in hits}), totals["recovered"])
                if expression == "0||svm":
                    repeated = cache_recovery.run(config, stacking, emit=False)
                    self.assertEqual(result["totals"], repeated["totals"])
                    self.assertEqual(result["details"], repeated["details"])
                    self.assertEqual(result["input_scans"], repeated["input_scans"])
                self.assertEqual(before, self.snapshot())

    def test_verified_row_is_checked_and_reported_separately(self):
        self.config["stacking"]["experiment_runs"] = 1
        path = canonical_cache.cache_path(self.dataset, self.plans[0][0], stacking)
        frame = pd.read_csv(path)
        encoded = frame.loc[0, "cache_provenance"]
        assert isinstance(encoded, str)
        proof = json.loads(encoded)
        frame.loc[0, "cache_provenance"] = json.dumps(
            {
                "version": 1,
                "status": "verified",
                "identity": proof["identity"],
                "context": proof["scope"],
            }
        )
        frame.to_csv(path, index=False)
        Path(str(path) + ".bak").write_bytes(path.read_bytes())
        before = self.snapshot()
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(result["totals"]["verified"], 1)
        self.assertEqual(result["totals"]["legacy_trusted"], 72)
        self.assertEqual(result["totals"]["migrated"], 91)
        self.assertEqual(result["totals"]["recovered"], 164)
        self.assertEqual(result["input_scans"][0]["policy"], "verified_scan")
        self.assertGreater(result["input_scans"][0]["bytes"], 0)
        self.assertEqual(before, self.snapshot())

    def test_streaming_and_descriptor_reuse_across_runs(self):
        from utils.stacking import synthetic_provenance

        self.config["stacking"]["trust_legacy_cache"] = False
        original_hasher = synthetic_provenance.sha256_stream
        reads = []

        def hash_checked(stream):
            def bounded_read(size=-1):
                self.assertGreater(size, 0)
                self.assertLessEqual(size, 1024 * 1024)
                reads.append(stream.name)
                return stream.read(size)

            return original_hasher(mock.Mock(read=bounded_read))

        synthetic_provenance._content_digest.cache_clear()
        with mock.patch.object(synthetic_provenance, "sha256_stream", side_effect=hash_checked) as hash_stream:
            first = cache_recovery.run(self.config, stacking, emit=False)
            self.assertEqual(hash_stream.call_count, 12)
            self.assertEqual(len(set(reads)), 12)
            second = cache_recovery.run(self.config, stacking, emit=False)
            self.assertEqual(hash_stream.call_count, 12)
        for key in ("totals", "details", "input_scans"):
            self.assertEqual(first[key], second[key])

    def test_current_missing_unreadable_changed_and_tampered_sources(self):
        self.config["stacking"]["trust_legacy_cache"] = False
        self.config["stacking"]["experiment_runs"] = 1
        manifest = self.synthetic.with_suffix(".provenance.json")
        original_bytes, manifest_bytes = self.synthetic.read_bytes(), manifest.read_bytes()
        original = self.root / "source00.csv"
        original_source_bytes = original.read_bytes()

        def inspect():
            before = self.snapshot()
            with self.forbidden_operations():
                result = cache_recovery.run(self.config, stacking, emit=False)
            self.assertEqual(before, self.snapshot())
            self.assertEqual(result["totals"]["recovered"], 92)
            self.assertEqual(result["totals"]["pending"], 386)
            return result

        self.synthetic.unlink()
        missing = inspect()
        self.assertEqual(missing["totals"]["unresolved"], 72)
        self.assertEqual(
            {d["reason"] for d in missing["details"] if d["status"] == "unresolved"},
            {"missing_independent_historical_augmented_input_proof"},
        )
        self.synthetic.write_bytes(original_bytes)
        with mock.patch.object(cache_recovery, "describe_synthetic_source", side_effect=PermissionError("denied")):
            unreadable = inspect()
        self.assertEqual(unreadable["totals"]["unresolved"], 72)
        self.assertIn("synthetic_source_PermissionError: denied", unreadable["input_scans"][0]["errors"].values())
        self.synthetic.write_bytes(original_bytes.replace(b"2,4,6,A", b"3,4,6,A"))
        tampered = inspect()
        self.assertEqual(tampered["totals"]["unresolved"], 72)
        self.assertIn("does not match its content manifest", tampered["input_scans"][0]["errors"]["synthetic"])
        record = json.loads(manifest_bytes)
        from hashlib import sha256

        record["population"]["sha256"] = sha256(self.synthetic.read_bytes()).hexdigest()
        manifest.write_text(json.dumps(record))
        changed = inspect()
        self.assertEqual(changed["totals"]["incompatible_tasks"], 72)
        self.assertEqual(changed["totals"]["unresolved"], 0)
        self.synthetic.write_bytes(original_bytes)
        manifest.write_bytes(manifest_bytes)
        original.write_bytes(original_source_bytes.replace(b"3,4,5,B", b"4,4,5,B"))
        changed = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(changed["totals"]["recovered"], 0)
        self.assertEqual(changed["totals"]["incompatible_tasks"], 164)

    def test_normal_individual_augmented_reuse_has_the_diagnostic_identity(self):
        config, models, _ = self.plans[0]
        config["explainability"]["enabled"] = False
        report = cache_recovery.run(self.config, stacking, emit=False)
        normal = stacking.load_cache_results(self.dataset, config=config, notify_discovery=False)
        row = next(
            item
            for item in normal.values()
            if item["model_name"] == "KNN"
            and item["augmentation_ratio"] == 0.25
            and item["feature_set"] == "Full Features"
        )
        frame = pd.DataFrame([[0, 0, 0]], columns=row["features_list"])
        with (
            mock.patch.object(stacking, "fit_classifier_with_progress", side_effect=AssertionError("fit")),
            mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("evaluation")),
            mock.patch.object(KNeighborsClassifier, "fit", side_effect=AssertionError("fit")),
            mock.patch.object(KNeighborsClassifier, "predict", side_effect=AssertionError("predict")),
            redirect_stdout(io.StringIO()),
        ):
            recovered, counter = stacking.run_individual_classifiers_for_feature_set(
                row["feature_set"],
                {"KNN": models["KNN"]},
                frame,
                range(row["n_samples_train"]),
                frame,
                range(row["n_samples_test"]),
                None,
                row["n_features"],
                self.dataset,
                "combined_files",
                ["A", "B"],
                row["data_source"],
                row["experiment_id"],
                row["experiment_mode"],
                0.25,
                {},
                None,
                None,
                None,
                row["features_list"],
                "attack_type",
                [],
                row["features_list"],
                1,
                1,
                mock.Mock(),
                config=config,
                cache_dict=normal,
                cache_ref_file=self.dataset,
            )
        self.assertEqual(counter, 2)
        hit = recovered[("Full Features", "KNN")]
        self.assertIn(
            canonical_cache.base_identity(hit),
            {detail["task_identity_sha256"] for detail in report["details"] if detail["status"] == "legacy_trusted"},
        )
        restarted = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(restarted["runs"][0]["recovered"], 164)
        self.assertEqual(restarted["runs"][0]["legacy_trusted"], 164)
        self.assertEqual(restarted["runs"][0]["verified"], 0)
        path = canonical_cache.cache_path(self.dataset, config, stacking)
        self.assertEqual(path.read_bytes(), Path(str(path) + ".bak").read_bytes())
        self.assertEqual(hit["weighted_f1_score"], row["weighted_f1_score"])

    def test_first_binding_claims_are_not_independent_historical_evidence(self):
        self.config["stacking"]["experiment_runs"] = 1
        path = canonical_cache.cache_path(self.dataset, self.plans[0][0], stacking)
        frame = pd.read_csv(path)
        mask = frame["augmentation_ratio"] > 0

        def first_binding(value):
            proof = json.loads(value)
            proof["prior_provenance"] = None
            proof["binding_kind"] = "first_matching_normal_execution"
            return json.dumps(proof)

        frame.loc[mask, "cache_provenance"] = frame.loc[mask, "cache_provenance"].map(first_binding)
        frame.to_csv(path, index=False)
        Path(str(path) + ".bak").write_bytes(path.read_bytes())
        before = self.snapshot()
        result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(result["totals"]["unresolved"], 0)
        self.assertEqual(result["totals"]["recovered"], 164)
        self.assertEqual(result["totals"]["legacy_trusted"], 164)
        self.assertEqual(result["totals"]["verified"], 0)
        strict = copy.deepcopy(self.config)
        strict["stacking"]["trust_legacy_cache"] = False
        strict_report = cache_recovery.run(strict, stacking, emit=False)
        self.assertEqual(strict_report["totals"]["unresolved"], 72)
        self.assertEqual(
            {detail["reason"] for detail in strict_report["details"] if detail["status"] == "unresolved"},
            {"missing_independent_historical_augmented_input_proof"},
        )
        self.assertEqual(before, self.snapshot())

    def test_inherited_normal_identity_cannot_cover_a_missing_synthetic_input(self):
        inherited = copy.deepcopy(self.plans[0][0])
        inherited["stacking"]["trust_legacy_cache"] = False
        inherited["stacking"]["experiment_runs"] = 1
        self.synthetic.unlink()
        result = cache_recovery.run(inherited, stacking, emit=False)
        self.assertEqual(result["totals"]["recovered"], 92)
        self.assertEqual(result["totals"]["unresolved"], 72)
        self.assertEqual(
            {detail["reason"] for detail in result["details"] if detail["status"] == "unresolved"},
            {"missing_independent_historical_augmented_input_proof"},
        )

    def test_recorded_scientific_changes_reject_augmented_pca(self):
        config = self.plans[0][0]
        path = canonical_cache.cache_path(self.dataset, config, stacking)
        _, rows = stacking.read_validated_cache_file(str(path), config=config)
        row = next(row for row in rows.values() if row["augmentation_ratio"] and row["feature_set"] == "PCA Components")
        self.assertEqual(canonical_cache.acceptance(row, config), "legacy_trusted")
        for field, value in {
            "seed": 47,
            "preprocessing": {"test_size": 0.3},
            "allocation": {"policy": "changed"},
            "selection": "changed",
            "pca_policy": {"n_components": 2},
            "feature_basis": 2,
        }.items():
            with self.subTest(field=field):
                changed = copy.deepcopy(row)
                proof = canonical_cache.metadata(changed)
                proof["scope"][field] = value
                changed["cache_provenance"] = proof
                self.assertEqual(canonical_cache.acceptance(changed, config), "incompatible_scientific_identity")

    def test_default_trust_still_requires_the_exact_augmented_task(self):
        from utils.stacking.cache_identity import ResumeCache, select_result, scientific_parameters

        config = self.plans[0][0]
        path = canonical_cache.cache_path(self.dataset, config, stacking)
        _, rows = stacking.read_validated_cache_file(str(path), config=config)
        row = next(
            item
            for item in rows.values()
            if item["model_name"] == "KNN"
            and item["augmentation_ratio"] == 0.25
            and item["feature_set"] == "Full Features"
        )
        key = stacking.build_cache_identity_from_row(row)
        task = {
            "classifier_name": "KNN",
            "experiment_run": 1,
            "dataset": self.dataset,
            "expected_n_features": row["n_features"],
            "expected_feature_names": row["features_list"],
            "expected_model": row["model"],
            "expected_parameters": scientific_parameters(row["hyperparameters"]),
        }

        def match(candidate, expected=task):
            cache = ResumeCache({stacking.build_cache_identity_from_row(candidate): candidate})
            cache.context_config = config
            return select_result(cache, key, expected)

        self.assertIsNotNone(match(row))
        for changed_task in (
            {**task, "expected_feature_names": ["different"]},
            {**task, "expected_parameters": {"n_neighbors": 999}},
            {**task, "experiment_run": 2},
        ):
            self.assertIsNone(match(row, changed_task))
        for field, value in (
            ("model_name", "SVM"),
            ("augmentation_ratio", 0.5),
            ("experiment_run", 2),
            ("cache_provenance", "{"),
        ):
            self.assertIsNone(match({**row, field: value}))
        contradiction = copy.deepcopy(row)
        proof = canonical_cache.metadata(contradiction)
        proof["known_incompatibility"] = "recorded_scientific_conflict"
        contradiction["cache_provenance"] = proof
        self.assertIsNone(match(contradiction))


if __name__ == "__main__":
    unittest.main()
