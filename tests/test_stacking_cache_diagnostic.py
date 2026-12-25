"""Production-shaped cache recovery shares the real grid and matcher without training."""

from contextlib import ExitStack, redirect_stdout
import copy
import csv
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
from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION

OWNER_EXCLUSIONS = '||'.join(
    [
        '0',
        'svm',
        'extra_trees&random_forest',
        'pca&gradient_boosting',
        'full&lstm',
        'pca&lstm',
        'optimized&ft_transformer',
        'optimized&tabular_resnet',
        'optimized&resnet18',
        'optimized&autoencoder',
        'optimized&lstm',
    ]
)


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
            "get_stacking_output_dir",
        ):
            stack.enter_context(mock.patch.object(stacking, name, side_effect=AssertionError(name)))
        stack.enter_context(mock.patch.object(KNeighborsClassifier, "fit", side_effect=AssertionError("fit")))
        stack.enter_context(mock.patch.object(KNeighborsClassifier, "predict", side_effect=AssertionError("predict")))
        stack.enter_context(mock.patch.object(Path, "mkdir", side_effect=AssertionError("mkdir")))
        return stack


class _ProductionShapedInventory(ReadOnlyDiagnosticTestCase):
    """Synthetic five-run inventory with the production grid and historical row counts."""

    original_counts = (92, 95, 99, 99, 13)
    quarter_count = 61
    eligible_only = False
    feature_names = ["a", "b", "c"]
    selectors = [["a"], 1, ["b"], ["a", "b"]]
    attacks = ["A", "B"]

    def setUp(self):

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
        features = self.selectors
        self.metadata = stacking.build_feature_process_metadata(self.feature_names, *features)
        exclusions = OWNER_EXCLUSIONS.removeprefix('0||') if self.eligible_only else OWNER_EXCLUSIONS
        with mock.patch('sys.argv', ['stacking.py', '--skip-combinations', exclusions]):
            owner_config = stacking.merge_configs(stacking.get_default_config(), {}, stacking.parse_cli_args())
        owner_rules = owner_config['stacking']['compiled_skip_combinations']
        self.plans = []
        for run, original_count in enumerate(self.original_counts, 1):
            config = stacking.build_experiment_run_config(self.config, run)
            models = stacking.get_models(config)
            subset = ["Random Forest", *list(models)[2:9]] if self.eligible_only else list(models)[2:10]
            optimized = {name: models[name] for name in subset}
            self.assertEqual(len(models), 14)
            self.assertNotIn("SVM", optimized)
            hp: list[tuple[bool, dict, dict]] = [(False, models, {}), (True, optimized, {})]
            self.plans.append((config, models, optimized))
            plan = stacking.build_evaluation_plan(hp, [None, 0.25, 0.5, 0.75, 1.0], list(self.metadata), False)
            rows: list[dict] = []
            for ratio, count in (
                (None, original_count),
                (0.25, self.quarter_count if run == 1 else 0),
                (0.5, 11 if run == 1 else 0),
            ):
                group = [
                    item for item in plan if item[2] == ratio and item[3] != "SVM" and (ratio is None or not item[1])
                ]
                if ratio is not None:
                    if count > 61:
                        group.extend(item for item in plan if item[2] == ratio and item[1])
                if ratio is not None or self.eligible_only:
                    group, _ = stacking.apply_skip_combination_rules(group, owner_rules, 'CLI')
                group = group[:count]
                self.assertEqual(len(group), count)
                for feature, optimized_mode, _, name in group:
                    model = models[name]
                    columns = self.metadata[feature]["feature_names"]
                    row = {
                        "experiment_run": run,
                        "experiment_id": f"fixture-{run}-{len(rows)}",
                        "dataset": self.dataset,
                        "execution_mode": "combined_files",
                        "attack_types_combined": json.dumps(self.attacks),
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
                        "weighted_precision": 0.8,
                        "weighted_recall": 0.7,
                        "weighted_f1_score": 0.75,
                        "fpr": 0.1,
                        "fnr": 0.2,
                        "elapsed_time_s": 1.0,
                        "cv_method": "StratifiedKFold",
                        "cache_schema_version": CACHE_SCHEMA_VERSION,
                    }
                    if name == "LSTM":
                        row["hyperparameters"].update(
                            trusted_sequence_input=True, chronological_field="row_order", group_fields=["source_file"]
                        )
                    rows.append(row)
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(stacking.flatten_and_serialize_results(rows)).reindex(columns=list(CACHE_COLUMNS))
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


class ProductionShapedDiagnosticTests(_ProductionShapedInventory):
    def test_all_470_and_72_augmented_are_recovered_without_writes(self):
        before = self.snapshot()
        with self.forbidden_operations():
            report = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual([r['recovered'] for r in report['runs']], [164, 95, 99, 99, 13])
        self.assertEqual(report['totals']['recovered'], 470)
        self.assertEqual(report['totals']['duplicates'], 0)
        hits = [row for row in report['details'] if row['status'] == 'recovered']
        self.assertEqual(sum(row['augmentation_ratio'] == 0.25 for row in hits), 61)
        self.assertEqual(sum(row['augmentation_ratio'] == 0.5 for row in hits), 11)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(sum(row['augmentation_ratio'] == 0 for row in hits), 398)
        for config, _, _ in self.plans:
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            frame, entries = stacking.read_validated_cache_file(str(path), config)
            self.assertEqual(tuple(frame.columns), CACHE_COLUMNS)
            self.assertEqual(len(frame), len(entries))
            self.assertTrue(all(row['weighted_f1_score'] == 0.75 for row in entries.values()))

    def test_exact_owner_exclusion_semantics_and_skipped_results_are_preserved(self):
        expression = OWNER_EXCLUSIONS
        before = self.snapshot()
        with mock.patch('sys.argv', ['stacking.py', '--test-augmentation', '--skip-combinations', expression]):
            config = stacking.merge_configs(
                stacking.get_default_config(), copy.deepcopy(self.config), stacking.parse_cli_args()
            )
        with self.forbidden_operations():
            result = cache_recovery.run(config, stacking, emit=False)
        # All 72 historical augmented configurations satisfy the unchanged owner policy.
        cache = stacking.load_cache_results(self.dataset, self.plans[0][0])
        rules = config['stacking']['compiled_skip_combinations']
        plan = [
            (row['feature_set'], bool(row['hyperparameters_enabled']), row['augmentation_ratio'], row['model_name'])
            for row in cache.values()
            if row['experiment_mode'] != 'original_only'
        ]
        eligible, _ = stacking.apply_skip_combination_rules(plan, rules, "CLI")
        self.assertEqual(result['totals']['recovered'], len(eligible))
        self.assertEqual(len(eligible), 72)
        self.assertEqual(result['totals']['recovered'], 72)
        self.assertTrue(all(row['augmentation_ratio'] for row in result['details'] if row['status'] == 'recovered'))
        self.assertEqual(before, self.snapshot())

    def test_diagnostic_rendering_and_dispatch_are_read_only(self):
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
            for format_name in ('summary', 'json', 'csv'):
                stream = io.StringIO()
                with redirect_stdout(stream):
                    cache_recovery.render(result, format_name)
                self.assertIn('recovered', stream.getvalue())


class SelectedRunDiagnosticTests(_ProductionShapedInventory):
    """Use reproducible 484-row fixtures with matching backups and both filter variants."""

    original_counts = (99, 95, 99, 99, 13)
    quarter_count = 68

    def test_selected_reports_match_sequential_evidence(self):
        before = self.snapshot()
        for run, (config, _, _) in enumerate(self.plans, 1):
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            self.assertEqual(path.read_bytes(), Path(str(path) + ".bak").read_bytes())
            frame, entries = stacking.read_validated_cache_file(str(path), config)
            self.assertEqual(tuple(frame.columns), CACHE_COLUMNS)
            self.assertEqual(len(entries), [178, 95, 99, 99, 13][run - 1])
        for expression in (OWNER_EXCLUSIONS.removeprefix('0||'), OWNER_EXCLUSIONS):
            argv = ['stacking.py', '--test-augmentation', '--disable-model-recovery', '--skip-combinations', expression]
            with mock.patch('sys.argv', argv):
                sequential = stacking.merge_configs(
                    stacking.get_default_config(), copy.deepcopy(self.config), stacking.parse_cli_args()
                )
            selected = copy.deepcopy(sequential)
            selected['evaluation']['experiment_run_workers'] = {2: 1, 1: 1, 3: 0}
            with self.forbidden_operations():
                legacy = cache_recovery.run(sequential, stacking, emit=False)
                report = cache_recovery.run(selected, stacking, emit=False)
            self.assertEqual(report['runs'], legacy['runs'][:2])
            self.assertEqual(report['details'], [d for d in legacy['details'] if d['experiment_run'] in (1, 2)])
            self.assertEqual(report['totals']['historical_candidates'], 273)
            self.assertEqual(report['totals']['duplicates'], 0)
            if expression == OWNER_EXCLUSIONS:
                self.assertEqual([r['recovered'] for r in report['runs']], [79, 0])
            else:
                self.assertEqual([r['recovered'] for r in report['runs']], [169, 86])
            self.assertEqual(report['totals']['unresolved'], 0)
            self.assertEqual(report['totals']['incompatible_tasks'], 0)
            self.assertEqual(report['totals']['pending'], 681 if expression == OWNER_EXCLUSIONS else 695)
        self.assertEqual(before, self.snapshot())


class AdmissionDiagnosticTests(_ProductionShapedInventory):
    """Exercise an eight-model HPO roster with exactly 55 excluded experiments."""

    original_counts = (99, 95, 99, 99, 13)
    quarter_count = 68
    eligible_only = True

    def test_eligible_snapshots_and_forecast(self):
        """Keep unresolved evidence separate and projections out of scientific rows."""
        before = self.snapshot()
        for augmented_only in (False, True):
            expression = OWNER_EXCLUSIONS if augmented_only else OWNER_EXCLUSIONS.removeprefix('0||')
            args = [
                'stacking.py',
                '--skip-combinations',
                expression,
                '--experiment-run-workers',
                '1=1,2=1',
                '--test-augmentation',
                '--disable-model-recovery',
            ]
            with mock.patch('sys.argv', args):
                config = stacking.merge_configs(
                    stacking.get_default_config(), copy.deepcopy(self.config), stacking.parse_cli_args()
                )
            with (
                self.forbidden_operations(),
                mock.patch('multiprocessing.process.BaseProcess.start', side_effect=AssertionError('spawn')),
            ):
                report = cache_recovery.run(config, stacking, emit=False)
                resources = report["resources"]
                self.assertEqual(resources["selected_run_ids"], [1, 2])
                self.assertEqual([r["pending"] for r in report["runs"]], [317, 396] if augmented_only else [317, 400])
                self.assertEqual([r["recovered"] for r in report["runs"]], [79, 0] if augmented_only else [178, 95])
                for item, estimate in zip(report["runs"], resources["runs"], strict=True):
                    self.assertEqual(item["canonical"], 550)
                    self.assertEqual(item["skipped"], 154 if augmented_only else 55)
                    self.assertEqual(item["eligible"], 396 if augmented_only else 495)
                    self.assertGreater(estimate["minimum_modeled_memory_bytes"], 0)
                    self.assertEqual(len(estimate["representatives"]), 3)
                    self.assertIn("phase_bytes", estimate["representatives"][0]["details"])
                self.assertEqual(any(not row["augmentation_ratio"] for row in report["details"]), not augmented_only)
                stream = io.StringIO()
                with redirect_stdout(stream):
                    cache_recovery.render(report, "csv")
                rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
                self.assertEqual(len(rows), len(report["details"]))
                self.assertEqual([row["status"] for row in rows], [row["status"] for row in report["details"]])
                self.assertTrue(all(row["resource_schema"] == "1" for row in rows))
        self.assertEqual(before, self.snapshot())


class CompleteForecastTests(_ProductionShapedInventory):
    """Verify the full forecast at production metadata scale without loading its population."""

    original_counts = (99, 95, 99, 99, 13)
    quarter_count = 68
    eligible_only = True
    feature_names = [f"column-{i}" for i in range(68)]
    selectors = [feature_names[:20], 48, feature_names[:10], feature_names[-20:]]
    attacks = [f"class-{i}" for i in range(13)]

    def test_every_pending_identity_has_one_joinable_forecast(self):
        """Keep scientific rows ordered and omit all recovered and skipped rows from estimates."""
        from utils.stacking import run_forecast
        from utils.stacking.run_budget import RunBudget

        argv = [
            "stacking.py",
            "--skip-combinations",
            OWNER_EXCLUSIONS.removeprefix("0||"),
            "--experiment-run-workers",
            "2=1,1=1",
            "--test-augmentation",
            "--disable-model-recovery",
            "--sort-pending-by-elapsed-time",
        ]
        with mock.patch("sys.argv", argv):
            config = stacking.merge_configs(
                stacking.get_default_config(), copy.deepcopy(self.config), stacking.parse_cli_args()
            )
        before = self.snapshot()
        budget = RunBudget(120 * 2**30, 2**44, 8)
        with (
            self.forbidden_operations(),
            mock.patch.object(run_forecast, "probe", return_value=budget) as probe,
            mock.patch("threadpoolctl.threadpool_info", return_value=[{"num_threads": 1}]) as native,
            mock.patch.object(run_forecast, "_interpreter_bytes", return_value=2**29),
            mock.patch.object(run_forecast, "estimate_fit", wraps=run_forecast.estimate_fit) as estimate,
        ):
            report = cache_recovery.run(config, stacking, emit=False)
            rendered = {}
            for fmt in ("summary", "json", "csv"):
                stream = io.StringIO()
                with redirect_stdout(stream):
                    cache_recovery.render(report, fmt)
                rendered[fmt] = stream.getvalue()
        self.assertEqual(self.snapshot(), before)
        probe.assert_called_once()
        native.assert_called_once()
        self.assertEqual(estimate.call_count, 717)
        for entry in report["resources"]["runs"]:
            for row in entry["experiments"]:
                phase = row["breakdown"]
                self.assertFalse(phase["column_gather"])
                self.assertEqual(
                    phase["original_resident_bytes"] + phase["candidate_resident_bytes"],
                    row["preparation_shared_bytes"],
                )
                self.assertEqual(bool(phase["pca_replay_bytes"]), row["feature_set"] == "PCA Components")
                self.assertEqual(
                    row["peak_memory_bytes"],
                    max(
                        row["preparation_private_bytes"] + row["preparation_shared_bytes"],
                        row["fit_private_bytes"] + row["fit_shared_bytes"],
                    ),
                )
        resources = json.loads(rendered["json"])["resources"]
        self.assertEqual(resources["schema_version"], 1)
        self.assertEqual(resources["forecast_schema"], 2)
        self.assertEqual(len(resources["observations"]), 1)
        self.assertEqual(resources["forecast_counts"]["cached"], 273)
        self.assertEqual(resources["forecast_counts"]["skipped"], 110)
        self.assertEqual(sum(resources["forecast_counts"].values()), 1100)
        self.assertIn("First (elapsed_time)", rendered["summary"])
        table = list(csv.DictReader(io.StringIO(rendered["csv"])))
        self.assertEqual(len(table), 990)
        self.assertEqual(sum(bool(row["forecast_observation"]) for row in table), 1)
        self.assertEqual(sum(bool(row["forecast_identity"]) for row in table), 717)
        self.assertTrue(all(not row["forecast_identity"] for row in table if row["status"] == "recovered"))
        offset = 0
        for run, expected in zip(resources["runs"], (317, 400), strict=True):
            self.assertIn(run["observation_id"], resources["observations"])
            forecasts = run["experiments"]
            self.assertEqual(len({row["identity"] for row in forecasts}), expected)
            self.assertEqual(len({row["global_id"] for row in forecasts}), expected)
            self.assertEqual({row["selected_width"] for row in forecasts}, {10, 20, 48, 68})
            self.assertEqual(sorted(row["scheduled_position"] for row in forecasts), list(range(1, expected + 1)))
            first = next(row for row in forecasts if row["scheduled_position"] == 1)
            self.assertEqual(run["first_planned_global_id"], first["global_id"])
            for key, highest in run["maxima"].items():
                self.assertEqual(highest["bytes"], max(r[key] for r in forecasts if r["confidence"] != "unknown"))
            for row in forecasts:
                csv_row = table[offset + row["detail_index"]]
                self.assertEqual(row["cache_status"], "pending")
                self.assertEqual((row["rows"], row["classes"]), (48_699_876, 13))
                self.assertEqual(row["peer_run"], 3 - run["run"])
                self.assertEqual(row["seed"], 41 + run["run"])
                self.assertEqual(row["identity"], csv_row["forecast_identity"])
                key = json.loads(row["identity"])
                self.assertEqual(key[6:], [csv_row["feature_set"], csv_row["model_name"]])
                self.assertEqual(json.loads(csv_row["forecast_breakdown"]), row["breakdown"])
                self.assertEqual(csv_row["forecast_solo"], row["solo"])
                self.assertIn("phase_bytes", row["breakdown"])
            offset += run["eligible"]

    def test_only_available_combined_inputs_receive_forecasts(self):
        """Retain historical augmented hits without forecasting unavailable augmented training."""
        from utils.stacking import run_forecast

        self.synthetic.unlink()
        self.config["evaluation"]["experiment_run_workers"] = {1: 1, 2: 1}
        before = self.snapshot()
        with (
            self.forbidden_operations(),
            mock.patch.object(run_forecast, "estimate_fit", wraps=run_forecast.estimate_fit) as estimate,
        ):
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(self.snapshot(), before)
        forecasts = [row for run in result["resources"]["runs"] for row in run["experiments"]]
        missing = [row for row in forecasts if row["augmentation_ratio"]]
        originals = [row for row in forecasts if not row["augmentation_ratio"]]
        self.assertTrue(missing and originals)
        self.assertTrue(any(row["status"] == "recovered" and row["augmentation_ratio"] for row in result["details"]))
        self.assertEqual(estimate.call_count, len(originals))
        self.assertTrue(all(row["scheduled_position"] is not None for row in originals))
        self.assertTrue(all(row["scheduled_position"] is None and row["solo"] == "unknown" for row in missing))
        self.assertTrue(all("synthetic source" in row["solo_reason"] for row in missing))

    def test_probe_failure_preserves_metric_order_and_all_identities(self):
        """Keep every eligible identity visible when live capacity cannot be observed."""
        from utils.stacking import run_forecast

        self.config["stacking"]["pending_sort"] = {"enabled": True}
        self.config["evaluation"]["experiment_run_workers"] = {1: 1}
        before = self.snapshot()
        with (
            self.forbidden_operations(),
            mock.patch.object(run_forecast, "probe", side_effect=OSError("missing budget")),
            mock.patch.object(
                stacking, "order_sequential_tasks_by_metrics", wraps=stacking.order_sequential_tasks_by_metrics
            ) as order,
        ):
            report = cache_recovery.run(self.config, stacking, emit=False)
        order.assert_called_once()
        self.assertEqual(self.snapshot(), before)
        (run,) = report["resources"]["runs"]
        self.assertEqual(run["order"], "metrics")
        self.assertEqual(len(run["experiments"]), run["pending"] + run["incompatible_tasks"] + run["unresolved"])
        self.assertTrue(all(row["solo"] == "unknown" for row in run["experiments"]))
        self.assertIn("probe unavailable", report["resources"]["observations"][run["observation_id"]]["reason"])


class DynamicRunDiagnosticTests(ReadOnlyDiagnosticTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.source = self.root / "fresh" / "traffic.csv"
        self.source.parent.mkdir()
        self.source.write_text("a,b,Label\n" + "1,2,A\n2,3,B\n" * 5, encoding="utf-8")
        self.config = stacking.get_default_config()
        self.config["execution"].update(execution_mode="separate_files", dataset_path=str(self.source))
        self.config["stacking"].update(
            enabled_classifiers=["KNN"],
            methods={
                "augmentation": False,
                "hyperparameter_optimization": False,
                "stacking": False,
                "feature_selection": False,
            },
        )

    def report(self, count):
        self.config["stacking"]["experiment_runs"] = count
        before = self.snapshot()
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(before, self.snapshot())
        self.assertEqual([r["run"] for r in result["runs"]], list(range(1, count + 1)))
        return result

    def save(self, run, **fields):
        config = stacking.build_experiment_run_config(self.config, run)
        row = {
            "experiment_id": f"fresh-{run}",
            "experiment_run": run,
            "dataset": str(self.source),
            "execution_mode": "separate_files",
            "experiment_mode": "original_only",
            "data_source": "Original",
            "feature_set": "Full Features",
            "model_name": "KNN",
            "model": "KNeighborsClassifier",
            "classifier_type": "Individual",
            "n_features": 2,
            "n_samples_train": 8,
            "n_samples_test": 2,
            "accuracy": 0.8,
            "weighted_precision": 0.8,
            "weighted_recall": 0.8,
            "weighted_f1_score": 0.8,
            "fpr": 0.2,
            "fnr": 0.2,
            "cv_method": "StratifiedKFold",
            "elapsed_time_s": 1.0,
            "features_list": ["a", "b"],
            "hyperparameters": stacking.serialize_effective_estimator_parameters(stacking.get_models(config)["KNN"]),
        }
        row.update(fields)
        stacking.save_cache_result_entry(str(self.source), row, config)
        return Path(stacking.get_cache_file_path(str(self.source), config))

    def test_forecast_multi_dataset_without_trusted_population(self):
        """Resolve each scope once and report unknown dimensions without reading source rows."""
        from utils.stacking import run_forecast

        other = self.source.with_name("other.csv")
        other.write_bytes(self.source.read_bytes())
        self.config["execution"].update(dataset_path=str(self.source.parent), execution_mode="both")
        self.config["evaluation"]["experiment_run_workers"] = {2: 1, 6: 1}
        before = self.snapshot()
        with (
            self.forbidden_operations(),
            mock.patch.object(run_forecast, "estimate_fit", side_effect=AssertionError("untrusted dimensions")),
            mock.patch.object(run_forecast, "probe", wraps=run_forecast.probe) as probe,
        ):
            result = cache_recovery.run(self.config, stacking, emit=False)
        resources = result["resources"]
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(probe.call_count, 3)
        self.assertEqual(len(resources["observations"]), 3)
        self.assertEqual(resources["selected_run_ids"], [2, 6])
        self.assertEqual(resources["forecast_counts"]["unknown"], 6)
        stream = io.StringIO()
        with redirect_stdout(stream):
            cache_recovery.render(result, "summary")
        summary = stream.getvalue().split("[RESOURCES]", 1)[1]
        for run in resources["runs"]:
            self.assertTrue(
                any(
                    line.startswith(f"  Run {run['run']} | {run['status']} | {run['plan']} |")
                    and line.endswith(f" | {run['mode']} | {run['dataset']}")
                    for line in summary.splitlines()
                )
            )
            (row,) = run["experiments"]
            self.assertEqual(row["solo"], "unknown")
            self.assertIsNone(row["classes"])
            self.assertNotIn("peak_memory_bytes", row)

    def test_forecast_cached_rerun_cap_and_source_filter(self):
        """Use source coverage and suppress completed destinations without allocating a run."""
        self.save(1)
        self.config["stacking"].update(
            rerun_cached_experiments=4, max_cached_experiments=2, enabled_classifiers=["KNN", "Nearest Centroid"]
        )
        before = self.snapshot()
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(result["resources"]["selected_run_ids"], [1, 2])
        first, second = result["resources"]["runs"]
        self.assertEqual([row["solo"] for row in first["experiments"]], ["excluded"])
        self.assertEqual(second["order"], "cached_f1")
        self.assertEqual(
            {row["classifier"]: row["scheduled_position"] for row in second["experiments"]},
            {"KNN": 1, "Nearest Centroid": None},
        )

    def test_no_probe_for_fully_recovered_and_no_unproven_compatibility(self):
        """Do not estimate cached results and keep incompatible evidence visible."""
        from utils.stacking import run_forecast

        self.save(1)
        with mock.patch.object(run_forecast, "probe", side_effect=AssertionError("cached")):
            report = self.report(1)
        self.assertEqual(report["resources"]["runs"][0]["experiments"], [])
        self.assertEqual(report["resources"]["observations"], {})
        self.save(2, hyperparameters={"n_neighbors": 99})
        report = self.report(2)
        (row,) = report["resources"]["runs"][1]["experiments"]
        self.assertEqual((row["cache_status"], row["solo"]), ("incompatible", "unknown"))

    def test_selected_ensemble_checks_current_member_parameters(self):
        """A different ensemble must remain pending even if its individual members are cached."""
        self.config["stacking"]["methods"]["stacking"] = True
        self.config["evaluation"]["experiment_run_workers"] = {1: 1}
        settings = stacking.build_experiment_run_config(self.config, 1)
        model = stacking.build_evaluation_stacking_model(stacking.get_models(settings), config=settings)
        exact = stacking.serialize_effective_estimator_parameters(model)
        self.save(1)
        ensemble = dict(model_name="StackingClassifier", model="StackingClassifier", classifier_type="Stacking")
        self.save(1, **ensemble, hyperparameters={"old": True})
        report = self.report(1)
        self.assertEqual(report["totals"]["planned_recovered"], 1)
        self.assertEqual(report["totals"]["incompatible_tasks"], 1)
        (pending,) = report["resources"]["runs"][0]["experiments"]
        self.assertEqual(pending["classifier"], "StackingClassifier")
        self.assertEqual(pending["cache_status"], "incompatible")
        self.save(1, **ensemble, hyperparameters=exact)
        report = self.report(1)
        self.assertEqual(report["totals"]["planned_recovered"], 2)
        self.assertFalse(report["resources"]["runs"][0]["experiments"])

    def test_elapsed_order_respects_legacy_separate_file_policy(self):
        self.config["stacking"].update(
            enabled_classifiers=["KNN", "Nearest Centroid"], sort_pending_by_elapsed_time=True
        )
        self.save(1, hyperparameters={"n_neighbors": 99}, elapsed_time_s=60.0)
        self.save(
            1,
            model_name="Nearest Centroid",
            model="NearestCentroid",
            hyperparameters={"metric": "manhattan"},
            elapsed_time_s=1.0,
        )
        for workers, order, positions in [({}, "canonical", [1, 2]), ({1: 1}, "elapsed_time", [2, 1])]:
            self.config["evaluation"]["experiment_run_workers"] = workers
            (projection,) = self.report(1)["resources"]["runs"]
            self.assertEqual(projection["order"], order)
            self.assertEqual([row["scheduled_position"] for row in projection["experiments"]], positions)

    def test_missing_rerun_source_is_unresolved(self):
        self.config["stacking"].update(rerun_cached_experiments=2)
        report = self.report(2)
        self.assertEqual(report["resources"]["forecast_counts"]["unknown"], 2)
        for run in report["resources"]["runs"]:
            self.assertEqual(run["status"], "unknown")
            self.assertIn("rerun source", run["reason"])
            (row,) = run["experiments"]
            self.assertIsNone(row["scheduled_position"])
            self.assertIn("rerun source", row["solo_reason"])

    def test_missing_augmentation_source_does_not_schedule_a_fit(self):
        self.config["execution"]["test_data_augmentation"] = True
        self.config["stacking"]["methods"]["augmentation"] = True
        self.config["stacking"]["augmentation_ratios"] = [0.5]
        self.config["evaluation"]["experiment_run_workers"] = {1: 1}
        self.save(1)
        report = self.report(1)
        self.assertEqual(report["totals"]["pending"], 1)
        (run,) = report["resources"]["runs"]
        self.assertIsNone(run["first_planned_global_id"])
        (row,) = run["experiments"]
        self.assertEqual(row["solo"], "unknown")
        self.assertIn("synthetic source", row["solo_reason"])
        self.assertIsNone(row["scheduled_position"])
        self.assertNotIn("peak_memory_bytes", row)

    def test_cached_rerun_executes_whole_groups_in_first_seen_order(self):
        self.config["execution"]["test_data_augmentation"] = True
        self.config["stacking"]["methods"]["augmentation"] = True
        self.config["stacking"].update(
            enabled_classifiers=["KNN", "Nearest Centroid"], augmentation_ratios=[0.5], rerun_cached_experiments=2
        )
        synthetic = self.source.parent / "Data_Augmentation/Samples/traffic_data_augmented.csv"
        synthetic.parent.mkdir(parents=True)
        synthetic.write_bytes(self.source.read_bytes())
        self.save(1, weighted_f1_score=0.9)
        self.save(
            1,
            model_name="Nearest Centroid",
            model="NearestCentroid",
            hyperparameters={"metric": "euclidean"},
            weighted_f1_score=0.5,
        )
        self.save(
            1,
            experiment_mode="original_training_augmented_training",
            data_source="TrainingAugmented@50%",
            augmentation_ratio=0.5,
            n_samples_train=12,
            n_samples_test=2,
            weighted_f1_score=0.7,
        )
        run = self.report(2)["resources"]["runs"][1]
        self.assertEqual([row["scheduled_position"] for row in run["experiments"]], [1, 2, 3, None])
        self.assertEqual([row["global_id"] for row in run["experiments"]], [1, 2, 3, 4])

    def test_only_the_header_is_shared_across_selected_runs(self):
        """Read the header once per inspection and preserve unknown population status."""
        self.config["evaluation"]["experiment_run_workers"] = {2: 1, 6: 1}
        with self.forbidden_operations(), mock.patch.object(pd, "read_csv", wraps=pd.read_csv) as reader:
            for attempt in (1, 2):
                result = cache_recovery.run(self.config, stacking, emit=False)
                self.assertEqual(reader.call_count, attempt)
                self.assertEqual(reader.call_args.kwargs, {"nrows": 0})
                self.assertEqual(result["resources"]["selected_run_ids"], [2, 6])
                for run in result["resources"]["runs"]:
                    self.assertEqual(run["status"], "unknown")
                    self.assertIsNone(run["minimum_modeled_memory_bytes"])

    def test_fresh_and_empty_cache_directory_are_read_only(self):
        for count in (1, 3, 5, 10):
            report = self.report(count)
            self.assertEqual(report["totals"]["recovered"], 0)
            self.assertEqual(report["totals"]["pending"], count)
        first = Path(stacking.get_cache_file_path(str(self.source), self.config, 1))
        self.assertFalse(first.parent.exists())
        first.parent.mkdir(parents=True)
        self.assertEqual(self.report(2)["totals"]["pending"], 2)
        self.assertEqual(list(first.parent.iterdir()), [])

    def test_increases_decreases_and_dataset_isolation(self):
        for run in (1, 3):
            self.save(run)
        self.assertEqual(self.report(3)["totals"]["recovered"], 2)
        for run in (4, 8):
            self.save(run)
        self.assertEqual(self.report(8)["totals"]["recovered"], 4)
        self.assertEqual(self.report(2)["totals"]["recovered"], 1)
        self.assertEqual(self.report(8)["totals"]["recovered"], 4)
        tenth = self.save(10)
        self.assertTrue(tenth.name.endswith("_Run_10.csv"))
        self.assertEqual(self.report(10)["totals"]["recovered"], 5)
        other = self.root / "different" / self.source.name
        other.parent.mkdir()
        other.write_bytes(self.source.read_bytes())
        self.config["execution"]["dataset_path"] = str(other)
        self.assertEqual(self.report(10)["totals"]["recovered"], 0)
        self.assertTrue(tenth.is_file())

    def test_selected_export_uses_disjoint_valid_snapshots(self):
        self.config["evaluation"]["experiment_run_workers"] = {2: 1}
        config = stacking.build_experiment_run_config(self.config, 2)
        primary = self.save(2)
        self.save(2, feature_set="Explicit Features", features_list=["b"], n_features=1)
        rows = pd.read_csv(primary)
        rows.iloc[:1].to_csv(primary, index=False)
        rows.iloc[1:].to_csv(str(primary) + ".bak", index=False)
        cache = stacking.load_cache_results(str(self.source), config, notify_discovery=False)
        self.assertEqual(len(cache), 2)
        with (
            mock.patch.object(stacking, "generate_table_image_from_dataframe"),
            mock.patch.object(stacking, "export_feature_artifacts"),
        ):
            stacking.save_stacking_results(str(self.source), list(cache.values()), config=config)
        final = pd.read_csv(stacking.get_stacking_results_file_path(str(self.source), config=config))
        self.assertEqual(set(final.feature_set), {"Full Features", "Explicit Features"})

    def test_selected_explicit_subset_uses_its_own_ordered_identity(self):
        self.save(2)
        self.save(2, feature_set="Explicit Features", features_list=["b"], n_features=1)
        self.config["evaluation"]["experiment_run_workers"] = {2: 1, 6: 1}
        self.config["stacking"]["methods"]["feature_selection"] = True
        self.config["stacking"]["feature_sets_config"].update(
            use_full=True, use_ga=False, use_pca=False, use_rfe=False, use_extra_trees=False, explicit_features=["b"]
        )
        before = self.snapshot()
        with self.forbidden_operations():
            result = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual([r["recovered"] for r in result["runs"]], [2, 0])
        self.assertEqual([r["pending"] for r in result["runs"]], [0, 2])
        self.assertEqual(before, self.snapshot())

    def test_sparse_json_report_uses_history_without_counting_it(self):
        self.save(1)
        primary = self.save(2)
        self.save(10)
        primary.unlink()
        self.config["evaluation"]["experiment_run_workers"] = {6: 1, 2: 1}
        self.config["execution"]["cache_recovery_format"] = "json"
        before = self.snapshot()
        output = io.StringIO()
        with self.forbidden_operations(), redirect_stdout(output):
            result = cache_recovery.run(self.config, stacking)
        self.assertEqual(json.loads(output.getvalue()), result)
        self.assertEqual([r["run"] for r in result["runs"]], [2, 6])
        self.assertEqual([r["seed"] for r in result["runs"]], [43, 47])
        self.assertEqual([r["recovered"] for r in result["runs"]], [1, 0])
        self.assertEqual([r["pending"] for r in result["runs"]], [0, 1])
        self.assertEqual(result["totals"]["historical_candidates"], 1)
        self.assertEqual([row["experiment_run"] for row in result["details"]], [2, 6])
        self.assertTrue(result["runs"][1]["plan_complete"])
        self.assertEqual(before, self.snapshot())

    def test_incompatible_effective_parameters_are_reported(self):
        self.save(1, hyperparameters={"n_neighbors": 99})
        report = self.report(1)
        self.assertEqual(report["totals"]["recovered"], 0)
        self.assertEqual(report["totals"]["incompatible_tasks"], 1)
        self.assertEqual(report["details"][0]["reason"], "effective_estimator_parameters")

    def test_augmented_only_cache_recovers_without_original_results(self):
        self.source.write_text("a,b,Label\n" + "1,2,A\n2,3,B\n" * 6 + "5,6,A\n", encoding="utf-8")
        self.config["execution"]["test_data_augmentation"] = True
        self.config["stacking"]["methods"]["augmentation"] = True
        self.config["stacking"]["augmentation_ratios"] = [0.5]
        with mock.patch(
            'sys.argv', ['stacking.py', '--separate-files', '--test-augmentation', '--skip-combinations', '0']
        ):
            self.config = stacking.merge_configs(stacking.get_default_config(), self.config, stacking.parse_cli_args())
        self.save(
            1,
            experiment_mode="original_training_augmented_training",
            data_source="TrainingAugmented@50%",
            augmentation_ratio=0.5,
            n_samples_train=15,
            n_samples_test=3,
        )
        report = self.report(1)
        self.assertEqual(report["totals"]["skipped"], 1)
        self.assertEqual(report["totals"]["recovered"], 1)
        self.assertEqual(report["totals"]["unresolved"], 0)
        self.assertEqual(report["details"][0]["augmentation_ratio"], 0.5)


class PhaseForecastTests(unittest.TestCase):
    """Check the same ledger used for grants against fixed capacities."""

    @staticmethod
    def _sample(run, budget, name="Nearest Centroid", device="cpu"):
        from utils.stacking.phase_forecast import Experiment
        from utils.stacking.run_demand import FitDemand

        details = {
            "classifier": name,
            "classes": 13,
            "train_rows": 4096,
            "confidence": "preliminary",
            "device": device,
            "quota_source": "observed",
            "preparation_memory_bytes": 80,
            "fit_memory_bytes": 20,
            "fit_resident_bytes": 0,
            "preparation_peak_phase": "split",
            "fit_peak_phase": "training",
            "output_bytes": 10,
        }
        demand = FitDemand(70, 30, 10, 0 if device == "cpu" else 80, details, 70, 20, 20, 30)
        example = Experiment(dict(run=run, global_id=2, classifier=name, solo="unknown"))
        example.model(demand, {})
        example.assess(budget, {}, 1)
        return example

    def test_staggered_preparation_capacity_and_exclusive_fits(self):
        """Keep both overheads, share one resident promise and apply the real model lock."""
        from utils.stacking.run_budget import RunBudget

        budget = RunBudget(110, 100, 8)
        first = self._sample(1, budget)
        second = self._sample(2, budget, "Gradient Boosting")
        first.pair(second, budget, 5)
        self.assertEqual(first.row["overlap"], "staggered")
        self.assertEqual(second.row["fit_cpus"], 4)
        self.assertEqual(
            first.row["overlap_checks"],
            {
                "prepare+prepare": "memory capacity",
                "prepare+fit": "feasible",
                "fit+prepare": "feasible",
                "fit+fit": "exclusive fit",
            },
        )
        capped = RunBudget(200, 100, 1)
        first.pair(second, capped, 5)
        self.assertEqual(first.row["overlap"], "queued")
        shared = RunBudget(160, 100, 8)
        first.pair(self._sample(2, shared), shared, 5)
        self.assertEqual(first.row["overlap"], "feasible")

    def test_unknown_accelerator_and_disk_reasons(self):
        """Do not invent VRAM, disk or inode availability."""
        from utils.stacking.run_budget import RunBudget

        budget = RunBudget(200, 100, 8)
        unknown = self._sample(1, budget, "LSTM", "cuda").row
        self.assertEqual((unknown["solo"], unknown["solo_reason"]), ("unknown", "accelerator capacity unknown"))
        self.assertEqual(self._sample(1, budget, "LSTM", "auto").row["solo"], "conditional")
        no_output = RunBudget(200, 100, 8, output_bytes=5)
        self.assertEqual(self._sample(1, no_output).row["solo_reason"], "output capacity")
        no_inode = RunBudget(200, 100, 8, evidence={"scratch": {"free_inodes": 0}})
        self.assertEqual(self._sample(1, no_inode).row["solo_reason"], "scratch_inodes capacity")
