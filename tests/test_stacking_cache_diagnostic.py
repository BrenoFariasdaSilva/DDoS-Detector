"""Production-shaped legacy recovery shares the real grid and matcher without training."""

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
from utils.stacking import cache_recovery, canonical_cache, cache_migration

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
            "get_cache_file_path",
            "get_stacking_output_dir",
        ):
            stack.enter_context(mock.patch.object(stacking, name, side_effect=AssertionError(name)))
        stack.enter_context(mock.patch.object(KNeighborsClassifier, "fit", side_effect=AssertionError("fit")))
        stack.enter_context(mock.patch.object(KNeighborsClassifier, "predict", side_effect=AssertionError("predict")))
        stack.enter_context(mock.patch.object(Path, "mkdir", side_effect=AssertionError("mkdir")))
        return stack


class ProductionShapedDiagnosticTests(ReadOnlyDiagnosticTestCase):
    """Synthetic five-run inventory with the production grid and historical row counts."""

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
        features = [["a"], 1, ["b"], ["a", "b"]]
        self.metadata = stacking.build_feature_process_metadata(["a", "b", "c"], *features)
        with mock.patch('sys.argv', ['stacking.py', '--skip-combination', OWNER_EXCLUSIONS]):
            owner_config = stacking.merge_configs(stacking.get_default_config(), {}, stacking.parse_cli_args())
        owner_rules = owner_config['stacking']['compiled_skip_combinations']
        self.plans = []
        for run, original_count in enumerate((92, 95, 99, 99, 13), 1):
            config = stacking.build_experiment_run_config(self.config, run)
            models = stacking.get_models(config)
            optimized = {name: models[name] for name in list(models)[2:10]}
            self.assertEqual(len(models), 14)
            self.assertNotIn("SVM", optimized)
            hp: list[tuple[bool, dict, dict]] = [(False, models, {}), (True, optimized, {})]
            self.plans.append((config, models, optimized))
            plan = stacking.build_evaluation_plan(hp, [None, 0.25, 0.5, 0.75, 1.0], list(self.metadata), False)
            rows: list[dict] = []
            for ratio, count in ((None, original_count), (0.25, 61 if run == 1 else 0), (0.5, 11 if run == 1 else 0)):
                group = [
                    item for item in plan if item[2] == ratio and item[3] != "SVM" and (ratio is None or not item[1])
                ]
                if ratio is not None:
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
                    if name == "LSTM":
                        row["hyperparameters"].update(
                            trusted_sequence_input=True, chronological_field="row_order", group_fields=["source_file"]
                        )
                    rows.append(row)
            path = canonical_cache.cache_path(self.dataset, config, stacking)
            path.parent.mkdir(parents=True, exist_ok=True)
            frame = pd.DataFrame(stacking.flatten_and_serialize_results(rows))
            if run == 1:
                frame["hpo_parameter_sources"] = ['{"KNN":{"source":"dataset","path":"fixture.csv"}}'] + [""] * (
                    len(rows) - 1
                )
            frame = stacking.prepare_cache_dataframe(frame, config=config)
            frame['cache_provenance'] = '{"status":"migrated"}'
            if run == 1:
                duplicates = frame.loc[frame['data_augmentation_enabled']].copy()
                duplicates['cache_provenance'] = '{"status":"legacy_trusted"}'
                frame = pd.concat([frame, duplicates], ignore_index=True)
                self.assertEqual(len(frame), 236)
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

    def test_all_470_and_72_augmented_are_recovered_before_and_after_conversion(self):
        before = self.snapshot()
        with self.forbidden_operations():
            report = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual([r['recovered'] for r in report['runs']], [164, 95, 99, 99, 13])
        self.assertEqual(report['totals']['recovered'], 470)
        hits = [row for row in report['details'] if row['status'] == 'recovered']
        self.assertEqual(sum(row['augmentation_ratio'] == 0.25 for row in hits), 61)
        self.assertEqual(sum(row['augmentation_ratio'] == 0.5 for row in hits), 11)
        self.assertEqual(before, self.snapshot())
        converted = cache_migration.migrate_dataset(self.dataset, self.config, mode='apply')
        self.assertEqual(converted['summary']['unique_records'], 470)
        self.assertEqual(converted['summary']['augmented_records'], 72)
        self.assertEqual(converted['summary']['conflicts'], 0)
        self.assertEqual(
            [
                len(pd.read_csv(canonical_cache.cache_path(self.dataset, config, stacking)))
                for config, _, _ in self.plans
            ],
            [164, 95, 99, 99, 13],
        )
        with self.forbidden_operations():
            after = cache_recovery.run(self.config, stacking, emit=False)
        self.assertEqual(after['totals']['recovered'], 470)
        self.assertEqual(report['totals']['pending'], after['totals']['pending'])

    def test_exact_owner_exclusion_semantics_and_skipped_results_are_preserved(self):
        expression = OWNER_EXCLUSIONS
        before = self.snapshot()
        with mock.patch('sys.argv', ['stacking.py', '--test-augmentation', '--skip-combination', expression]):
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
        self.assertFalse(
            any(word in json.dumps(result) for word in ('legacy_trusted', 'cache_provenance', 'verified', 'migrated'))
        )
