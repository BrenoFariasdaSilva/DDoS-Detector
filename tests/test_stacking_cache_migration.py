"""Versioned migration uses the production codec and atomic publisher without training."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from typing import Any
from unittest import mock
import copy
import io
import json
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

from utils.stacking.cache_runtime import CacheRuntime, default_config
from utils.stacking import cache_migration as migration, cache_migration_cli, canonical_cache
from utils.stacking.cache_identity import select_result, measurement_values


def row(run=1, *, mode="original_only", name="KNN"):
    return {
        "experiment_id": "historical-fixture",
        "experiment_run": run,
        "experiment_mode": mode,
        "execution_mode": "combined_files",
        "data_source": "Original" if mode == "original_only" else "TrainingAugmented@25%_CombinedFiles",
        "dataset": "Datasets/Fixture/",
        "attack_types_combined": json.dumps(["A", "B"]),
        "augmentation_ratio": 0.0 if mode == "original_only" else 0.25,
        "feature_selection_enabled": False,
        "hyperparameters_enabled": False,
        "data_augmentation_enabled": mode != "original_only",
        "hyperparameter_mode": "Default Hyperparameters",
        "feature_set": "Full Features",
        "classifier_type": "Individual",
        "model_name": name,
        "model": "KNeighborsClassifier",
        "n_features": 2,
        "n_samples_train": 10,
        "n_samples_test": 2,
        "accuracy": 0.75,
        "precision": 0.8,
        "recall": 0.7,
        "f1_score": 0.74,
        "macro_f1_score": 0.73,
        "per_class_f1_scores": json.dumps(
            [{"class_label": "A", "f1_score": 0.8}, {"class_label": "B", "f1_score": 0.66}]
        ),
        "fpr": 0.2,
        "fnr": 0.3,
        "elapsed_time_s": 12.12345678912345,
        "training_time_s": 9.123456789,
        "inference_time_s": 0.123456789,
        "preprocessing_time_s": 1.25,
        "feature_selection_time_s": 0.0,
        "hyperparameter_optimization_time_s": 0.0,
        "cv_method": "StratifiedKFold(n_splits=10)",
        "features_list": '["a", "b"]',
        "hyperparameters": '{"n_neighbors": 5}',
        "rfe_ranking": '[1, 2]',
        "Hardware": "historical hardware",
    }


class CacheMigrationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.dataset = self.root / "dataset"
        self.dataset.mkdir()
        self.config = default_config()
        self.runtime = CacheRuntime(self.config)

    def path(self, run=1, reference=None):
        return Path(
            self.runtime.get_cache_file_path(str(reference or self.dataset), config=self.config, experiment_run=run)
        )

    def write(self, records, run=1, *, suffix="", reference=None):
        path = Path(str(self.path(run, reference)) + suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(records).to_csv(path, index=False)
        return path

    def apply(self, **kwargs):
        return migration.migrate_dataset(str(self.dataset), self.config, mode="apply", runtime=self.runtime, **kwargs)

    def observed_config(self, *, original="original-a", synthetic="synthetic-a"):
        config = copy.deepcopy(self.config)
        config["stacking"]["_synthetic_identity"] = {
            "original": [{"name": "original.csv", "sha256": sha256(original.encode()).hexdigest()}],
            "synthetic": [{"name": "synthetic.csv", "sha256": sha256(synthetic.encode()).hexdigest()}],
        }
        return config

    def test_hpo_provenance_survives_cold_start(self):
        self.write([row()])
        self.apply()
        path = self.path()
        self.assertEqual(len(pd.read_csv(path).columns), 41)
        warm = copy.deepcopy(self.config)
        warm['stacking']['hpo_sources_by_feature'] = {'Full Features': {'KNN': 'dataset'}}
        frame, _ = self.runtime.read_validated_cache_file(str(path), config=warm)
        sources = ' {"KNN": {"source": "dataset", "path": "hpo.csv"}} '
        frame['hpo_parameter_sources'] = sources
        frame = self.runtime.prepare_cache_dataframe(frame, config=warm)
        self.runtime.persist_cache_dataframe_atomically(str(path), frame, None, None, config=warm)
        self.assertEqual(len(pd.read_csv(path).columns), 42)
        cold = default_config()
        report = migration.migrate_dataset(str(self.dataset), cold, mode='apply', runtime=CacheRuntime(cold))
        self.assertFalse(report['summary']['migration_required'])
        restored, _ = CacheRuntime(cold).read_validated_cache_file(str(path), config=cold)
        self.assertEqual(restored['hpo_parameter_sources'].tolist(), [sources])

    def test_preview_apply_verify_and_idempotency_all_runs(self):
        for run in range(1, 6):
            records = [row(run)] + ([row(run, mode="original_training_augmented_training")] if run == 1 else [])
            self.write(records, run)
            self.write(records, run, suffix=".bak")
        before = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.root.rglob("*.csv*")}
        preview = migration.migrate_dataset(str(self.dataset), self.config, runtime=self.runtime)
        self.assertEqual(preview["summary"]["primary_records"], 6)
        self.assertEqual(preview["summary"]["migratable_records"], 6)
        self.assertTrue(preview["summary"]["metrics_preserved"])
        self.assertEqual(before, {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in before})
        applied = self.apply()
        self.assertEqual(applied["summary"]["migrated_records"], 6)
        self.assertEqual(applied["summary"]["files_modified"], 10)
        for run in range(1, 6):
            path = self.path(run)
            frame = pd.read_csv(path, float_precision="round_trip")
            self.assertEqual(path.read_bytes(), Path(str(path) + ".bak").read_bytes())
            self.assertTrue(frame.cache_schema_version.eq(2).all())
            proof = json.loads(str(frame.loc[0, "cache_provenance"]))
            self.assertEqual(proof["status"], "migrated")
            self.assertEqual(proof["available_evidence"], {})
            self.assertNotIn("original", proof["scope"])
            self.assertEqual(proof["scope"]["seed"], 41 + run)
            self.assertEqual(float(str(frame.loc[0, "elapsed_time_s"])), row()["elapsed_time_s"])
            self.assertEqual(float(str(frame.loc[0, "training_time_s"])), row()["training_time_s"])
        stable = {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in self.root.rglob("*.csv*")}
        second = self.apply()
        self.assertFalse(second["summary"]["migration_required"])
        self.assertEqual(second["summary"]["migrated_records"], 0)
        self.assertEqual(second["summary"]["new_duplicate_records"], 0)
        self.assertEqual(second["summary"]["files_modified"], 0)
        self.assertEqual(stable, {path: (path.read_bytes(), path.stat().st_mtime_ns) for path in stable})
        verified = migration.migrate_dataset(str(self.dataset), self.config, mode="verify", runtime=self.runtime)
        self.assertFalse(any(item.get("error") for item in verified["runs"]))

    def test_pure_policy_import_does_not_require_the_terminal_runtime(self):
        code = """
import importlib.abc
import json
import sys

class NoTerminalRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'utils.stacking.cache_runtime' or fullname.split('.')[0] == 'colorama':
            raise AssertionError('Pure migration policy imported terminal runtime: ' + fullname)
sys.meta_path.insert(0, NoTerminalRuntime())
from utils.stacking.cache_migration import migrate_row
from utils.stacking.canonical_cache import metadata
migrated, decision = migrate_row(json.loads(sys.argv[1]), {})
assert decision == 'migratable'
assert metadata(migrated)['status'] == 'migrated'
"""
        subprocess.run(
            [sys.executable, "-B", "-W", "error", "-c", code, json.dumps(row())],
            check=True,
            capture_output=True,
            text=True,
        )

    def test_standalone_import_does_not_import_training_modules(self):
        code = (
            "from utils.stacking.cache_runtime import CacheRuntime; from utils.stacking.cache_migration import"
            " migrate_dataset; import sys; assert not any(x in sys.modules for x in"
            " ('stacking','torch','tensorflow','sklearn','matplotlib','xgboost'))"
        )
        subprocess.run([sys.executable, "-B", "-W", "error", "-c", code], check=True, capture_output=True, text=True)

    def test_mixed_directory_and_separate_file_families_are_isolated(self):
        self.write([row()])
        separate = self.dataset / "a.csv"
        separate.write_text("feature,label\n1,A\n")
        separate_row = row(name="Nearest Centroid")
        self.write([separate_row], reference=separate)
        result = self.apply()
        self.assertEqual(result["summary"]["primary_records"], 2)
        self.assertEqual(result["summary"]["migrated_records"], 2)
        self.assertEqual(len(result["runs"]), 2)
        explicit = migration.migrate_dataset(str(separate), self.config, mode="verify", runtime=self.runtime)
        self.assertEqual(explicit["summary"]["primary_records"], 1)

    def test_obsolete_dated_only_rows_are_reported_not_imported(self):
        primary = self.write([row()])
        outdated = row(mode="original_training_augmented_testing")
        self.write([row(), outdated], suffix=".backup_2020")
        self.write([row(), outdated], suffix=".backup_2021")
        dated = {path: path.read_bytes() for path in primary.parent.glob("*.backup_*")}
        report = self.apply()
        self.assertEqual(report["runs"][0]["incompatible"], 1)
        self.assertEqual(report["summary"]["primary_records"], 1)
        self.assertEqual(len(pd.read_csv(primary)), 1)
        self.assertEqual(dated, {path: path.read_bytes() for path in dated})

    def test_missing_primary_recovers_backup_and_retains_corrupt_original(self):
        primary = self.write([row()], suffix=".bak")
        bad = self.path()
        bad.write_bytes(b"broken original cache")
        self.apply()
        self.assertEqual(bad.read_bytes(), primary.read_bytes())
        rollback = list((bad.parent.parent / "Cache_Migration_Originals").glob("*.original"))
        self.assertEqual(len(rollback), 1)
        self.assertIn(b"broken original cache", [path.read_bytes() for path in rollback])
        stable = {path: path.read_bytes() for path in rollback}
        self.apply()
        self.assertEqual(stable, {path: path.read_bytes() for path in rollback})

    def test_first_normal_recovery_binds_once_and_rejects_changed_population(self):
        self.write([row()])
        self.apply()
        observed = self.observed_config()
        cache = migration.preview_cache(str(self.dataset), observed, self.runtime)
        cached = next(iter(cache.values()))
        original = copy.deepcopy(cached)
        self.assertEqual(canonical_cache.acceptance(cached, observed), "migrated")
        bound = migration.bind_migrated_result(str(self.dataset), cached, observed, _runtime=self.runtime)
        self.assertEqual(canonical_cache.metadata(bound)["unbound_inputs"], [])
        self.assertEqual(canonical_cache.metadata(bound)["available_evidence"], {})
        self.assertEqual(len(pd.read_csv(self.path())), 1)
        stable = (self.path().read_bytes(), self.path().stat().st_mtime_ns)
        migration.bind_migrated_result(str(self.dataset), original, observed, _runtime=self.runtime)
        self.assertEqual(stable, (self.path().read_bytes(), self.path().stat().st_mtime_ns))
        changed = self.observed_config(original="changed-population")
        with self.assertRaisesRegex(ValueError, "different scientific inputs"):
            migration.bind_migrated_result(str(self.dataset), original, changed, _runtime=self.runtime)
        self.assertEqual(stable, (self.path().read_bytes(), self.path().stat().st_mtime_ns))

    def test_binding_refuses_conflicting_committed_measurements(self):
        self.write([row()])
        self.apply()
        original = next(iter(migration.preview_cache(str(self.dataset), self.observed_config(), self.runtime).values()))
        for source in (self.path(), Path(str(self.path()) + ".bak")):
            frame = pd.read_csv(source)
            frame["accuracy"] = 0.123
            frame.to_csv(source, index=False)
        before = self.path().read_bytes()
        with self.assertRaisesRegex(ValueError, "conflicting scientific measurements"):
            migration.bind_migrated_result(str(self.dataset), original, self.observed_config(), _runtime=self.runtime)
        self.assertEqual(before, self.path().read_bytes())

    def test_interruption_then_retry_preserves_committed_primary(self):
        self.write([row()])
        replace = self.runtime.replace_cache_file_atomically
        calls = []

        def interrupted(temporary, destination):
            calls.append(destination)
            if len(calls) == 2:
                raise OSError("injected interruption")
            return replace(temporary, destination)

        with mock.patch.object(self.runtime, "replace_cache_file_atomically", side_effect=interrupted):
            with self.assertRaisesRegex(OSError, "injected interruption"):
                self.apply()
        self.assertEqual(len(pd.read_csv(self.path())), 1)
        self.apply()
        self.assertEqual(self.path().read_bytes(), Path(str(self.path()) + ".bak").read_bytes())
        self.assertEqual(len(pd.read_csv(self.path())), 1)

    def test_concurrent_migrators_reload_under_the_writer_lock(self):
        self.write([row()])
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: self.apply(), range(2)))
        self.assertEqual(sum(result["summary"]["migrated_records"] for result in results), 1)
        self.assertEqual(len(pd.read_csv(self.path())), 1)
        self.assertEqual(self.path().read_bytes(), Path(str(self.path()) + ".bak").read_bytes())

    def test_schema_marker_without_proof_is_repaired_and_future_schema_fails_safe(self):
        item = row()
        item["cache_schema_version"] = 2
        self.write([item])
        result = self.apply()
        self.assertEqual(result["summary"]["migrated_records"], 1)
        frame = pd.read_csv(self.path())
        frame["cache_schema_version"] = 999
        frame.to_csv(self.path(), index=False)
        before = self.path().read_bytes()
        with self.assertRaisesRegex(ValueError, "Unsupported cache schema"):
            self.apply()
        self.assertEqual(before, self.path().read_bytes())

    def test_known_receipt_evidence_survives_historical_metadata_and_restarts(self):
        original = self.observed_config()["stacking"]["_synthetic_identity"]["original"]
        historical = {"version": 1, "status": "historical", "available_evidence": {"seed": 42}}
        path = self.write([{**row(), "cache_provenance": json.dumps(historical)}])
        receipt: dict[str, Any] = {
            "cache_sha256": sha256(path.read_bytes()).hexdigest(),
            "experiment_run": 1,
            "identity": {"original": original, "seed": 42},
        }
        Path(str(path) + ".provenance.json").write_text(json.dumps(receipt))
        self.apply()
        migrated = next(iter(migration.preview_cache(str(self.dataset), self.config, self.runtime).values()))
        proof = canonical_cache.metadata(migrated)
        self.assertEqual(proof["available_evidence"]["original"], original)
        self.assertNotIn("original", proof["unbound_inputs"])
        self.assertEqual(
            canonical_cache.acceptance(migrated, self.observed_config(original="changed")),
            "incompatible_scientific_identity",
        )
        # A contradictory receipt must remain rejected after rewriting invalidates its old checksum.
        bad = self.write([row()])
        Path(str(bad) + ".bak").unlink(missing_ok=True)
        receipt["cache_sha256"] = sha256(bad.read_bytes()).hexdigest()
        receipt["identity"]["seed"] = 41
        Path(str(bad) + ".provenance.json").write_text(json.dumps(receipt))
        result = self.apply()
        self.assertEqual(result["summary"]["rejected_records"], 1)
        self.apply()
        stored = next(iter(migration.preview_cache(str(self.dataset), self.config, self.runtime).values()))
        self.assertEqual(canonical_cache.acceptance(stored, self.config), "incompatible_scientific_identity")

    def test_raw_external_copy_cannot_recreate_an_unbound_association(self):
        source = row()
        self.write([source])
        namespace = self.path().parent.parent / "Synthetic-v1-old" / "Cache_Results" / self.path().name
        namespace.parent.mkdir(parents=True)
        pd.DataFrame([source]).to_csv(namespace, index=False)
        self.apply()
        observed = self.observed_config()
        pending = next(iter(migration.preview_cache(str(self.dataset), observed, self.runtime).values()))
        migration.bind_migrated_result(str(self.dataset), pending, observed, _runtime=self.runtime)
        self.apply()
        changed = self.observed_config(original="changed")
        cache = migration.preview_cache(str(self.dataset), changed, self.runtime)
        self.assertEqual(len(cache), 1)
        self.assertTrue(
            all(
                canonical_cache.acceptance(item, changed) == "incompatible_scientific_identity"
                for item in cache.values()
            )
        )
        self.assertEqual(len(pd.read_csv(self.path())), 1)

    def test_normal_matcher_binds_before_return_and_rejects_failed_commit(self):
        self.write([row()])
        self.apply()
        config = self.observed_config()
        current = self.runtime.read_validated_cache_file(str(self.path()), config=config)[1]
        cache = canonical_cache.reconcile(str(self.dataset), config, self.runtime, current)
        key = next(iter(cache))
        task = {
            "classifier_name": "KNN",
            "expected_n_features": 2,
            "expected_feature_names": ["a", "b"],
            "expected_model": "KNeighborsClassifier",
            "expected_parameters": {"n_neighbors": 5},
        }
        with mock.patch.object(
            self.runtime, "persist_cache_dataframe_atomically", side_effect=OSError("commit failed")
        ):
            with self.assertRaisesRegex(OSError, "commit failed"):
                select_result(cache, key, task)
        self.assertTrue(canonical_cache.metadata(cache[key])["unbound_inputs"])
        recovered = select_result(cache, key, task)
        self.assertEqual(canonical_cache.metadata(recovered)["unbound_inputs"], [])
        self.assertIsInstance(recovered["features_list"], list)
        self.assertIsInstance(recovered["hyperparameters"], dict)
        self.assertIsNotNone(select_result(cache, key, task))
        self.assertEqual(len(pd.read_csv(self.path())), 1)

    def test_unsupported_scientific_columns_fail_without_trimming(self):
        path = self.write([{**row(), "new_scientific_metric": 0.123}])
        before = path.read_bytes()
        with self.assertRaisesRegex(ValueError, "Unsupported cache columns"):
            self.apply()
        self.assertEqual(before, path.read_bytes())

    def test_configured_hyphen_prefix_does_not_enumerate_one_family_twice(self):
        self.config["stacking"]["cache_prefix"] = "Cache-"
        self.write([row()])
        report = self.apply()
        self.assertEqual(report["summary"]["primary_records"], 1)
        self.assertEqual(len(report["runs"]), 1)

    def test_optional_namespace_enrichment_keeps_the_existing_bound_association(self):
        cases = [
            (field, unavailable, direction)
            for field, unavailable in (
                ("macro_f1_score", None),
                ("per_class_f1_scores", None),
                ("cv_method", None),
                ("cv_method", "StratifiedKFold"),
            )
            for direction in (False, True)
        ]
        for field, unavailable, external_enriched in cases:
            with self.subTest(field=field, unavailable=unavailable, external_enriched=external_enriched):
                complete = row()
                partial = {**complete, field: unavailable}
                self.write([partial])
                self.write([partial if external_enriched else complete], suffix=".bak")
                self.apply()
                observed = self.observed_config()
                pending = next(iter(migration.preview_cache(str(self.dataset), observed, self.runtime).values()))
                bound = migration.bind_migrated_result(str(self.dataset), pending, observed, _runtime=self.runtime)
                proof_before = copy.deepcopy(canonical_cache.metadata(bound))
                namespace = self.path().parent.parent / "Synthetic-v1-old" / "Cache_Results" / self.path().name
                namespace.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([complete if external_enriched else partial]).to_csv(namespace, index=False)
                source_bytes = namespace.read_bytes()
                self.apply()
                cached = migration.preview_cache(str(self.dataset), observed, self.runtime)
                self.assertEqual(len(cached), 1)
                enriched = next(iter(cached.values()))
                self.assertEqual(measurement_values(enriched)[field], measurement_values(complete)[field])
                self.assertEqual(canonical_cache.metadata(enriched), proof_before)
                self.assertEqual(namespace.read_bytes(), source_bytes)
                changed = self.observed_config(original="changed-population")
                changed_cache = migration.preview_cache(str(self.dataset), changed, self.runtime)
                key = next(iter(changed_cache))
                task = {
                    "classifier_name": "KNN",
                    "expected_n_features": 2,
                    "expected_feature_names": ["a", "b"],
                    "expected_model": "KNeighborsClassifier",
                    "expected_parameters": {"n_neighbors": 5},
                }
                changed_cache.authorize_legacy = mock.Mock(side_effect=AssertionError("must remain pending"))
                self.assertIsNone(select_result(changed_cache, key, task))
                changed_cache.authorize_legacy.assert_not_called()
                stable = (
                    self.path().read_bytes(),
                    self.path().stat().st_mtime_ns,
                    Path(str(self.path()) + ".bak").stat().st_mtime_ns,
                )
                repeated = self.apply()
                self.assertFalse(repeated["summary"]["migration_required"])
                self.assertEqual(repeated["summary"]["files_modified"], 0)
                self.assertEqual(
                    stable,
                    (
                        self.path().read_bytes(),
                        self.path().stat().st_mtime_ns,
                        Path(str(self.path()) + ".bak").stat().st_mtime_ns,
                    ),
                )
                namespace.unlink()

    def test_conflicting_migrated_decision_is_withheld_before_binding_in_all_modes(self):
        from utils.stacking.cache_migration_cli import successful

        source = row()
        self.write([source])
        self.apply()
        observed = self.observed_config()
        pending = next(iter(migration.preview_cache(str(self.dataset), observed, self.runtime).values()))
        bound = migration.bind_migrated_result(str(self.dataset), pending, observed, _runtime=self.runtime)
        namespace = self.path().parent.parent / "Synthetic-v1-old" / "Cache_Results" / self.path().name
        namespace.parent.mkdir(parents=True)
        contradictory = {**source, "macro_f1_score": 0.123, "per_class_f1_scores": None}
        pd.DataFrame([contradictory]).to_csv(namespace, index=False)
        before = (self.path().read_bytes(), self.path().stat().st_mtime_ns, namespace.read_bytes())
        preview = migration.preview_cache(str(self.dataset), observed, self.runtime)
        self.assertFalse(preview)
        self.assertGreater(preview.migration_report["runs"][0]["conflicts"], 0)
        self.assertEqual(before, (self.path().read_bytes(), self.path().stat().st_mtime_ns, namespace.read_bytes()))
        report = self.apply()
        self.assertGreater(report["runs"][0]["conflicts"], 0)
        stored, committed = self.runtime.read_validated_cache_file(str(self.path()), config=observed)
        self.assertEqual(len(stored), 2)
        self.assertTrue(
            all(canonical_cache.metadata(item).get("migration_decision_conflict") for item in committed.values())
        )
        normal = canonical_cache.reconcile(str(self.dataset), observed, self.runtime, committed)
        key = self.runtime.build_cache_identity_from_row(bound)
        task = {
            "classifier_name": "KNN",
            "expected_n_features": 2,
            "expected_feature_names": ["a", "b"],
            "expected_model": "KNeighborsClassifier",
            "expected_parameters": {"n_neighbors": 5},
        }
        normal.authorize_legacy = mock.Mock(side_effect=AssertionError("conflicting decision cannot bind"))
        self.assertIsNone(select_result(normal, key, task))
        normal.authorize_legacy.assert_not_called()
        verification = migration.migrate_dataset(str(self.dataset), self.config, mode="verify", runtime=self.runtime)
        self.assertFalse(successful(verification))
        self.assertGreater(verification["runs"][0]["conflicts"], 0)
        self.assertEqual(namespace.read_bytes(), before[2])

    def test_known_namespace_population_is_retained_alongside_historical_population(self):
        source = row(mode="original_training_augmented_training")
        observed = self.observed_config()

        def historical(settings):
            return {
                **source,
                "cache_provenance": json.dumps(
                    {
                        "version": 1,
                        "status": "historical",
                        "available_evidence": canonical_cache.scientific_context(settings, source),
                    }
                ),
            }

        self.write([historical(observed)])
        self.apply()
        namespace = self.path().parent.parent / "Synthetic-v1-different" / "Cache_Results" / self.path().name
        namespace.parent.mkdir(parents=True)
        other = self.observed_config(original="different-original")
        evidence = other["stacking"]["_synthetic_identity"]
        pd.DataFrame([historical(other)]).to_csv(namespace, index=False)
        self.apply()
        cached = migration.preview_cache(str(self.dataset), observed, self.runtime)
        self.assertEqual(len(cached), 2)
        scopes = [canonical_cache.metadata(item)["scope"] for item in cached.values()]
        self.assertEqual(
            {json.dumps(scope["original"], sort_keys=True) for scope in scopes},
            {
                json.dumps(observed["stacking"]["_synthetic_identity"]["original"], sort_keys=True),
                json.dumps(evidence["original"], sort_keys=True),
            },
        )

    def test_future_schema_does_not_fall_back_to_an_older_backup(self):
        self.write([row()])
        self.apply()
        path = self.path()
        backup = Path(str(path) + ".bak")
        frame = pd.read_csv(path)
        frame["cache_schema_version"] = 999
        frame.to_csv(path, index=False)
        original, original_backup = path.read_bytes(), backup.read_bytes()
        with self.assertRaisesRegex(ValueError, "Unsupported cache schema"):
            self.runtime.read_validated_cache_file(str(path), config=self.config)
        with self.assertRaisesRegex(ValueError, "Unsupported cache schema"):
            self.apply()
        self.assertEqual(original, path.read_bytes())
        self.assertEqual(original_backup, backup.read_bytes())

    def test_proof_identity_contradiction_is_rejected_for_every_version(self):
        source = self.runtime.prepare_cache_dataframe(pd.DataFrame([row()]), config=self.config).to_dict("records")[0]
        proof = canonical_cache.computed_provenance(source, self.observed_config())
        proof["identity"] = "wrong-record"
        for version in (None, 2):
            with self.subTest(schema=version):
                record = {**source, "cache_schema_version": version, "cache_provenance": json.dumps(proof)}
                _, decision = migration.migrate_row(record, self.config)
                self.assertEqual(decision, "incompatible_scientific_identity")

    def test_preview_uses_same_mirror_repair_plan_and_pca_binding_policy(self):
        source = row()
        source["feature_set"] = "PCA Components"
        source["feature_selection_enabled"] = True
        self.write([source])
        preview = migration.preview_cache(str(self.dataset), self.config, self.runtime)
        report = preview.migration_report
        self.assertTrue(report["summary"]["migration_required"])
        self.assertEqual(report["summary"]["files_would_change"], 2)
        proof = canonical_cache.metadata(next(iter(preview.values())))
        self.assertIn("pca_policy", proof["unbound_inputs"])
        self.assertNotIn("pca_policy", proof["scope"])
        self.apply()
        explicit = self.observed_config()
        explicit["stacking"]["hpo_context"] = "opaque-audit-hash"
        current = next(iter(migration.preview_cache(str(self.dataset), explicit, self.runtime).values()))
        bound = migration.bind_migrated_result(str(self.dataset), current, explicit, _runtime=self.runtime)
        self.assertEqual(canonical_cache.metadata(bound)["scope"]["pca_policy"]["svd_solver"], "full")
        self.assertEqual(canonical_cache.acceptance(bound, self.observed_config()), "incompatible_scientific_identity")

    def test_contradictory_receipt_never_overwrites_existing_verified_scope(self):
        source = self.runtime.prepare_cache_dataframe(pd.DataFrame([row()]), config=self.config).to_dict("records")[0]
        proof = canonical_cache.computed_provenance(source, self.observed_config())
        source["cache_provenance"] = json.dumps(proof)
        source["_legacy_context"] = {
            "original": self.observed_config(original="contradictory")["stacking"]["_synthetic_identity"]["original"]
        }
        for schema in (None, 2):
            with self.subTest(schema=schema):
                source["cache_schema_version"] = schema
                rejected, status = migration.migrate_row(source, self.config)
                self.assertEqual(status, "incompatible_scientific_identity")
                preserved = canonical_cache.metadata(rejected)
                self.assertEqual(preserved["context"], proof["context"])
                self.assertEqual(preserved["receipt_evidence"], source["_legacy_context"])
                self.assertEqual(
                    canonical_cache.acceptance(rejected, self.observed_config()), "incompatible_scientific_identity"
                )

    def test_unsigned_augmented_receipt_cannot_override_embedded_proof(self):
        source = row(mode="original_training_augmented_training")
        observed = self.observed_config()
        proof = canonical_cache.computed_provenance(source, observed)
        source["cache_provenance"] = json.dumps(proof)
        source["cache_schema_version"] = 2
        source["_legacy_context"] = {"synthetic": [{"name": "synthetic.csv", "sha256": "later-claim"}]}
        retained, status = migration.migrate_row(source, self.config)
        self.assertEqual(status, "already_current")
        self.assertEqual(canonical_cache.metadata(retained), proof)
        self.assertEqual(canonical_cache.acceptance(retained, observed), "verified")

    def test_shared_feature_repair_requires_the_reported_predictor_count(self):
        source = row()
        source["features_list"] = json.dumps(["a", "__stacking_lstm_source_file", "b", "__stacking_lstm_row_order"])
        path = self.write([source])
        self.apply()
        stored = pd.read_csv(path)
        self.assertEqual(json.loads(str(stored.loc[0, "features_list"])), ["a", "b"])
        source["n_features"] = 4
        self.write([source])
        Path(str(path) + ".bak").unlink()
        self.apply()
        stored = pd.read_csv(path)
        self.assertEqual(json.loads(str(stored.loc[0, "features_list"])), json.loads(source["features_list"]))

    def test_competing_first_bindings_commit_only_one_population(self):
        self.write([row()])
        self.apply()
        pending = next(iter(migration.preview_cache(str(self.dataset), self.config, self.runtime).values()))

        def bind(population):
            try:
                return migration.bind_migrated_result(
                    str(self.dataset), pending, self.observed_config(original=population), _runtime=self.runtime
                )
            except ValueError as error:
                return error

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(bind, ("population-a", "population-b")))
        self.assertEqual(sum(isinstance(item, ValueError) for item in results), 1)
        self.assertEqual(sum(isinstance(item, dict) for item in results), 1)
        self.assertEqual(len(pd.read_csv(self.path())), 1)
        self.assertEqual(self.path().read_bytes(), Path(str(self.path()) + ".bak").read_bytes())

    def test_concurrent_migration_and_existing_atomic_writer_preserve_both_results(self):
        self.write([row()])

        def publish_new_result():
            path = self.path()
            with self.runtime.cache_file_lock(str(path), exclusive=True):
                existing, _ = self.runtime.read_validated_cache_file(str(path), config=self.config)
                computed = self.runtime.prepare_cache_dataframe(
                    pd.DataFrame([row(name="Nearest Centroid")]), config=self.config
                )
                record = computed.to_dict("records")[0]
                record["cache_schema_version"] = migration.SCHEMA_VERSION
                record["cache_provenance"] = json.dumps(
                    canonical_cache.computed_provenance(record, self.observed_config())
                )
                merged = self.runtime.prepare_cache_dataframe(
                    pd.concat([existing, pd.DataFrame([record])], ignore_index=True), config=self.config
                )
                self.runtime.persist_cache_dataframe_atomically(str(path), merged, existing, None, config=self.config)

        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = [pool.submit(self.apply), pool.submit(publish_new_result)]
            for future in futures:
                future.result()
        self.apply()
        stored = pd.read_csv(self.path())
        self.assertEqual(len(stored), 2)
        self.assertEqual(set(stored.model_name), {"KNN", "Nearest Centroid"})
        self.assertEqual(self.path().read_bytes(), Path(str(self.path()) + ".bak").read_bytes())

    def test_verified_and_previous_trusted_proofs_preserve_known_bindings(self):
        current_config = self.observed_config()
        raw = row()
        normalized = self.runtime.prepare_cache_dataframe(pd.DataFrame([raw]), config=self.config).to_dict("records")[0]
        verified = canonical_cache.computed_provenance(normalized, current_config)
        trusted = canonical_cache.legacy_authorization(normalized, current_config)
        for proof in (verified, trusted):
            with self.subTest(status=proof["status"]):
                item = {**raw, "cache_provenance": json.dumps(proof)}
                self.write([item])
                Path(str(self.path()) + ".bak").unlink(missing_ok=True)
                self.apply()
                migrated = next(iter(migration.preview_cache(str(self.dataset), current_config, self.runtime).values()))
                expected = "verified" if proof["status"] == "verified" else "migrated"
                self.assertEqual(canonical_cache.acceptance(migrated, current_config), expected)
                self.assertEqual(
                    canonical_cache.acceptance(migrated, self.observed_config(original="changed")),
                    "incompatible_scientific_identity",
                )


SOURCE = ' { "KNN" : {"selection": "dataset", "source_artifact": "fixture.csv"} } '


class CacheHpoSchemaTests(unittest.TestCase):
    """Use bounded invented records; never read historical production artifacts."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="stacking-hpo-schema-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config = default_config()
        self.runtime = CacheRuntime(self.config)

    def path(self, run=1):
        return Path(self.runtime.get_cache_file_path(str(self.root), config=self.config, experiment_run=run))

    def snapshot(self):
        return {
            str(path.relative_to(self.root)): (path.read_bytes(), path.stat().st_mtime_ns)
            for path in self.root.rglob("*")
            if path.is_file()
        }

    def initialize(self, counts=(1,)):
        """Build schema-v2 fixtures through the existing migration implementation."""
        ordinal = 0
        for run, count in enumerate(counts, 1):
            records = []
            for index in range(count):
                mode = "original_training_augmented_training" if index % 2 else "original_only"
                record = row(run, mode=mode)
                record["n_samples_train"] = 1000 if mode == "original_only" else 1250
                record["n_samples_test"] = 26
                classes = [f"Class{label:02d}" for label in range(13)]
                record["attack_types_combined"] = json.dumps(classes)
                record["per_class_f1_scores"] = json.dumps(
                    [{"class_label": label, "f1_score": 0.5 + index / 100} for index, label in enumerate(classes)]
                )
                record["dataset"] = str(self.root) + "/"
                record["experiment_id"] = f"invented-{run}-{index}"
                record["hyperparameters"] = json.dumps({"n_neighbors": ordinal + 1})
                optimized = ordinal < 146
                record["hyperparameters_enabled"] = optimized
                record["hyperparameter_mode"] = "Optimized Hyperparameters" if optimized else "Default Hyperparameters"
                records.append(record)
                ordinal += 1
            path = self.path(run)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(records).to_csv(path, index=False)
        migration.migrate_dataset(str(self.root), self.config, mode="apply", runtime=self.runtime)
        for run in range(1, len(counts) + 1):
            self.assertEqual(len(pd.read_csv(self.path(run)).columns), 41)
            self.assertEqual(self.path(run).read_bytes(), Path(str(self.path(run)) + ".bak").read_bytes())

    def add_sources(self, value=SOURCE):
        """Reproduce the warm-context normalization and durable publication path."""
        warm = copy.deepcopy(self.config)
        warm["stacking"]["hpo_sources_by_feature"] = {"Full Features": {"KNN": {"selection": "dataset"}}}
        runtime = CacheRuntime(warm)
        frame, _ = runtime.read_validated_cache_file(str(self.path()), config=warm, expected_experiment_run=1)
        frame["hpo_parameter_sources"] = value
        with runtime.cache_file_lock(str(self.path())):
            runtime.persist_cache_dataframe_atomically(str(self.path()), frame, None, None, config=warm)
        self.assertEqual(len(pd.read_csv(self.path()).columns), 42)

    def test_warm_publication_then_repeated_cold_start_preserves_mixed_470_records(self):
        self.initialize((164, 95, 99, 99, 13))
        self.add_sources()
        expected = {}
        for run in range(1, 6):
            frame = pd.read_csv(self.path(run), float_precision="round_trip")
            expected[run] = frame.to_dict("records")
        stable = self.snapshot()
        for _ in range(2):
            cold = default_config()
            runtime = CacheRuntime(cold)
            with redirect_stdout(io.StringIO()):
                report = cache_migration_cli.ensure_startup_migration(str(self.root), cold, runtime)
            assert report is not None
            self.assertEqual(report["summary"]["primary_records"], 470)
            self.assertFalse(report["summary"]["migration_required"])
            for mode in ("preview", "verify", "apply"):
                report = migration.migrate_dataset(str(self.root), cold, mode=mode, runtime=runtime)
                self.assertEqual(report["summary"]["primary_records"], 470)
                self.assertEqual(sum(run["unique_records"] for run in report["runs"]), 470)
                self.assertEqual(report["summary"]["files_modified"], 0)
                self.assertTrue(report["summary"]["metrics_preserved"])
            optimized = 0
            for run, count in enumerate((164, 95, 99, 99, 13), 1):
                run_config = migration.run_config(cold, run)
                frame, recovered = runtime.read_validated_cache_file(
                    str(self.path(run)), config=run_config, expected_experiment_run=run
                )
                self.assertEqual(len(frame), count)
                self.assertEqual(len(recovered), count)
                self.assertEqual(len(frame.columns), 42 if run == 1 else 41)
                observed = frame.to_dict("records")
                self.assertEqual(
                    [measurement_values(record) for record in observed],
                    [measurement_values(record) for record in expected[run]],
                )
                self.assertEqual(
                    [record["hyperparameters"] for record in observed],
                    [record["hyperparameters"] for record in expected[run]],
                )
                optimized += int(frame.hyperparameters_enabled.sum())
                self.assertEqual(
                    {json.loads(record["cache_provenance"])["scope"]["seed"] for record in observed}, {41 + run}
                )
                if run == 1:
                    self.assertEqual(frame.hpo_parameter_sources.tolist(), [SOURCE] * count)
                    self.assertEqual(
                        [record["hpo_parameter_sources"] for record in recovered.values()], [SOURCE] * count
                    )
            self.assertEqual(optimized, 146)
            self.assertEqual(stable, self.snapshot())

    def test_empty_optional_column_survives_cold_migration_and_load(self):
        self.initialize()
        self.add_sources("")
        stable = self.snapshot()
        cold = default_config()
        runtime = CacheRuntime(cold)
        report = migration.migrate_dataset(str(self.root), cold, mode="apply", runtime=runtime)
        self.assertFalse(report["summary"]["migration_required"])
        frame, recovered = runtime.read_validated_cache_file(str(self.path()), config=cold, expected_experiment_run=1)
        self.assertIn("hpo_parameter_sources", frame)
        self.assertEqual(frame.hpo_parameter_sources.tolist(), [""])
        self.assertEqual(len(recovered), 1)
        self.assertEqual(stable, self.snapshot())

    def test_legacy_schema_remains_current_even_with_runtime_hpo_context(self):
        self.initialize()
        stable = self.snapshot()
        for context in ("hpo_context", "hpo_legacy_context", "hpo_sources_by_feature"):
            warm = copy.deepcopy(self.config)
            warm["stacking"][context] = {"fixture": "present"}
            report = migration.migrate_dataset(str(self.root), warm, mode="apply", runtime=CacheRuntime(warm))
            self.assertFalse(report["summary"]["migration_required"])
            self.assertEqual(stable, self.snapshot())

    def test_unknown_column_is_rejected_without_publication(self):
        self.initialize()
        for path in (self.path(), Path(str(self.path()) + ".bak")):
            frame = pd.read_csv(path)
            frame["unrecognized_scientific_field"] = "must not disappear"
            frame.to_csv(path, index=False)
        stable = self.snapshot()
        with self.assertRaisesRegex(ValueError, "Unsupported cache columns.*unrecognized_scientific_field"):
            migration.migrate_dataset(str(self.root), self.config, mode="apply", runtime=self.runtime)
        self.assertEqual(stable, self.snapshot())

    def test_malformed_populated_provenance_is_rejected_without_publication(self):
        self.initialize()
        for payload in ("{not-json}", "[]", '{"KNN": 3}', "NA", "null", "NaN"):
            with self.subTest(payload=payload):
                for path in (self.path(), Path(str(self.path()) + ".bak")):
                    frame = pd.read_csv(path)
                    frame["hpo_parameter_sources"] = payload
                    frame.to_csv(path, index=False)
                stable = self.snapshot()
                with self.assertRaises(ValueError):
                    migration.migrate_dataset(str(self.root), self.config, mode="apply", runtime=self.runtime)
                self.assertEqual(stable, self.snapshot())

    def test_backup_provenance_enriches_matching_primary_without_fabrication(self):
        self.initialize()
        legacy = self.path().read_bytes()
        self.add_sources()
        self.path().write_bytes(legacy)
        report = migration.migrate_dataset(str(self.root), self.config, mode="apply", runtime=self.runtime)
        self.assertTrue(report["summary"]["metrics_preserved"])
        frame, recovered = self.runtime.read_validated_cache_file(str(self.path()), config=self.config)
        self.assertEqual(frame.hpo_parameter_sources.tolist(), [SOURCE])
        self.assertEqual(len(recovered), 1)
        self.assertEqual(self.path().read_bytes(), Path(str(self.path()) + ".bak").read_bytes())

    def test_conflicting_primary_backup_provenance_refuses_publication(self):
        self.initialize()
        self.add_sources()
        backup = Path(str(self.path()) + ".bak")
        frame = pd.read_csv(backup)
        frame["hpo_parameter_sources"] = '{"KNN": {"selection": "different-source"}}'
        frame.to_csv(backup, index=False)
        stable = self.snapshot()
        with self.assertRaisesRegex(ValueError, "Conflicting hpo_parameter_sources"):
            migration.migrate_dataset(str(self.root), self.config, mode="apply", runtime=self.runtime)
        self.assertEqual(stable, self.snapshot())

    def test_interrupted_extended_publication_recovers_on_fresh_cold_restart(self):
        self.initialize()
        old_backup = Path(str(self.path()) + ".bak").read_bytes()
        frame, _ = self.runtime.read_validated_cache_file(str(self.path()), config=self.config)
        frame["hpo_parameter_sources"] = SOURCE
        replace = self.runtime.replace_cache_file_atomically
        destinations = []

        def interrupted(temporary, destination):
            destinations.append(destination)
            if len(destinations) == 2:
                raise OSError("injected backup interruption")
            return replace(temporary, destination)

        with mock.patch.object(self.runtime, "replace_cache_file_atomically", side_effect=interrupted):
            with self.runtime.cache_file_lock(str(self.path())):
                with self.assertRaisesRegex(OSError, "injected backup interruption"):
                    self.runtime.persist_cache_dataframe_atomically(
                        str(self.path()), frame, None, None, config=self.config
                    )
        self.assertEqual(Path(str(self.path()) + ".bak").read_bytes(), old_backup)
        self.assertEqual(len(pd.read_csv(self.path()).columns), 42)
        self.assertEqual(list(self.path().parent.glob("*.tmp")), [])
        cold = default_config()
        with redirect_stdout(io.StringIO()):
            cache_migration_cli.ensure_startup_migration(str(self.root), cold, CacheRuntime(cold))
        self.assertEqual(self.path().read_bytes(), Path(str(self.path()) + ".bak").read_bytes())
        recovered = pd.read_csv(self.path())
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered.hpo_parameter_sources.tolist(), [SOURCE])
        stable = self.snapshot()
        with redirect_stdout(io.StringIO()):
            cache_migration_cli.ensure_startup_migration(str(self.root), default_config(), CacheRuntime())
        self.assertEqual(stable, self.snapshot())
