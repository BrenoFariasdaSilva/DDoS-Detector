if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass

import multiprocessing as mp  # Provide independent-process cache writer coverage.
import os  # Provide explicit process exit handling.
from pathlib import Path  # Provide deterministic temporary artifact inspection.
import tempfile  # Provide isolated cache directories for every test.
from typing import Any  # Provide explicit annotations for injected interfaces.
import unittest  # Provide the repository-independent standard test runner.
from unittest import mock  # Provide deterministic failure injection.

import numpy as np  # Provide compact evaluation-flow fixtures.
import pandas as pd  # Provide legacy cache fixtures and serialization failure injection.

from utils.stacking.cache_identity import UnsupportedCacheSchemaError

import stacking  # Exercise the real production cache persistence and recovery paths.


def make_cache_result(index: int) -> dict:
    """
    Build one complete production-compatible cache result.

    :param index: Unique result index used in resume identity fields.
    :return: Complete cache result dictionary.
    """

    return {  # Return every field required by the production cache schema.
        "experiment_id": f"experiment-{index}",  # Provide stable experiment identity metadata.
        "experiment_mode": "original_only",  # Use baseline evaluation semantics.
        "execution_mode": "separate_files",  # Use single-file evaluation semantics.
        "data_source": "Original",  # Use the baseline data-source label.
        "dataset": "dataset.csv",  # Provide stable dataset identity metadata.
        "attack_types_combined": None,  # Preserve separate-files attack scope semantics.
        "augmentation_ratio": 0.0,  # Persist the explicit baseline ratio.
        "feature_selection_enabled": True,  # Mark the selected feature-set context.
        "hyperparameters_enabled": False,  # Mark default hyperparameter mode.
        "data_augmentation_enabled": False,  # Mark baseline data usage.
        "hyperparameter_mode": "Default Hyperparameters",  # Provide the resume identity label.
        "feature_set": f"Feature Set {index}",  # Provide a unique feature-set identity.
        "classifier_type": "Individual",  # Mark the classifier grouping.
        "model_name": f"Model {index}",  # Provide a unique classifier identity.
        "model": "DeterministicClassifier",  # Provide concrete estimator metadata.
        "n_features": 2,  # Provide the evaluated feature count.
        "n_samples_train": 8,  # Provide the training sample count.
        "n_samples_test": 2,  # Provide the test sample count.
        "accuracy": 0.9,  # Provide a completed accuracy metric.
        "precision": 0.8,  # Provide a completed precision metric.
        "recall": 0.7,  # Provide a completed recall metric.
        "f1_score": 0.75,  # Provide a completed F1 metric.
        "fpr": 0.1,  # Provide a completed false-positive rate.
        "fnr": 0.2,  # Provide a completed false-negative rate.
        "elapsed_time_s": float(index + 1),  # Provide deterministic elapsed-time metadata.
        "cv_method": "StratifiedKFold",  # Provide evaluation-method metadata.
        "rfe_ranking": None,  # Preserve optional RFE ranking semantics.
        "hyperparameters": {"index": index},  # Provide meaningful effective estimator parameters.
        "features_list": ["feature_a", "feature_b"],  # Provide complete ordered feature metadata.
    }  # Complete the production-compatible cache result.


def run_process_cache_writer(cache_path: str, index: int, start_event: Any) -> None:
    """
    Persist one cache result from an independent process.

    :param cache_path: Shared primary cache destination.
    :param index: Unique result index.
    :param start_event: Multiprocessing event coordinating simultaneous starts.
    :return: None.
    """

    try:  # Convert child failures into a nonzero process exit status.
        if not start_event.wait(60.0):
            raise TimeoutError("Cache writer barrier timed out")
        with mock.patch.object(
            stacking, "get_cache_file_path", return_value=cache_path
        ):  # Route the production writer to the shared test cache.
            with mock.patch.object(
                stacking, "send_exception_via_telegram"
            ):  # Prevent external notifications during deterministic tests.
                stacking.save_cache_result_entry(
                    "dataset.csv", make_cache_result(index), config={}
                )  # Execute the complete locked production write path.
    except Exception:  # Report independent-process persistence failure through the process exit code.
        os._exit(1)  # Exit immediately with failure for deterministic parent assertions.


class AtomicCacheRecoveryTests(unittest.TestCase):  # Group cache transaction and recovery behavior.
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()  # Allocate one isolated cache directory.
        self.addCleanup(self.temporary_directory.cleanup)  # Remove isolated test files after every test.
        self.cache_path = str(
            Path(self.temporary_directory.name) / "Cache_dataset-Stacking_Classifiers_Results.csv"
        )  # Resolve the primary cache path.
        self.backup_path = stacking.get_cache_backup_path(self.cache_path)  # Resolve the sibling backup path.
        self.path_patch = mock.patch.object(
            stacking, "get_cache_file_path", return_value=self.cache_path
        )  # Route production path construction to the isolated cache.
        self.path_patch.start()  # Activate isolated cache path routing.
        self.addCleanup(self.path_patch.stop)  # Restore production path construction after every test.
        self.telegram_patch = mock.patch.object(
            stacking, "send_exception_via_telegram"
        )  # Prevent external notifications during failure tests.
        self.telegram_patch.start()  # Activate notification isolation.
        self.addCleanup(self.telegram_patch.stop)  # Restore notification behavior after every test.

    def read_cache(self, path: str, config: Any = None) -> dict:
        """
        Read one validated cache artifact through production deserialization.

        :param path: Primary or backup cache path.
        :param config: Optional runtime configuration used for run-specific validation.
        :return: Production resume dictionary.
        """

        runtime_config = {} if config is None else config  # Resolve optional test config.
        _, cache_dict = stacking.read_validated_cache_file(path, config=runtime_config)
        return cache_dict  # Return recovered cache entries.

    def temporary_artifacts(self) -> list:
        """
        List incomplete cache transaction files in the isolated directory.

        :return: Paths matching the production transaction suffix.
        """

        directory = Path(self.temporary_directory.name)  # Resolve the isolated cache directory.
        return list(directory.glob(".*.tmp"))  # Return every unconsumed transaction file.

    def test_first_write_creates_valid_primary_and_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Persist the first completed result.
        self.assertTrue(Path(self.cache_path).is_file())  # Verify primary creation.
        self.assertTrue(Path(self.backup_path).is_file())  # Verify first-write backup creation.
        primary_cache = self.read_cache(self.cache_path)  # Deserialize the primary cache.
        backup_cache = self.read_cache(self.backup_path)  # Deserialize the backup cache.
        self.assertEqual(len(primary_cache), 1)  # Verify primary deserialization.
        self.assertEqual(len(backup_cache), 1)  # Verify backup deserialization.
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify first-write logical synchronization.
        self.assertEqual(self.temporary_artifacts(), [])  # Verify successful transaction cleanup.

    def test_subsequent_write_keeps_primary_and_backup_synchronized(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create the initial primary and backup.
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(1), config={}
        )  # Persist a second distinct result.
        primary_cache = self.read_cache(self.cache_path)  # Deserialize the authoritative primary.
        backup_cache = self.read_cache(self.backup_path)  # Deserialize the synchronized backup.
        self.assertEqual(len(primary_cache), 2)  # Verify the authoritative primary includes both results.
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify the backup mirrors the committed primary.
        self.assertEqual({entry["model_name"] for entry in backup_cache.values()}, {"Model 0", "Model 1"})

    def test_primary_updates_incrementally_after_each_completed_result(self) -> None:
        expected_names = set()  # Track identities expected after each atomic persistence call.
        for index in range(4):  # Persist several completed results sequentially.
            stacking.persist_cache_result_entry("dataset.csv", make_cache_result(index), {}, config={})
            expected_names.add(f"Model {index}")  # Record the newly committed identity.
            primary_cache = self.read_cache(self.cache_path)
            backup_cache = self.read_cache(self.backup_path)  # Read the backup immediately after this completed result.
            self.assertEqual({entry["model_name"] for entry in primary_cache.values()}, expected_names)
            self.assertEqual(set(primary_cache), set(backup_cache))  # Verify backup synchronization after each result.

    def test_missing_cache_reference_fails_explicitly(self) -> None:
        with self.assertRaisesRegex(ValueError, "Cache reference file is required"):
            stacking.persist_cache_result_entry(None, make_cache_result(0), {}, config={})
        self.assertFalse(Path(self.cache_path).exists())  # Verify no cache file was created.

    def test_corrupt_primary_falls_back_to_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create recoverable primary and backup files.
        Path(self.cache_path).write_text(
            "corrupt-cache", encoding="utf-8"
        )  # Replace the primary with invalid CSV content.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Execute production backup recovery.
        self.assertEqual(len(recovered), 1)  # Verify one known-good entry was recovered.
        self.assertIn(
            "Model 0", {entry["model_name"] for entry in recovered.values()}
        )  # Verify recovered identity preservation.
        self.assertEqual(set(self.read_cache(self.cache_path)), set(self.read_cache(self.backup_path)))

    def test_truncated_primary_falls_back_to_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create recoverable primary and backup files.
        primary_bytes = Path(self.cache_path).read_bytes()  # Read the complete primary bytes.
        Path(self.cache_path).write_bytes(
            primary_bytes[: max(1, len(primary_bytes) // 3)]
        )  # Truncate the primary deterministically.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Execute production backup recovery.
        self.assertEqual(len(recovered), 1)  # Verify the valid backup remains recoverable.
        self.assertEqual(set(self.read_cache(self.cache_path)), set(self.read_cache(self.backup_path)))

    def test_startup_recovery_promotes_newer_valid_backup_to_primary(self) -> None:
        primary_df = stacking.prepare_cache_dataframe(pd.DataFrame([make_cache_result(0)]), config={})
        backup_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(1)]),
            config={},
        )
        primary_df.to_csv(self.cache_path, index=False)  # Publish the older primary fixture.
        backup_df.to_csv(self.backup_path, index=False)  # Publish the newer backup fixture.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Run the real startup cache loading path.
        primary_cache = self.read_cache(self.cache_path)  # Read the repaired primary.
        backup_cache = self.read_cache(self.backup_path)  # Read the synchronized backup.
        self.assertEqual({entry["model_name"] for entry in recovered.values()}, {"Model 0", "Model 1"})
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify recovery synchronized cache artifacts.
        self.assertEqual({entry["model_name"] for entry in primary_cache.values()}, {"Model 0", "Model 1"})
        recovered_again = stacking.load_cache_results("dataset.csv", config={})
        self.assertEqual(set(recovered), set(recovered_again))

    def test_startup_recovery_keeps_more_complete_primary(self) -> None:
        primary_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(1)]),
            config={},
        )
        backup_df = stacking.prepare_cache_dataframe(pd.DataFrame([make_cache_result(0)]), config={})
        primary_df.to_csv(self.cache_path, index=False)  # Publish the newer primary fixture.
        backup_df.to_csv(self.backup_path, index=False)  # Publish the older backup fixture.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Run the real startup cache loading path.
        primary_cache = self.read_cache(self.cache_path)  # Read the primary after loading.
        backup_cache = self.read_cache(self.backup_path)  # Read the backup after loading.
        self.assertEqual({entry["model_name"] for entry in recovered.values()}, {"Model 0", "Model 1"})
        self.assertEqual({entry["model_name"] for entry in primary_cache.values()}, {"Model 0", "Model 1"})
        self.assertEqual({entry["model_name"] for entry in backup_cache.values()}, {"Model 0"})

    def test_startup_recovery_leaves_equivalent_files_stable(self) -> None:
        cache_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(1)]),
            config={},
        )
        cache_df.to_csv(self.cache_path, index=False)  # Publish primary fixture.
        cache_df.to_csv(self.backup_path, index=False)  # Publish equivalent backup fixture.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Run the real startup cache loading path.
        self.assertEqual({entry["model_name"] for entry in recovered.values()}, {"Model 0", "Model 1"})
        self.assertEqual(set(self.read_cache(self.cache_path)), set(self.read_cache(self.backup_path)))

    def test_startup_recovery_ignores_invalid_backup(self) -> None:
        primary_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(1)]),
            config={},
        )
        primary_df.to_csv(self.cache_path, index=False)  # Publish the valid primary fixture.
        Path(self.backup_path).write_text("invalid-backup", encoding="utf-8")  # Publish an invalid backup fixture.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Run the real startup cache loading path.
        primary_cache = self.read_cache(self.cache_path)  # Read the authoritative primary after loading.
        self.assertEqual({entry["model_name"] for entry in recovered.values()}, {"Model 0", "Model 1"})
        self.assertEqual({entry["model_name"] for entry in primary_cache.values()}, {"Model 0", "Model 1"})

    def test_startup_recovery_merges_divergent_valid_content(self) -> None:
        primary_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(2)]),
            config={},
        )
        backup_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(1)]),
            config={},
        )
        primary_df.to_csv(self.cache_path, index=False)  # Publish divergent primary fixture.
        backup_df.to_csv(self.backup_path, index=False)  # Publish divergent backup fixture.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Run the real startup cache loading path.
        primary_cache = self.read_cache(self.cache_path)  # Read the merged primary.
        backup_cache = self.read_cache(self.backup_path)  # Read the merged backup.
        self.assertEqual({entry["model_name"] for entry in recovered.values()}, {"Model 0", "Model 1", "Model 2"})
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify divergent recovery synchronized artifacts.

    def test_both_invalid_files_follow_cache_miss_behavior(self) -> None:
        Path(self.cache_path).write_text(
            "invalid-primary", encoding="utf-8"
        )  # Create an invalid primary cache artifact.
        Path(self.backup_path).write_text(
            "invalid-backup", encoding="utf-8"
        )  # Create an invalid backup cache artifact.
        with mock.patch(
            "builtins.print"
        ) as print_mock:  # Capture recovery diagnostics without relying on terminal text output.
            recovered = stacking.load_cache_results(
                "dataset.csv", config={}
            )  # Attempt production recovery from both invalid sources.
        self.assertEqual(recovered, {})  # Verify established cache-miss behavior.
        printed_text = " ".join(
            str(call) for call in print_mock.call_args_list
        )  # Flatten diagnostics for one factual assertion.
        self.assertIn(
            "No valid cache data could be recovered", printed_text
        )  # Verify recovery is not claimed silently.

    def test_unreadable_primary_does_not_overwrite_valid_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create recoverable primary and backup files.
        original_reader = stacking.read_validated_cache_file  # Preserve the real validator for non-primary paths.

        def deny_primary(path: str, config: Any = None, **kwargs: Any) -> Any:
            if path == self.cache_path:  # Inject deterministic primary unreadability.
                raise PermissionError("Injected primary read failure")  # Simulate an unreadable primary cache.
            return original_reader(path, config=config, **kwargs)  # Preserve backup and temporary validation behavior.

        with mock.patch.object(
            stacking, "read_validated_cache_file", side_effect=deny_primary
        ):  # Activate primary read failure during one update.
            stacking.save_cache_result_entry(
                "dataset.csv", make_cache_result(1), config={}
            )  # Merge the new result from the valid backup.
        primary_cache = self.read_cache(self.cache_path)  # Read the recovered primary.
        backup_cache = self.read_cache(self.backup_path)  # Read the synchronized backup.
        self.assertEqual(len(primary_cache), 2)  # Verify recovered entries were preserved in the new primary.
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify backup synchronization after primary recovery.

    def test_failed_temporary_write_preserves_primary_and_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create the known-good baseline files.
        primary_before = Path(self.cache_path).read_bytes()  # Snapshot the primary before injected failure.
        backup_before = Path(self.backup_path).read_bytes()  # Snapshot the backup before injected failure.
        with mock.patch.object(
            pd.DataFrame, "to_csv", side_effect=OSError("Injected serialization failure")
        ):  # Fail the first temporary serialization deterministically.
            with self.assertRaises(OSError):  # Require the original serialization error to surface.
                stacking.save_cache_result_entry(
                    "dataset.csv", make_cache_result(1), config={}
                )  # Attempt the failed transaction.
        self.assertEqual(Path(self.cache_path).read_bytes(), primary_before)  # Verify primary preservation.
        self.assertEqual(Path(self.backup_path).read_bytes(), backup_before)  # Verify backup preservation.
        self.assertEqual(self.temporary_artifacts(), [])  # Verify failed transaction cleanup.

    def test_failed_validation_preserves_primary_and_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create the known-good baseline files.
        primary_before = Path(self.cache_path).read_bytes()  # Snapshot the primary before injected failure.
        backup_before = Path(self.backup_path).read_bytes()  # Snapshot the backup before injected failure.
        original_reader = stacking.read_validated_cache_file  # Preserve validation for existing final paths.

        def reject_temporary(path: str, config: Any = None, **kwargs: Any) -> Any:
            if str(path).endswith(".tmp"):  # Inject failure only after temporary serialization.
                raise ValueError("Injected temporary validation failure")  # Reject the staged cache deterministically.
            return original_reader(path, config=config, **kwargs)  # Preserve existing primary and backup validation.

        with mock.patch.object(
            stacking, "read_validated_cache_file", side_effect=reject_temporary
        ):  # Activate temporary validation failure.
            with self.assertRaises(ValueError):  # Require the original validation error to surface.
                stacking.save_cache_result_entry(
                    "dataset.csv", make_cache_result(1), config={}
                )  # Attempt the failed transaction.
        self.assertEqual(Path(self.cache_path).read_bytes(), primary_before)  # Verify primary preservation.
        self.assertEqual(Path(self.backup_path).read_bytes(), backup_before)  # Verify backup preservation.
        self.assertEqual(self.temporary_artifacts(), [])  # Verify rejected temporary cleanup.

    def test_failed_primary_replacement_does_not_advance_backup(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create the known-good baseline files.
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(1), config={}
        )  # Make the primary newer than its known-good backup.
        primary_before = Path(self.cache_path).read_bytes()  # Snapshot the primary before injected failure.
        backup_before = Path(self.backup_path).read_bytes()  # Snapshot the backup before injected failure.
        original_replace = stacking.replace_cache_file_atomically

        def fail_primary_replace(source: str, destination: str) -> None:
            if destination == self.cache_path:  # Inject failure only when publishing the new primary.
                raise OSError("Injected primary replacement failure")  # Simulate an atomic primary replacement failure.
            original_replace(source, destination)  # Preserve non-primary publication behavior.

        with mock.patch.object(
            stacking, "replace_cache_file_atomically", side_effect=fail_primary_replace
        ):  # Activate primary replacement failure.
            with self.assertRaises(OSError):  # Require the original replacement error to surface.
                stacking.save_cache_result_entry(
                    "dataset.csv", make_cache_result(2), config={}
                )  # Attempt the failed transaction.
        self.assertEqual(Path(self.cache_path).read_bytes(), primary_before)  # Verify primary preservation.
        self.assertEqual(Path(self.backup_path).read_bytes(), backup_before)
        self.assertEqual(self.temporary_artifacts(), [])  # Verify replacement failure cleanup.

    def test_failed_backup_replacement_preserves_recoverable_files(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create the known-good baseline files.
        backup_before = Path(self.backup_path).read_bytes()  # Snapshot the backup before injected failure.
        original_replace = (
            stacking.replace_cache_file_atomically
        )  # Preserve real atomic replacement for non-backup destinations.

        def fail_backup_replace(source: str, destination: str) -> None:
            if destination == self.backup_path:  # Inject failure only when rotating the known-good backup.
                raise OSError("Injected backup replacement failure")  # Simulate an atomic backup replacement failure.
            original_replace(source, destination)  # Preserve other atomic replacement behavior.

        with mock.patch.object(
            stacking, "replace_cache_file_atomically", side_effect=fail_backup_replace
        ):  # Activate backup replacement failure.
            with self.assertRaises(OSError):  # Require the original replacement error to surface.
                stacking.save_cache_result_entry(
                    "dataset.csv", make_cache_result(1), config={}
                )  # Attempt the failed transaction.
        self.assertEqual(
            {entry["model_name"] for entry in self.read_cache(self.cache_path).values()},
            {"Model 0", "Model 1"},
        )
        self.assertEqual(Path(self.backup_path).read_bytes(), backup_before)  # Verify known-good backup preservation.
        self.assertEqual(self.temporary_artifacts(), [])  # Verify backup replacement failure cleanup.

    def test_existing_legacy_cache_remains_compatible(self) -> None:
        legacy_result = make_cache_result(0)  # Build one complete row before removing newer context fields.
        legacy_result.pop("feature_selection_enabled")  # Remove a field supplied by schema migration.
        legacy_result.pop("hyperparameters_enabled")  # Remove a field supplied by hyperparameter-mode migration.
        legacy_result.pop("data_augmentation_enabled")  # Remove a field supplied by augmentation migration.
        pd.DataFrame([legacy_result]).to_csv(self.cache_path, index=False)  # Write the legacy-compatible CSV directly.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Load through production schema migration.
        self.assertEqual(len(recovered), 1)  # Verify legacy cache compatibility.
        self.assertIn(
            "Model 0", {entry["model_name"] for entry in recovered.values()}
        )  # Verify legacy identity preservation.

    def test_recovered_entries_are_not_lost_during_next_write(self) -> None:
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(0), config={}
        )  # Create recoverable primary and backup files.
        Path(self.cache_path).write_text(
            "invalid-primary", encoding="utf-8"
        )  # Corrupt only the primary before the next write.
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(1), config={}
        )  # Merge from backup and publish a new primary.
        primary_cache = self.read_cache(self.cache_path)  # Deserialize the recovered authoritative primary.
        backup_cache = self.read_cache(self.backup_path)  # Deserialize the synchronized backup.
        self.assertEqual(len(primary_cache), 2)  # Verify both recovered and new entries are present.
        self.assertEqual(
            {entry["model_name"] for entry in primary_cache.values()}, {"Model 0", "Model 1"}
        )  # Verify no logical update was lost.
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify backup synchronized after recovery write.

    def test_backup_only_valid_rows_are_recovered_with_valid_primary(self) -> None:
        primary_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0)]), config={}
        )  # Build valid primary rows.
        backup_df = stacking.prepare_cache_dataframe(
            pd.DataFrame([make_cache_result(0), make_cache_result(1)]), config={}
        )  # Build valid backup rows with one extra identity.
        primary_df.to_csv(self.cache_path, index=False)  # Publish the valid but older primary fixture.
        backup_df.to_csv(self.backup_path, index=False)  # Publish the valid newer backup fixture.
        recovered = stacking.load_cache_results(
            "dataset.csv", config={}
        )  # Load through production primary and backup recovery.
        self.assertEqual(
            {entry["model_name"] for entry in recovered.values()}, {"Model 0", "Model 1"}
        )  # Verify backup-only identity recovery.
        stacking.save_cache_result_entry(
            "dataset.csv", make_cache_result(2), config={}
        )  # Merge a new result after recovery.
        primary_cache = self.read_cache(self.cache_path)  # Read the final authoritative primary.
        backup_cache = self.read_cache(self.backup_path)  # Read the final synchronized backup.
        self.assertEqual(
            {entry["model_name"] for entry in primary_cache.values()}, {"Model 0", "Model 1", "Model 2"}
        )  # Verify writer union preservation.
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify backup mirrors the recovered primary.

    def test_stale_in_memory_cache_does_not_skip_disk_persistence(self) -> None:
        stale_entry = make_cache_result(0)  # Build one completed result entry.
        stale_key = stacking.build_cache_identity_from_row(stale_entry)  # Build the production resume identity.
        stale_cache = {stale_key: stale_entry}  # Simulate worker memory that believes the row already exists.
        stacking.persist_cache_result_entry(
            "dataset.csv", stale_entry, stale_cache, config={}
        )  # Persist through the public atomic result path.
        recovered = stacking.load_cache_results("dataset.csv", config={})  # Reload from disk through production resume.
        self.assertIn(stale_key, recovered)  # Verify stale memory did not suppress persistence.

    def test_duplicate_completed_result_does_not_create_duplicate_rows(self) -> None:
        result_entry = make_cache_result(0)  # Build one completed result entry.
        stacking.persist_cache_result_entry("dataset.csv", result_entry, {}, config={})  # Persist the result once.
        stacking.persist_cache_result_entry("dataset.csv", dict(result_entry), {}, config={})
        primary_cache = self.read_cache(self.cache_path)  # Read the primary after duplicate persistence.
        backup_cache = self.read_cache(self.backup_path)  # Read the backup after duplicate persistence.
        self.assertEqual(len(primary_cache), 1)  # Verify duplicate identity collapsed to one row.
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify synchronized deduplicated cache artifacts.

    def test_run_specific_cache_files_remain_isolated(self) -> None:
        run_paths = {
            run_index: str(
                Path(self.temporary_directory.name) / f"Cache_dataset-Stacking_Classifiers_Results_Run_{run_index}.csv"
            )
            for run_index in (1, 2)
        }

        def run_cache_path(csv_path: str, config: Any = None, experiment_run: Any = None, legacy: bool = False) -> str:
            run_index = int(experiment_run or stacking.get_current_experiment_run(config))
            return run_paths[run_index]  # Return the destination for the requested run.

        with mock.patch.object(stacking, "get_cache_file_path", side_effect=run_cache_path):
            run_one = {"stacking": {"experiment_run": 1}}  # Build run 1 configuration.
            run_two = {"stacking": {"experiment_run": 2}}  # Build run 2 configuration.
            run_one_result = make_cache_result(0)  # Build run 1 result data.
            run_two_result = make_cache_result(1)  # Build run 2 result data.
            run_one_result["experiment_run"] = 1  # Match the run 1 destination.
            run_two_result["experiment_run"] = 2  # Match the run 2 destination.
            stacking.persist_cache_result_entry("dataset.csv", run_one_result, {}, config=run_one)
            stacking.persist_cache_result_entry("dataset.csv", run_two_result, {}, config=run_two)
            run_one_cache = self.read_cache(run_paths[1], config=run_one)  # Read run 1 primary.
            run_two_cache = self.read_cache(run_paths[2], config=run_two)  # Read run 2 primary.
            self.assertEqual({entry["model_name"] for entry in run_one_cache.values()}, {"Model 0"})
            self.assertEqual({entry["model_name"] for entry in run_two_cache.values()}, {"Model 1"})
            self.assertEqual(
                set(run_one_cache),
                set(self.read_cache(stacking.get_cache_backup_path(run_paths[1]), config=run_one)),
            )
            self.assertEqual(
                set(run_two_cache),
                set(self.read_cache(stacking.get_cache_backup_path(run_paths[2]), config=run_two)),
            )

    def test_artifact_recovery_target_persists_to_primary_and_backup(self) -> None:
        config = {
            "stacking": {"methods": {"feature_selection": False, "stacking": False}},
            "evaluation": {"random_state": 42},
            "explainability": {"enabled": False},
        }
        dataframe = pd.DataFrame(
            {
                "feature_a": [0.0, 1.0, 2.0, 3.0],
                "feature_b": [1.0, 2.0, 3.0, 4.0],
                "attack_type": ["benign", "attack", "benign", "attack"],
            }
        )
        progress_bar = mock.Mock()  # Provide the minimal progress API used by evaluate_on_dataset.
        splits = (
            np.zeros((2, 2)),
            np.ones((2, 2)),
            np.array([0, 1]),
            np.array([0, 1]),
            mock.Mock(),
            mock.Mock(classes_=np.array(["attack", "benign"])),
            None,
            None,
        )

        def feature_sets(*args: Any, **kwargs: Any) -> Any:
            yield ("Feature Set 0", np.zeros((2, 2)), np.ones((2, 2)), ["feature_a", "feature_b"], None)

        def persist_recovered_classifier(*args: Any, **kwargs: Any) -> Any:
            result_entry = make_cache_result(0)  # Build the recovered completed result.
            stacking.persist_cache_result_entry(
                kwargs["cache_ref_file"],
                result_entry,
                kwargs["cache_dict"],
                config=kwargs["config"],
            )
            return ({("Feature Set 0", "Model 0"): result_entry}, 2)

        with mock.patch.object(stacking, "sanitize_and_verify_feature_selections", return_value=(None, None, None)):
            with mock.patch.object(stacking, "prepare_evaluation_data_splits", return_value=splits):
                with mock.patch.object(stacking, "iterate_feature_sets_sequentially", side_effect=feature_sets):
                    with mock.patch.object(stacking, "tqdm", return_value=progress_bar):
                        with mock.patch.object(
                            stacking,
                            "run_individual_classifiers_for_feature_set",
                            side_effect=persist_recovered_classifier,
                        ):
                            stacking.evaluate_on_dataset(
                                "combined_files_combined",
                                dataframe,
                                ["feature_a", "feature_b"],
                                None,
                                None,
                                None,
                                {"Model 0": object()},
                                data_source_label="Original",
                                hyperparams_map={},
                                experiment_id="artifact-recovery",
                                experiment_mode="original_only",
                                augmentation_ratio=None,
                                execution_mode_str="combined_files",
                                attack_types_combined=["DDoS"],
                                config=config,
                                cache_ref_file="dataset.csv",
                                hyperparameters_enabled=False,
                                artifact_recovery_target=("Feature Set 0", "Model 0"),
                            )
        primary_cache = self.read_cache(self.cache_path)  # Read the authoritative primary after artifact recovery.
        backup_cache = self.read_cache(self.backup_path)  # Read the synchronized backup after artifact recovery.
        self.assertEqual({entry["model_name"] for entry in primary_cache.values()}, {"Model 0"})
        self.assertEqual(set(primary_cache), set(backup_cache))  # Verify recovered result reached backup too.

    @unittest.skipUnless(
        os.name == "posix" and "spawn" in mp.get_all_start_methods(), "POSIX multiprocessing and fcntl are required"
    )  # Limit independent-process coverage to the supported production platform.
    def test_independent_process_updates_preserve_all_entries(self) -> None:
        process_context = mp.get_context("spawn")  # Use independent processes sharing only the filesystem cache state.
        start_event = process_context.Event()  # Coordinate simultaneous writer starts deterministically.
        processes = [
            process_context.Process(target=run_process_cache_writer, args=(self.cache_path, index, start_event))
            for index in range(6)
        ]  # Create distinct cache writers.
        for process in processes:  # Start every writer before releasing the synchronization event.
            process.start()  # Launch one independent cache writer.
        start_event.set()  # Release every writer into the locked read-modify-write path.
        for process in processes:  # Await deterministic completion of every writer.
            process.join(120.0)  # Bound child completion time.
            self.assertEqual(process.exitcode, 0)  # Require every independent writer to succeed.
        primary_cache = self.read_cache(self.cache_path)  # Validate and deserialize the final primary.
        backup_cache = self.read_cache(self.backup_path)  # Validate and deserialize the final backup.
        self.assertEqual(len(primary_cache), 6)  # Verify no unrelated concurrent update was lost.
        self.assertEqual(len(backup_cache), 6)  # Verify the backup mirrors the final committed primary snapshot.
        self.assertEqual(set(primary_cache), set(backup_cache))
        self.assertEqual(
            {entry["model_name"] for entry in primary_cache.values()}, {f"Model {index}" for index in range(6)}
        )  # Verify every concurrent identity survived.
        self.assertEqual(self.temporary_artifacts(), [])  # Verify concurrent transaction cleanup.

    def hpo_snapshot(self):
        return {
            path: (path.read_bytes(), path.stat().st_mtime_ns)
            for path in (Path(self.cache_path), Path(self.backup_path))
        }

    def test_legacy_load_does_not_upgrade_for_runtime_context(self):
        result = make_cache_result(0)
        frame = stacking.prepare_cache_dataframe(pd.DataFrame(stacking.flatten_and_serialize_results([result])), {})
        self.assertEqual(len(frame.columns), 41)
        for path in (self.cache_path, self.backup_path):
            frame.to_csv(path, index=False)
        config = {'stacking': {'hpo_sources_by_feature': {'Full Features': {'KNN': {'source': 'dataset'}}}}}
        self.assertTrue(stacking.cache_file_schema_is_current(self.cache_path, config))
        before = self.hpo_snapshot()
        for _ in range(2):
            self.assertEqual(len(stacking.load_cache_results('dataset.csv', config)), 1)
            self.assertEqual(before, self.hpo_snapshot())

    def test_new_provenance_result_and_later_cold_write_preserve_sources(self):
        first = make_cache_result(0)
        frame = stacking.prepare_cache_dataframe(pd.DataFrame(stacking.flatten_and_serialize_results([first])), {})
        for path in (self.cache_path, self.backup_path):
            frame.to_csv(path, index=False)
        sources = ' {"Model 1": {"source": "dataset", "path": "historical-hpo.csv"}} '
        second = make_cache_result(1)
        second['hpo_parameter_sources'] = sources
        warm = {'stacking': {'hpo_sources_by_feature': {'Feature Set 1': {'Model 1': {'source': 'dataset'}}}}}
        stacking.save_cache_result_entry('dataset.csv', second, warm)
        self.assertTrue(stacking.cache_file_schema_is_current(self.cache_path, {}))
        self.assertEqual(len(pd.read_csv(self.cache_path).columns), 42)
        stacking.save_cache_result_entry('dataset.csv', make_cache_result(2), {})
        for _ in range(2):
            before = self.hpo_snapshot()
            restored = stacking.load_cache_results('dataset.csv', {})
            self.assertEqual(len(restored), 3)
            self.assertEqual(
                {entry['model_name']: entry.get('hpo_parameter_sources') for entry in restored.values()},
                {'Model 0': '', 'Model 1': sources, 'Model 2': ''},
            )
            self.assertEqual(before, self.hpo_snapshot())
        self.assertEqual(Path(self.cache_path).read_bytes(), Path(self.backup_path).read_bytes())

    def test_invalid_primary_schema_cannot_be_overwritten_by_valid_backup(self):
        result = make_cache_result(0)
        valid = stacking.prepare_cache_dataframe(pd.DataFrame(stacking.flatten_and_serialize_results([result])), {})
        for column, value, message in (
            ('unrecognized_metadata', 'foreign value', 'Unsupported cache columns'),
            ('hpo_parameter_sources', '{broken', 'Malformed hpo_parameter_sources'),
            (' hpo_parameter_sources ', 'NA', 'Malformed hpo_parameter_sources'),
        ):
            with self.subTest(column=column):
                invalid = valid.assign(**{column: value})
                invalid.to_csv(self.cache_path, index=False)
                valid.to_csv(self.backup_path, index=False)
                before = self.hpo_snapshot()
                with self.assertRaisesRegex(UnsupportedCacheSchemaError, message):
                    stacking.load_cache_results('dataset.csv', {})
                self.assertEqual(before, self.hpo_snapshot())
                with self.assertRaisesRegex(UnsupportedCacheSchemaError, message):
                    stacking.save_cache_result_entry('dataset.csv', make_cache_result(1), {})
                self.assertEqual(before, self.hpo_snapshot())


class ResumeLifecycleTests(unittest.TestCase):
    """Exercise real result storage and classifiers without model exports or external messages."""

    def setUp(self) -> None:
        from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
        from utils.stacking.synthetic_provenance import version_augmented_results

        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        original = self.root / "original.csv"
        synthetic = self.root / "synthetic.csv"
        original.write_text("x,label\n1,a\n")
        synthetic.write_text("x,label\n2,b\n")
        self.dataset = str(self.root) + "/"
        self.configs = [
            version_augmented_results(
                stacking.build_experiment_run_config(
                    {
                        "stacking": {"model_recovery": False, "trust_legacy_cache": False},
                        "telegram": {"enabled": False},
                    },
                    run,
                ),
                [original],
                [synthetic],
                feature_selection=[],
                hyperparameters=[{}],
            )
            for run in range(1, 6)
        ]
        self.config = self.configs[0]
        self.models = {"Nearest Centroid": NearestCentroid(), "KNN": KNeighborsClassifier(n_jobs=1)}
        self.features = ["a", "b"]
        self.attacks = ["A", "B"]
        self.messages = self.enterContext(mock.patch.object(stacking, "send_telegram_message"))
        for name in (
            "send_exception_via_telegram",
            "notify_new_best_result_if_applicable",
            "persist_per_run_confusion_matrix_artifacts_safely",
            "build_stacking_model_artifact_context",
            "write_memory_phase_event",
            "schedule_cached_classifier_explainability",
            "should_export_completed_classifier",
        ):
            self.enterContext(mock.patch.object(stacking, name, return_value=False))

    def tasks(self, run: int) -> list:
        return stacking.build_feature_process_plan(
            [("Full Features", False, 0.25, name) for name in self.models],
            {"Full Features": {"feature_count": 2, "feature_names": self.features}},
            10,
            self.dataset,
            "combined_files",
            run,
        )

    def evaluate(self, config: dict, names: list) -> dict:
        x = np.arange(20, dtype=float).reshape(10, 2)
        y = np.repeat([0, 1], 5)
        test = x[[0, 9]]
        return stacking.run_individual_classifiers_for_feature_set(
            "Full Features",
            {name: self.models[name] for name in names},
            x,
            y,
            test,
            y[[0, 9]],
            test,
            2,
            self.dataset,
            "combined_files",
            self.attacks,
            f"TrainingAugmented@{int(getattr(self, 'ratio', 0.25) * 100)}%_CombinedFiles",
            "fixture",
            "original_training_augmented_training",
            getattr(self, "ratio", 0.25),
            {},
            None,
            mock.Mock(classes_=np.array(self.attacks)),
            None,
            self.features,
            "label",
            [],
            self.features,
            len(names),
            1,
            mock.Mock(),
            config=config,
            cache_dict=stacking.load_cache_results(self.dataset, config),
            cache_ref_file=self.dataset,
        )[0]

    def test_restart_after_commit_before_notification(self) -> None:
        def interrupt(bot, message):
            if "[COMPUTED]" in str(message):
                for suffix in ("", ".bak"):
                    path = stacking.get_cache_file_path(self.dataset, self.config) + suffix
                    self.assertEqual(len(stacking.read_validated_cache_file(path, self.config)[1]), 1)
                raise InterruptedError("after commit")

        self.messages.side_effect = interrupt
        with self.assertRaisesRegex(InterruptedError, "after commit"):
            self.evaluate(self.config, list(self.models))
        self.messages.side_effect = None
        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
            self.assertEqual(len(self.evaluate(self.config, ["Nearest Centroid"])), 1)
        self.assertIn("[CACHE]", str(self.messages.call_args))

    def test_five_run_partition_and_immediate_visibility(self) -> None:
        executed = []
        for run in range(1, 6):
            config = self.configs[run - 1]
            path = stacking.get_cache_file_path(self.dataset, config)
            self.assertIn("/Stacking/Cache_Results/", path)
            self.assertNotIn("/Synthetic-v1-", path)
            self.assertTrue(path.endswith(f"_Run_{run}.csv"))
            seeded = list(self.models)[: run % 3]
            if seeded:
                self.evaluate(config, seeded)
            tasks = self.tasks(run)
            cache = stacking.load_cache_results(self.dataset, config)
            cached, pending = stacking.partition_feature_process_tasks(
                tasks,
                cache,
                {
                    "config": config,
                    "attack_types_combined": self.attacks,
                    "execution_mode": "combined_files",
                    "feature_mode_names": ["Full Features"],
                },
                {False: self.models},
            )
            self.assertEqual([row["model_name"] for row in cached.values()], seeded)
            for task in pending["Full Features"]:
                executed.append((run, task["classifier_name"]))
                self.evaluate(config, [task["classifier_name"]])
                cache = stacking.load_cache_results(self.dataset, config)
                self.assertIsNotNone(stacking.feature_process_cache_result(task, cache, self.attacks))
            self.assertEqual(len(cache), 2)
            for field, value in (
                ("experiment_run", run + 1),
                ("dataset", "other/"),
                ("expected_feature_names", ["b", "a"]),
                ("feature_set", "GA Features"),
                ("augmentation_ratio", 0.5),
                ("classifier_name", "other"),
                ("hyperparameters_enabled", True),
                ("execution_mode", "separate_files"),
            ):
                self.assertIsNone(
                    stacking.feature_process_cache_result({**tasks[0], field: value}, cache, self.attacks)
                )
        self.assertEqual(executed, [(1, "KNN"), (3, "Nearest Centroid"), (3, "KNN"), (4, "KNN")])

    def test_failed_write_never_announces_success(self) -> None:
        with mock.patch.object(stacking, "replace_cache_file_atomically", side_effect=PermissionError("read only")):
            with self.assertRaises(PermissionError):
                self.evaluate(self.config, ["KNN"])
        self.assertNotIn("[COMPUTED]", str(self.messages.call_args_list))
        self.assertFalse(stacking.load_cache_results(self.dataset, self.config))

    def test_parameter_variants_survive_and_select_the_matching_row(self) -> None:
        self.evaluate(self.config, ["KNN"])
        self.models["KNN"].set_params(n_neighbors=3)
        self.evaluate(self.config, ["KNN"])
        restored = stacking.load_cache_results(self.dataset, self.config)
        self.assertEqual(len(restored), 2)
        self.models["KNN"].set_params(n_neighbors=5)
        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
            row = self.evaluate(self.config, ["KNN"])[("Full Features", "KNN")]
        self.assertEqual(row["hyperparameters"]["n_neighbors"], 5)

    def test_legacy_backup_in_versioned_directory_is_run_one_only(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        legacy = stacking.get_cache_file_path(self.dataset, self.config, legacy=True)
        path.unlink()
        Path(str(path) + ".bak").rename(legacy + ".bak")
        self.assertFalse(
            stacking.load_cache_results(self.dataset, stacking.build_experiment_run_config(self.config, 2))
        )
        self.assertEqual(len(stacking.load_cache_results(self.dataset, self.config)), 1)
        self.assertTrue(path.is_file())

    def test_sync_and_lock_failures_propagate(self) -> None:
        with mock.patch.object(stacking.os, "fsync", side_effect=OSError("sync failed")):
            with self.assertRaisesRegex(OSError, "sync failed"):
                stacking.sync_cache_parent_directory(self.dataset)
        with mock.patch.object(stacking.fcntl, "flock", side_effect=TimeoutError("lock timeout")):
            with self.assertRaisesRegex(TimeoutError, "lock timeout"):
                self.evaluate(self.config, ["KNN"])
        self.messages.assert_not_called()

    def test_changed_population_cannot_resume_or_publish(self) -> None:
        self.evaluate(self.config, ["KNN"])
        (self.root / "synthetic.csv").write_text("x,label\n9,b\n")
        with self.assertRaisesRegex(RuntimeError, "Synthetic population changed"):
            stacking.load_cache_results(self.dataset, self.config)
        with self.assertRaisesRegex(RuntimeError, "Synthetic population changed"):
            stacking.save_cache_result_entry(self.dataset, make_cache_result(1), self.config)

    def test_group_refreshes_after_peer_commit(self) -> None:
        original = stacking.evaluate_individual_classifier
        fitted = []

        def observe(*args, **kwargs):
            fitted.append(args[1])
            result = original(*args, **kwargs)
            if len(fitted) == 1:
                self.evaluate(self.config, ["KNN"])
            return result

        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=observe):
            self.assertEqual(len(self.evaluate(self.config, list(self.models))), 2)
        self.assertEqual(fitted, ["Nearest Centroid", "KNN"])

    def historical_snapshot(self):
        """Move a real published snapshot and its execution receipt to the historical root."""
        self.evaluate(self.config, ["KNN"])
        current = Path(stacking.get_cache_file_path(self.dataset, self.config))
        historical = Path(stacking.get_stacking_output_dir(self.dataset, self.config)) / "Cache_Results" / current.name
        historical.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("", ".bak"):
            Path(str(current) + suffix).rename(str(historical) + suffix)
        return current, historical

    def test_proven_historical_snapshot_recovers_before_fit(self) -> None:
        current, historical = self.historical_snapshot()
        before = historical.read_bytes()
        for _ in range(2):
            with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
                recovered = self.evaluate(self.config, ["KNN"])
            self.assertEqual(len(recovered), 1)
            self.assertTrue(current.exists())
            self.assertEqual(historical.read_bytes(), before)

    def test_historical_recovery_all_runs_and_ratios(self) -> None:
        for run in range(1, 6):
            for ratio in (0.25, 0.5, 0.75, 1.0):
                with self.subTest(run=run, ratio=ratio):
                    self.config = self.configs[run - 1]
                    self.ratio = ratio
                    self.dataset = str(self.root / f"case-{run}-{ratio}") + "/"
                    Path(self.dataset).mkdir()
                    current, historical = self.historical_snapshot()
                    with mock.patch.object(
                        stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")
                    ):
                        self.assertEqual(len(self.evaluate(self.config, ["KNN"])), 1)
                    self.assertTrue(current.exists())
                    self.assertTrue(historical.exists())

    def test_new_publication_does_not_certify_unproven_old_rows(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        for suffix in ("", ".bak"):
            frame = pd.read_csv(str(path) + suffix).drop(columns=["cache_provenance"])
            frame.to_csv(str(path) + suffix, index=False)
        self.evaluate(self.config, ["Nearest Centroid"])
        stored = pd.read_csv(path)
        self.assertTrue(stored.loc[stored.model_name == "KNN", "cache_provenance"].isna().all())
        self.assertTrue(stored.loc[stored.model_name == "Nearest Centroid", "cache_provenance"].notna().all())

    def test_execution_receipt_preserves_tuple_model_parameters(self) -> None:
        from utils.stacking.synthetic_provenance import version_augmented_results

        self.config = version_augmented_results(
            {"stacking": {"model_recovery": False}, "models": {"mlp": {"hidden_layer_sizes": (2, 2)}}},
            [self.root / "original.csv"],
            [self.root / "synthetic.csv"],
            feature_selection=[],
            hyperparameters=[{}],
        )
        current, _ = self.historical_snapshot()
        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
            self.assertEqual(len(self.evaluate(self.config, ["KNN"])), 1)
        self.assertTrue(current.exists())

    def test_historical_receipt_alone_cannot_authorize_augmented_reuse(self) -> None:
        from utils.stacking.historical_cache import publish_receipts, reconcile

        _, historical = self.historical_snapshot()
        for suffix in ("", ".bak"):
            path = Path(str(historical) + suffix)
            frame = pd.read_csv(path).drop(columns=["cache_provenance"])
            frame.to_csv(path, index=False)
        recovered = reconcile(self.dataset, self.config, stacking)
        self.assertEqual(
            {row["status"] for row in recovered.reconciliation}, {"unverified_provenance", "duplicate_equivalent"}
        )
        task = self.tasks(1)[1]
        stacking.cache_identity.bind_task_models(
            [task], {False: self.models}, stacking.serialize_effective_estimator_parameters
        )
        self.assertIsNone(stacking.feature_process_cache_result(task, recovered, self.attacks))
        from utils.stacking.cache_migration import migrate_dataset

        # A valid-looking receipt added after publication cannot prove the old inputs.
        publish_receipts(historical, self.config, 1)
        migrate_dataset(self.dataset, self.config, mode="apply", runtime=stacking)
        migrated = reconcile(self.dataset, self.config, stacking)
        self.assertIsNone(stacking.feature_process_cache_result(task, migrated, self.attacks))
        other_run = stacking.build_experiment_run_config(self.config, 2)
        self.assertFalse(reconcile(self.dataset, other_run, stacking))

    def test_changed_historical_execution_proof_and_sources_are_rejected(self) -> None:
        from utils.stacking.historical_cache import reconcile
        import json

        _, historical = self.historical_snapshot()
        for suffix in ("", ".bak"):
            path = Path(str(historical) + suffix)
            frame = pd.read_csv(path)
            encoded_proof = frame.loc[0, "cache_provenance"]
            assert isinstance(encoded_proof, str)
            proof = json.loads(encoded_proof)
            proof["context"]["synthetic"][0]["sha256"] = "0" * 64
            frame["cache_provenance"] = json.dumps(proof)
            frame.to_csv(path, index=False)
        result = reconcile(self.dataset, self.config, stacking)
        self.assertIn("incompatible_scientific_identity", {entry["status"] for entry in result.reconciliation})
        task = self.tasks(1)[1]
        stacking.cache_identity.bind_task_models(
            [task], {False: self.models}, stacking.serialize_effective_estimator_parameters
        )
        self.assertIsNone(stacking.feature_process_cache_result(task, result, self.attacks))
        (self.root / "original.csv").write_text("x,label\n9,a\n")
        with self.assertRaisesRegex(RuntimeError, "Original population changed"):
            reconcile(self.dataset, self.config, stacking)

    def test_equivalent_per_class_json_formatting_does_not_conflict(self) -> None:
        from utils.stacking.canonical_cache import reconcile
        from utils.stacking.cache_identity import result_variant
        import json

        _, historical = self.historical_snapshot()
        backup = Path(str(historical) + ".bak")
        frame = pd.read_csv(backup)
        scores = json.loads(str(frame.loc[0, "per_class_f1_scores"]))
        for score in scores:
            self.assertEqual(score["f1_score"], 1.0)
            score["f1_score"] = 1
        scores = [{key: score[key] for key in reversed(score)} for score in scores]
        for field in (
            "accuracy",
            "weighted_precision",
            "weighted_recall",
            "weighted_f1_score",
            "macro_f1_score",
            "fpr",
            "fnr",
        ):
            frame[field] = frame[field].astype(int)
        frame.loc[0, "per_class_f1_scores"] = json.dumps(scores, indent=2)
        frame.to_csv(backup, index=False)
        recovered = reconcile(self.dataset, self.config, stacking)
        self.assertEqual(len(recovered), 1)
        self.assertEqual([entry["status"] for entry in recovered.reconciliation], ["verified", "duplicate_equivalent"])
        variants = [result_variant(entry["row"]) for entry in recovered.reconciliation]
        self.assertEqual(variants[0], variants[1])
        scores[0]["f1_score"] = 0.123
        frame.loc[0, "per_class_f1_scores"] = json.dumps(scores, indent=2)
        frame.to_csv(backup, index=False)
        conflicted = reconcile(self.dataset, self.config, stacking)
        self.assertFalse(conflicted)
        self.assertIn("conflicting_duplicate", {entry["status"] for entry in conflicted.reconciliation})

    def test_optional_measurement_enrichment_preserves_known_scores(self) -> None:
        from utils.stacking.canonical_cache import reconcile
        import json

        _, historical = self.historical_snapshot()
        backup = Path(str(historical) + ".bak")
        complete = pd.read_csv(historical)
        for missing_field in ("macro_f1_score", "per_class_f1_scores"):
            incomplete = complete.copy()
            incomplete[missing_field] = None
            for primary_complete in (False, True):
                with self.subTest(missing=missing_field, primary_complete=primary_complete):
                    (complete if primary_complete else incomplete).to_csv(historical, index=False)
                    (incomplete if primary_complete else complete).to_csv(backup, index=False)
                    recovered = reconcile(self.dataset, self.config, stacking)
                    self.assertEqual(len(recovered), 1)
                    row = next(iter(recovered.values()))
                    self.assertEqual(row["macro_f1_score"], float(str(complete.loc[0, "macro_f1_score"])))
                    self.assertEqual(
                        json.loads(row["per_class_f1_scores"]),
                        json.loads(str(complete.loc[0, "per_class_f1_scores"])),
                    )
                    self.assertFalse(recovered.conflicts)
                    complete.to_csv(historical, index=False)
                    changed = complete.copy()
                    if missing_field == "macro_f1_score":
                        changed[missing_field] = 0.123
                    else:
                        scores = json.loads(str(changed.loc[0, missing_field]))
                        scores[0]["f1_score"] = 0.123
                        changed.loc[0, missing_field] = json.dumps(scores)
                    changed.to_csv(backup, index=False)
                    conflicted = reconcile(self.dataset, self.config, stacking)
                    self.assertFalse(conflicted)
                    self.assertIn("conflicting_duplicate", {entry["status"] for entry in conflicted.reconciliation})

    def test_cv_evidence_enrichment_preserves_explicit_contract(self) -> None:
        from utils.stacking.canonical_cache import reconcile

        _, historical = self.historical_snapshot()
        backup = Path(str(historical) + ".bak")
        complete = pd.read_csv(historical)
        complete["cv_method"] = "StratifiedKFold(n_splits=10)"
        for old_method in (None, "StratifiedKFold", " StratifiedKFold( n_splits = 10 ) "):
            for primary_complete in (False, True):
                with self.subTest(old=old_method, primary_complete=primary_complete):
                    incomplete = complete.copy()
                    incomplete["cv_method"] = old_method
                    (complete if primary_complete else incomplete).to_csv(historical, index=False)
                    (incomplete if primary_complete else complete).to_csv(backup, index=False)
                    recovered = reconcile(self.dataset, self.config, stacking)
                    self.assertEqual(len(recovered), 1)
                    self.assertEqual(
                        "".join(next(iter(recovered.values()))["cv_method"].split()), "StratifiedKFold(n_splits=10)"
                    )
        complete.to_csv(historical, index=False)
        for other_method in ("StratifiedKFold(n_splits=5)", "KFold(n_splits=10)"):
            with self.subTest(conflicting=other_method):
                complete.assign(cv_method=other_method).to_csv(backup, index=False)
                self.assertFalse(reconcile(self.dataset, self.config, stacking))

    def test_optional_enrichment_survives_atomic_republication(self) -> None:
        from utils.stacking.canonical_cache import reconcile

        self.evaluate(self.config, ["KNN"])
        primary = Path(stacking.get_cache_file_path(self.dataset, self.config))
        backup = Path(str(primary) + ".bak")
        complete = pd.read_csv(primary)
        candidate = next(iter(stacking.deserialize_cache_dataframe(complete).values()))
        for missing_field in ("macro_f1_score", "per_class_f1_scores", "cv_method"):
            with self.subTest(missing=missing_field):
                incomplete = complete.copy()
                incomplete[missing_field] = None
                incomplete.to_csv(primary, index=False)
                complete.to_csv(backup, index=False)
                stacking.save_cache_result_entry(self.dataset, dict(candidate), config=self.config)
                published = pd.read_csv(primary)
                self.assertEqual(len(published), 1)
                self.assertEqual(primary.read_bytes(), backup.read_bytes())
                self.assertEqual(len(reconcile(self.dataset, self.config, stacking)), 1)
        incomplete = complete.copy()
        incomplete["macro_f1_score"] = None
        incomplete.to_csv(primary, index=False)
        complete.to_csv(backup, index=False)
        dated = primary.with_name(primary.name + ".backup_enrichment")
        complete.assign(macro_f1_score=0.123).to_csv(dated, index=False)
        self.assertFalse(reconcile(self.dataset, self.config, stacking))
        dated.unlink()
        complete.assign(macro_f1_score=0.123).to_csv(backup, index=False)
        stacking.save_cache_result_entry(self.dataset, dict(candidate), config=self.config)
        self.assertEqual(len(pd.read_csv(primary)), 2)
        self.assertFalse(reconcile(self.dataset, self.config, stacking))

    def test_historical_conflict_rejected_and_current_precedence(self) -> None:
        from utils.stacking.historical_cache import reconcile

        current, historical = self.historical_snapshot()
        backup = Path(str(historical) + ".bak")
        frame = pd.read_csv(backup)
        frame.assign(accuracy=0.25).to_csv(backup, index=False)
        conflicted = reconcile(self.dataset, self.config, stacking)
        self.assertFalse(conflicted)
        self.assertIn("conflicting_duplicate", [entry["status"] for entry in conflicted.reconciliation])
        historical.write_text("broken")
        recovered = reconcile(self.dataset, self.config, stacking)
        self.assertEqual(len(recovered), 1)
        self.assertEqual(next(iter(recovered.values()))["accuracy"], 0.25)
        historical.unlink()
        backup.unlink()
        self.evaluate(self.config, ["KNN"])
        authoritative = stacking.load_cache_results(self.dataset, self.config)
        historical.write_bytes(current.read_bytes())
        # Current namespace data remains authoritative when historical data is ambiguous.
        result = reconcile(self.dataset, self.config, stacking, authoritative)
        self.assertEqual(next(iter(result.values()))["accuracy"], 1.0)

    def test_inventory_cli_creates_nothing_and_never_notifies(self) -> None:
        from utils.stacking.historical_cache import main

        self.historical_snapshot()
        before = {str(path): path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        relative = self.config["stacking"]["results_dir"]
        with (
            mock.patch.object(Path, "mkdir", side_effect=AssertionError("mkdir")),
            mock.patch("os.makedirs", side_effect=AssertionError("makedirs")),
            mock.patch.object(stacking, "send_telegram_message", side_effect=AssertionError("notification")),
            mock.patch.object(stacking, "fit_classifier_with_progress", side_effect=AssertionError("fit")),
        ):
            main(["--dataset-path", self.dataset, "--config", "config.yaml", "--results-dir", relative])
        self.assertEqual(before, {str(path): path.read_bytes() for path in self.root.rglob("*") if path.is_file()})

    def test_unchanged_historical_snapshots_are_parsed_once(self) -> None:
        from utils.stacking.historical_cache import reconcile, _SNAPSHOTS

        self.historical_snapshot()
        _SNAPSHOTS.clear()
        with mock.patch.object(
            stacking, "read_validated_cache_file", wraps=stacking.read_validated_cache_file
        ) as reader:
            self.assertEqual(len(reconcile(self.dataset, self.config, stacking)), 1)
            first = reader.call_count
            self.assertEqual(len(reconcile(self.dataset, self.config, stacking)), 1)
            self.assertEqual(reader.call_count, first)
            self.assertEqual(first, 2)

    def test_reconciliation_is_read_only_and_paths_match(self) -> None:
        from utils.stacking.historical_cache import cache_path, reconcile

        self.historical_snapshot()
        before = {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()}
        expected = stacking.get_cache_file_path(self.dataset, self.config)
        self.assertEqual(str(cache_path(self.dataset, self.config, stacking)), expected)
        with (
            mock.patch.object(stacking, "send_telegram_message", side_effect=AssertionError("notification")),
            mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("fit")),
            mock.patch("os.makedirs", side_effect=AssertionError("mkdir")),
        ):
            result = reconcile(self.dataset, self.config, stacking)
        self.assertEqual(len(result), 1)
        self.assertEqual(before, {str(p): p.read_bytes() for p in self.root.rglob("*") if p.is_file()})

    def test_migration_preserves_unproven_augmented_rows_without_reusing_them(self) -> None:
        import json
        from utils.stacking.canonical_cache import metadata
        from utils.stacking.cache_migration_cli import ensure_startup_migration

        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        for suffix in ("", ".bak"):
            frame = pd.read_csv(str(path) + suffix).drop(columns=["cache_provenance", "cache_schema_version"])
            frame.to_csv(str(path) + suffix, index=False)
        ensure_startup_migration(self.dataset, self.config, stacking)
        committed = pd.read_csv(path)
        self.assertEqual(len(committed), 1)
        self.assertEqual(path.read_bytes(), Path(str(path) + ".bak").read_bytes())
        encoded_proof = committed.loc[0, "cache_provenance"]
        assert isinstance(encoded_proof, str)
        proof = json.loads(encoded_proof)
        self.assertEqual(proof["status"], "migrated")
        self.assertEqual(proof["association_kind"], "owner_authorized_schema_migration")
        self.assertNotIn("original", proof["available_evidence"])
        self.assertNotIn("synthetic", proof["available_evidence"])
        cache = stacking.load_cache_results(self.dataset, self.config)
        task = self.tasks(1)[1]
        stacking.cache_identity.bind_task_models(
            [task], {False: self.models}, stacking.serialize_effective_estimator_parameters
        )
        self.assertIsNone(stacking.feature_process_cache_result(task, cache, self.attacks))
        self.assertTrue(all(metadata(row)["status"] == "migrated" for row in cache.values()))

    def test_unproven_augmented_match_does_not_attempt_publication(self) -> None:
        from copy import deepcopy
        from utils.stacking.canonical_cache import metadata
        from utils.stacking.cache_migration import migrate_dataset

        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        for suffix in ("", ".bak"):
            frame = pd.read_csv(str(path) + suffix).drop(columns=["cache_provenance", "cache_schema_version"])
            frame.to_csv(str(path) + suffix, index=False)
        migration_config = deepcopy(self.config)
        for key in (
            "_synthetic_identity",
            "_original_source_snapshot",
            "_synthetic_source_snapshot",
            "_cache_original_sources",
        ):
            migration_config["stacking"].pop(key, None)
        migrate_dataset(self.dataset, migration_config, mode="apply", runtime=stacking)
        cache = stacking.load_cache_results(self.dataset, self.config)
        task = self.tasks(1)[1]
        stacking.cache_identity.bind_task_models(
            [task], {False: self.models}, stacking.serialize_effective_estimator_parameters
        )
        before = {str(p): p.read_bytes() for p in (path, Path(str(path) + ".bak"))}
        proofs = [metadata(row) for row in cache.values()]
        self.assertTrue(all(proof["unbound_inputs"] for proof in proofs))
        with mock.patch.object(
            stacking, "persist_cache_dataframe_atomically", side_effect=PermissionError("denied")
        ) as writer:
            for _ in range(2):
                self.assertIsNone(stacking.feature_process_cache_result(task, cache, self.attacks))
                self.assertEqual([metadata(row) for row in cache.values()], proofs)
                self.assertEqual(before, {str(p): p.read_bytes() for p in (path, Path(str(path) + ".bak"))})
            writer.assert_not_called()

    def test_normal_load_with_canonical_dated_snapshots_reuses_held_lock(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        for suffix in ("", ".bak"):
            source = Path(str(path) + suffix)
            Path(str(source) + ".backup_20261019_235628").write_bytes(source.read_bytes())
        cache = stacking.load_cache_results(self.dataset, self.config)
        self.assertEqual(len(cache), 1)
        self.assertEqual(sum(item["kind"] == "dated_snapshot" for item in cache.artifact_summaries), 2)

    def test_bad_metadata_or_fractional_seed_does_not_hide_valid_row(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        source = pd.read_csv(path)
        Path(str(path) + ".bak").unlink()
        for field, value in (("cache_provenance", "{"), ("evaluation_seed", 42.5)):
            with self.subTest(field=field):
                damaged = source.assign(**{field: value})
                pd.concat([source, damaged], ignore_index=True).to_csv(path, index=False)
                _, rows = stacking.read_validated_cache_file(str(path), self.config)
                self.assertEqual(len(rows), 1)
                self.assertEqual(next(iter(rows.values()))["model_name"], "KNN")

    def test_quoted_false_does_not_authorize_legacy_reuse(self) -> None:
        from utils.stacking.canonical_cache import acceptance
        from utils.stacking.cache_migration import migrate_row

        row = make_cache_result(1)
        migrated, status = migrate_row(row, {})
        self.assertEqual(status, "migratable")
        for value in (False, True, "false", "true", "invalid", 1):
            with self.subTest(value=value):
                config = {"stacking": {"trust_legacy_cache": value}}
                self.assertEqual(
                    acceptance(row, config), "legacy_trusted" if value is True else "unverified_provenance"
                )
                self.assertEqual(acceptance(migrated, config), "migrated")

    def test_verified_external_adoption_survives_interrupted_cache_notice(self) -> None:
        current, historical = self.historical_snapshot()
        before = historical.read_bytes()

        def interrupt(bot, message):
            if "[CACHE]" in str(message):
                raise InterruptedError("after adoption")

        self.messages.side_effect = interrupt
        with self.assertRaisesRegex(InterruptedError, "after adoption"):
            self.evaluate(self.config, ["KNN"])
        self.assertTrue(current.is_file())
        self.assertEqual(historical.read_bytes(), before)
        for suffix in ("", ".bak"):
            Path(str(historical) + suffix).unlink()
        committed = current.read_bytes()
        self.messages.side_effect = None
        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
            self.assertEqual(len(self.evaluate(self.config, ["KNN"])), 1)
        self.assertEqual(current.read_bytes(), committed)

    def test_adoption_reloads_peer_commit_before_publication(self) -> None:
        current, historical = self.historical_snapshot()
        before = historical.read_bytes()
        original = stacking.persist_cache_result_entry
        committed = False

        def peer_then_adopt(*args, **kwargs):
            nonlocal committed
            if not committed:
                committed = True
                stacking.save_cache_result_entry(self.dataset, make_cache_result(9), self.config)
            return original(*args, **kwargs)

        with mock.patch.object(stacking, "persist_cache_result_entry", side_effect=peer_then_adopt):
            with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
                self.assertEqual(len(self.evaluate(self.config, ["KNN"])), 1)
        for suffix in ("", ".bak"):
            _, stored = stacking.read_validated_cache_file(str(current) + suffix, self.config)
            self.assertEqual({row["model_name"] for row in stored.values()}, {"KNN", "Model 9"})
        self.assertEqual(historical.read_bytes(), before)

    def test_legacy_trust_cannot_override_a_known_seed(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        for suffix in ("", ".bak"):
            frame = pd.read_csv(str(path) + suffix).drop(columns=["cache_provenance"])
            frame["evaluation_seed"] = 100
            frame.to_csv(str(path) + suffix, index=False)
        trusted = {**self.config, "stacking": {**self.config["stacking"], "trust_legacy_cache": True}}
        recovered = stacking.load_cache_results(self.dataset, trusted)
        task = self.tasks(1)[1]
        stacking.cache_identity.bind_task_models(
            [task], {False: self.models}, stacking.serialize_effective_estimator_parameters
        )
        self.assertIsNone(stacking.feature_process_cache_result(task, recovered, self.attacks))

    def test_operational_controls_do_not_invalidate_scientific_result(self) -> None:
        self.evaluate(self.config, ["KNN"])
        changed = {
            **self.config,
            "logging": {"verbose": True},
            "models": {"unused_model": {"depth": 100}},
            "dataset": {"unused_option": "changed", "label_candidates": ["unused"], "min_test_fraction": 0.01},
            "evaluation": {
                **self.config.get("evaluation", {}),
                "n_jobs": 2,
                "feature_set_workers": {"full": 2},
                "threads_limit": 4,
                "training_progress_interval_minutes": 1,
            },
            "stacking": {**self.config["stacking"], "process_name": "different", "feature_set_workers": {"full": 3}},
        }
        self.models["KNN"].set_params(n_jobs=2)
        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
            self.assertEqual(len(self.evaluate(changed, ["KNN"])), 1)

    def test_opaque_hpo_changes_do_not_invalidate_effective_parameters(self) -> None:
        from utils.stacking.canonical_cache import computed_provenance
        from utils.stacking.cache_identity import ResumeCache, select_result

        row = make_cache_result(1)
        row.update(hyperparameters_enabled=True, hyperparameter_mode="Optimized Hyperparameters", experiment_run=1)
        row.update(
            weighted_precision=row.pop("precision"),
            weighted_recall=row.pop("recall"),
            weighted_f1_score=row.pop("f1_score"),
        )
        from utils.stacking.synthetic_provenance import describe_source_bytes

        source, _, checksum = describe_source_bytes(self.root / "original.csv")
        original = [{"name": source.name, "sha256": checksum}]
        before = {"stacking": {"hpo_context": "first-study", "_cache_original_sources": original}}
        row["cache_provenance"] = computed_provenance(row, before)
        after = {"stacking": {"hpo_context": "different-unrelated-study-metadata", "_cache_original_sources": original}}
        key = stacking.build_cache_identity_from_row(row)
        cache = ResumeCache({key: row})
        cache.context_config = after
        task = {
            "classifier_name": row["model_name"],
            "expected_model": row["model"],
            "expected_parameters": {"index": 1},
            "expected_n_features": 2,
            "expected_feature_names": row["features_list"],
            "expected_n_samples_train": 8,
            "expected_n_samples_test": 2,
        }
        self.assertIs(select_result(cache, key, task), row)
        self.assertIsNone(select_result(cache, key, {**task, "expected_parameters": {"index": 2}}))
        self.assertEqual(row["cache_provenance"]["audit"]["hpo_context"], "first-study")

    def test_pca_solver_policy_is_scientific_but_opaque_study_hash_is_not(self) -> None:
        from utils.stacking.canonical_cache import acceptance, computed_provenance

        row = make_cache_result(1)
        row.update(feature_set="PCA Components", experiment_run=1)
        from utils.stacking.synthetic_provenance import describe_source_bytes

        source, _, checksum = describe_source_bytes(self.root / "original.csv")
        original = [{"name": source.name, "sha256": checksum}]
        first = {"stacking": {"hpo_context": "first", "_cache_original_sources": original}}
        row["cache_provenance"] = computed_provenance(row, first)
        self.assertEqual(
            acceptance(row, {"stacking": {"hpo_context": "second", "_cache_original_sources": original}}), "verified"
        )
        self.assertEqual(
            acceptance(row, {"stacking": {"trust_legacy_cache": True, "_cache_original_sources": original}}),
            "incompatible_scientific_identity",
        )
        changed_preprocessing = {
            "stacking": {"hpo_context": "first", "_cache_original_sources": original},
            "dataset": {"remove_zero_variance": False},
        }
        self.assertEqual(acceptance(row, changed_preprocessing), "verified")

    def test_supported_augmented_modes_keep_their_own_population_context(self) -> None:
        from utils.stacking.canonical_cache import computed_provenance, provenance_token

        row = make_cache_result(1)
        first = {
            "stacking": {
                "_synthetic_identity": {"original": [{"sha256": "original"}], "synthetic": [{"sha256": "first"}]}
            }
        }
        second = {
            "stacking": {
                "_synthetic_identity": {"original": [{"sha256": "original"}], "synthetic": [{"sha256": "second"}]}
            }
        }
        for mode in (
            "original_training_augmented_training",
            "original_training_augmented_testing",
            "original_plus_augmented",
        ):
            with self.subTest(mode=mode):
                row["experiment_mode"] = mode
                row["cache_provenance"] = computed_provenance(row, first)
                old_token = provenance_token(row)
                row["cache_provenance"] = computed_provenance(row, second)
                self.assertNotEqual(provenance_token(row), old_token)

    def test_method_and_known_class_evidence_cannot_be_overridden_by_trust(self) -> None:
        import json
        from utils.stacking.canonical_cache import methodology_status
        from utils.stacking.cache_identity import ResumeCache, select_result

        self.evaluate(self.config, ["KNN"])
        row = next(iter(stacking.load_cache_results(self.dataset, self.config).values()))
        key = stacking.build_cache_identity_from_row(row)
        task = self.tasks(1)[1]
        stacking.cache_identity.bind_task_models(
            [task], {False: self.models}, stacking.serialize_effective_estimator_parameters
        )
        trusted = {**self.config, "stacking": {**self.config["stacking"], "trust_legacy_cache": True}}
        for method in ("KFold(n_splits=10)", "StratifiedKFold(n_splits=5)"):
            cache = ResumeCache({key: {**row, "cv_method": method}})
            cache.context_config = trusted
            self.assertIsNone(select_result(cache, key, task))
        for names in (("A", "A"), ("A", "different")):
            changed = {
                **row,
                "per_class_f1_scores": json.dumps([{"class_label": value, "f1_score": 1.0} for value in names]),
            }
            self.assertEqual(methodology_status(changed, key, task, trusted), "incompatible_class_labels")
        encoded = {
            **row,
            "per_class_f1_scores": json.dumps([{"class_label": value, "f1_score": 1.0} for value in (0, 1)]),
        }
        self.assertEqual(methodology_status(encoded, key, task, self.config), "unresolved_class_mapping")
        self.assertEqual(methodology_status(encoded, key, task, trusted), "unresolved_class_mapping")
        from utils.stacking.cache_migration import migrate_row

        historical = {k: value for k, value in encoded.items() if k not in ("cache_provenance", "cache_schema_version")}
        migrated, status = migrate_row(historical, self.config)
        self.assertEqual(status, "migratable")
        self.assertEqual(methodology_status(migrated, key, task, self.config), "compatible")

    def test_bare_producer_does_not_fabricate_input_provenance(self) -> None:
        from utils.stacking.canonical_cache import computed_provenance, acceptance

        row = make_cache_result(1)
        row["cache_provenance"] = computed_provenance(row, {})
        self.assertEqual(row["cache_provenance"]["status"], "historical")
        self.assertEqual(row["cache_provenance"]["audit"]["origin"], "computed_without_input_proof")
        self.assertEqual(acceptance(row, {}), "legacy_trusted")

    def test_original_source_mutation_blocks_publication(self) -> None:
        from utils.stacking.synthetic_provenance import describe_source_bytes

        source, revision, checksum = describe_source_bytes(self.root / "original.csv")
        config = {"stacking": {"_original_source_snapshot": [(str(source), revision, checksum)]}}
        source.write_text("x,label\n100,a\n")
        with self.assertRaisesRegex(RuntimeError, "Original population changed"):
            stacking.save_cache_result_entry(self.dataset, make_cache_result(1), config)

    def test_canonical_cache_preserves_two_synthetic_populations(self) -> None:
        from utils.stacking.synthetic_provenance import version_augmented_results
        from utils.stacking.canonical_cache import metadata

        first = self.config
        other = self.root / "other-synthetic.csv"
        other.write_text("x,label\n3,b\n")
        second = version_augmented_results(
            {"stacking": {"model_recovery": False}, "telegram": {"enabled": False}},
            [self.root / "original.csv"],
            [other],
            feature_selection=[],
            hyperparameters=[{}],
        )
        self.assertEqual(
            stacking.get_cache_file_path(self.dataset, first), stacking.get_cache_file_path(self.dataset, second)
        )
        for config in (first, second):
            self.evaluate(config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, first))
        self.assertEqual(len(pd.read_csv(path)), 2)
        for config in (first, second):
            with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
                rows = self.evaluate(config, ["KNN"])
            self.assertEqual(
                metadata(next(iter(rows.values())))["context"]["synthetic"],
                config["stacking"]["_synthetic_identity"]["synthetic"],
            )

    def test_statistics_only_primary_cannot_mask_a_complete_backup(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        frame = pd.read_csv(path).drop(columns=["weighted_precision", "weighted_recall", "fpr", "fnr"])
        frame.assign(accuracy=0.25).to_csv(path, index=False)
        recovered = stacking.load_cache_results(self.dataset, self.config)
        self.assertEqual(next(iter(recovered.values()))["accuracy"], 1.0)
        frame.to_csv(path, index=False)
        Path(str(path) + ".bak").unlink()
        self.assertFalse(stacking.load_cache_results(self.dataset, self.config))

    def test_unreadable_pair_is_not_overwritten(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = Path(stacking.get_cache_file_path(self.dataset, self.config))
        before = path.read_bytes()
        with mock.patch.object(stacking, "read_validated_cache_file", side_effect=PermissionError("denied")):
            with self.assertRaisesRegex(PermissionError, "denied"):
                stacking.load_cache_results(self.dataset, self.config)
        self.assertEqual(path.read_bytes(), before)

    def test_fitted_parameter_metadata(self) -> None:
        from classifiers.lstm import from_stacking_config, prepare_lstm_sequence_evaluation_inputs
        from xgboost import XGBClassifier
        from utils.stacking.cache_identity import bind_task_models, select_result

        x = np.arange(36, dtype=float).reshape(18, 2)
        y = np.repeat([0, 1, 2], 6)
        metadata = pd.DataFrame({"source_file": ["file"] * len(y), "row_order": np.arange(len(y))})
        for name, model in (("LSTM", from_stacking_config({})), ("XGBoost", XGBClassifier(n_estimators=2, n_jobs=1))):
            task = {**self.tasks(1)[0], "classifier_name": name}
            bind_task_models([task], {False: {name: model}}, stacking.serialize_effective_estimator_parameters)
            if name == "LSTM":
                prepare_lstm_sequence_evaluation_inputs(model, x, y, x, y, metadata, metadata)
            else:
                model.fit(x, y)
            row = {
                "model": type(model).__name__,
                "n_features": 2,
                "features_list": self.features,
                "n_samples_train": 10,
                "n_samples_test": 2,
                "per_class_f1_scores": "[{}, {}, {}]",
                "hyperparameters": stacking.serialize_effective_estimator_parameters(model),
            }
            self.assertIs(select_result({(name,): row}, (name,), task), row)
            changed = "sequence_length" if name == "LSTM" else "n_estimators"
            task["expected_parameters"][changed] += 1
            self.assertIsNone(select_result({(name,): row}, (name,), task))

    def test_worker_status_follows_commit_and_locked_reload(self) -> None:
        task = self.tasks(1)[0]
        payload = {
            "config": self.config,
            "cache_ref_file": self.dataset,
            "file": self.dataset,
            "feature_set": task["feature_set"],
            "execution_mode": "combined_files",
            "attack_types_combined": self.attacks,
            "optimized_params": {},
        }
        stacking.partition_feature_process_tasks(
            [task], {}, {**payload, "feature_mode_names": ["Full Features"]}, {False: self.models}
        )
        resources = {
            "X_test": np.array([[0.0, 1.0], [18.0, 19.0]]),
            "y_test": np.array([0, 1]),
            "scaler": None,
            "label_encoder": mock.Mock(classes_=np.array(self.attacks)),
        }
        state = {"active_ratio": 0.25, "ratio_data": {}, "original_resources": resources, "cache_dict": {}}
        training = {
            "X_train": np.arange(20, dtype=float).reshape(10, 2),
            "y_train": np.repeat([0, 1], 5),
            "synthetic_rows": 2,
        }
        for name in (
            "feature_process_runtime_skip_requested",
            "log_feature_process_combination",
            "publish_feature_process_training_start_event",
            "await_feature_process_notification_acknowledgement",
            "await_feature_process_new_best_decision",
            "finish_eta_pending_run_experiment",
            "publish_feature_process_training_eta_event",
            "cleanup_feature_process_augmented_training_data",
        ):
            self.enterContext(mock.patch.object(stacking, name, return_value=False))
        self.enterContext(mock.patch("utils.synthetic_dashboard.publish_utility"))
        self.enterContext(mock.patch.object(stacking, "build_feature_process_artifact_context", return_value={}))
        self.enterContext(
            mock.patch.object(stacking, "build_feature_process_augmented_training_data", return_value=training)
        )
        events = []

        def transition(status, current, event):
            if event in ("computed", "cached"):
                fresh = stacking.load_cache_results(self.dataset, self.config)
                self.assertIsNotNone(stacking.feature_process_cache_result(current, fresh, self.attacks))
            events.append(event)

        self.enterContext(mock.patch.object(stacking, "transition_feature_process_status", side_effect=transition))
        queue = mock.Mock()

        def execute():
            stacking.process_feature_process_task(task, payload, {False: self.models}, state, queue, {})

        with mock.patch.object(stacking, "sync_cache_file_data", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                execute()
        self.assertEqual(events, ["started", "failed"])
        self.assertNotIn("[COMPUTED]", str(self.messages.call_args_list))
        execute()
        with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
            execute()
        self.assertEqual(events[2:], ["started", "computed", "started", "cached"])
        terminal = [
            call.args[0]["event"]
            for call in queue.put.call_args_list
            if call.args[0].get("event") in ("computed", "cached")
        ]
        self.assertEqual(terminal, ["computed", "cached"])

    def test_reject_invalid_rows_before_deduplication(self) -> None:
        self.evaluate(self.config, ["KNN"])
        path = stacking.get_cache_file_path(self.dataset, self.config)
        frame = pd.read_csv(path)
        for field, bad in (
            ("accuracy", float("inf")),
            ("weighted_f1_score", float("nan")),
            ("hyperparameters", "{"),
            ("features_list", "bad"),
            ("attack_types_combined", "null"),
            ("hyperparameters_enabled", "??"),
            ("data_augmentation_enabled", False),
        ):
            with self.subTest(field=field):
                damaged = frame.assign(**{field: bad})
                pd.concat([frame, damaged]).to_csv(path, index=False)
                _, entries = stacking.read_validated_cache_file(path, self.config)
                self.assertEqual(len(entries), 1)
                self.assertEqual(next(iter(entries.values()))["accuracy"], 1.0)
                damaged.to_csv(path, index=False)
                with self.assertRaises(ValueError):
                    stacking.read_validated_cache_file(path, self.config)

    def test_completed_optimized_variants_are_read_only_and_do_not_fill_current_tasks(self) -> None:
        import copy

        from utils.stacking.canonical_cache import computed_provenance
        from utils.stacking.cache_identity import ResumeCache, bind_task_models
        from utils.stacking.historical_hpo import recover, include_completed

        self.evaluate(self.config, ["KNN"])
        row = dict(next(iter(stacking.load_cache_results(self.dataset, self.config).values())))
        row.update(hyperparameters_enabled=True, hyperparameter_mode="Optimized Hyperparameters")
        row["cache_provenance"] = computed_provenance(row, self.config)
        key = stacking.build_cache_identity_from_row(row)
        cache = ResumeCache({key: row})
        cache.context_config = self.config
        metadata = {"Full Features": {"feature_count": 2, "feature_names": self.features}}
        before = copy.deepcopy(row)
        with mock.patch.object(stacking.classifier_catalog, "enabled_stacking_prototypes", return_value=self.models):
            with mock.patch.object(stacking, "evaluate_individual_classifier", side_effect=AssertionError("refit")):
                recovered = recover(
                    self.dataset, metadata, 10, ["Full Features"], [0.25], self.attacks, cache, self.config, stacking
                )
        self.assertEqual(recovered, [row])
        self.assertEqual(row, before)
        task = stacking.build_feature_process_plan(
            [("Full Features", True, 0.25, "KNN")], metadata, 10, self.dataset, "combined_files", 1
        )[0]
        self.models["KNN"].set_params(n_neighbors=3)
        bind_task_models([task], {True: self.models}, stacking.serialize_effective_estimator_parameters)
        self.assertIsNone(stacking.feature_process_cache_result(task, cache, self.attacks))
        other = dict(row, hyperparameters={**row["hyperparameters"], "n_neighbors": 3})
        self.assertEqual(len(include_completed([other], recovered)), 2)
        self.assertEqual(len(include_completed([row], recovered)), 1)
        changed = {**metadata, "Full Features": {"feature_count": 2, "feature_names": ["b", "a"]}}
        with mock.patch.object(stacking.classifier_catalog, "enabled_stacking_prototypes", return_value=self.models):
            self.assertFalse(
                recover(
                    self.dataset, changed, 10, ["Full Features"], [0.25], self.attacks, cache, self.config, stacking
                )
            )


if __name__ == "__main__":  # Support direct focused test execution.
    unittest.main()  # Run the cache recovery test suite.
