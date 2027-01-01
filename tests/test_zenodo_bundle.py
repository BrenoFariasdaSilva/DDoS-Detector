"""Small local fixtures. No experiment dependencies or network."""

import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from Scripts import zenodo_bundle as bundle
from Dashboards.catalog import discover


class BundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "Datasets"
        self.out = self.base / "out"
        self.name = "São Paulo IoT"
        self.dataset = self.root / self.name
        self.dataset.mkdir(parents=True)
        self.cache = self.dataset / "01-12/Stacking/Cache_Results/Cache-Test-Stacking_Classifiers_Results_Run_1.csv"
        self.cache.parent.mkdir(parents=True)
        self.cache.write_bytes(b"accuracy,experiment_run\n0.8,1\n")

    def pack(self, **kwargs):
        return bundle.pack(self.root, self.out, None, **kwargs)

    def test_selection(self):
        (self.root / "link").symlink_to(self.dataset)
        for bad in ("", "link", ".", "..", "/x", "x/y", "x\\y", "missing", self.name + ",link"):
            with self.assertRaises(ValueError):
                bundle.discover(self.root, bad)
        self.assertEqual(bundle.discover(self.root, self.name), [self.name])
        self.dataset.rename(self.base / "removed")
        with self.assertRaises(ValueError):
            bundle.discover(self.root, None)

    def test_ablation_is_reserved_only_at_dataset_root(self):
        """Skip cross-dataset outputs while preserving similar names and nested files."""
        results = self.root / "ablation"
        results.mkdir()
        (results / "summary.txt").write_text("cross-dataset")
        nested = self.dataset / "ablation" / "summary.txt"
        nested.parent.mkdir()
        nested.write_text("within dataset")
        (self.root / "ablation-study").mkdir()

        folder = self.pack(content="full")
        index = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
        self.assertEqual(index["selected"], [self.name, "ablation-study"])
        dest = self.base / "restore"
        bundle.restore(folder, dest)
        self.assertFalse((dest / "ablation").exists())
        self.assertEqual((dest / nested.relative_to(self.root)).read_text(), "within dataset")
        with self.assertRaisesRegex(ValueError, "exactly one discovered"):
            bundle.discover(self.root, "ablation", report=False)

    def test_generated_roots_are_not_datasets(self):
        """Reject whole output names regardless of case, preserving real names and nested results."""
        names = (
            "ablation",
            "Cache",
            "Cache_Results",
            "Classifiers",
            "Classifiers_Hyperparameters",
            "Converted",
            "Data_Augmentation",
            "Data_Separability",
            "Dataset_Description",
            "Explainability",
            "Feature_Analysis",
            "ga_progress",
            "Hyperparameter_Optimization",
            "logs",
            "Output",
            "outputs",
            "Preprocessing_Summary",
            "Results",
            "Stacking",
            "__pycache__",
        )
        for name in names:
            (self.root / name).mkdir()
        (self.root / "Logs-2026").mkdir()
        (self.root / "My_Stacking").mkdir()
        expected = ["Logs-2026", "My_Stacking", self.name]
        self.assertEqual(bundle.discover(self.root, None, report=False), expected)
        for name in names:
            (self.root / name).rename(self.base / name)
            (self.root / name.swapcase()).mkdir()
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "exactly one discovered"):
                bundle.discover(self.root, name.swapcase(), report=False)
        folder = self.pack()
        index = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
        self.assertEqual(index["selected"], expected)
        self.assertIn(str(self.cache.relative_to(self.root)), index["included"])

    def test_only_ablation_is_empty(self):
        """Reject a results-only tree before creating any bundle output."""
        self.dataset.rename(self.root / "ablation")
        with self.assertRaisesRegex(ValueError, "No eligible datasets"):
            self.pack()
        self.assertFalse(self.out.exists())

    def test_roundtrip_and_repeat(self):
        (self.root / "A").mkdir()
        checkpoint = self.dataset / "03-11/Data_Augmentation/Checkpoints/model.pt"
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(os.urandom(5000))
        for file in ("run.log", "raw.csv", "key.lock", ".DS_Store", "run.csv.bak", "unknown.xyz", "results.csv"):
            (self.dataset / file).write_bytes(b"/Users/example/private")
        (self.dataset / "measurements.xyz").write_bytes(b"measurements")
        (self.dataset / "link").symlink_to(self.cache)
        first = self.pack(companion=True, content="full")
        second = self.pack(content="full")
        index = json.loads((first / f"DDoS-Detector-{first.name}.json").read_text())
        self.assertEqual(index["selected"], ["A", self.name])
        self.assertEqual(len(index["excluded"]), 8)
        self.assertIn(f"{self.name}/unknown.xyz", index["excluded"])
        self.assertIn(f"{self.name}/measurements.xyz", index["included"])
        self.assertEqual((index["level"], index["threads"]), (3, 1))
        self.assertLess(first.name, second.name)
        for folder in (first, second):
            metadata = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
            prepared = datetime.fromisoformat(metadata["prepared_utc"])
            self.assertEqual(prepared.tzinfo, timezone.utc)
            self.assertEqual(folder.name, f"{prepared:%Y-%m-%dT%H%M%S.%fZ}-full-{index['sha256'][:16]}")
        self.assertEqual(
            (first / f"DDoS-Detector-{first.name}.tar.zst").read_bytes(),
            (second / f"DDoS-Detector-{second.name}.tar.zst").read_bytes(),
        )
        dest = self.base / "restore"
        bundle.restore(first, dest)
        self.assertTrue((dest / "A").is_dir())
        for path in (self.cache, checkpoint):
            rel = path.relative_to(self.root)
            self.assertEqual((dest / rel).read_bytes(), path.read_bytes())
            self.assertEqual(index["included"][str(rel)]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(
            (first / "dashboard" / self.cache.relative_to(self.root)).read_bytes(), self.cache.read_bytes()
        )
        self.assertTrue(discover(first / "dashboard").artifacts)
        self.assertFalse((first / "dashboard" / checkpoint.relative_to(self.root)).exists())
        with self.assertRaises(FileExistsError):
            bundle.restore(first, dest)

    def test_snapshot_collision(self):
        with patch.object(bundle, "datetime") as clock:
            clock.fromisoformat.side_effect = datetime.fromisoformat
            clock.now.return_value = datetime(2026, 12, 20, 17, 40, 35, 123456, tzinfo=timezone.utc)
            first = self.pack()
            self.assertTrue(first.name.startswith("2026-12-20T174035.123456Z-"))
            manifest = (first / f"DDoS-Detector-{first.name}.json").read_bytes()
            with self.assertRaisesRegex(FileExistsError, "Snapshot already exists"):
                self.pack()
            self.assertEqual(list(self.out.iterdir()), [first])
            self.assertEqual((first / f"DDoS-Detector-{first.name}.json").read_bytes(), manifest)

    def test_terminal_colors(self):
        with patch("sys.stdout", new_callable=io.StringIO) as out, patch.dict(os.environ, NO_COLOR=""):
            with patch.object(out, "isatty", return_value=True):
                self.pack()
                with patch.dict(os.environ, NO_COLOR="1"):
                    bundle.log("plain")
            text = out.getvalue()
            self.assertIn("\033[96m\nInventory\033[0m", text)
            self.assertIn("\033[93m  Excluded files:", text)
            self.assertIn("\033[92m\nVerified bundle\033[0m", text)
            self.assertTrue(text.endswith("\nplain\n"))
            with patch("sys.stderr", new_callable=io.StringIO) as err, patch.object(err, "isatty", return_value=True):
                bundle.log("failure", bundle.BackgroundColors.RED, error=True)
                self.assertEqual(err.getvalue(), "\033[91mfailure\033[0m\n")

    def test_producer_policy(self):
        for name in (
            "Feature_Analysis/RFE/ModelsRFE-model.joblib",
            "Feature_Analysis/GA/ga_progress/id_gen.pkl",
            "Data_Augmentation/Samples/run.quality.json",
        ):
            self.assertIsNone(bundle.exclusion(Path("Test") / name, 0o100600, "full"))
        for name in (
            "Feature_Analysis/RFE/Models/run-features.json",
            "Feature_Analysis/GA/Models/run-params.json",
            "Data_Augmentation/Checkpoints/run_metrics_history.json",
        ):
            self.assertIsNone(bundle.exclusion(Path("Test") / name, 0o100600))
        for name in ("Converted/input.csv", "Data_Augmentation/Samples/run.csv", "Stacking/raw.csv"):
            self.assertTrue(bundle.exclusion(Path("Test") / name, 0o100600))
        with self.cache.open("ab"), self.assertRaisesRegex(ValueError, "writer"):
            self.pack()

    def test_content_modes_preserve_run_results(self):
        stacking = self.cache.parent.parent
        runs = [
            self.cache,
            self.cache.with_suffix(".csv.bak"),
            self.cache.with_name("Cache-Dataset-Stacking_Classifiers_Results_Run_2.csv"),
            self.cache.with_name("Cache-Dataset-Stacking_Classifiers_Results_Run_73.csv.bak"),
            stacking / "Stacking_Classifiers_CombinedFiles_Results_Run_1.csv.bak",
            self.cache.parent / "Run_Metrics.csv",
        ]
        for i, path in enumerate(runs):
            path.write_text(f"experiment_run,accuracy\n{i},0.8\n")
        full_only = [
            "Stacking/Cache_Results/estimator.joblib",
            "Stacking/Models/classifier.json",
            "Stacking/weights.PLK",
            "Feature_Analysis/Models/model.pkl",
            "Feature_Analysis/GA/ga_progress/generation.pickle",
            "Data_Augmentation/Checkpoints/generator.pt",
            "Data_Augmentation/Samples/train_data_augmented.csv",
            "Converted/training.csv",
            "Converted/split_cache_test0.2.pkl",
            "Feature_Analysis/GA/ga_progress/ga-worker-1/X.npy",
            "results/model.onnx",
        ]
        for name in full_only:
            path = self.dataset / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"opaque")
        self.cache.with_suffix(".csv.lock").touch()
        (stacking / "unrelated.csv.bak").touch()
        (stacking / "results.csv").write_bytes(b"X" * (bundle.BLOCK - 2) + b"API_KEY=example")
        (self.dataset / "config.yaml").touch()
        (self.dataset / ".DS_Store").touch()
        for content in ("results-only", "full"):
            folder = self.pack(content=content, companion=True)
            index = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
            self.assertEqual(index["mode"], content)
            self.assertEqual(index["archive"], f"DDoS-Detector-{folder.name}.tar.zst")
            self.assertEqual(index["parts"][0]["name"], index["archive"])
            self.assertTrue(folder.name.endswith(f"Z-{content}-{index['sha256'][:16]}"))
            expected = {str(p.relative_to(self.root)) for p in runs}
            if content == "full":
                expected.update(f"{self.name}/{name}" for name in full_only)
            self.assertEqual(set(index["included"]), expected)
            self.assertEqual(len(index["excluded"]), 5 + (len(full_only) if content == "results-only" else 0))
            self.assertIn(str(self.cache.relative_to(self.root)), index["dashboard"])
            self.assertFalse(any(f"{self.name}/{name}" in index["dashboard"] for name in full_only))
            restored = self.base / content
            bundle.restore(folder, restored)
            for name in expected:
                self.assertEqual((restored / name).read_bytes(), (self.root / name).read_bytes())

    def test_archive_names_and_legacy_restore(self):
        for limit in (61, bundle.LIMIT):
            folder = self.pack(limit=limit)
            manifest = folder / f"DDoS-Detector-{folder.name}.json"
            index = json.loads(manifest.read_text())
            parts = index["parts"]
            self.assertEqual(len(parts) > 1, limit == 61)
            index["archive"] = "../outside.tar.zst"
            manifest.write_text(json.dumps(index))
            with self.assertRaisesRegex(ValueError, "Invalid archive"):
                bundle.restore(folder, None)
            manifest = manifest.rename(folder / "manifest.json")
            for archive in (f"{folder.name}.tar.zst", "results.tar.zst"):
                index["archive"] = archive
                for i, part in enumerate(parts, 1):
                    suffix = f".part{i:03}" if len(parts) > 1 else ""
                    legacy = archive + suffix
                    (folder / part["name"]).rename(folder / legacy)
                    part["name"] = legacy
                manifest.write_text(json.dumps(index))
                bundle.restore(folder, None)

    def test_individual_filenames_and_restore(self):
        for mode, limit in (("results-only", 61), ("full", bundle.LIMIT)):
            with self.subTest(mode=mode):
                folder = bundle.pack(self.root, self.out, self.name, content=mode, limit=limit)
                stem = f"DDoS-Detector-{self.name}-{folder.name}"
                manifest = folder / f"{stem}.json"
                index = json.loads(manifest.read_text())
                self.assertEqual(index["archive"], f"{stem}.tar.zst")
                parts = index["parts"]
                self.assertEqual(len(parts) > 1, limit == 61)
                for i, part in enumerate(parts, 1):
                    suffix = f".part{i:03}" if len(parts) > 1 else ""
                    self.assertEqual(part["name"], f"{stem}.tar.zst{suffix}")
                target = self.base / mode
                bundle.restore(folder, target)
                self.assertEqual((target / self.cache.relative_to(self.root)).read_bytes(), self.cache.read_bytes())
                for selected in (["Wrong"], [self.name, "Other"]):
                    manifest.write_text(json.dumps({**index, "selected": selected}))
                    with self.assertRaisesRegex(ValueError, "Invalid manifest name"):
                        bundle.restore(folder, None)

    def test_manifest_discovery(self):
        folder = self.pack(limit=61)
        stem = f"DDoS-Detector-{folder.name}"
        folder = folder.rename(self.base / "download")
        manifest = folder / f"{stem}.json"
        index = json.loads(manifest.read_text())
        for i, part in enumerate(index["parts"], 1):
            self.assertEqual(part["name"], f"{stem}.tar.zst.part{i:03}")
        bundle.restore(folder, None)
        extra = folder / "manifest.json"
        extra.write_bytes(manifest.read_bytes())
        with self.assertRaisesRegex(ValueError, "manifest"):
            bundle.restore(folder, None)
        extra.unlink()
        wrong = manifest.rename(folder / "DDoS-Detector-other.json")
        with self.assertRaisesRegex(ValueError, "manifest"):
            bundle.restore(folder, None)
        manifest.symlink_to(wrong.rename(folder / "other.json"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            bundle.restore(folder, None)
        manifest.unlink()
        with self.assertRaisesRegex(ValueError, "manifest"):
            bundle.restore(folder, None)

    def test_parts(self):
        parts, _ = bundle.split(io.BytesIO(b"abcdefgh"), self.base, 4)
        self.assertEqual([p["size"] for p in parts], [4, 4])
        folder = self.pack(limit=61)
        manifest = folder / f"DDoS-Detector-{folder.name}.json"
        index = json.loads(manifest.read_text())
        bundle.restore(folder, self.base / "restored")
        index["sha256"] = index["sha256"][:16] + "0" * 48
        manifest.write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "Archive checksum"):
            bundle.restore(folder, self.base / "bad")
        self.assertFalse((self.base / "bad").exists())
        first = folder / index["parts"][0]["name"]
        first.write_bytes(b"!" * 61)
        with self.assertRaisesRegex(ValueError, "Invalid part"):
            bundle.restore(folder, None)
        first.unlink()
        with self.assertRaises(FileNotFoundError):
            bundle.restore(folder, None)

    def test_manifest(self):
        stats = self.dataset / "Stacking/Statistics"
        stats.mkdir(parents=True)
        manifest = stats / "Manifest.csv"
        content = b"accuracy\n1\n"
        manifest.write_text(
            "file,sha256,status,rows,snapshot_started_utc\nWithin_Runs/Observations.csv,"
            + hashlib.sha256(content).hexdigest()
            + ",complete,1,2026-01-01T00:00:00Z\n"
        )
        with self.assertRaises((OSError, ValueError)):
            self.pack()
        member = stats / "Within_Runs/Observations.csv"
        member.parent.mkdir()
        member.write_bytes(content)
        folder = self.pack(companion=True)
        for p in (manifest, member):
            self.assertEqual((folder / "dashboard" / p.relative_to(self.root)).read_bytes(), p.read_bytes())
        member.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.pack()

    def test_manifested_configuration_means_plot(self):
        """Keep the verified Stacking graph in both modes and dashboard copies without admitting private files."""
        from Scripts import zenodo_publish

        stats = self.dataset / "Converted/Stacking/Statistics"
        plot = stats / "Across_Runs/Configuration_Means.png"
        plot.parent.mkdir(parents=True)
        content = bytes.fromhex(
            "89504e470d0a1a0a0000000d4948445200000001000000010804000000b51c0c02"
            "0000000b4944415478da6364f80f00010501012718e3660000000049454e44ae426082"
        )
        plot.write_bytes(content)
        key = str(plot.relative_to(self.root))
        manifest = stats / "Manifest.csv"
        manifest.write_text(
            "file,sha256,status,rows,snapshot_started_utc\nAcross_Runs/Configuration_Means.png,"
            + hashlib.sha256(content).hexdigest()
            + ",complete,,2026-01-01T00:00:00Z\n"
        )
        private = [
            plot.with_suffix(".yaml"),
            plot.with_name("Configuration_Means_backup.png"),
            stats / plot.name,
            self.dataset / "private" / plot.relative_to(self.dataset),
            self.dataset / "config" / plot.relative_to(self.dataset),
        ]
        for other in private:
            other.parent.mkdir(parents=True, exist_ok=True)
            other.write_bytes(content)
        for mode in ("results-only", "full"):
            with self.subTest(mode=mode):
                folder = self.pack(content=mode, companion=True)
                index, _ = zenodo_publish.verify(folder)
                self.assertEqual(index["included"][key]["sha256"], hashlib.sha256(content).hexdigest())
                self.assertEqual((folder / "dashboard" / key).read_bytes(), content)
                for other in private:
                    self.assertIn(str(other.relative_to(self.root)), index["excluded"])

        plot.write_bytes(content + b"changed")
        with self.assertRaisesRegex(ValueError, "Invalid Statistics member"):
            self.pack()

    def test_configuration_plot_requires_manifest_and_png(self):
        """Exclude orphan plots and refuse disguised configuration files even with a matching checksum."""
        stats = self.dataset / "Stacking/Statistics"
        plot = stats / "Across_Runs/Configuration_Means.png"
        plot.parent.mkdir(parents=True)
        plot.write_bytes(b"settings = true")
        key = str(plot.relative_to(self.root))
        _, included, excluded, dashboard = bundle.plan(self.root, [self.name], "results-only", True)
        self.assertNotIn(key, included)
        self.assertIn(key, excluded)
        self.assertNotIn(key, dashboard)
        with self.assertRaisesRegex(ValueError, "Unverified Statistics graph"):
            bundle.verify_configuration_plots(self.root, {key: {"sha256": bundle.digest(plot)}})

        (stats / "Manifest.csv").write_text(
            "file,sha256,status,rows,snapshot_started_utc\nAcross_Runs/Configuration_Means.png,"
            + hashlib.sha256(plot.read_bytes()).hexdigest()
            + ",complete,,2026-01-01T00:00:00Z\n"
        )
        with self.assertRaisesRegex(ValueError, "Configuration_Means.png"):
            self.pack()

    def test_full_only_statistics_member_cannot_enter_companion(self):
        stats = self.dataset / "Stacking/Statistics"
        stats.mkdir(parents=True)
        model = stats / "model.pt"
        model.write_bytes(b"weights")
        (stats / "Manifest.csv").write_text(
            "file,sha256,status,rows,snapshot_started_utc\nmodel.pt,"
            + hashlib.sha256(model.read_bytes()).hexdigest()
            + ",complete,,2026-01-01T00:00:00Z\n"
        )
        with self.assertRaisesRegex(ValueError, "dashboard.*model.pt"):
            self.pack(content="full", companion=True)
        with self.assertRaisesRegex(ValueError, "Invalid Statistics member"):
            self.pack(content="results-only")
        folder = self.pack(content="full")
        index = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
        self.assertIn(str(model.relative_to(self.root)), index["included"])
        self.assertEqual(index["dashboard"], [])

    def test_platform_metadata_excluded_from_archive_and_dashboard(self):
        for directory in ("__MACOSX", "System Volume Information", "$RECYCLE.BIN", "lost+found"):
            (self.root / directory).mkdir()
        files = [
            ".DS_Store",
            "Icon",
            "Icon\r",
            "._results.csv",
            "__MACOSX/Stacking/Statistics/Manifest.csv",
            "Desktop.INI",
            "Thumbs.db",
            "ehthumbs.db",
            "$RECYCLE.BIN/results.csv",
            ".directory",
            ".Trash-1000/files/results.csv",
            ".thumbnails/image.png",
        ]
        for name in files:
            path = self.cache.parent / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"metadata")
        icon_plot = self.cache.parent / "Icon.png"
        icon_plot.write_bytes(b"plot")
        folder = self.pack(companion=True)
        index = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
        self.assertEqual(index["selected"], [self.name])
        expected = {str(p.relative_to(self.root)) for p in (self.cache, icon_plot)}
        self.assertEqual(set(index["included"]), expected)
        self.assertEqual(set(index["dashboard"]), expected)
        for name in files:
            key = str((self.cache.parent / name).relative_to(self.root))
            self.assertEqual(index["excluded"][key]["reason"], "operating system metadata")
        restored = self.base / "restored"
        bundle.restore(folder, restored)
        self.assertEqual({str(p.relative_to(restored)) for p in restored.rglob("*") if p.is_file()}, expected)

    def test_metadata_writers_do_not_mask_result_writers(self):
        with (self.cache.parent / "Thumbs.db").open("wb"), (self.cache.parent / ".directory").open("wb"):
            self.pack()
            with self.cache.open("ab"), self.assertRaisesRegex(ValueError, "Active writer"):
                self.pack()

    def test_finder_changes_during_compression(self):
        finder = self.cache.parent / ".DS_Store"
        original = bundle.split

        def change(*args):
            result = original(*args)
            (self.cache.parent / "desktop.ini").touch()
            (self.cache.parent / ".directory").touch()
            if not finder.exists():
                finder.write_bytes(b"initial")
            elif finder.read_bytes() == b"initial":
                finder.write_bytes(b"updated")
            else:
                finder.unlink()
            return result

        with patch.object(bundle, "split", change):
            for existed in (False, True, True):
                folder = self.pack()
                index = json.loads((folder / f"DDoS-Detector-{folder.name}.json").read_text())
                self.assertEqual(str(finder.relative_to(self.root)) in index["excluded"], existed)
                self.assertEqual(list(index["included"]), [str(self.cache.relative_to(self.root))])
        self.assertFalse(finder.exists())

    def test_inventory_reports_result_changes_alongside_finder(self):
        finder = self.cache.parent / ".DS_Store"
        before = bundle.inventory(self.root, [self.name])
        finder.touch()
        result = self.cache.parent / "results.csv"
        result.write_bytes(b"score\n1\n")
        after = bundle.inventory(self.root, [self.name])
        with self.assertRaisesRegex(ValueError, "added.*results.csv"):
            bundle.verify_inventory(before, after)
        with self.assertRaisesRegex(ValueError, "removed.*results.csv"):
            bundle.verify_inventory(after, before)

    def test_finder_exception_rejects_links_and_parent_replacement(self):
        finder = self.cache.parent / ".DS_Store"
        before = bundle.inventory(self.root, [self.name])
        finder.symlink_to(self.cache)
        with self.assertRaisesRegex(ValueError, "added.*DS_Store"):
            bundle.verify_inventory(before, bundle.inventory(self.root, [self.name]))
        finder.unlink()
        finder.touch()
        after = bundle.inventory(self.root, [self.name])
        parent = str(self.cache.parent.relative_to(self.root))
        mode, size, device, inode, mtime, ctime = after[parent]
        after[parent] = (mode, size, device, inode + 1, mtime, ctime)
        with self.assertRaisesRegex(ValueError, "modified.*Cache_Results"):
            bundle.verify_inventory(before, after)

    def test_selection_change_during_final_inventory(self):
        original = bundle.inventory

        def add_dataset(*args):
            result = original(*args)
            if self.out.exists():
                (self.root / "New dataset").mkdir()
            return result

        with (
            patch.object(bundle, "inventory", add_dataset),
            self.assertRaisesRegex(ValueError, "selection changed.*New dataset"),
        ):
            self.pack()
        self.assertFalse(list(self.out.iterdir()))

    def test_failure_cleanup(self):
        with patch.object(bundle.shutil, "disk_usage") as usage:
            usage.return_value.free = 0
            with self.assertRaisesRegex(ValueError, "disk space"):
                self.pack()
        original = bundle.split

        def change(*args):
            result = original(*args)
            self.cache.write_bytes(b"changed")
            return result

        with patch.object(bundle, "split", change):
            with self.assertRaisesRegex(ValueError, "modified.*Run_1.csv"):
                self.pack()
        self.assertFalse(list(self.out.iterdir()))
        (self.dataset / "active.sqlite3-wal").touch()
        with self.assertRaisesRegex(ValueError, "journal"):
            self.pack()

    def test_unsafe_tar(self):
        for name, kind in [
            ("../outside", tarfile.REGTYPE),
            ("/absolute", tarfile.REGTYPE),
            ("link", tarfile.SYMTYPE),
            ("link", tarfile.LNKTYPE),
        ]:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as archive:
                entry = tarfile.TarInfo(name)
                entry.type = kind
                entry.linkname = "../outside"
                archive.addfile(entry)
            data = subprocess.check_output(["zstd", "-qc"], input=buf.getvalue())
            sha = hashlib.sha256(data).hexdigest()
            (self.base / bundle.ARCHIVE).write_bytes(data)
            (self.base / "manifest.json").write_text(
                json.dumps(
                    dict(
                        included={},
                        selected=[],
                        sha256=sha,
                        parts=[dict(name=bundle.ARCHIVE, size=len(data), sha256=sha)],
                    )
                )
            )
            with self.assertRaises(ValueError):
                bundle.restore(self.base, self.base / "new")
            self.assertFalse((self.base / "new").exists())

    def test_size_units_and_output_boundary(self):
        for size, expected in [
            (0, "0 B"),
            (999, "999 B"),
            (1500, "1.50 kB"),
            (2_500_000, "2.50 MB"),
            (7_252_051_478, "7.25 GB"),
            (1_000_000_000_000, "1.00 TB"),
        ]:
            self.assertEqual(bundle.format_size(size), expected)
        self.out.symlink_to(self.root)
        with self.assertRaisesRegex(ValueError, "outside Datasets"):
            self.pack()

    def test_offline_bundle_help(self):
        """Every standalone help level must exit before discovery and leave the working directory empty."""
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as empty:
            for command in ([], ["all"], ["dataset"], ["restore"]):
                result = subprocess.run(
                    [sys.executable, "-B", "-m", "Scripts.zenodo_bundle", *command, "--help"],
                    env=dict(os.environ, PYTHONPATH=str(repo), ZSTD_LEVEL="invalid"),
                    cwd=empty,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("Command dataset", result.stdout)
                self.assertIn("destination  New directory outside Datasets", result.stdout)
                self.assertEqual(list(Path(empty).iterdir()), [])

    def test_make(self):
        repo = Path(__file__).resolve().parents[1]
        env = dict(
            os.environ,
            HOME=str(self.base),
            PYTHONPATH=str(repo),
            GIT_DIR=str(subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], text=True).strip()),
        )
        env.pop("DATASET", None)
        env.pop("MODE", None)

        def make(target, *args):
            return subprocess.run(
                ["make", "-f", str(repo / "Makefile"), "zenodo-bundle-" + target, *args],
                env=env,
                cwd=self.base,
                capture_output=True,
                text=True,
            )

        single = make("dataset", "DATASET=" + self.name)
        self.assertEqual(single.returncode, 0, single.stderr)
        self.assertNotIn("\033[", single.stdout)
        self.assertIn("Content: results-only", single.stdout)
        self.assertIn("Size increase", single.stdout)
        for target in ("all", "dataset"):
            full = make(target, "DATASET=" + self.name, "MODE=full")
            self.assertEqual(full.returncode, 0, full.stderr)
            self.assertIn("Content: full", full.stdout)
            bad = make(target, "DATASET=" + self.name, "MODE=typo")
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("MODE must be", bad.stderr)
        self.assertIn("Output: Bundle/", single.stdout)
        self.assertFalse((self.base / ".local").exists())
        self.cache.write_bytes(b"accuracy\n" + b"0.8\n" * 10000)
        result = make("all", "MODE=results-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("discovered)"), 1)
        for section in ("Inventory", "Disk space", "Verified bundle"):
            self.assertIn(f"\n\n{section}\n", result.stdout)
        folder = self.base / result.stdout.split("Output: ")[1].strip()
        self.assertEqual(folder.parent, self.base / "Bundle")
        ratio = 1 - (folder / f"DDoS-Detector-{folder.name}.tar.zst").stat().st_size / self.cache.stat().st_size
        self.assertIn(f"({ratio:.2%})", result.stdout)
        self.assertIn("Space saved", result.stdout)
        self.assertIn("40.01 kB", result.stdout)
        self.cache.unlink()
        empty = make("all")
        self.assertEqual(empty.returncode, 0, empty.stderr)
        self.assertIn("N/A (empty input)", empty.stdout)
        self.assertNotEqual(make("dataset").returncode, 0)
        self.root.rename(self.base / "gone")
        for mode in ("dataset", "all"):
            failure = make(mode)
            self.assertNotEqual(failure.returncode, 0)
            self.assertIn("Datasets", failure.stderr)
