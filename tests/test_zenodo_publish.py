"""Offline protocol fixtures for Zenodo publication."""

import hashlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch
from urllib.parse import unquote

from Scripts import zenodo_publish as cli, zenodo_deposit as api


class PublisherTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(cli, "ROOT", self.root))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop(cli.TOKEN, None)
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.dataset = self.root / "Datasets" / "With spaces"
        self.dataset.mkdir(parents=True)
        self.file = self.dataset / "results.csv"
        self.file.write_text("metric,value\nf1,0.1\n")
        self.local = self.root / ".zenodo-local"
        self.local.mkdir()
        (self.local / "owner").write_text("17")
        self.requests = []
        self.records = {}
        self.enterContext(patch.object(api, "request", self.server))
        self.interrupt = None

    def pack(self, mode="results-only"):
        return cli.bundle.pack(self.dataset.parent, self.root / "Bundle", None, content=mode, limit=99)

    def server(self, token, method, path, body=None):
        self.requests.append((method, path))
        if path.startswith("/api/records/"):
            self.assertIsNone(token)
            return self.records[path.split("/")[-1]]
        self.assertEqual(token, "fixture")
        if path.startswith(api.BASE + "?"):
            return list(self.records.values())
        if path == api.BASE:
            self.records["21"] = dict(
                id=21,
                record_id=21,
                owner=17,
                submitted=False,
                conceptrecid="20",
                files=[],
                metadata={},
                links=dict(bucket="https://zenodo.org/api/files/test"),
            )
            return self.records["21"]
        if path.startswith("/api/files/"):
            name = unquote(path.split("/")[-1])
            self.assertFalse(isinstance(body, bytes))
            data = body.read()
            size = len(data)
            record = list(self.records.values())[-1]
            record["files"].append(
                dict(
                    filename=name,
                    id=len(record["files"]),
                    filesize=size,
                    checksum=hashlib.md5(data, usedforsecurity=False).hexdigest(),
                )
            )
            if self.interrupt == "upload":
                self.interrupt = None
                raise TimeoutError
            return {}
        record = self.records[path.split("/")[4]]
        if method == "DELETE":
            record["files"] = [f for f in record["files"] if str(f["id"]) != path.split("/")[-1]]
        elif method == "PUT":
            record.update(body)
        elif path.endswith("/publish"):
            record.update(submitted=True, doi=f"10.5281/zenodo.{record['id']}")
            if self.interrupt == "publish":
                self.interrupt = None
                raise TimeoutError
        elif path.endswith("/newversion"):
            new = deepcopy(record)
            new.update(id=22, record_id=22, submitted=False)
            self.records["22"] = new
            record["links"]["latest_draft"] = "https://zenodo.org" + api.BASE + "/22"
        return record

    def approve(self, folder):
        index, files = cli.verify(folder)
        _, _, _, review = cli.proposal(index, files, self.local)
        review.write_text(
            json.dumps(
                dict(
                    approved_manifest=review.name.split(".")[0],
                    creators=[{"name": "Test, Example"}],
                    description="Fixture",
                    license="cc-by-4.0",
                    attribution={"With spaces": "Fixture rights"},
                )
            )
        )
        os.environ[cli.TOKEN] = "fixture"
        return ["--bundle", str(folder)]

    def test_env_and_noninteractive(self):
        self.assertFalse(cli.token())
        (self.root / ".env").write_text("ZENODO_ACCESS_TOKEN='file'\n")
        self.assertEqual(cli.token(), "file")
        os.environ[cli.TOKEN] = "fixture"
        self.assertEqual(cli.token(), "fixture")
        with (
            patch("sys.stdin.isatty", return_value=False),
            patch("builtins.input", side_effect=AssertionError),
            self.assertRaises(SystemExit),
        ):
            cli.main([])
        self.assertFalse(self.requests)

    def test_make_publisher(self):
        folder = self.pack().rename(self.root / "snapshot with spaces")
        command = ["make", "zenodo-publish"]
        options = dict(
            cwd=Path(__file__).resolve().parents[1], stdin=subprocess.DEVNULL, capture_output=True, text=True
        )
        result = subprocess.run(command + [f"ARGS=--bundle '{folder}' --dry-run"], **options)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"VERIFIED {folder}", result.stdout)
        result = subprocess.run(command, env={**os.environ, "ARGS": "--help"}, **options)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Specify --dry-run", result.stderr)

    def test_capture_make_output(self):
        folder = self.pack()
        with patch.object(cli.subprocess, "run") as run:
            run.return_value.stdout = f"Output: Bundle/{folder.name}\n"
            run.return_value.returncode = 0
            self.assertEqual(cli.generate("With spaces", "results-only"), folder)
            self.assertIn("DATASET=With spaces", run.call_args.args[0])
            with self.assertRaises(api.Blocked):
                cli.generate(None, "full")
            (self.dataset.parent / "Other").mkdir()
            with self.assertRaises(api.Blocked):
                cli.generate("Other", "results-only")

    def test_menu(self):
        with (
            patch("builtins.input", side_effect=["1", "1", "", "1", "2", "2", "3"]),
            patch.object(cli, "generate") as generate,
        ):
            cli.menu()
            generate.assert_called_once_with("With spaces", "results-only")
            cli.menu()
            generate.assert_called_with(None, "full")
            self.assertIsNone(cli.menu())
        folder = self.pack()
        with patch("builtins.input", side_effect=["2", "1"]):
            self.assertEqual(cli.menu(), folder)

    def test_dry_run_full_and_integrity(self):
        folder = self.pack()
        cli.main(["--bundle", str(folder), "--dry-run"])
        self.assertEqual(cli.main(["--bundle", str(self.pack("full")), "--publish"]), 1)
        next(folder.glob("*.part001")).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            cli.verify(folder)
        self.assertFalse(self.requests)

    def test_authentication(self):
        with patch.object(api, "HTTPSConnection") as conn:
            conn.return_value.getresponse.return_value.status = 403
            with self.assertRaisesRegex(api.Blocked, "permissions"):
                self.enterContext(patch.object(api, "request", ORIGINAL))
                api.request("fixture", "GET", api.BASE)
            self.assertEqual(conn.return_value.request.call_args.args[-1]["Authorization"], "Bearer fixture")
            self.assertNotIn("fixture", self.output.getvalue())

    def test_draft_resume_publish_duplicate_and_new_version(self):
        folder = self.pack()
        os.environ[cli.TOKEN] = "fixture"
        self.assertEqual(cli.main(["--bundle", str(folder), "--publish"]), 1)
        self.assertFalse(self.records["21"]["submitted"])
        args = self.approve(folder)
        cli.main(args + ["--draft-only"])
        self.assertFalse(self.records["21"]["submitted"])
        self.interrupt = "publish"
        with self.assertRaises(TimeoutError):
            cli.main(args + ["--publish"])
        cli.main(args + ["--publish"])
        cli.main(args + ["--publish"])
        self.assertIn("NO CHANGE", self.output.getvalue())
        self.assertEqual(sum(p.endswith("/publish") for _, p in self.requests), 1)
        old = deepcopy(self.records["21"]["files"])
        self.file.write_text("changed")
        changed = self.pack()
        with self.assertRaises(api.Blocked):
            cli.main(["--bundle", str(changed), "--publish"])
        self.assertNotIn("22", self.records)
        cli.main(self.approve(changed) + ["--publish"])
        self.assertEqual(self.records["21"]["files"], old)
        self.assertTrue(self.records["22"]["submitted"])
        self.assertNotIn("fixture", "".join(p.read_text() for p in self.local.glob("*.json")))

    def test_changed_source(self):
        digest = cli.fingerprints(self.file)
        self.file.write_text("different")
        with self.assertRaises(api.Blocked), api.verified_upload(self.file, digest):
            self.fail()
        with api.verified_upload(self.file, cli.fingerprints(self.file)) as upload:
            self.file.write_text("changed again")
            self.assertEqual(upload.read(), b"different")

    def test_interruption_and_remote_corruption(self):
        args = self.approve(self.pack()) + ["--draft-only"]
        self.interrupt = "upload"
        with self.assertRaises(TimeoutError):
            cli.main(args)
        cli.main(args)
        self.assertEqual(sum(p.startswith("/api/files/") for _, p in self.requests), len(self.records["21"]["files"]))
        self.records["21"]["files"][0]["checksum"] = "corrupt"
        with self.assertRaises(api.Blocked):
            cli.main(args)


ORIGINAL = api.request
