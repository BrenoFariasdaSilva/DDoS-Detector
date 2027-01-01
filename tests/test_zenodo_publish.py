"""Offline protocol fixtures for Zenodo publication."""

import hashlib
import io
import json
import os
import shutil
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
        self.community = dict(id=api.COMMUNITY_ID, slug=api.COMMUNITY)

    def pack(self, mode="results-only"):
        return cli.bundle.pack(self.dataset.parent, self.root / "Bundle", None, content=mode, limit=99)

    def server(self, token, method, path, body=None):
        self.requests.append((method, path))
        if path == f"/api/communities/{api.COMMUNITY}":
            self.assertEqual(method, "GET")
            return self.community
        if path.startswith("/api/records/"):
            rid = path.split("/")[3]
            record = self.records[rid]
            parent = record["parent"]
            if path == f"/api/records/{rid}":
                self.assertIsNone(token)
                return dict(
                    id=rid,
                    parent=parent,
                    is_published=record["submitted"],
                    is_draft=False,
                    access=dict(record="public", files="public", status="open"),
                    metadata=dict(record["metadata"], publication_date="2026-12-21"),
                    pids={"doi": {"identifier": record["doi"]}},
                    files={"entries": api.inventory(record)},
                )
            self.assertEqual(token, "fixture")
            if path.endswith("/draft"):
                self.assertEqual(method, "GET")
                return dict(
                    id=rid, is_draft=True, is_published=False, parent=parent, versions=dict(index=int(rid) - 20)
                )
            if path.endswith("/review"):
                self.assertEqual(method, "PUT")
                self.assertNotIn("review", parent)
                self.assertEqual(body, {"type": "community-submission", "receiver": {"community": api.COMMUNITY_ID}})
                parent["review"] = dict(body, status="created")
                if self.interrupt == "selection":
                    self.interrupt = None
                    raise TimeoutError
                return parent["review"]
            self.assertEqual(method, "POST")
            if path.endswith("/submit-review"):
                review = parent["review"]
                self.assertEqual(review["receiver"]["community"], api.COMMUNITY_ID)
                if self.interrupt == "pending":
                    review["status"] = "submitted"
                    return review
                parent.pop("review")
                parent["communities"] = {"ids": [api.COMMUNITY_ID]}
            else:
                self.assertEqual(path, "/api/records/22/draft/actions/publish")
                self.assertIn(api.COMMUNITY_ID, parent["communities"]["ids"])
            record.update(submitted=True, doi=f"10.5281/zenodo.{rid}")
            if self.interrupt == "publish":
                self.interrupt = None
                raise TimeoutError
            return record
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
                parent=dict(id="20", access={"owned_by": {"user": "17"}}, communities={}),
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
                    references=["Example paper"],
                )
            )
        )
        os.environ[cli.TOKEN] = "fixture"
        return ["--bundle", str(folder)]

    def test_comparison_citations_and_manual_confirmation(self):
        folder = self.pack()
        args = self.approve(folder)
        review = next(self.local.glob("*.review.json"))
        data = json.loads(review.read_text())
        data["attribution"].update({"CAIDA 2007": "Comparison only", "UNSW-NB15-Dataset": "Research"})
        review.write_text(json.dumps(data))
        reports = self.local / "caida-reports.json"
        cli.main(args + ["--draft-only"])
        self.assertFalse(reports.exists())
        refs = self.records["21"]["metadata"]["references"]
        self.assertEqual(len(set(refs)), 7)
        self.assertIn(cli.citations.CAIDA, refs)
        cli.main(args + ["--publish"])
        doi = "10.5281/zenodo.21"

        def report():
            return json.loads(reports.read_text())["reports"][doi]

        self.assertIsNone(report()["confirmed_at"])
        self.assertEqual(report()["url"], "https://doi.org/" + doi)
        requests = len(self.requests)
        with self.assertRaises(api.Blocked):
            cli.main(["--confirm-caida", "10.5281/zenodo.22"])
        self.assertEqual(cli.main(["--confirm-caida", doi]), 0)
        self.assertEqual(requests, len(self.requests))
        confirmed = report()["confirmed_at"]
        self.assertTrue(confirmed)
        cli.main(args + ["--publish"])
        self.assertEqual(report()["confirmed_at"], confirmed)
        self.assertEqual(self.requests.count(("POST", "/api/records/21/draft/actions/submit-review")), 1)
        self.records["21"]["metadata"]["references"].clear()
        with self.assertRaisesRegex(api.Blocked, "missing reviewed references"):
            cli.main(args + ["--publish"])

    def test_existing_report_and_native_references(self):
        doi = "10.5281/zenodo.21"
        receipt = dict(
            version_doi=doi,
            state="PUBLISHED",
            caida_report=dict(form=cli.citations.FORM, status="Thank You", confirmation_utc="2026-12-21T22:13:03Z"),
        )
        metadata = dict(
            title="Test",
            creators=[dict(person_or_org=dict(name="Example"))],
            publication_date="2026-12-21",
            references=[dict(reference=cli.citations.CAIDA)],
        )
        cli.citations.track(self.local, doi, metadata, [cli.citations.CAIDA])
        pending = json.loads((self.local / "caida-reports.json").read_text())["reports"]
        self.assertIsNone(pending[doi]["confirmed_at"])
        (self.local / "publication-verification.json").write_text(json.dumps(dict(records=[receipt])))
        for version in (doi, "10.5281/zenodo.22"):
            cli.citations.track(self.local, version, metadata, [cli.citations.CAIDA])
        reports = json.loads((self.local / "caida-reports.json").read_text())["reports"]
        self.assertEqual(reports[doi]["confirmed_at"], "2026-12-21T22:13:03Z")
        self.assertIsNone(reports["10.5281/zenodo.22"]["confirmed_at"])

    def test_reference_validation(self):
        for extra in ([], [" "], "paper", [1]):
            blockers: list[str] = []
            cli.citations.references(["Unknown"], {"references": extra}, blockers)
            self.assertTrue(blockers)
        blockers = []
        refs = cli.citations.references(["CAIDA 2007"], {"references": [cli.citations.CAIDA]}, blockers)
        self.assertFalse(blockers)
        self.assertEqual(refs, [cli.citations.CAIDA])

    def test_env_and_noninteractive(self):
        with self.assertRaisesRegex(api.Blocked, "Missing .env"):
            cli.token()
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

    def test_dotenv_draft_without_export(self):
        folder = self.pack()
        env = self.root / ".env"
        content = b'\xef\xbb\xbfexport ZENODO_ACCESS_TOKEN = "fixture"  # private\r\nUNRELATED_SETTING=ignored\r\n'
        env.write_bytes(content)
        self.assertEqual(cli.main(["--bundle", str(folder), "--draft-only"]), 0)
        self.assertIn("21", self.records)
        self.assertFalse(cli.TOKEN in os.environ)
        self.assertFalse("UNRELATED_SETTING" in os.environ)
        self.assertEqual(env.read_bytes(), content)
        self.assertNotIn("fixture", self.output.getvalue())
        self.assertNotIn("fixture", "".join(p.read_text() for p in self.local.glob("*.json")))

    def test_dotenv_errors_and_precedence(self):
        env = self.root / ".env"
        for content, reason in (
            ("# ZENODO_ACCESS_TOKEN=fixture", "Missing ZENODO_ACCESS_TOKEN"),
            ("ZENODO_ACCESS_TOKEN= # private", "empty"),
            ("ZENODO_ACCESS_TOKEN='fixture", "Malformed"),
            ("ZENODO_ACCESS_TOKEN=fixture\nZENODO_ACCESS_TOKEN=other", "only one"),
            ("ZENODO_ACCESS_TOKEN=${OTHER}", "Invalid"),
        ):
            with self.subTest(reason=reason):
                env.write_text(content)
                with self.assertRaisesRegex(api.Blocked, reason) as error:
                    cli.token()
                self.assertNotIn("fixture", str(error.exception))
        env.write_text("ZENODO_ACCESS_TOKEN=fixture # private")
        self.assertEqual(cli.token(), "fixture")
        os.environ[cli.TOKEN] = ""
        with self.assertRaisesRegex(api.Blocked, "empty in the process"):
            cli.token()
        os.environ[cli.TOKEN] = "override"
        self.assertEqual(cli.token(), "override")

    def test_preflight_before_explicit_generation(self):
        with patch.object(cli, "generate") as generate:
            for source in (["--dataset", "With spaces"], ["--all"], ["--separate"]):
                with self.assertRaisesRegex(api.Blocked, "Missing .env"):
                    cli.main(source + ["--publish"])
            generate.assert_not_called()
        self.assertFalse(self.requests)

    @staticmethod
    def run_make(command: list[str], cwd: Path, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)

    def test_make_check_config(self):
        """Check local settings in a disposable checkout without exposing the fixture token."""
        repo = Path(__file__).resolve().parents[1]
        shutil.copy(repo / "Makefile", self.root)
        scripts = self.root / "Scripts"
        scripts.mkdir()
        (scripts / "__init__.py").touch()
        for script in (repo / "Scripts").glob("zenodo_*.py"):
            shutil.copy(script, scripts)
        for module in (
            "help_publication",
            "help_arguments",
            "help_pages",
            "parser_metadata",
        ):
            shutil.copy(repo / "Scripts" / f"{module}.py", scripts)
        shutil.copy(repo / "Scripts" / "zenodo_references.json", scripts)
        env = self.root / ".env"
        command = ["make", "zenodo-publish", "ARGS=--check-config"]
        make_env = {**os.environ, "PYTHONPATH": str(repo)}
        env.write_text("ZENODO_ACCESS_TOKEN=fixture")
        result = self.run_make(command, self.root, make_env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Token and owner settings found", result.stdout)
        self.assertNotIn("fixture", result.stdout + result.stderr)
        (self.local / "owner").unlink()
        result = self.run_make(command, self.root, make_env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Owner will be discovered", result.stdout)
        self.assertNotIn("fixture", result.stdout + result.stderr)
        env.write_text("ZENODO_ACCESS_TOKEN='fixture")
        result = self.run_make(command, self.root, make_env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Malformed", result.stderr)
        self.assertNotIn("fixture", result.stdout + result.stderr)

    def test_authenticated_owner_discovery_before_generation(self):
        owner = self.local / "owner"
        owner.unlink()
        (self.root / ".env").write_text("ZENODO_ACCESS_TOKEN=fixture")
        self.records = {"11": {"id": 11, "owner": 17}, "12": {"id": 12, "owner": "17"}}
        with patch.object(cli, "generate") as generate:

            def build(name, mode):
                self.assertEqual(owner.read_text().strip(), "17")
                return self.root / "snapshot"

            generate.side_effect = build
            with (
                patch.object(cli, "process_bundle", return_value=0),
                patch("sys.stdin.isatty", return_value=True),
                patch("builtins.input", side_effect=["1", "1", "2", "1", "2"]),
            ):
                self.assertEqual(cli.main([]), 0)
            generate.assert_called_once_with("With spaces", "results-only")
        self.assertTrue(self.requests)
        self.assertTrue(all(method == "GET" for method, _ in self.requests))

    def test_owner_check_preserves_pin_and_rejects_ambiguity(self):
        owner = self.local / "owner"
        os.environ[cli.TOKEN] = "fixture"
        self.records = {"11": {"id": 11, "owner": 18}}
        with self.assertRaisesRegex(api.Blocked, "mismatch"), patch.object(cli, "generate") as generate:
            cli.main(["--all", "--draft-only"])
        generate.assert_not_called()
        self.assertEqual(owner.read_text(), "17")
        owner.unlink()
        self.records["12"] = {"id": 12, "owner": 19}
        with self.assertRaisesRegex(api.Blocked, "Conflicting"):
            cli.main(["--check-account"])
        self.assertFalse(owner.exists())
        self.assertTrue(all(method == "GET" for method, _ in self.requests))

    def test_empty_account_pins_only_the_requested_draft(self):
        owner = self.local / "owner"
        owner.unlink()
        os.environ[cli.TOKEN] = "fixture"
        self.assertEqual(cli.main(["--check-account"]), 0)
        self.assertFalse(owner.exists())
        self.assertTrue(all(method == "GET" for method, _ in self.requests))
        self.assertEqual(cli.main(["--bundle", str(self.pack()), "--draft-only"]), 0)
        self.assertEqual(owner.read_text(), "17\n")
        self.assertEqual(self.requests.count(("POST", api.BASE)), 1)
        self.assertLess(
            self.requests.index(("GET", api.BASE + "/21")),
            next(i for i, (method, _) in enumerate(self.requests) if method == "PUT"),
        )

    def test_first_draft_owner_must_match_before_upload(self):
        (self.local / "owner").unlink()
        os.environ[cli.TOKEN] = "fixture"

        def changed_owner(token, method, path, body=None):
            result = self.server(token, method, path, body)
            if method == "GET" and path.endswith("/21"):
                return {**result, "owner": 18}
            return result

        with patch.object(api, "request", changed_owner), self.assertRaisesRegex(api.Blocked, "mismatch"):
            cli.main(["--bundle", str(self.pack()), "--draft-only"])
        self.assertFalse((self.local / "owner").exists())
        self.assertFalse(any(method == "PUT" for method, _ in self.requests))

    def test_make_publisher(self):
        folder = self.pack().rename(self.root / "snapshot with spaces")
        command = ["make", "zenodo-publish"]
        repo = Path(__file__).resolve().parents[1]
        result = self.run_make(command + [f"ARGS=--bundle '{folder}' --dry-run"], repo)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(f"VERIFIED {folder}", result.stdout)
        result = self.run_make(command, repo, env={**os.environ, "ARGS": "--help"})
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Specify --dry-run", result.stderr)

    def test_safe_generation_diagnostics(self):
        """Report actionable failure classes while suppressing arbitrary Make output and private paths."""
        cases = (
            (
                "Invalid Statistics member: private-fixture.png",
                "Statistics/Manifest.csv",
            ),
            (
                "Unverified Statistics graph: private-fixture.png",
                "Statistics/Manifest.csv",
            ),
            ("Active writer in private-fixture", "Wait for all result writers"),
            ("Insufficient disk space", "Free disk space"),
            ("private-fixture", "Check local Make prerequisites"),
        )
        for detail, advice in cases:
            with (
                self.subTest(detail=detail),
                patch.object(cli.subprocess, "run") as run,
            ):
                run.return_value = subprocess.CompletedProcess(
                    [],
                    2,
                    "private-fixture",
                    f"Bundle failed: {detail}\nmake: private-fixture",
                )
                with self.assertRaises(api.Blocked) as blocked:
                    cli.generate(self.dataset.name, "results-only")
                self.assertIn(advice, str(blocked.exception))
                self.assertNotIn("private-fixture", str(blocked.exception))
        self.assertNotIn("private-fixture", self.output.getvalue())
        self.assertFalse(self.requests)

    def test_publisher_help_matches_offline_arguments(self):
        """Both native help flags render the complete reviewed section before credentials or generation."""
        expected = cli.help_publication.section(cli.help_publication.options())
        for flag in ("-h", "--help"):
            with (
                redirect_stdout(io.StringIO()) as output,
                self.assertRaises(SystemExit) as stopped,
            ):
                cli.main([flag])
            self.assertEqual(stopped.exception.code, 0)
            self.assertIn(expected, output.getvalue())
        self.assertFalse(self.requests)
        self.assertFalse((self.root / "Bundle").exists())

    def test_plot_verification_precedes_upload(self):
        """Reject extracted plots lacking report evidence before opening an upload session."""
        folder = self.pack()
        with patch.object(
            cli.bundle,
            "verify_configuration_plots",
            side_effect=ValueError("invalid plot"),
        ):
            with self.assertRaisesRegex(ValueError, "invalid plot"):
                cli.process_bundle(folder, "draft-only")
        self.assertFalse(self.requests)

    def test_capture_make_output(self):
        folder = cli.bundle.pack(self.dataset.parent, self.root / "Bundle", self.dataset.name)
        _, files = cli.verify(folder)
        self.assertTrue(all(name.startswith("DDoS-Detector-With spaces-") for name in files))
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
            patch("builtins.input", side_effect=["1", "2", "", "4", "1", "1", "1", "2", "1", "3"]),
            patch.object(cli, "generate") as generate,
        ):
            cli.menu()
            generate.assert_called_once_with("With spaces", "results-only")
            cli.menu()
            generate.assert_called_with(None, "full")
            self.assertEqual(cli.menu(), [])
        folder = self.pack()
        with patch("builtins.input", side_effect=["2", "1"]):
            self.assertEqual(cli.menu(), [(folder, None)])

    def test_all_datasets_first_and_individual_numbers(self):
        (self.dataset.parent / "Another").mkdir()
        for number, name in (("2", "Another"), ("3", "With spaces")):
            with (
                self.subTest(number=number),
                patch("builtins.input", side_effect=["1", number, "", "4"]),
                patch.object(cli, "generate") as generate,
            ):
                cli.menu()
                generate.assert_called_once_with(name, "results-only")
        self.assertIn("1. All datasets\n2. Another\n3. With spaces\n", self.output.getvalue())

    def test_all_layouts_through_make(self):
        repo = Path(__file__).resolve().parents[1]
        (self.root / "Makefile").symlink_to(repo / "Makefile")
        os.environ.update(
            PYTHONPATH=str(repo),
            GIT_DIR=subprocess.check_output(["git", "rev-parse", "--absolute-git-dir"], text=True).strip(),
        )
        other = self.dataset.parent / "Second"
        other.mkdir()
        (other / "results.csv").write_text("score\n42\n")
        with (
            patch("sys.stdin.isatty", return_value=True),
            patch("builtins.input", side_effect=["1", "1", "2", "", "4"]),
        ):
            self.assertEqual(cli.main([]), 0)

        def selections():
            return sorted(json.loads(path.read_text())["selected"] for path in (self.root / "Bundle").glob("*/*.json"))

        self.assertEqual(selections(), [["Second"], ["With spaces"]])
        text = self.output.getvalue()
        self.assertEqual(text.count("Action > "), 1)
        self.assertLess(text.index("Action > "), text.index("Generating results-only"))
        with patch("sys.stdin.isatty", return_value=False), patch("builtins.input", side_effect=AssertionError):
            self.assertEqual(cli.main(["--all", "--dry-run"]), 0)
            self.assertEqual(cli.main(["--separate", "--dry-run"]), 0)
        self.assertEqual(
            selections(), [["Second"], ["Second"], ["Second", "With spaces"], ["With spaces"], ["With spaces"]]
        )
        self.assertFalse(self.requests)

    def test_layout_cancel_and_private_mode(self):
        (self.dataset.parent / "Another").mkdir()
        with patch("builtins.input", side_effect=["1", "1", "3"]), patch.object(cli, "generate") as generate:
            self.assertEqual(cli.menu(), [])
            generate.assert_not_called()
        with patch("builtins.input", side_effect=["1", "1", "2", "2", "1"]), patch.object(cli, "generate") as generate:
            cli.menu()
            self.assertEqual(
                [call.args for call in generate.call_args_list], [("Another", "full"), ("With spaces", "full")]
            )

    def test_actions_collected_before_generation(self):
        (self.dataset.parent / "Another").mkdir()
        first = self.pack()
        self.file.write_text("different")
        second = self.pack()
        (self.root / ".env").write_text("ZENODO_ACCESS_TOKEN=fixture")
        for choices, expected in [(["1"], [False, False]), (["2"], [True, True]), (["5", "1", "2"], [False, True])]:
            answers = ["1", "1", "2", "", *choices]
            with (
                self.subTest(choices=choices),
                patch("sys.stdin.isatty", return_value=True),
                patch("builtins.input", side_effect=answers) as prompt,
                patch.object(cli, "generate") as generate,
                patch.object(cli, "deposit", return_value=0) as deposit,
            ):

                def build(name, mode):
                    self.assertEqual(prompt.call_count, len(answers))
                    self.assertEqual(mode, "results-only")
                    return first if name == "Another" else second

                generate.side_effect = build
                self.assertEqual(cli.main([]), 0)
                self.assertEqual(prompt.call_count, len(answers))
                self.assertEqual([call.args[2] for call in deposit.call_args_list], [first, second])
                self.assertEqual([call.args[6] for call in deposit.call_args_list], expected)

    def test_cancel_or_missing_credentials_never_starts_make(self):
        (self.dataset.parent / "Another").mkdir()
        with patch("sys.stdin.isatty", return_value=True), patch.object(cli, "generate") as generate:
            for answers in (
                ["1", "2", "", "3"],
                ["1", "1", "1", "", "3"],
                ["1", "1", "2", "", "5", "1", "3"],
                ["1", "2", "2", "2"],
            ):
                with patch("builtins.input", side_effect=answers):
                    self.assertEqual(cli.main([]), 0)
            with (
                patch("builtins.input", side_effect=["1", "1", "2", "", "2"]),
                self.assertRaisesRegex(api.Blocked, "Missing .env"),
            ):
                cli.main([])
            (self.root / ".env").write_text("ZENODO_ACCESS_TOKEN=fixture")
            (self.local / "owner").write_text("invalid")
            with (
                patch("builtins.input", side_effect=["1", "1", "2", "", "1"]),
                self.assertRaisesRegex(api.Blocked, "owner"),
            ):
                cli.main([])
            with patch("builtins.input", return_value="2"), self.assertRaisesRegex(api.Blocked, "owner"):
                cli.main(["--all"])
            generate.assert_not_called()
        self.assertFalse(self.requests)

    def test_existing_bundle_keeps_preview_before_action(self):
        folder = self.pack()
        with patch("sys.stdin.isatty", return_value=True), patch("builtins.input", side_effect=["3"]):
            self.assertEqual(cli.main(["--bundle", str(folder)]), 0)
        text = self.output.getvalue()
        self.assertLess(text.index("Rights and review"), text.index("Action > "))
        self.assertFalse(self.requests)

    def test_publisher_colors(self):
        folder = self.pack()
        self.assertNotIn("\033[", self.output.getvalue())
        with patch.object(self.output, "isatty", return_value=True), patch.dict(os.environ, NO_COLOR=""):
            with patch("builtins.input", side_effect=["1", "1", "invalid", "3"]):
                cli.menu()
            cli.main(["--bundle", str(folder), "--dry-run"])
            text = self.output.getvalue()
            self.assertIn("\033[96m2. One bundle per dataset\033[0m", text)
            self.assertIn("\033[1m\033[96mBundle layout > \033[0m", text)
            self.assertIn("\033[93mEnter a number", text)
            self.assertIn("\033[92mVERIFIED", text)
            self.output.seek(0)
            self.output.truncate()
            with patch.dict(os.environ, NO_COLOR="1"), patch("builtins.input", return_value="3"):
                cli.menu()
            self.assertNotIn("\033[", self.output.getvalue())

    def test_dry_run_full_and_integrity(self):
        folder = self.pack()
        cli.main(["--bundle", str(folder), "--dry-run"])
        self.assertEqual(cli.main(["--bundle", str(self.pack("full")), "--publish"]), 1)
        next(folder.glob("*.part001")).write_bytes(b"broken")
        with self.assertRaises(ValueError):
            cli.verify(folder)
        self.assertFalse(self.requests)

    @patch.object(api.time, "sleep")
    @patch.object(api, "HTTPSConnection")
    def test_gateway_retries_only_reads(self, conn, sleep):
        response = conn.return_value.getresponse.return_value
        response.status = 504
        with self.assertRaisesRegex(api.Blocked, "deposit listing: HTTP 504 after 3 attempts"):
            ORIGINAL("fixture", "GET", api.BASE + "?page=1")
        self.assertEqual(conn.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        for method in ("POST", "PUT", "DELETE"):
            conn.reset_mock()
            with self.assertRaisesRegex(api.Blocked, "Write uncertain"):
                ORIGINAL("fixture", method, api.BASE)
            conn.assert_called_once()
        response.status = 200
        response.read.return_value = b"[]"
        conn.return_value.getresponse.side_effect = [TimeoutError("fixture"), response]
        self.assertEqual(ORIGINAL("fixture", "GET", api.BASE), [])
        self.assertNotIn("fixture", self.output.getvalue())

    def test_resume_batch_after_gateway_failure(self):
        args = ["--bundle", "first", "--bundle", "second snapshot", "--bundle", "third", "--draft-only"]
        with (
            patch.object(cli.sys.stdin, "isatty", return_value=False),
            patch.object(cli, "process_bundle", side_effect=[0, api.Blocked("HTTP 504")]) as process,
        ):
            with self.assertRaisesRegex(api.Blocked, "504"):
                cli.main(args)
            self.assertEqual(process.call_count, 2)
            self.assertEqual(process.call_args.args, (Path("second snapshot"), "draft-only"))
        command = self.output.getvalue().split("Resume this action after resolving the blocker: ")[-1]
        self.assertIn("--draft-only '--bundle=second snapshot' --bundle=third", command)
        self.assertNotIn("first", command)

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
        self.assertEqual(sum(p.endswith("/submit-review") for _, p in self.requests), 1)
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

    def test_unapproved_version_draft_reuses_only_descriptive_metadata(self):
        """Save a new draft, retain manual edits on retry and require its own review for publication."""
        cli.main(self.approve(self.pack()) + ["--publish"])
        parent = self.records["21"]
        source = {"identifier": "https://example.com/data", "relation": "isDerivedFrom"}
        parent["metadata"].update(
            title="Original research",
            keywords=[*parent["metadata"]["keywords"], "research"],
            language="eng",
            doi=parent["doi"],
            publication_date="2026-12-21",
            prereserve_doi={"recid": 21},
            related_identifiers=[source, {"identifier": "https://example.com/old", "relation": "isCompiledBy"}],
        )
        previous = deepcopy(parent)
        self.file.write_text("changed")
        folder = self.pack()
        index, files = cli.verify(folder)
        args = ["--bundle", str(folder)]
        self.assertEqual(cli.main(args + ["--draft-only"]), 0)
        draft = self.records["22"]
        self.assertFalse(draft["submitted"])
        self.assertEqual(parent["files"], previous["files"])
        self.assertEqual(parent["metadata"], previous["metadata"])
        api.compare(api.inventory(draft), files)
        current = draft["metadata"]
        for field in ("title", "description", "creators", "license", "references", "language"):
            self.assertEqual(current[field], previous["metadata"][field])
        self.assertEqual(current["version"], index["sha256"])
        self.assertEqual(current["related_identifiers"], [source])
        self.assertIn("research", current["keywords"])
        self.assertIn("ddos-snapshot-" + index["sha256"], current["keywords"])
        self.assertNotIn("ddos-snapshot-" + previous["metadata"]["version"], current["keywords"])
        self.assertTrue({"doi", "publication_date", "prereserve_doi", "approved_manifest"}.isdisjoint(current))
        current["title"] = "Manual draft edit"
        self.requests.clear()
        self.assertEqual(cli.main(args + ["--draft-only"]), 0)
        with self.assertRaisesRegex(api.Blocked, "Review required"):
            cli.main(args + ["--publish"])
        self.assertTrue(all(method == "GET" for method, _ in self.requests))
        self.assertEqual(draft["metadata"]["title"], "Manual draft edit")
        self.assertFalse(draft["submitted"])
        self.assertEqual(cli.main(self.approve(folder) + ["--publish"]), 0)
        self.assertTrue(draft["submitted"])

    def test_reset_version_recovery(self):
        """Recover a missing version and stale parent link only for an unedited, verified draft."""
        cli.main(self.approve(self.pack()) + ["--publish"])
        self.file.write_text("changed")
        folder = self.pack()
        args = ["--bundle", str(folder), "--draft-only"]

        def reset_version(token, method, path, body=None):
            """Model a lost creation response with Zenodo clearing the new version field."""
            response = self.server(token, method, path, body)
            if path.endswith("/newversion"):
                del self.records["22"]["metadata"]["version"]
                response["links"]["latest_draft"] = "https://zenodo.org" + api.BASE + "/21"
                raise TimeoutError
            return response

        with patch.object(api, "request", reset_version), self.assertRaises(TimeoutError):
            cli.main(args)
        draft = self.records["22"]
        draft["metadata"]["title"] = "Manual"
        with self.assertRaisesRegex(api.Blocked, "Existing draft"):
            cli.main(args)
        draft["metadata"]["version"] = self.records["21"]["metadata"]["version"]
        with self.assertRaisesRegex(api.Blocked, "Existing draft"):
            cli.main(args)
        del draft["metadata"]["version"]
        draft["metadata"]["title"] = self.records["21"]["metadata"]["title"]
        self.assertEqual(cli.main(args), 0)
        index, files = cli.verify(folder)
        self.assertEqual(draft["metadata"]["version"], index["sha256"])
        api.compare(api.inventory(draft), files)
        self.assertFalse(draft["submitted"])
        self.assertEqual(sum(path.endswith("/newversion") for _, path in self.requests), 1)

    def test_partial_review_preserves_explicit_fields(self):
        """Respect a fallback title and cleared contributors while appending new attribution."""
        cli.main(self.approve(self.pack()) + ["--publish"])
        parent = self.records["21"]["metadata"]
        parent.update(title="Previous", contributors=[{"name": "Former", "type": "Other"}])
        self.file.write_text("changed")
        folder = self.pack()
        index, files = cli.verify(folder)
        _, metadata, _, path = cli.proposal(index, files, self.local)
        name = index["selected"][0]
        review = {"title": metadata["title"], "contributors": [], "attribution": {name: "Updated"}}
        path.write_text(json.dumps(review))
        self.assertEqual(cli.main(["--bundle", str(folder), "--draft-only"]), 0)
        draft = self.records["22"]["metadata"]
        self.assertEqual(draft["title"], review["title"])
        self.assertEqual(draft["contributors"], [])
        self.assertEqual(draft["description"], parent["description"] + f"\n{name} — Updated")

    def test_version_draft_partial_deletion_and_prior_draft_guard(self):
        """Reject foreign drafts and unexpected files, then safely resume an interrupted replacement."""
        cli.main(self.approve(self.pack()) + ["--publish"])
        self.file.write_text("changed")
        folder = self.pack()
        args = ["--bundle", str(folder), "--draft-only"]
        parent = self.records["21"]
        prior_version = parent["metadata"]["version"]
        parent["metadata"]["version"] = "unrecognized"
        with self.assertRaisesRegex(api.Blocked, "differs from the journal"):
            cli.main(args)
        parent["metadata"]["version"] = prior_version
        parent["links"]["latest_draft"] = "https://zenodo.org" + api.BASE + "/23"
        with self.assertRaisesRegex(api.Blocked, "separate version draft"):
            cli.main(args)
        del parent["links"]["latest_draft"]

        def lose_response(token, method, path, body=None):
            """Simulate a lost response after the server performed one non-idempotent operation."""
            response = self.server(token, method, path, body)
            if path.endswith("/newversion") or method == "DELETE":
                raise TimeoutError
            return response

        with patch.object(api, "request", lose_response):
            with self.assertRaises(TimeoutError):
                cli.main(args)
            with self.assertRaises(TimeoutError):
                cli.main(args)
        draft = self.records["22"]
        self.assertEqual(len(draft["files"]), len(parent["files"]) - 1)
        draft["metadata"]["title"] = "Keep on retry"
        draft["files"].append({"filename": "unexpected"})
        with self.assertRaisesRegex(api.Blocked, "Unexpected files"):
            cli.main(args)
        draft["files"].pop()
        original = draft["files"][0]["checksum"]
        draft["files"][0]["checksum"] = "corrupt"
        with self.assertRaisesRegex(api.Blocked, "checksum"):
            cli.main(args)
        draft["files"][0]["checksum"] = original
        self.assertEqual(cli.main(args), 0)
        self.assertEqual(draft["metadata"]["title"], "Keep on retry")
        self.assertEqual(sum(path.endswith("/newversion") for _, path in self.requests), 1)
        api.compare(api.inventory(draft), cli.verify(folder)[1])

    def test_version_draft_respects_current_metadata(self):
        """Current explicit details override inherited defaults without changing the caller's proposal."""
        prior = {
            "title": "Prior",
            "description": "Old",
            "creators": [{"name": "Original"}],
            "keywords": ["ddos-series-old", "topic"],
            "references": ["Original paper", "Both"],
            "related_identifiers": [{"identifier": "https://example.com/old", "relation": "references"}],
        }
        current = {
            "title": "New",
            "description": "Current",
            "creators": [],
            "version": "current",
            "keywords": ["ddos-series-right", "ddos-snapshot-current"],
            "references": ["Both", "Current paper"],
            "related_identifiers": [{"identifier": "https://example.com/new", "relation": "isCompiledBy"}],
        }
        cleared = api.version_metadata(
            prior, dict(current, related_identifiers=[]), {"title", "description", "related_identifiers"}
        )
        self.assertEqual(cleared["related_identifiers"], [])
        original = deepcopy(current)
        merged = api.version_metadata(prior, current, {"title", "description"})
        self.assertEqual(original, current)
        for field in ("description", "title", "version", "related_identifiers"):
            self.assertEqual(merged[field], current[field])
        self.assertEqual(merged["creators"], prior["creators"])
        self.assertEqual(merged["keywords"], [*current["keywords"], "topic"])
        self.assertEqual(merged["references"], ["Both", "Current paper", "Original paper"])

    def test_wrong_community_blocks_before_creation(self):
        args = self.approve(self.pack())
        self.community["id"] = "wrong"
        with self.assertRaisesRegex(api.Blocked, "community mismatch"):
            cli.main(args + ["--publish"])
        self.assertFalse(self.records)
        self.assertIn(api.COMMUNITY_URL, self.output.getvalue())

    def test_draft_selection_recovery_and_conflict(self):
        args = self.approve(self.pack())
        self.interrupt = "selection"
        with self.assertRaises(TimeoutError):
            cli.main(args + ["--draft-only"])
        cli.main(args + ["--draft-only"])
        self.assertEqual(self.requests.count(("PUT", "/api/records/21/draft/review")), 1)
        self.records["21"]["parent"]["review"]["receiver"]["community"] = "other"
        with self.assertRaisesRegex(api.Blocked, "Conflicting"):
            cli.main(args + ["--publish"])
        self.assertFalse(self.records["21"]["submitted"])

    def test_pending_review_never_resubmitted(self):
        args = self.approve(self.pack()) + ["--publish"]
        self.interrupt = "pending"
        for _ in range(2):
            with self.assertRaises(api.Blocked):
                cli.main(args)
        self.assertEqual(self.requests.count(("POST", "/api/records/21/draft/actions/submit-review")), 1)
        self.assertNotIn("PUBLISHED", self.output.getvalue())

    def test_lost_community_during_unapproved_upload_blocks_draft_success(self):
        os.environ[cli.TOKEN] = "fixture"
        folder = self.pack()

        def dropped(token, method, path, body=None):
            result = self.server(token, method, path, body)
            if path.startswith("/api/files/"):
                self.records["21"]["parent"].pop("review", None)
            return result

        with patch.object(api, "request", dropped), self.assertRaisesRegex(api.Blocked, "community missing"):
            cli.main(["--bundle", str(folder), "--draft-only"])
        self.assertNotIn("DRAFT.", self.output.getvalue())
        self.assertFalse(self.records["21"]["submitted"])

    def test_lost_community_before_submission_blocks(self):
        args = self.approve(self.pack())

        def dropped(token, method, path, body=None):
            result = self.server(token, method, path, body)
            if method == "PUT" and path == api.BASE + "/21":
                result["parent"].pop("review")
            return result

        with patch.object(api, "request", dropped), self.assertRaisesRegex(api.Blocked, "community missing"):
            cli.main(args + ["--publish"])
        self.assertFalse(self.records["21"]["submitted"])

    def test_new_version_cannot_publish_without_inherited_community(self):
        cli.main(self.approve(self.pack()) + ["--publish"])
        self.records["21"]["parent"]["communities"] = {}
        self.file.write_text("changed")
        with self.assertRaisesRegex(api.Blocked, "community missing"):
            cli.main(self.approve(self.pack()) + ["--publish"])
        self.assertFalse(self.records["22"]["submitted"])
        self.assertFalse(any(path.endswith("/publish") for _, path in self.requests))

    def test_no_change_requires_public_membership(self):
        args = self.approve(self.pack()) + ["--publish"]
        cli.main(args)
        self.records["21"]["parent"]["communities"] = {"ids": ["other"]}
        with self.assertRaisesRegex(api.Blocked, "membership"):
            cli.main(args)
        self.assertNotIn("NO CHANGE", self.output.getvalue())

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
