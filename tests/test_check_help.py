"""Exercise the offline help command without running any repository target."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import pytest

from Scripts.check_help import main
from Scripts.cli_action_coverage import Coverage
from Scripts.cli_rollout import Exclusion, Rollout
from Scripts.help_baseline import Comparison
from Scripts.help_evidence import Matrix, Observation, Outcome, Route
from Scripts.help_verification import check, identity, report

_SHA = "a" * 40
_ROUTE = Route("Makefile", "tool", "suffix")
_ROW = Observation(_SHA, "local", _ROUTE, Outcome.VERIFIED)
_PAGES = Comparison(_SHA, Matrix((_ROW,)), (), ())
_COMMANDS = Rollout((Coverage("tool", 1, 2),), (), ())


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_help_without_checkout(tmp_path: Path, flag: str) -> None:
    """Prove help wins over invalid options with no verifier, Make or repository access."""
    source = Path(__file__).resolve().parents[1] / "Scripts"
    package = tmp_path / "Scripts"
    package.mkdir()
    for name in ("check_help", "help_options", "help_arguments", "help_pages", "parser_metadata"):
        shutil.copyfile(source / f"{name}.py", package / f"{name}.py")
    before = {path: path.read_bytes() for path in package.iterdir()}
    result = subprocess.run(
        [sys.executable, "-ESB", "-m", "Scripts.check_help", "--base", "bad", flag],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert not result.stderr and list(tmp_path.iterdir()) == [package]
    assert {path: path.read_bytes() for path in package.iterdir()} == before
    for token in ("-h, --help", "--base SHA", "--final", "Local origin/main", "YAML: None", "Example:"):
        assert token in result.stdout


def test_policy_report() -> None:
    """Retain both kinds of unresolved evidence and keep excluded assets out of totals."""
    page = _PAGES._replace(matrix=Matrix((_ROW._replace(outcome=Outcome.ROUTED, reason="legacy"),)))
    asset = Exclusion("a.js", "x", "browser")
    cli = _COMMANDS._replace(pending=("unverified",), excluded=(asset,))
    result = json.loads(json.dumps(report(page, cli, final=False)))
    assert not result["failures"]
    assert result["cli"]["totals"] is None
    assert result["cli"]["excluded"] == [asset._asdict()]
    assert result["make"]["observations"][0]["arguments"] == ["tool", "help"]
    assert result["make"]["platforms"]["local"]["verified"] == [0, 1]
    assert report(page, cli, final=True)["failures"] == [
        "incomplete public help evidence",
        "unknown argument denominator",
    ]
    complete = json.loads(json.dumps(report(_PAGES, _COMMANDS, final=True)))
    assert complete["cli"]["totals"] == {"actions": 1, "spellings": 2}
    assert not complete["failures"]


def test_command_status(capsys: pytest.CaptureFixture[str]) -> None:
    """Verify default base resolution, explicit overrides, redirectable JSON and distinct failures."""
    with patch("Scripts.help_verification.main_tip", return_value=_SHA) as tip:
        with patch("Scripts.help_verification.check", return_value={"failures": []}) as verify:
            assert main([]) == 0
            assert verify.call_args.args[1] == _SHA
            assert json.loads(capsys.readouterr().out) == {"failures": []}
            verify.return_value = {"failures": ["gap"]}
            assert main(["--base", "other", "--final"]) == 1
            assert verify.call_args.args[1] == "other" and verify.call_args.kwargs["final"]
            tip.assert_called_once()
            assert json.loads(capsys.readouterr().out)["failures"] == ["gap"]
            verify.side_effect = ValueError("invalid history")
            assert main(["--base", "bad"]) == 2
            assert json.loads(capsys.readouterr().err) == {"error": "invalid history"}


def test_snapshot_identity(tmp_path: Path) -> None:
    """Distinguish tracked working edits at the same HEAD and reject missing inputs."""
    paths = ["Makefile", "Scripts/check_help.py"]
    (tmp_path / "Scripts").mkdir()
    for name in paths:
        (tmp_path / name).write_text("original")
    with (
        patch("Scripts.help_verification.tracked_paths", return_value=paths),
        patch("Scripts.help_verification.subprocess.check_output", return_value=_SHA.encode()),
    ):
        before = identity(tmp_path)
        (tmp_path / "Makefile").write_text("edit")
        assert identity(tmp_path) != before
        paths.pop()
        with pytest.raises(ValueError, match="missing tracked"):
            identity(tmp_path)


def test_reject_concurrent_change(tmp_path: Path) -> None:
    """Refuse to publish observations across different checkout endpoints."""
    (tmp_path / "Makefile").write_bytes(b"fixture")
    with (
        patch("Scripts.help_verification.identity", side_effect=[(_SHA, "one"), (_SHA, "two")]),
        patch("Scripts.help_verification.merge_base", return_value=_SHA),
        patch("Scripts.help_verification.root_expectations", return_value={}),
        patch("Scripts.help_verification.observe", return_value=()),
        patch("Scripts.help_verification.compare_checkout", return_value=_PAGES),
        patch("Scripts.help_verification.check_checkout", return_value=_COMMANDS),
        pytest.raises(ValueError, match="changed during verification"),
    ):
        check(tmp_path, _SHA, final=False)
