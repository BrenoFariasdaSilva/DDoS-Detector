"""Check the help CI contract with local reports and a substitute Make executable."""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

_PATH = Path(__file__).resolve().parents[1] / ".github/workflows/help-coverage.yml"
_JOB = yaml.load(_PATH.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
_COVERAGE = _JOB["jobs"]["coverage"]
_STEP = _COVERAGE["steps"][-1]
_HEAD = "a" * 40
_BASE = "b" * 40


def test_help_matrix() -> None:
    """Require both POSIX hosts on every main PR and keep checkout credentials unavailable."""
    assert _JOB["on"] == {"pull_request": {"branches": ["main"]}}
    assert _JOB["permissions"] == {"contents": "read"}
    assert _COVERAGE["strategy"]["matrix"] == {
        "include": [
            {"runner": "ubuntu-24.04", "platform": "linux"},
            {"runner": "macos-latest", "platform": "darwin"},
        ]
    }
    assert _COVERAGE["runs-on"] == "${{ matrix.runner }}"
    assert _COVERAGE["steps"][0]["with"] == {"fetch-depth": "0", "persist-credentials": "false"}
    assert _STEP["env"]["BASE"] == "${{ github.event.pull_request.base.sha }}"
    assert _STEP["env"]["HOST_PLATFORM"] == "${{ matrix.platform }}"
    assert _STEP["env"]["POLICY"] in {"rollout", "final"}


@pytest.mark.skipif(os.name != "posix" or not shutil.which("jq") or not shutil.which("bash"), reason="POSIX CI tools")
def test_report_gate(tmp_path: Path) -> None:
    """Keep Make failures visible through the JSON pipeline and reject stale, partial or unsafe success."""
    make = tmp_path / "make"
    make.write_text(
        '#!/bin/sh\n[ "$1" != "--version" ] || exit 0\nprintf "%s\\n" "$@" > invocation\n'
        'printf "%s\\n" "$REPORT"\nexit "$STATUS"\n'
    )
    make.chmod(0o700)
    observation = {"platform": "linux", "revision": _HEAD, "outcome": "verified"}
    summary = {"platforms": {"linux": {"safe_routes": [1, 1]}}, "observations": [observation]}
    cli = {"entries": [{"entry": "check-help", "problem": ""}], "pending": [], "totals": {"actions": 3, "spellings": 4}}
    valid = {
        "revision": _HEAD,
        "requested_base": _BASE,
        "base": _BASE,
        "make": summary,
        "cli": cli,
        "pending_pages": [],
        "failures": [],
    }

    def execute(policy: str, status: int = 0, **updates: object) -> bool:
        """Run the actual gate with inert Make output and an isolated environment."""
        report = json.dumps({**valid, "policy": policy, **updates})
        env = {
            "PATH": f"{tmp_path}:{os.environ['PATH']}",
            "BASE": _BASE,
            "GITHUB_SHA": _HEAD,
            "HOST_PLATFORM": "linux",
            "POLICY": policy,
            "REPORT": report,
            "STATUS": str(status),
        }
        result = subprocess.run(
            ["bash", "-s"], input=_STEP["run"], env=env, cwd=tmp_path, text=True, capture_output=True, timeout=10
        )
        return result.returncode == 0

    for mode in ("rollout", "final"):
        assert execute(mode)
        args = f"ARGS=--base {_BASE}" + (" --final" if mode == "final" else "")
        assert (tmp_path / "invocation").read_text().splitlines() == ["check-help", "PYTHON=python", args]
        assert not execute(mode, status=2)
        assert not execute(mode, revision=_BASE)
        assert not execute(mode, requested_base=_HEAD)
        assert not execute(mode, failures=["missing target"])
        assert not execute(mode, make={**summary, "observations": []})
        for field in ({"platform": "darwin"}, {"revision": _BASE}, {"outcome": "failed"}):
            assert not execute(mode, make={**summary, "observations": [{**observation, **field}]})
        assert not execute(mode, cli={**cli, "entries": []})
    assert not execute("unknown")
    pending = {**cli, "totals": None, "pending": ["pending source"]}
    assert execute("rollout", cli=pending)
    assert not execute("final", cli=pending)
    assert not execute("final", pending_pages=[["Makefile", "tool"]])


def test_reconstruct_report(tmp_path: Path) -> None:
    """Compare reported counts, commands and routes with independent source evidence."""
    import sys
    from unittest.mock import patch

    from Scripts.cli_action_coverage import Coverage
    from Scripts.cli_rollout import Rollout
    from Scripts.help_baseline import Comparison, Inventory, compare
    from Scripts.help_ci import validate
    from Scripts.help_evidence import Observation, Outcome, routes
    from Scripts.help_verification import report

    host = sys.platform
    rules = {("Makefile", "check-help"), ("utils/reviewer.py:MAKE", "review")}
    inventory = Inventory(rules, rules)
    observed = [Observation(_HEAD, host, route, Outcome.VERIFIED) for route in routes(rules)]
    entries = tuple(Coverage(name, 3, 4) for name in ("check-help", "standalone", "another"))
    rollout = Rollout(entries, (), ())

    def comparison(root: Path, base: str, head: str, platforms: set[str], rows: list[Observation]) -> Comparison:
        """Use the independently supplied rules for both revisions of this synthetic checkout."""
        assert root == tmp_path
        return compare(base, inventory, inventory, platforms, head, rows)

    valid = report(comparison(tmp_path, _BASE, _HEAD, {host}, observed), rollout, final=True)
    valid.update(requested_base=_BASE, revision=_HEAD, checkout_sha256="digest")

    def verify(**changes: object) -> dict[str, object]:
        """Submit a modified report without changing the review or expected inventory."""
        text = json.dumps({**valid, **changes}, sort_keys=True) + "\n"
        return validate(text, tmp_path, _HEAD, _BASE, host, "final")

    with (
        patch("Scripts.help_ci.identity", return_value=(_HEAD, "digest")),
        patch("Scripts.help_ci.compare_checkout", side_effect=comparison),
        patch("Scripts.help_ci.check_checkout", return_value=rollout),
    ):
        assert verify() == valid
        parsed = json.loads(json.dumps(valid))
        cli = parsed["cli"]
        pages = parsed["make"]
        rows = pages["observations"]
        for changes in (
            {"revision": _BASE},
            {"policy": "rollout"},
            {"checkout_sha256": "wrong"},
            {"cli": {**cli, "totals": {"actions": 9, "spellings": 3}}},
            {"cli": {**cli, "entries": cli["entries"][:1]}},
            {"cli": {**cli, "entries": [*cli["entries"][:2], {**cli["entries"][2], "problem": "stale"}]}},
            {"make": {**pages, "observations": [{"revision": _HEAD, "platform": host, "outcome": "verified"}]}},
            {"make": {**pages, "observations": rows[:-1]}},
            {"make": {**pages, "observations": [*rows[:-1], rows[0]]}},
            {"make": {**pages, "observations": [{**rows[0], "arguments": ["wrong"]}, *rows[1:]]}},
        ):
            with pytest.raises(ValueError):
                verify(**changes)
