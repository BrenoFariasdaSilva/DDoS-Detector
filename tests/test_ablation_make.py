"""Exercise Make launchers with bounded results in an isolated working directory."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.skipif(shutil.which("make") is None, reason="GNU Make is required for Makefile integration checks")
def test_make_targets(tmp_path: Path) -> None:
    """Preserve literal arguments, propagate errors and avoid all experiment launchers."""
    repo = Path(__file__).resolve().parents[1]
    executable = shutil.which("make")
    assert executable
    directory = tmp_path / "saved $results; literal" / "Stacking"
    directory.mkdir(parents=True)
    (directory / "sample_Results.csv").write_text(
        "model_name,feature_set,execution_mode,accuracy\ncustom,all,combined_files,0.5\n"
    )
    (tmp_path / "ablation").mkdir()

    def run(target: str, args: str = "", dry: bool = False) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                executable,
                "--no-print-directory",
                "-f",
                str(repo / "Makefile"),
                *(["-n"] if dry else []),
                target,
                f"PYTHON={sys.executable}",
                f"ARGS={args}",
            ],
            cwd=tmp_path,
            env={**os.environ, "PYTHONPATH": str(repo), "PYTHONWARNINGS": "error"},
            capture_output=True,
            text=True,
            check=False,
        )

    args = '--dataset-path "saved $results; literal" --output-dir reports --no-plots'
    strict = run("ablation", args + ' --provenance-dir "missing evidence" --provenance-policy strict')
    assert strict.returncode != 0 and "provenance" in strict.stderr.lower()
    active = run("ablation", args + ' --provenance-dir "run records" --enable-provenance')
    assert active.returncode == 0 and not active.stderr
    for suffix in (
        "",
        "-help",
        "-dry-run",
        "-coverage",
        "-missing",
        "-force",
        "-benchmark",
        "-snapshots",
        "-resources",
        "-resource-history",
        "-storage",
        "-verify",
        "-cross-dataset",
        "-cleanup-dry-run",
        "-cleanup",
        "-test",
    ):
        target = "ablation" + suffix
        preview = run(target, dry=True)
        assert preview.returncode == 0
        assert "service_setup" not in preview.stdout and "pip install" not in preview.stdout
        if suffix == "-test":
            assert "pytest" in preview.stdout
            continue
        if suffix == "-benchmark":
            before = {p: p.read_bytes() for p in tmp_path.rglob("current.json")}
            result = run(target, args + " --benchmark-repetitions 2")
            assert result.returncode == 0 and not result.stderr, result.stderr
            assert len(json.loads(result.stdout)["runs"]) == 2
            assert before == {p: p.read_bytes() for p in tmp_path.rglob("current.json")}
            continue
        result = run(target, "" if suffix == "-help" else args)
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert result.stdout.strip()
    pointer = next(p for p in (tmp_path / "reports").rglob("current.json") if p.parent.name != "resources")
    version = json.loads(pointer.read_bytes())["snapshot"]
    for target in ("ablation-pin", "ablation-unpin"):
        assert run(target, args + " --snapshot-id " + version).returncode == 0
        assert run(target, args).returncode != 0
    assert run("ablation", '--config "missing file"').returncode != 0
    assert run("ablation", '--config "unfinished').returncode != 0

    help_text = run("help")
    assert help_text.returncode == 0
    for suffix in (
        "",
        "-test",
        "-help",
        "-dry-run",
        "-coverage",
        "-missing",
        "-force",
        "-snapshots",
        "-storage",
        "-cleanup",
        "-cleanup-dry-run",
        "-pin",
        "-unpin",
        "-verify",
        "-resources",
        "-resource-history",
        "-cross-dataset",
        "-benchmark",
    ):
        assert "ablation" + suffix in help_text.stdout
    assert run("ablation-test", "--help").returncode == 0
    assert run("ablation-test", "-p unexpected").returncode != 0
    assert run("ablation-benchmark", args + " --benchmark-repetitions 0").returncode != 0
    assert run("ablation-benchmark", args + " --cleanup").returncode != 0
    marker = tmp_path / "unexpected"
    literal = '--classifier "$(shell touch unexpected) ; touch unexpected ; `touch unexpected`"'
    assert run("ablation-dry-run", args + " " + literal).returncode == 0
    assert not marker.exists()
