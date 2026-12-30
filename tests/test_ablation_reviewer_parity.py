"""Compare the shipped nested fixture with direct CSV replay across private roots."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

from Scripts import reproduction
from utils.ablation.incremental import _snapshot


def run(root: Path, home: Path) -> dict:
    """Use only the chosen tree, even when invoked from a development environment."""
    home.mkdir()
    env = dict(
        os.environ,
        HOME=str(home),
        PYTHONPATH="",
        ARGS="",
        PYTHONNOUSERSITE="1",
        MPLCONFIGDIR=str(home / "mpl"),
        XDG_CACHE_HOME=str(home / "cache"),
    )
    # Nested Make must not inherit the outer ablation-test selection flags.
    for key in ("MAKEFLAGS", "MFLAGS", "MAKEOVERRIDES"):
        env.pop(key, None)
    if root == reproduction.ROOT:
        (home / "direct.yaml").write_text("{}\n")
        env["ARGS"] = "--config " + shlex.quote(str(home / "direct.yaml"))
    output = subprocess.check_output(
        ["make", "--no-print-directory", "demo-analysis", f"PYTHON_CMD={sys.executable}"], cwd=root, env=env, text=True
    )
    result = json.loads(output)
    assert result["fixture"] == "synthetic" and result["plan_coverage"] == "unknown"
    assert Path(result["report"]).is_relative_to(home)
    return result


def evidence(report: str) -> dict:
    """Bind each run-local identity to its physical CSV rows before comparing pairs."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        snapshot = _snapshot(Path(report), pool)
    rows = {}
    identities = {}
    for row in snapshot.table("Observations"):
        key = tuple(sorted((o["source"], o["digest"], o["number"]) for o in row["origins"]))
        assert key and key not in rows and row["identity"] not in identities
        identities[row["identity"]] = key
        rows[key] = {k: v for k, v in row.items() if k not in ("identity", "cache_family", "origins")}
    assert len(rows) == 2 and sum(map(len, rows)) == 3
    (effect,) = snapshot.table("Effects")
    (pair,) = effect["pairs"]
    assert effect["grade"] == "B" and effect["Sample Count"] == 1 and effect["Mean"] == 0.125
    reference = identities[pair["reference"]]
    candidate = identities[pair["candidate"]]
    assert rows[candidate]["accuracy"] - rows[reference]["accuracy"] == effect["Mean"]
    return dict(
        observations=rows,
        reference=reference,
        candidate=candidate,
        run=pair["run"],
        effect={k: v for k, v in effect.items() if k not in ("dataset", "pairs")},
        availability=snapshot.table("Metric_Availability"),
        sources=snapshot.table("Source_Files"),
    )


def test_reviewer_replay_matches_checkout(tmp_path, monkeypatch):
    """Require equal scientific evidence without assuming identical attempt IDs."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = tmp_path / "review.yaml"
    config.write_text("{}\n")
    flags = ["--config", str(config)]
    creation = reproduction.run([reproduction.CREATE, *flags])
    tree = tmp_path / "review tree"
    verified = reproduction.run([reproduction.VERIFY, *flags, "--reproduction-extract", str(tree)])
    assert verified["sha256"] == creation["sha256"]
    original = run(reproduction.ROOT, tmp_path / "direct")
    copy = run(tree, tmp_path / "extracted")
    assert original["report"] != copy["report"]
    for key in ("records", "observations", "duplicates", "missing_weighted_f1", "effects", "files"):
        assert original[key] == copy[key]
    assert evidence(original["report"]) == evidence(copy["report"])
