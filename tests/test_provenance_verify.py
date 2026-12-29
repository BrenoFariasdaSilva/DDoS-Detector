"""Validate the read-only Make and CLI contract with disposable records."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from Scripts.provenance_verify import main
from utils.provenance_store import publish, stable_digest


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)


def test_precedence_and_missing(capsys):
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "unknown"
    Path("config.yaml").write_text("provenance: {enabled: false, policy: strict, directory: missing}")
    assert main([]) == 1
    assert "incomplete" in capsys.readouterr().err
    assert main(["--provenance-policy", "compatibility"]) == 0
    assert json.loads(capsys.readouterr().out)["policy"] == "compatibility"
    assert not Path("missing").exists()


@pytest.mark.parametrize("text", ["provenance: {polciy: strict}", "provenance: [private", "false"])
def test_invalid_profile(text, capsys):
    assert main(["--config", "absent.yaml"]) == 2
    Path("config.yaml").write_text(text)
    assert main([]) == 2
    assert "private" not in capsys.readouterr().err


def test_make_verify(tmp_path):
    root = Path(__file__).resolve().parents[1]
    directory = tmp_path / "store $(shell touch injected) ; $HOME"
    start = dict(
        logical_id="0" * 64,
        attempt_id="a" * 32,
        producer="sensitive",
        schema_version=1,
        state="started",
        observed_at="2026-01-01T00:00:00Z",
        source={"entry_sha256": "c" * 64},
    )
    publish(directory, start)
    final = publish(
        directory,
        dict(
            start,
            state="completed",
            start_sha256=stable_digest(start),
            cache_hits=0,
            omitted=0,
            evidence=[dict(role=role, size=18, sha256="a" * 64) for role in ("input", "output")],
        ),
    )
    Path("custom config.yaml").write_text("provenance: {policy: compatibility, directory: missing}")

    def run(args):
        return subprocess.run(
            [
                "make",
                "-s",
                "-f",
                str(root / "Makefile"),
                "provenance-verify",
                f"PYTHON={sys.executable}",
                f"ARGS={args}",
            ],
            env={"HOME": str(tmp_path), "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=15,
        )

    args = f'--config "custom config.yaml" --provenance-policy strict --provenance-dir "{directory}"'
    result = run(args)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["completed"] == 1
    assert not Path("injected").exists()
    assert "sensitive" not in result.stdout
    final.chmod(0o600)
    final.write_text("sensitive")
    result = run(args)
    assert result.returncode != 0 and "sensitive" not in result.stderr
    assert run('"unclosed').returncode != 0
    assert not Path("Logs").exists()
