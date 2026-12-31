"""Verify reviewed runtime and maintenance script inputs without launching them."""

from pathlib import Path

import pytest

from Scripts.embedded_inventory import embedded_inventory
from Scripts.source_inventory import tracked_paths


def test_runtime_inputs() -> None:
    """Check every non-test operand and retain pending test fixtures during rollout."""
    root = Path(__file__).resolve().parents[1]
    sources = {p: (root / p).read_bytes() for p in tracked_paths(root) if p.endswith((".py", ".pyi"))}
    mappings = (root / "Scripts/embedded_sources.tsv").read_text(encoding="utf-8")
    evidence = (root / "Scripts/embedded_decisions.tsv").read_text(encoding="utf-8")
    result = embedded_inventory(sources, "checkout", mappings, evidence=evidence)
    assert not [location for location in result.unresolved if not location.path.startswith("tests/")]
    assert len(result.unresolved) == 248
    assert sum(site.kind == "Module" and not site.path.startswith("tests/") for site in result.python) == 8


def test_runtime_evidence_changes() -> None:
    """Keep the dashboard probe and its caller bound to the reviewed snapshot."""
    root = Path(__file__).resolve().parents[1]
    path = "Dashboards/environment.py"
    sources = {path: (root / path).read_bytes()}

    def records(name: str) -> str:
        """Select only catalogue rows belonging to the dashboard environment module."""
        text = (root / "Scripts" / name).read_text(encoding="utf-8")
        return "\n".join(row for row in text.splitlines() if row.startswith(path + "\t"))

    mapping = records("embedded_sources.tsv")
    evidence = records("embedded_decisions.tsv")
    embedded_inventory(sources, "checkout", mapping, evidence=evidence).require_complete()
    with pytest.raises(ValueError, match="unresolved"):
        embedded_inventory(sources, "checkout", mapping).require_complete()
    with pytest.raises(ValueError, match="duplicate"):
        embedded_inventory(sources, "checkout", mapping, evidence=evidence + "\n" + evidence)
    for edited in (sources[path].replace(b"import sys", b"import os"), sources[path] + b"\nexec(payload)\n"):
        with pytest.raises(ValueError, match="stale"):
            embedded_inventory({path: edited}, "checkout", mapping, evidence=evidence)
