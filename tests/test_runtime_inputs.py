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
    assert len(result.unresolved) == 105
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


def test_boot_fixture_evidence() -> None:
    """Keep the launcher's two references distinct and detect changed forwarding context."""
    root = Path(__file__).resolve().parents[1]
    path = "tests/test_boot_detach.py"
    sources = {path: (root / path).read_bytes()}

    def select(name: str) -> list[str]:
        """Read the exact decisions for the terminal sandbox without running a launcher."""
        text = (root / "Scripts" / name).read_text(encoding="utf-8")
        return [line for line in text.splitlines() if line.startswith(path + "\t")]

    mappings = "\n".join(select("embedded_sources.tsv"))
    rows = select("embedded_decisions.tsv")
    evidence = "\n".join(rows)
    result = embedded_inventory(sources, "checkout", mappings, evidence=evidence)
    result.require_complete()
    assert len(result.python) == 3
    for index in range(len(rows)):
        partial = "\n".join(rows[:index] + rows[index + 1 :])
        with pytest.raises(ValueError, match="unresolved"):
            embedded_inventory(sources, "checkout", mappings, evidence=partial).require_complete()
    with pytest.raises(ValueError, match="duplicate"):
        embedded_inventory(sources, "checkout", mappings, evidence=evidence + "\n" + rows[0])
    for edit in (
        sources[path].replace(b"REAL_PYTHON=sys.executable", b"REAL_PYTHON=other"),
        sources[path] + b"exec(x)",
    ):
        with pytest.raises(ValueError, match="stale"):
            embedded_inventory({path: edit}, "checkout", mappings, evidence=evidence)


def test_recovery_identity_origins() -> None:
    """Require every source of the parameterized identity comparison to remain verified."""
    root = Path(__file__).resolve().parents[1]
    host = "tests/test_recovery_source_compatibility.py"
    paths = {"main.py", "dataset_converter.py", "dataset_descriptor.py", "pca.py", "rfe.py"}
    sources = {path: (root / path).read_bytes() for path in paths | {host}}
    text = (root / "Scripts/embedded_decisions.tsv").read_text(encoding="utf-8")
    rows = [line for line in text.splitlines() if line.startswith(host + "\t")]
    assert len(rows) == 2
    for line in rows:
        references = line.split("\t")[4].split("|")
        assert len(references) == 8
        assert {item.split(":")[0] for item in references} == paths | {host}
    inputs = [line for line in text.splitlines() if line.partition("\t")[0] in paths]
    evidence = "\n".join([*inputs, *rows])
    embedded_inventory(sources, "checkout", "", evidence=evidence).require_complete()
    with pytest.raises(ValueError, match="unresolved"):
        partial = "\n".join([*inputs, rows[0]])
        embedded_inventory(sources, "checkout", "", evidence=partial).require_complete()
    for path in paths:
        changed = {**sources, path: sources[path] + b"\nnew_program()\n"}
        with pytest.raises(ValueError, match="stale"):
            embedded_inventory(changed, "checkout", "", evidence=evidence)


@pytest.mark.parametrize("host", ["ablation_cli", "example_inventory", "quality_targets"])
def test_parser_and_ablation_inputs(host: str) -> None:
    """Keep parser data distinct from programs and invalidate edits to either kind of host."""
    root = Path(__file__).resolve().parents[1]
    path = f"tests/test_{host}.py"
    sources = {path: (root / path).read_bytes()}

    def select(name: str) -> str:
        """Limit the input to complete rows for the selected fixture."""
        text = (root / "Scripts" / name).read_text(encoding="utf-8")
        return "\n".join(row for row in text.splitlines() if row.startswith(path + "\t"))

    mappings = select("embedded_sources.tsv")
    evidence = select("embedded_decisions.tsv")
    result = embedded_inventory(sources, "checkout", mappings, evidence=evidence)
    result.require_complete()
    assert len(result.python) == {"ablation_cli": 1, "example_inventory": 0, "quality_targets": 2}[host]
    with pytest.raises(ValueError, match="unresolved"):
        embedded_inventory(sources, "checkout", mappings).require_complete()
    with pytest.raises(ValueError, match="duplicate"):
        embedded_inventory(sources, "checkout", mappings, evidence=evidence + "\n" + evidence)
    for suffix in (b"\n", b"\nexec(payload)\n"):
        with pytest.raises(ValueError, match="stale"):
            embedded_inventory({path: sources[path] + suffix}, "checkout", mappings, evidence=evidence)
    if host == "ablation_cli":
        with pytest.raises(ValueError, match="unverified maintained sources"):
            embedded_inventory(sources, "checkout", "", evidence=evidence)
