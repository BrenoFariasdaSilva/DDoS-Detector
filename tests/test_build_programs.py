"""Verify build input ownership and diagnostics on literal program text."""

from pathlib import Path

import pytest

from Scripts.build_programs import build_sites, workflow_sites
from Scripts.workflow_inventory import workflow_programs

ROOT = Path(__file__).resolve().parents[1]


def test_make_templates() -> None:
    """Record each module once and block unreviewed substitutions in a tool invocation."""
    source = (ROOT / "Makefile").read_text(encoding="utf-8")
    bindings, examples = build_sites("Makefile", source, "revision")
    assert {binding.name for binding in bindings} >= {"TRACKED_PYTHON", "CHECK_PYTHON"}
    assert [example.site.kind for example in examples] == ["Module"] * 6
    with pytest.raises(ValueError, match="unsupported Make program references"):
        build_sites("Makefile", source.replace("CHECK_PYTHON,ruff", "CHECK_PYTHON,other"), "revision")


def test_historical_make_inputs() -> None:
    """Accept the pre-help build inputs while rejecting changes to executable log setup."""
    source = (ROOT / "Makefile").read_text(encoding="utf-8")
    before, pages = source.split("# Begin generated operation help\n")
    generated, after = pages.split("# End generated operation help\n")
    assert "LOG_DIR" in generated
    previous = before + after
    for version in (previous, source):
        _, examples = build_sites("Makefile", version, "revision")
        assert len(examples) == 6
        with pytest.raises(ValueError, match="unsupported Make program references"):
            build_sites("Makefile", version.replace("LOG_DIR := ./Logs", "LOG_DIR := ./Other"), "revision")


def test_render_alias() -> None:
    """Bind the interpreter alias to the single reviewed workflow step."""
    path = ".github/workflows/table-images.yml"
    steps = workflow_programs(path, (ROOT / path).read_text(encoding="utf-8"))
    step = next(w for w in steps if w.job == "render" and w.step == 3)
    (example,) = workflow_sites(step, "revision")
    assert example.site.kind == "Module"
    with pytest.raises(ValueError, match="changed renderer"):
        workflow_sites(step._replace(source=step.source.replace("venv/bin/python", "other")), "revision")
