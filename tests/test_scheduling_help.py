"""Verify classifier scheduling help against the offline group and effective policy."""

import argparse
from hashlib import sha256

import pytest

from classifiers.catalog import MODULES
from Scripts.help_arguments import render_arguments
from Scripts.help_scheduling import scheduling_notes
from Scripts.parser_metadata import snapshot
from utils import hpo_controls


def test_scheduling_group_help(capsys: pytest.CaptureFixture[str]) -> None:
    """Cover all seven actions, the negative adaptive spelling and complete YAML paths without printing."""
    parser = argparse.ArgumentParser(prog="scheduling", add_help=False)
    hpo_controls.add_arguments(parser)
    metadata = snapshot(parser)
    assert sha256(metadata.encode()).hexdigest() == "a505d97107f77a6f67b4ff66c85fd6619366ec2619d4bf85a64c286e41a5c34b"
    notes = scheduling_notes()
    section = render_arguments(parser, metadata, notes)
    assert len(notes) == len(parser._actions) == 7
    assert set(hpo_controls.FIELDS) == {action.dest for action in parser._actions}
    for action in parser._actions:
        assert all(flag in section for flag in action.option_strings)
        assert f"YAML: hyperparameters_optimization.execution.{action.dest}\n" in section
    assert "--no-adaptive-trials" in section
    assert section == render_arguments(parser, metadata, scheduling_notes())
    assert not any(capsys.readouterr())
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(parser, metadata, notes[:-1])


def test_scheduling_names() -> None:
    """Require public model names and accepted aliases to resolve to the documented scheduling keys."""
    text = " ".join(note.usage for note in scheduling_notes())
    for model, module in MODULES.items():
        assert model in text
        assert hpo_controls._canonical(module) == model
        for alias in hpo_controls._ALIASES.get(model, ()):
            assert alias in text and hpo_controls._canonical(alias) == model


def test_effective_scheduling_defaults() -> None:
    """Compare single-worker and concurrent defaults with the switch and budget explanations."""
    notes = {note.key[0]: note for note in scheduling_notes()}
    assert hpo_controls.controls({}, []) is None
    for workers, expected in [(1, None), (-1, -1), (2, -1)]:
        config = {"hyperparameters_optimization": {"execution": {"classifier_workers": workers}}}
        settings = hpo_controls.controls(config, [])
        assert settings is not None and settings["classifier_threads"] == expected
    assert "automatic workers" in notes["--classifier-threads"].default
    assert "128 MiB" in notes["--classifier-memory-budget-mb"].usage
    assert "serially" in notes["--adaptive-trials"].usage
    assert "n_jobs" in notes["--classifier-cpu-budget"].default
    assert "normalized model name" in notes["--trial-workers-by-model"].precedence
