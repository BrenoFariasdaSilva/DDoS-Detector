"""Characterize WGAN-GP's native argument boundary before YAML resolution, supervision or training."""

import argparse
import ast
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from Scripts.help_arguments import Note, _argument
from Scripts.parser_metadata import snapshot
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "45d6b40274f320b034aba6c3c88a11cd2b30183aacf1c9e3014122d8c0ce8ffa"
_METADATA = "844dc85e4b23f74acdbadcf81d1e0fc3b15395b3a290665b78e017dcf76690df"


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Bind native parsing and core overrides to temporary argv and a scratch directory restored by monkeypatch."""
    path = Path(__file__).resolve().parents[1] / "wgangp.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review WGAN-GP objective names and parser source before extracting definitions")
    selected = [node for node in ast.parse(data).body if node.lineno in (2052, 3826, 4060)]
    objectives, parser, core = selected
    assert isinstance(core, ast.FunctionDef) and core.name == "apply_core_cli_overrides"
    assert isinstance(objectives, ast.Assign) and isinstance(objectives.value, ast.Tuple)
    assert isinstance(parser, ast.FunctionDef) and parser.name == "parse_args"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [path.name])
    captured: list[argparse.ArgumentParser] = []

    def record(**kwargs: Any) -> argparse.ArgumentParser:
        """Collect each native WGAN-GP parser before it consumes the isolated command line."""
        captured.append(argparse.ArgumentParser(**kwargs))
        return captured[-1]

    forbidden = Mock(side_effect=AssertionError("unexpected WGAN-GP startup or notification"))
    scope: dict[str, Any] = {
        "__name__": "wgangp",
        "Dict": dict,
        "OPTIONAL_GENERATOR_OBJECTIVES": ast.literal_eval(objectives.value),
        "argparse": SimpleNamespace(ArgumentParser=record, BooleanOptionalAction=argparse.BooleanOptionalAction),
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "maybe_supervise": forbidden,
        "send_exception_via_telegram": forbidden,
        "initialize_logger": forbidden,
        "load_configuration": forbidden,
        "train": forbidden,
        "generate": forbidden,
        "main": forbidden,
        "captured": captured,
    }
    exec(compile(ast.Module(body=[parser, core], type_ignores=[]), path.name, "exec"), scope)
    return SimpleNamespace(**scope)


def test_wgangp_declarations(generator: SimpleNamespace) -> None:
    """Pin ordered metadata, absent provenance fields and native unset values independently of worker defaults."""
    args = generator.parse_args()
    parser = generator.captured[0]
    assert generator.OPTIONAL_GENERATOR_OBJECTIVES == ("mmd", "diversity", "classification")
    assert len(parser._actions) == 75
    assert sum(len(action.option_strings) for action in parser._actions) == 91
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    assert args.config is args.mode is args.boot_recovery is args.auto_restart_on_oom is None
    assert args.force_regenerate_samples is args.only_missing_augmented is args.resume_unique_generation is None
    assert args.verbose is args.force_cpu is args.no_sound is args.from_scratch is False
    assert not {"provenance_enabled", "provenance_policy", "provenance_dir"}.intersection(vars(args))
    parser.set_defaults(resume_unique_generation=False)
    assert sha256(snapshot(parser).encode()).hexdigest() != _METADATA


@pytest.mark.parametrize("mode", ["train", "gen", "both"])
def test_wgangp_modes(generator: SimpleNamespace, mode: str) -> None:
    """Check repeated modes, paths with spaces, variable lists and objective weights without opening inputs."""
    sys.argv.extend(["--mode=both", "--mode", mode, "--csv_path", "datasets/training file.csv"])
    sys.argv.extend(["--feature_cols", "packet size", "rate", "--g_hidden", "64", "32"])
    sys.argv.extend(["--fidelity-batch-size=0", "--mmd-fidelity-weight=0", "--diversity-fidelity-weight=0.25"])
    sys.argv.extend(
        ["--classification-fidelity-weight=1", "--critic-execution=primary", "--no-coalesce-critic-forwards"]
    )
    args = generator.parse_args()
    assert args.mode == mode and args.csv_path == "datasets/training file.csv"
    assert args.feature_cols == ["packet size", "rate"] and args.g_hidden == [64, 32]
    assert args.fidelity_batch_size == 0 and args.coalesce_critic_forwards is False
    assert args.critic_execution == "primary"
    assert args.mmd_fidelity_weight == 0 and args.diversity_fidelity_weight == 0.25
    assert args.classification_fidelity_weight == 1


@pytest.mark.parametrize("force", ["--force_new_samples", "--force_regenerate_samples", "--force-regenerate-samples"])
def test_wgangp_generation_aliases(generator: SimpleNamespace, force: str) -> None:
    """Exercise positive aliases, ordered explicit opt-outs and values left for later semantic validation."""
    sys.argv[1:] = [
        force,
        "--only_missing_augmented",
        "--max_duplicate_refill_rounds=4",
        "--max-duplicate-refill-rounds=0",
        "--distribution-diagnostic-rows=1",
        "--epochs=-1",
        "--resume-unique-generation",
    ]
    args = generator.parse_args()
    assert args.force_regenerate_samples is args.only_missing_augmented is args.resume_unique_generation is True
    assert args.max_duplicate_refill_rounds == 0 and args.distribution_diagnostic_rows == 1 and args.epochs == -1
    sys.argv.extend(["--no-force-regenerate-samples", "--no_only_missing_augmented", "--no-resume-unique-generation"])
    sys.argv.extend(["--no-auto-restart-on-oom", "--disable-provenance", "--oom-max-restart-attempts=0"])
    args = generator.parse_args()
    assert args.force_regenerate_samples is args.only_missing_augmented is args.resume_unique_generation is False
    assert args.auto_restart_on_oom is args.provenance_enabled is False
    assert type(args.oom_max_restart_attempts) is int and args.oom_max_restart_attempts == 0


@pytest.mark.parametrize(
    "argv",
    [
        ["--mode=generate"],
        ["--critic-execution=parallel"],
        ["--feature_cols"],
        ["--epochs=1.5"],
        ["--classification-fidelity-weight=invalid"],
        ["--boot-recovery=always"],
        ["--auto-restart-on-oom", "--no-auto-restart-on-oom"],
        ["--enable-provenance", "--disable-provenance"],
        ["--unknown"],
    ],
)
def test_wgangp_rejections(generator: SimpleNamespace, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    """Require native usage errors before WGAN-GP can enter configuration or send any notification."""
    sys.argv[1:] = argv
    with pytest.raises(SystemExit) as rejected:
        generator.parse_args()
    assert rejected.value.code == 2
    assert "wgangp.py: error:" in capsys.readouterr().err


def _render_notes(parser: argparse.ArgumentParser, flags: tuple[str, ...], notes: tuple[Note, ...]) -> dict[str, str]:
    """Match a staged family to native order and reject missing precedence before rendering each action."""
    actions = [action for action in parser._actions if action.option_strings[0] in flags]
    assert tuple(action.option_strings[0] for action in actions) == flags
    assert tuple(note.key for note in notes) == tuple((flag,) for flag in flags)
    formatter = argparse.HelpFormatter(parser.prog, width=100)
    pages = {}
    for flag, action, note in zip(flags, actions, notes, strict=True):
        with pytest.raises(ValueError, match="missing argument detail"):
            _argument(formatter, action, replace(note, precedence=""))
        pages[flag] = "\n".join(_argument(formatter, action, note))
    return pages


def test_input_guidance(generator: SimpleNamespace) -> None:
    """Require all launch notes in native order with real configuration keys and independently reviewed content."""
    from Scripts.help_wgangp_inputs import input_notes

    generator.parse_args()
    parser = generator.captured[0]
    flags = (
        "-h",
        "--config",
        "--process-name",
        "--verbose",
        "--no_sound",
        "--mode",
        "--csv_path",
        "--label_col",
        "--feature_cols",
        "--out_dir",
        "--logs_dir",
    )
    notes = input_notes()
    pages = _render_notes(parser, flags, notes)
    for flag, key in zip(
        flags,
        (
            "--help",
            "config.yaml.example",
            "wgangp.process_name",
            "execution.verbose",
            "sound.enabled",
            "wgangp.mode",
            "wgangp.csv_path",
            "wgangp.label_col",
            "wgangp.feature_cols",
            "paths.out_dir",
            "paths.logs_dir",
        ),
        strict=True,
    ):
        assert key in pages[flag]
    for index in range(len(notes)):
        with pytest.raises(AssertionError):
            _render_notes(parser, flags, notes[:index] + notes[index + 1 :])
    digest = sha256("\n".join(pages.values()).encode()).hexdigest()
    assert digest == "6735decc65f76d30e2c5a9922513ce8ef7a22f57e3539d73cd9f73ba880bcdde"


def test_input_overrides(generator: SimpleNamespace) -> None:
    """Verify omitted flags leave YAML intact and later CLI fields replace earlier preset values."""
    from utils.process_name import resolve_runtime_process_name

    overrides: dict[str, Any] = {}
    generator.apply_core_cli_overrides(generator.parse_args(), overrides)
    assert not overrides
    sys.argv[1:] = [
        "--mode",
        "both",
        "--csv_path",
        "preset.csv",
        "--mode",
        "gen",
        "--csv_path",
        "my data/input.csv",
        "--feature_cols",
        "old",
        "--feature_cols",
        "packet size",
        "rate",
        "--label_col",
        "Class",
        "--process-name",
        " trial A ",
        "--verbose",
        "--no_sound",
        "--logs_dir",
        "run logs",
        "--out_dir",
        "models",
        "--config",
        "trial settings.yaml",
    ]
    args = generator.parse_args()
    generator.apply_core_cli_overrides(args, overrides)
    assert args.config == "trial settings.yaml"
    assert overrides == {
        "wgangp": {
            "mode": "gen",
            "csv_path": "my data/input.csv",
            "feature_cols": ["packet size", "rate"],
            "label_col": "Class",
        },
        "execution": {"verbose": True},
        "sound": {"enabled": False},
        "paths": {"out_dir": "models", "logs_dir": "run logs"},
    }
    settings = {"runtime": {"process_name": "second"}, "wgangp": {"process_name": "fourth"}}
    assert resolve_runtime_process_name(args.process_name, "wgangp.py", config=settings) == "trial A"
    assert resolve_runtime_process_name(None, "wgangp.py", config=settings) == "second"
    with pytest.raises(ValueError):
        resolve_runtime_process_name(" ", "wgangp.py", config=settings)
