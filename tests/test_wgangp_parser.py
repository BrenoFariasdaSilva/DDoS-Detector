"""Characterize WGAN-GP's native argument boundary before YAML resolution, supervision or training."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest

from Scripts.parser_metadata import snapshot
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "45d6b40274f320b034aba6c3c88a11cd2b30183aacf1c9e3014122d8c0ce8ffa"
_METADATA = "844dc85e4b23f74acdbadcf81d1e0fc3b15395b3a290665b78e017dcf76690df"


@pytest.fixture
def generator(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Extract only the pinned WGAN-GP objective tuple and parser, binding real shared recovery declarations."""
    path = Path(__file__).resolve().parents[1] / "wgangp.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review WGAN-GP objective names and parser source before extracting definitions")
    selected = [node for node in ast.parse(data).body if node.lineno in (2052, 3826)]
    objectives, parser = selected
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
    exec(compile(ast.Module(body=[parser], type_ignores=[]), path.name, "exec"), scope)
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
