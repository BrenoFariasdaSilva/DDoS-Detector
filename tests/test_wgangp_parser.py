"""Characterize WGAN-GP's native argument boundary before YAML resolution, supervision or training."""

import argparse
import ast
from dataclasses import replace
from hashlib import sha256
import math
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
    """Isolate parsing and settings with a fake device adapter, temporary argv and a scratch working directory."""
    path = Path(__file__).resolve().parents[1] / "wgangp.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review WGAN-GP objective names and parser source before extracting definitions")
    module = ast.parse(data)
    objectives = next(node for node in module.body if node.lineno == 2052)
    assert isinstance(objectives, ast.Assign) and isinstance(objectives.value, ast.Tuple)
    expected = {
        2044: "resolve_fidelity_batch_size",
        2057: "resolve_optional_generator_weights",
        3826: "parse_args",
        4060: "apply_core_cli_overrides",
        4101: "apply_training_and_model_cli_overrides",
        4171: "apply_generation_and_data_cli_overrides",
        4454: "safe_float",
        5632: "select_wgangp_device",
        5673: "active_wgangp_cuda_devices",
    }
    selected: list[ast.stmt] = []
    for node in module.body:
        if node.lineno in expected:
            assert isinstance(node, ast.FunctionDef) and node.name == expected[node.lineno]
            selected.append(node)
    assert len(selected) == len(expected)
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
        "Any": Any,
        "List": list,
        "torch": SimpleNamespace(cuda=Mock(), device=Mock()),
        "math": math,
        "OPTIONAL_GENERATOR_OBJECTIVES": ast.literal_eval(objectives.value),
        "argparse": SimpleNamespace(ArgumentParser=record, BooleanOptionalAction=argparse.BooleanOptionalAction),
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
        "maybe_supervise": forbidden,
        "send_exception_via_telegram": forbidden,
        "initialize_logger": forbidden,
        "load_configuration": forbidden,
        "validate_diagnostic_rows": forbidden,
        "train": forbidden,
        "generate": forbidden,
        "main": forbidden,
        "captured": captured,
    }
    exec(compile(ast.Module(body=selected, type_ignores=[]), path.name, "exec"), scope)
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


def _verified_pages(
    parser: argparse.ArgumentParser, flags: tuple[str, ...], notes: tuple[Note, ...], expected: str
) -> dict[str, str]:
    """Check the full reviewed text of one action family and prove every single omission is detected."""
    pages = _render_notes(parser, flags, notes)
    for index in range(len(notes)):
        with pytest.raises(AssertionError):
            _render_notes(parser, flags, notes[:index] + notes[index + 1 :])
    digest = sha256("\n".join(pages.values()).encode()).hexdigest()
    assert digest == expected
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
    pages = _verified_pages(parser, flags, notes, "6735decc65f76d30e2c5a9922513ce8ef7a22f57e3539d73cd9f73ba880bcdde")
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


def test_training_guidance(generator: SimpleNamespace) -> None:
    """Bind all eleven training notes, including generated objective names, to the native declaration order."""
    from Scripts.help_wgangp_training import training_notes

    generator.parse_args()
    parser = generator.captured[0]
    flags = (
        "--epochs",
        "--batch_size",
        "--fidelity-batch-size",
        "--mmd-fidelity-weight",
        "--diversity-fidelity-weight",
        "--classification-fidelity-weight",
        "--critic_steps",
        "--lr",
        "--beta1",
        "--beta2",
        "--lambda_gp",
    )
    notes = training_notes()
    pages = _verified_pages(parser, flags, notes, "b9f21cf1af9b655aa3a15bcf667c34978c79b45c842bc2369393fe562294a571")
    for flag in flags:
        assert "training." + flag[2:].replace("-", "_") in pages[flag]


def test_training_overrides(generator: SimpleNamespace) -> None:
    """Preserve omission, CLI batch authority and explicit zero weights independently of hardware scaling."""
    overrides: dict[str, Any] = {}
    generator.apply_training_and_model_cli_overrides(generator.parse_args(), overrides)
    assert not overrides
    sys.argv[1:] = [
        "--epochs=12",
        "--epochs=24",
        "--batch_size=16",
        "--fidelity-batch-size=8",
        "--mmd-fidelity-weight=0",
        "--diversity-fidelity-weight=1",
        "--classification-fidelity-weight=0.25",
        "--critic_steps=2",
        "--lr=0.001",
        "--beta1=0",
        "--beta2=0.9",
        "--lambda_gp=0",
    ]
    generator.apply_training_and_model_cli_overrides(generator.parse_args(), overrides)
    assert overrides == {
        "training": {
            "epochs": 24,
            "batch_size": 16,
            "batch_size_cli_override": True,
            "fidelity_batch_size": 8,
            "mmd_fidelity_weight": 0.0,
            "diversity_fidelity_weight": 1.0,
            "classification_fidelity_weight": 0.25,
            "critic_steps": 2,
            "lr": 0.001,
            "beta1": 0.0,
            "beta2": 0.9,
            "lambda_gp": 0.0,
        }
    }
    assert generator.resolve_optional_generator_weights(overrides) == {
        "diversity_fidelity_weight": 1.0,
        "classification_fidelity_weight": 0.25,
    }


def test_fidelity_boundaries(generator: SimpleNamespace) -> None:
    """Reject unsupported sizes and nonfinite or negative weights before any objective can draw samples."""
    resolve = generator.resolve_fidelity_batch_size
    weights = generator.resolve_optional_generator_weights
    assert resolve({}) == 0 and weights({}) == {}
    for size in (0, 8, 1024):
        assert resolve({"training": {"fidelity_batch_size": size}}) == size
    for invalid in (-1, 1, 7, 1025, True, 8.0):
        with pytest.raises(ValueError, match="fidelity_batch_size"):
            resolve({"training": {"fidelity_batch_size": invalid}})
    for name in generator.OPTIONAL_GENERATOR_OBJECTIVES:
        key = name + "_fidelity_weight"
        with pytest.raises(ValueError, match="--fidelity-batch-size"):
            weights({"training": {key: 1.0, "fidelity_batch_size": 0}})
        for value in (True, -0.1, math.inf, math.nan):
            with pytest.raises(ValueError, match=key):
                weights({"training": {key: value, "fidelity_batch_size": 8}})


def test_runtime_guidance(generator: SimpleNamespace) -> None:
    """Verify worker settings and launch warnings for all runtime switches in native order."""
    from Scripts.help_wgangp_runtime import runtime_notes

    generator.parse_args()
    parser = generator.captured[0]
    flags = (
        "--seed",
        "--save_every",
        "--log_interval",
        "--sample_batch",
        "--force_cpu",
        "--gpu",
        "--use_amp",
        "--compile",
        "--critic-execution",
        "--coalesce-critic-forwards",
        "--from_scratch",
    )
    notes = runtime_notes()
    pages = _verified_pages(parser, flags, notes, "9e811f598fe0997fb4d1dbb7abed6fab7d8634af01ec56ea7ed8b51c22846b24")
    for flag in flags:
        section = "wgangp" if flag in {"--seed", "--force_cpu", "--gpu", "--from_scratch"} else "training"
        assert section + "." + flag[2:].replace("-", "_") in pages[flag]


def test_runtime_override_order(generator: SimpleNamespace) -> None:
    """Keep zero and explicit opt-outs separate from absence when Make presets precede user options."""
    sys.argv[1:] = [
        "--use_amp",
        "--compile",
        "--from_scratch",
        "--seed=0",
        "--gpu=1",
        "--gpu=0",
        "--force_cpu",
        "--save_every=2",
        "--log_interval=3",
        "--sample_batch=0",
        "--critic-execution=legacy",
        "--coalesce-critic-forwards",
        "--no-coalesce-critic-forwards",
    ]
    args = generator.parse_args()
    overrides: dict[str, Any] = {}
    generator.apply_core_cli_overrides(args, overrides)
    generator.apply_training_and_model_cli_overrides(args, overrides)
    assert overrides["wgangp"] == {"seed": 0, "gpu": 0, "force_cpu": True, "from_scratch": True}
    assert overrides["training"] == {
        "use_amp": True,
        "compile": True,
        "save_every": 2,
        "log_interval": 3,
        "sample_batch": 0,
        "critic_execution": "legacy",
        "coalesce_critic_forwards": False,
    }


@pytest.mark.parametrize(
    ("flags", "visible", "selected", "active"),
    [
        ([], 2, 0, [0, 1]),
        (["--gpu=1"], 2, 1, [1]),
        (["--gpu=5"], 2, 0, [0]),
        (["--gpu=0"], 0, None, []),
        (["--force_cpu", "--gpu=1"], 2, None, []),
    ],
)
def test_runtime_selection(
    generator: SimpleNamespace, flags: list[str], visible: int, selected: int | None, active: list[int]
) -> None:
    """Record device selection and active indices with a simulated CUDA adapter even for out-of-range pins."""
    sys.argv[1:] = flags
    args = generator.parse_args()
    cuda = generator.torch.cuda
    cuda.is_available.return_value = bool(visible)
    cuda.device_count.return_value = visible
    device = generator.torch.device.return_value
    device.type = "cpu" if selected is None else "cuda"
    device.index = selected
    assert generator.select_wgangp_device(args) is device
    generator.torch.device.assert_called_once_with("cpu" if selected is None else f"cuda:{selected}")
    assert args._selected_cuda_gpu == selected
    if selected is None:
        cuda.set_device.assert_not_called()
    else:
        cuda.set_device.assert_called_once_with(selected)
    assert generator.active_wgangp_cuda_devices(args, device) == active


def test_invalid_pin_before_cpu_selection(generator: SimpleNamespace) -> None:
    """Preserve negative GPU rejection before forced CPU fallback or device access."""
    sys.argv[1:] = ["--force_cpu", "--gpu=-1"]
    with pytest.raises(ValueError, match="nonnegative"):
        generator.select_wgangp_device(generator.parse_args())
    generator.torch.cuda.is_available.assert_not_called()


def test_model_guidance(generator: SimpleNamespace) -> None:
    """Match all eight topology notes to the native parser and distinguish the two embedding settings."""
    from Scripts.help_wgangp_model import model_notes

    generator.parse_args()
    flags = (
        "--latent_dim",
        "--g_hidden",
        "--g_embed_dim",
        "--n_resblocks",
        "--g_leaky_relu_alpha",
        "--d_hidden",
        "--d_embed_dim",
        "--d_leaky_relu_alpha",
    )
    pages = _verified_pages(
        generator.captured[0], flags, model_notes(), "0dce03041d24e78d87c066dd0399df27635a530a90b28b9e5cae2d859282688c"
    )
    for flag, key in zip(
        flags,
        (
            "generator.latent_dim",
            "generator.hidden_dims",
            "generator.embed_dim",
            "generator.n_resblocks",
            "generator.leaky_relu_alpha",
            "discriminator.hidden_dims",
            "discriminator.embed_dim",
            "discriminator.leaky_relu_alpha",
        ),
        strict=True,
    ):
        assert key in pages[flag]
    assert "generator.embed_dim" in pages["--d_embed_dim"]


def test_model_section_overrides(generator: SimpleNamespace) -> None:
    """Keep distinct parsed embedding values, ordered hidden lists and explicit zero residual count and slopes."""
    sys.argv[1:] = [
        "--latent_dim=64",
        "--g_hidden",
        "9",
        "--g_hidden",
        "32",
        "128",
        "--g_embed_dim=12",
        "--n_resblocks=0",
        "--g_leaky_relu_alpha=0",
        "--d_hidden",
        "128",
        "32",
        "--d_embed_dim=40",
        "--d_leaky_relu_alpha=0.25",
    ]
    overrides: dict[str, Any] = {}
    generator.apply_training_and_model_cli_overrides(generator.parse_args(), overrides)
    assert overrides == {
        "generator": {
            "latent_dim": 64,
            "hidden_dims": [32, 128],
            "embed_dim": 12,
            "n_resblocks": 0,
            "leaky_relu_alpha": 0.0,
        },
        "discriminator": {"hidden_dims": [128, 32], "embed_dim": 40, "leaky_relu_alpha": 0.25},
    }


def test_shared_embedding_width() -> None:
    """Check the actual namespace and constructor expressions without importing PyTorch or building models."""
    path = Path(__file__).resolve().parents[1] / "wgangp.py"
    tree = ast.parse(path.read_bytes())
    namespace = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ConfigNamespace")
    assignments = [
        ast.unparse(node.value)
        for node in ast.walk(namespace)
        if isinstance(node, ast.Assign) and any(ast.unparse(target) == "self.embed_dim" for target in node.targets)
    ]
    assert assignments == ["int(cfg.get('generator', {}).get('embed_dim', 32))"]
    for name, expected in (
        ("create_models_and_optimizers", {"Generator": "args.g_hidden", "Discriminator": "args.d_hidden"}),
        ("build_and_load_generator", {"Generator": "args.g_hidden"}),
    ):
        factory = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)
        calls = [
            node
            for node in ast.walk(factory)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in expected
        ]
        assert len(calls) == len(expected)
        assert {ast.unparse(call.func) for call in calls} == set(expected)
        for call in calls:
            arguments = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
            assert arguments["embed_dim"] == "args.embed_dim"
            assert arguments["hidden_dims"] == expected[ast.unparse(call.func)]


def test_sampling_guidance(generator: SimpleNamespace) -> None:
    """Require sample requests and inverse flags in declaration order with the real generation keys."""
    from Scripts.help_wgangp_sampling import sampling_notes

    generator.parse_args()
    flags = (
        "--checkpoint",
        "--n_samples",
        "--force-regenerate-samples",
        "--only-missing-augmented",
        "--no-only-missing-augmented",
        "--no-force-regenerate-samples",
        "--gen_label",
        "--out_file",
        "--gen_batch_size",
    )
    pages = _verified_pages(
        generator.captured[0],
        flags,
        sampling_notes(),
        "5012931fd160db4cfd8f17b5611f7483db8dcae5a2ed3d3fa1ff8edca261cfc1",
    )
    for flag in flags:
        key = "label" if flag == "--gen_label" else flag.removeprefix("--").removeprefix("no-").replace("-", "_")
        assert "generation." + key in pages[flag]
    assert "--force_new_samples" in pages["--force-regenerate-samples"]


def test_sample_cli_overrides(generator: SimpleNamespace) -> None:
    """Keep omission distinct from explicit zeros and resolve opposing aliases by their last occurrence."""
    overrides: dict[str, Any] = {}
    write = generator.apply_generation_and_data_cli_overrides
    write(generator.parse_args(), overrides)
    assert not overrides
    sys.argv[1:] = [
        "--n_samples=1000",
        "--n_samples=0",
        "--checkpoint",
        "run A/input.pt",
        "--gen_label=0",
        "--out_file",
        "run A/sample.csv",
        "--gen_batch_size=8",
        "--force_new_samples",
        "--only_missing_augmented",
    ]
    write(generator.parse_args(), overrides)
    assert overrides == {
        "generation": {
            "checkpoint": "run A/input.pt",
            "n_samples": 0.0,
            "label": 0,
            "out_file": "run A/sample.csv",
            "gen_batch_size": 8,
            "force_regenerate_samples": True,
            "only_missing_augmented": True,
        }
    }
    sys.argv.extend(["--no-only-missing-augmented", "--no_force_regenerate_samples"])
    write(generator.parse_args(), overrides)
    assert overrides["generation"]["only_missing_augmented"] is False
    assert overrides["generation"]["force_regenerate_samples"] is False


@pytest.mark.parametrize(
    ("request_size", "label", "expected"),
    [(0.0, None, []), (0.5, None, [0, 1, 1]), (1.0, 0, [0, 0, 0]), (2.9, 1, [1, 1])],
)
def test_sample_allocation(
    generator: SimpleNamespace, request_size: float, label: int | None, expected: list[int]
) -> None:
    """Distinguish per-class flooring from total rounding and truncate absolute counts without random draws."""
    from functools import partial

    import numpy as np

    from utils import wgangp_sampling as sampling

    runtime = SimpleNamespace(
        math=math,
        safe_float=generator.safe_float,
        np=SimpleNamespace(array=np.array, int64=np.int64),
        BackgroundColors=SimpleNamespace(CYAN="", GREEN=""),
        Style=SimpleNamespace(RESET_ALL=""),
    )
    runtime.calculate_generated_count_from_ratio = partial(
        sampling.calculate_generated_count_from_ratio, _runtime=runtime
    )
    encoder = Mock()
    encoder.inverse_transform.return_value = ["fixture"]
    args = SimpleNamespace(n_samples=request_size, label=label)
    counts, labels, total = sampling.compute_generation_counts_and_labels(
        args, {}, {0: 3, 1: 5}, encoder, 2, _runtime=runtime
    )
    assert labels.tolist() == expected and total == len(expected)
    if request_size > 1:
        assert counts is None
    else:
        assert counts == {key: expected.count(key) for key in (0, 1) if label is None or label == key}


def test_quality_guidance(generator: SimpleNamespace) -> None:
    """Check all quality controls and generated switches against worker declarations and override locations."""
    from Scripts.help_wgangp_quality import quality_notes

    generator.parse_args()
    flags = (
        "--distribution-diagnostic-rows",
        "--preserve-source-precision",
        "--max-duplicate-refill-rounds",
        "--max-duplicate-draw-multiplier",
        "--duplicate-refill-batch-rows",
        "--quality-recovery-max-draw-rows-per-class",
        "--quality-recovery-max-draw-multiplier",
        "--historical-training-time-s",
        "--resume-unique-generation",
        "--quality-recovery-dynamic-draw-budget",
    )
    pages = _verified_pages(
        generator.captured[0],
        flags,
        quality_notes(),
        "596c8bd67e3bdee0dfc1fb3259e995f0e29611278712edcc224a6fcc4edfbd3e",
    )
    for index, flag in enumerate(flags):
        namespace = "quality." if index < 2 else "generation."
        assert namespace + flag[2:].replace("-", "_") in pages[flag]


def test_quality_overrides(generator: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> None:
    """Retain explicit zero and false in the last setting while leaving omitted settings to YAML."""
    from utils.wgangp_distribution_quality import validate_diagnostic_rows

    write = generator.apply_generation_and_data_cli_overrides
    monkeypatch.setitem(write.__globals__, "validate_diagnostic_rows", validate_diagnostic_rows)
    overrides: dict[str, Any] = {}
    write(generator.parse_args(), overrides)
    assert not overrides
    sys.argv[1:] = [
        "--distribution-diagnostic-rows=2",
        "--distribution-diagnostic-rows=0",
        "--preserve-source-precision",
        "--no-preserve-source-precision",
        "--max-duplicate-refill-rounds=1",
        "--max_duplicate_refill_rounds=4",
        "--max-duplicate-draw-multiplier=1.5",
        "--duplicate_refill_batch_rows=7",
        "--quality-recovery-max-draw-rows-per-class=10",
        "--quality_recovery_max_draw_multiplier=2.5",
        "--historical_training_time_s=0.25",
        "--resume-unique-generation",
        "--no-resume-unique-generation",
        "--quality-recovery-dynamic-draw-budget",
        "--no-quality-recovery-dynamic-draw-budget",
    ]
    write(generator.parse_args(), overrides)
    assert overrides == {
        "quality": {"distribution_diagnostic_rows": 0, "preserve_source_precision": False},
        "generation": {
            "max_duplicate_refill_rounds": 4,
            "max_duplicate_draw_multiplier": 1.5,
            "duplicate_refill_batch_rows": 7,
            "quality_recovery_max_draw_rows_per_class": 10,
            "quality_recovery_max_draw_multiplier": 2.5,
            "historical_training_time_s": 0.25,
            "resume_unique_generation": False,
            "quality_recovery_dynamic_draw_budget": False,
        },
    }


@pytest.mark.parametrize("rows", [-1, 0, 1, 2, 2048, 2049])
def test_diagnostic_limits(generator: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, rows: int) -> None:
    """Enforce the disabled sentinel and both endpoints before recording an audit override."""
    from utils.wgangp_distribution_quality import validate_diagnostic_rows

    write = generator.apply_generation_and_data_cli_overrides
    monkeypatch.setitem(write.__globals__, "validate_diagnostic_rows", validate_diagnostic_rows)
    sys.argv[1:] = [f"--distribution-diagnostic-rows={rows}"]
    args = generator.parse_args()
    overrides: dict[str, Any] = {}
    if rows in (0, 2, 2048):
        write(args, overrides)
        assert overrides == {"quality": {"distribution_diagnostic_rows": rows}}
    else:
        with pytest.raises(ValueError, match="distribution_diagnostic_rows"):
            write(args, overrides)
        assert not overrides


def test_draw_ceilings() -> None:
    """Distinguish the adaptive refill ceiling from scaled and fixed per-class recovery allowances."""
    from utils.wgangp_generation_resume import adaptive_refill_limit, recovery_draw_budget

    settings = {"max_draw_rows": 10, "draw_multiplier": 2.5, "dynamic_draw_budget": True}
    assert recovery_draw_budget(5, settings) == 13
    settings["dynamic_draw_budget"] = False
    assert recovery_draw_budget(5, settings) == 10
    assert recovery_draw_budget(3, settings) == 8
    assert adaptive_refill_limit(1, 10, 12, 20, 10, 2, 100) == 9
    assert adaptive_refill_limit(64, 10, 12, 20, 10, 2, 23) == 5


def test_data_guidance(generator: SimpleNamespace) -> None:
    """Bind data options to the generation, loader and dataset keys used by the worker."""
    from Scripts.help_wgangp_data import data_notes

    generator.parse_args()
    flags = ("--feature_dim", "--num_workers", "--remove_zero_variance", "--no_remove_zero_variance")
    pages = _verified_pages(
        generator.captured[0], flags, data_notes(), "aae5919cd03ebad792c017aaa5ff13fdcf78dcf6ebb03b83ba5856187836db89"
    )
    assert "generation.feature_dim" in pages["--feature_dim"]
    assert "dataloader.num_workers" in pages["--num_workers"]
    for flag in flags[2:]:
        assert "dataset.remove_zero_variance" in pages[flag]


@pytest.mark.parametrize(
    ("flags", "remove"),
    [
        (["--remove_zero_variance"], True),
        (["--no_remove_zero_variance"], False),
        (["--remove_zero_variance", "--no_remove_zero_variance"], False),
        (["--no_remove_zero_variance", "--remove_zero_variance"], False),
    ],
)
def test_data_precedence(generator: SimpleNamespace, flags: list[str], remove: bool) -> None:
    """Negative filtering wins in either order and zero workers retains the explicit CLI marker."""
    overrides: dict[str, Any] = {}
    write = generator.apply_generation_and_data_cli_overrides
    write(generator.parse_args(), overrides)
    assert not overrides
    sys.argv[1:] = ["--feature_dim=5", "--feature_dim=7", "--num_workers=1", "--num_workers=0", *flags]
    write(generator.parse_args(), overrides)
    assert overrides == {
        "generation": {"feature_dim": 7},
        "dataloader": {"num_workers": 0, "num_workers_cli_override": True},
        "dataset": {"remove_zero_variance": remove},
    }


def test_staged_generator_inventory(generator: SimpleNamespace) -> None:
    """Match every action and spelling, including shared recovery options, before enabling public routes."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_wgangp import wgangp_notes

    generator.parse_args()
    parser = generator.captured[0]
    metadata = snapshot(parser)
    assert sha256(metadata.encode()).hexdigest() == _METADATA
    notes = wgangp_notes()
    assert len(notes) == 75
    assert [note.key for note in notes] == [(action.option_strings[0],) for action in parser._actions]
    page = render_arguments(parser, metadata, notes)
    spellings = {flag for action in parser._actions for flag in action.option_strings}
    assert len(spellings) == 91
    invocations = [line.split("  ", 1)[0] for line in page.splitlines() if line.startswith("-")]
    assert len(invocations) == len(notes)
    grouped = [action for group in parser._action_groups for action in group._group_actions]
    for action, invocation in zip(grouped, invocations, strict=True):
        assert action.option_strings == [word.rstrip(",") for word in invocation.split() if word.startswith("-")]
    assert "wgangp.oom_recovery.enabled" in page
    assert "wgangp.boot_recovery.policy" in page
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(parser, metadata, notes[:1] + notes[2:])
    parser.set_defaults(num_workers=0)
    with pytest.raises(ValueError, match="parser metadata differs"):
        render_arguments(parser, metadata, notes)
