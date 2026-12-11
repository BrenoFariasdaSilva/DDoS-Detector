"""Native recovery notices follow accepted state restoration, never mere discovery."""

import ast
from contextlib import nullcontext
from collections.abc import Callable
import copy
from pathlib import Path
import pickle
import sys
from types import SimpleNamespace
from typing import cast

import pytest

from utils import hpo_progress, oom_artifact, wgangp_checkpoints
from utils.stacking import notifications

ROOT = Path(__file__).resolve().parents[1]


def load_function(name, function_name, scope):
    tree = ast.parse((ROOT / name).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function_name)
    exec(compile(ast.Module(body=[copy.deepcopy(node)], type_ignores=[]), name, "exec"), scope)
    return scope[function_name]


@pytest.mark.parametrize("result_kind", ["valid", "wrong-component", "corrupt-bytes", "invalid-pickle"])
def test_pca_acknowledges_only_verified_deserialized_components(tmp_path, result_kind):
    checkpoint = tmp_path / "component.pkl"
    value = {"n_components": 2 if result_kind != "wrong-component" else 3, "score": 0.8}
    checkpoint.write_bytes(pickle.dumps(value) if result_kind != "invalid-pickle" else b"invalid pickle")
    oom_artifact.publish_completion(checkpoint, "original-run")
    if result_kind == "corrupt-bytes":
        checkpoint.write_bytes(b"corrupt bytes")
    notices = []
    scope = {
        "PCA_RECOVERY_IDENTITY": "original-run",
        "_pca_checkpoint": lambda _: checkpoint,
        "output_lock": lambda _: nullcontext(),
        "cleanup_staged": lambda _: None,
        "completed_matches": oom_artifact.completed_matches,
        "pickle": pickle,
        "record_validated_recovery": lambda *args: notices.append(args),
    }
    restore = load_function("pca.py", "_pca_load_checkpoint", scope)
    result = restore(2)
    assert (result is not None) == (result_kind == "valid")
    assert len(notices) == int(result_kind == "valid")
    if notices:
        assert notices[0] == (str(checkpoint), "Validated PCA component 2")


@pytest.mark.parametrize("phase", ["recovered", "durable", "refit", "reuse"])
@pytest.mark.parametrize("completed", [0, 2])
def test_hpo_native_progress_is_observed_without_an_optional_progress_callback(monkeypatch, phase, completed):
    notices = []
    monkeypatch.setattr(hpo_progress, "record_validated_recovery", lambda *args: notices.append(args))
    hpo_progress.emit_progress(None, hpo_progress.SearchProgress(phase, completed, 3, 0))
    assert len(notices) == int(completed > 0 and phase in {"recovered", "reuse"})


@pytest.mark.parametrize("failure", [None, "discriminator", "rng", "from-scratch"])
def test_wgan_training_acknowledgement_follows_complete_pair_and_rng_restore(tmp_path, monkeypatch, failure):
    source = tmp_path / "input.csv"
    checkpoint_dir = tmp_path / "checkpoints"
    checkpoint_dir.mkdir()
    generator = checkpoint_dir / "input_generator_epoch3.pt"
    generator.touch()
    discriminator = checkpoint_dir / "input_discriminator_epoch3.pt"
    events = []
    checkpoint = {
        "epoch": 3,
        "training_step": 30,
        "rng_state": {"python": "py", "numpy": "np", "torch": SimpleNamespace(cpu=lambda: "cpu"), "cuda": []},
    }

    def restore_discriminator(*_args):
        if failure == "discriminator":
            raise ValueError("invalid paired discriminator")
        events.append("discriminator restored")

    def restore_rng(_state):
        if failure == "rng":
            raise ValueError("invalid saved RNG")
        events.append("CPU RNG restored")

    runtime = SimpleNamespace(
        Path=Path,
        BackgroundColors=SimpleNamespace(GREEN="", CYAN="", YELLOW=""),
        Style=SimpleNamespace(RESET_ALL=""),
        resolve_flow_checkpoint_directory=lambda *_args, **_kwargs: checkpoint_dir,
        select_finite_saved_pair=lambda *_args: (generator, discriminator),
        load_and_restore_generator_state=lambda *_args: (checkpoint, 3),
        checkpoint_training_duration=lambda *_args: 1,
        normalize_recorded_training_duration=lambda duration: duration,
        restore_metrics_from_checkpoint_or_json=lambda *_args: ({"loss": [1]}, 29, True),
        load_and_restore_discriminator_state=restore_discriminator,
        regenerate_missing_training_plot=lambda *_args: None,
        random=SimpleNamespace(setstate=lambda _: events.append("Python RNG restored")),
        np=SimpleNamespace(random=SimpleNamespace(set_state=lambda _: events.append("NumPy RNG restored"))),
        torch=SimpleNamespace(set_rng_state=restore_rng),
    )
    monkeypatch.setattr(wgangp_checkpoints, "record_validated_recovery", lambda *_args: events.append("acknowledged"))
    args = SimpleNamespace(from_scratch=failure == "from-scratch", csv_path=str(source))

    def command():
        return wgangp_checkpoints.resume_from_checkpoint(
            args, {}, SimpleNamespace(type="cpu"), None, None, None, None, None, {}, 0, 0, _runtime=runtime
        )

    if failure in {"discriminator", "rng"}:
        with pytest.raises(RuntimeError, match="Checkpoint resume failed"):
            command()
        assert "acknowledged" not in events
    else:
        metrics, epoch, step = command()
        if failure == "from-scratch":
            assert not events and (metrics, epoch, step) == ({}, 0, 0)
        else:
            assert events == [
                "discriminator restored",
                "Python RNG restored",
                "NumPy RNG restored",
                "CPU RNG restored",
                "acknowledged",
            ]
            assert (metrics, epoch, step) == ({"loss": [1]}, 3, 30)


@pytest.mark.parametrize("valid", [False, True])
def test_stacking_cached_result_acknowledgement_follows_successful_native_composition(monkeypatch, valid):
    notices = []
    monkeypatch.setattr(notifications, "record_validated_recovery", lambda *args: notices.append(args))

    def metric(*_args):
        if not valid:
            raise ValueError("invalid recovered metric")
        return 0.8

    def command():
        return notifications.build_cached_telegram_result_messages(
            {"experiment_run": 1, "elapsed_time_s": 2},
            "Full Features",
            "Toy",
            None,
            False,
            "SeparateFiles",
            BackgroundColors=SimpleNamespace(CYAN="", GREEN=""),
            Style=SimpleNamespace(RESET_ALL=""),
            build_telegram_combination_header=lambda *_args, **_kwargs: "Run 1 / Toy / Full Features",
            calculate_execution_time=str,
            format_result_value=str,
            resolve_result_metric_float=metric,
        )

    if valid:
        assert "Recovered saved result" in command()[1]
        assert notices == [("Full Features/Toy", "Run 1 / Toy / Full Features")]
    else:
        with pytest.raises(ValueError, match="invalid recovered metric"):
            command()
        assert not notices


@pytest.mark.parametrize("raises", [False, True])
def test_native_notification_adapters_ignore_results_and_isolate_failures(monkeypatch, raises):
    calls = []

    def callback(*args):
        calls.append(args)
        if raises:
            raise RuntimeError("notification infrastructure unavailable")
        return "must not become a scientific result"

    monkeypatch.setitem(
        sys.modules,
        "utils.oom_notifications",
        SimpleNamespace(
            notify_native_progress=callback,
            notify_recovery_completed=callback,
        ),
    )
    assert cast(Callable[..., object], oom_artifact.record_validated_recovery)("checkpoint", "progress") is None
    assert cast(Callable[..., object], oom_artifact.record_recovery_completion)() is None
    assert calls == [("checkpoint", "progress"), ()]


def test_stacking_reports_completion_only_after_successful_native_finalization():
    tree = ast.parse((ROOT / "stacking.py").read_text())
    occurrences = []
    for parent in ast.walk(tree):
        body = getattr(parent, "body", None)
        if not isinstance(body, list):
            continue
        for index, statement in enumerate(body):
            if (
                isinstance(statement, ast.Expr)
                and isinstance(statement.value, ast.Call)
                and isinstance(statement.value.func, ast.Name)
                and statement.value.func.id == "record_recovery_completion"
            ):
                assert index > 0
                previous = body[index - 1]
                assert isinstance(previous, ast.Assign) and isinstance(previous.targets[0], ast.Name)
                assert previous.targets[0].id == "normal_completion" and isinstance(previous.value, ast.Constant)
                assert previous.value.value is True
                occurrences.append(statement)
    assert len(occurrences) == 1
