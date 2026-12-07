"""Early WGAN supervision follows the checkpoint and generation-journal switches."""

import ast
from pathlib import Path
import sys
from unittest.mock import patch


def _bootstrap():
    script_path = Path("wgangp.py").resolve()
    module = ast.parse(script_path.read_text(encoding="utf-8"))
    branch = next(
        node
        for node in module.body
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.FunctionDef) and child.name == "_wgangp_oom_recovery_allowed" for child in node.body
        )
    )
    predicate = next(child for child in branch.body if isinstance(child, ast.FunctionDef))
    scope = {"__name__": "__main__", "__file__": str(script_path)}
    exec(compile(ast.Module(body=[predicate], type_ignores=[]), str(script_path), "exec"), scope)
    return script_path, branch, scope["_wgangp_oom_recovery_allowed"]


def test_wgangp_oom_gate_uses_existing_recovery_switches(tmp_path):
    _, _, allowed = _bootstrap()
    assert allowed({}, ["--mode", "train"])
    assert allowed({}, [])
    assert allowed({}, ["--mode", "gen"])
    assert not allowed({}, ["--mode", "train", "--from_scratch"])
    assert not allowed({"wgangp": {"from_scratch": True}}, ["--mode", "train"])
    assert allowed({"wgangp": {"from_scratch": True}}, ["--mode", "gen"])
    assert not allowed({"generation": {"resume_unique_generation": False}}, ["--mode", "gen"])
    assert not allowed({}, ["--mode", "both", "--no-resume-unique-generation"])
    assert allowed({"generation": {"resume_unique_generation": False}}, ["--mode", "gen", "--resume-unique-generation"])
    assert not allowed({}, ["--config", str(tmp_path / "missing.yaml")])


def test_wgangp_bootstrap_uses_example_config_fallback(tmp_path, monkeypatch):
    script_path, branch, _ = _bootstrap()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script_path)])
    (tmp_path / "config.yaml.example").write_text("generation:\n  resume_unique_generation: false\n", encoding="utf-8")
    with patch("utils.oom_supervisor.capture_execution_context", side_effect=AssertionError("supervised")):
        exec(
            compile(ast.Module(body=[branch], type_ignores=[]), str(script_path), "exec"),
            {"__name__": "__main__", "__file__": str(script_path)},
        )


def test_wgangp_bootstrap_preserves_invalid_yaml_fallback(tmp_path, monkeypatch):
    script_path, branch, _ = _bootstrap()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script_path)])
    (tmp_path / "config.yaml").write_text("generation: [\n", encoding="utf-8")
    with patch("utils.oom_supervisor.capture_execution_context", side_effect=AssertionError("supervised")):
        exec(
            compile(ast.Module(body=[branch], type_ignores=[]), str(script_path), "exec"),
            {"__name__": "__main__", "__file__": str(script_path)},
        )
        (tmp_path / "config.yaml").write_text("invalid scalar\n", encoding="utf-8")
        exec(
            compile(ast.Module(body=[branch], type_ignores=[]), str(script_path), "exec"),
            {"__name__": "__main__", "__file__": str(script_path)},
        )
