"""Scheduling configuration through the HPO parser, YAML loader and Make target."""

from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

import hyperparameters_optimization as hpo
from utils.hpo_controls import controls

ROOT = Path(__file__).resolve().parents[1]
SECTION = "hyperparameters_optimization"


def resolved(args="", config=None):
    """Resolve the public argument and YAML layers using production validation."""
    parsed = hpo.build_cli_parser().parse_args(shlex.split(args))
    cfg = hpo.deep_merge(hpo.get_default_config(), config or {})
    hpo.validate_hyperopt_config(hpo.apply_cli_overrides_to_cfg(cfg, parsed))
    return controls(cfg, cfg[SECTION]["enabled_models"])


def test_legacy_and_explicit_single_worker():
    """Preserve the legacy path until the user explicitly selects a scheduling option."""
    assert resolved() is None
    for template in ("config.yaml", "config.yaml.example"):
        assert resolved(config=hpo.load_config_file(str(ROOT / template))) is None
    assert resolved("--classifier-workers 1")["classifier_threads"] is None
    assert resolved("--classifier-threads=-1")["classifier_workers"] == 1
    assert resolved("--classifier-threads=-1")["classifier_threads"] == -1
    assert resolved("--classifier-workers=4")["classifier_threads"] == -1


@pytest.mark.parametrize("budget", [8, -1, -2])
@pytest.mark.parametrize("separator", ["=", " "])
def test_automatic_allocation_arguments(budget, separator):
    """Accept sentinel values in both separated and equals-style arguments."""
    values = resolved(
        f"--classifier-workers{separator}-1 --classifier-cpu-budget{separator}{budget}"
        f" --classifier-threads{separator}-1"
    )
    assert values == {
        "classifier_workers": -1,
        "classifier_cpu_budget": budget,
        "classifier_threads": -1,
        "classifier_threads_by_model": {},
        "classifier_memory_budget_mb": None,
    }


def test_yaml_and_cli_merge_after_canonicalization(tmp_path):
    """Merge per-model requests without mutating the original profile."""
    path = tmp_path / "profile.yaml"
    path.write_text("""hyperparameters_optimization:
  execution:
    classifier_workers: 4
    classifier_cpu_budget: 8
    classifier_threads: 1
    classifier_threads_by_model:
      random_forest: 3
      XGBoost: 3
    classifier_memory_budget_mb: 4096
""")
    file_cfg = hpo.load_config_file(str(path))
    values = resolved(config=file_cfg)
    assert values["classifier_threads_by_model"] == {"Random Forest": 3, "XGBoost": 3}
    assert values["classifier_threads"] == 1
    assert values["classifier_memory_budget_mb"] == 4096
    changed = resolved(
        '--classifier-workers=2 --classifier-threads -1 --classifier-threads-by-model "Random Forest=-1" '
        '--classifier-threads-by-model="KNN=2" --classifier-memory-budget-mb=2048',
        file_cfg,
    )
    assert changed == {
        "classifier_workers": 2,
        "classifier_cpu_budget": 8,
        "classifier_threads": -1,
        "classifier_threads_by_model": {"Random Forest": -1, "XGBoost": 3, "KNN": 2},
        "classifier_memory_budget_mb": 2048,
    }
    assert resolved(config=file_cfg) == values


@pytest.mark.parametrize(
    "setting",
    [
        "classifier_workers: false",
        "classifier_workers: -2",
        "classifier_workers: 0",
        "classifier_workers: 2.5",
        "classifier_workers: 1\n    classifier_workers: 2",
        "classifier_threads: -2",
        "classifier_threads: null",
        "classifier_cpu_budget: -3",
        "classifier_cpu_budget: true",
        "classifier_cpu_budget: '2'",
        "classifier_memory_budget_mb: 0",
        "classifier_memory_budget_mb: -1",
        "trial_workers_by_model: {MLP: -1}",
        "trial_workers_by_model: {MLP: false}",
        "trial_workers_by_model: {MLP: 2, MLP: 3}",
        "trial_workers_by_model: {MLP: 1, neural_net: 2}",
        "classifier_threads_by_model: []",
        "classifier_threads_by_model: {KNN: false}",
        "classifier_threads_by_model: {KNN: -2}",
        "classifier_threads_by_model: {KNN: 1, KNN: 2}",
        "classifier_threads_by_model: {Random Forest: 1, random-forest: 2}",
        "classifier_threads_by_model: {XGB: 1, XGBoost: 2}",
        "classifier_threads_by_model: {Missing: 3}",
        "classifier_threads_by_model: {Decision Tree: 3}",
    ],
)
def test_invalid_yaml(tmp_path, setting):
    """Reject malformed and duplicate YAML settings before model construction."""
    path = tmp_path / "invalid.yaml"
    path.write_text(f"{SECTION}:\n  execution:\n    {setting}\n")
    with pytest.raises(ValueError):
        resolved(config=hpo.load_config_file(str(path)))


@pytest.mark.parametrize(
    "args",
    [
        "--trial-workers-by-model MLP=-1",
        "--trial-workers-by-model MLP=0",
        "--trial-workers-by-model MLP=1.5",
        "--classifier-workers -2",
        "--classifier-cpu-budget=0",
        "--classifier-threads -2",
        "--classifier-memory-budget-mb=-1",
        "--classifier-threads-by-model KNN",
        "--classifier-threads-by-model KNN=-2",
        "--classifier-threads-by-model KNN=2.5",
        "--classifier-threads-by-model KNN=1=2",
        "--classifier-threads-by-model =2",
    ],
)
def test_cli_rejects_invalid_counts(args):
    """Reject values outside the domain for the selected option."""
    with pytest.raises(SystemExit) as error:
        resolved(args)
    assert error.value.code == 2


@pytest.mark.parametrize(
    "args,reason",
    [
        ("--classifier-threads-by-model MLP=2 --classifier-threads-by-model neural_net=1", "Duplicate"),
        ("--models KNN --classifier-threads-by-model SVM=1", "disabled"),
        ("--classifier-cpu-budget=2 --classifier-threads 3", "exceeds"),
        ("--classifier-cpu-budget 2 --classifier-threads-by-model XGBoost=3", "exceeds"),
    ],
)
def test_cli_conflicts(args, reason):
    """Reject inconsistent requests after merging the enabled model list."""
    with pytest.raises(ValueError, match=reason):
        resolved(args)


def test_ambiguous_alias(monkeypatch):
    """Fail closed if catalog aliases cease to identify a unique model."""
    monkeypatch.setitem(hpo.hpo_controls.MODULES, "Another", "knn")
    with pytest.raises(ValueError, match="ambiguous"):
        resolved("--classifier-threads-by-model KNN=2")


def test_lightweight_help(tmp_path):
    """Keep help available without scientific dependencies."""
    result = subprocess.run(
        [sys.executable, "-S", str(ROOT / "hyperparameters_optimization.py"), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    for key in hpo.hpo_controls.FIELDS:
        assert "--" + key.replace("_", "-") in result.stdout


@pytest.mark.skipif(sys.platform == "win32" or not shutil.which("make"), reason="Requires POSIX make recipe")
def test_make_passes_quoted_classifier_names(tmp_path):
    """Check shell quoting through the production Make recipe."""
    # Exercise the real shell expansion while substituting only the service boundary.
    launcher = tmp_path / "launcher"
    launcher.write_text(
        '#!/bin/sh\nset -eu\n[ "$1 $2" = "-m utils.service_setup" ]\n'
        'case "$3" in\nprepare-experiment) exit 0;;\nrun-experiment) shift 3; printf "%s\\n" "$@" > args;;\n'
        '*) exit 1;;\nesac\n'
    )
    launcher.chmod(0o700)
    args = (
        '--target-column "Observed class" --classifier-workers 4 --classifier-cpu-budget=-2 --classifier-threads -1 '
        '--classifier-threads-by-model "Random Forest=3" --classifier-threads-by-model "XGBoost=3"'
    )
    subprocess.run(
        [
            "make",
            "-f",
            str(ROOT / "Makefile"),
            "-o",
            "experiment-dependencies",
            "hyperparameters_optimization",
            f"PYTHON={launcher}",
            "CLEAR_CMD=:",
            "DETACH=",
            f"ARGS={args}",
        ],
        cwd=tmp_path,
        capture_output=True,
        check=True,
    )
    script, *forwarded = (tmp_path / "args").read_text().splitlines()
    assert script == "./hyperparameters_optimization.py"
    assert forwarded == shlex.split(args)
    assert resolved(shlex.join(forwarded))["classifier_threads_by_model"] == {"Random Forest": 3, "XGBoost": 3}


def test_trial_caps_merge_by_classifier():
    """CLI aliases replace only matching YAML caps and leave thread controls independent."""
    key = "trial_workers_by_model"
    cfg = {SECTION: {"execution": {key: {"MLP": 2, "Logistic Regression": 3}}}}
    result = resolved("--trial-workers-by-model logistic_regression=4 --trial-workers-by-model knn=1", cfg)
    assert result[key] == {"Logistic Regression": 4, "MLP (Neural Net)": 2, "KNN": 1}


@pytest.mark.parametrize("value", ["unknown=3", "MLP=2 --trial-workers-by-model neural_net=1"])
def test_invalid_trial_caps(value):
    """Reject unknown classifiers and duplicate canonical names."""
    with pytest.raises(ValueError):
        resolved("--trial-workers-by-model " + value)


def test_adaptive_controls():
    """Require an explicit concurrent limit and honor both boolean CLI choices over YAML."""
    key = "adaptive_trials"
    options = {"trial_workers_by_model": {"mlp": 2}, key: True}
    cfg = {SECTION: {"execution": options}}
    assert resolved("--no-adaptive-trials") is None
    assert resolved(config=cfg)[key]
    assert key not in resolved("--adaptive-trials --no-adaptive-trials", cfg)
    assert resolved("--no-adaptive-trials --adaptive-trials --trial-workers-by-model mlp=4")[key]
    with pytest.raises(ValueError, match="above one"):
        resolved("--adaptive-trials")
    with pytest.raises(ValueError, match="boolean"):
        resolved(config={SECTION: {"execution": {key: "true"}}})
