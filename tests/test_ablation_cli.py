"""Check CLI and shared YAML resolution without invoking training entry points."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

import ablation
from utils.ablation.configuration import resolve


def test_precedence_and_selection(tmp_path: Path) -> None:
    """Override only explicit settings, including Boolean and repeated arguments."""
    config = tmp_path / "custom.yml"
    config.write_text("ablation:\n  filters: {runs: [7], classifiers: [Custom]}\n  matching: {strict: true}\n")
    settings = resolve(
        [
            "--config",
            str(config),
            "--runs",
            "2,41",
            "--augmentation-ratios",
            "0,.32",
            "--dataset-path",
            "one",
            "--dataset-path",
            "two",
            "--no-plots",
            "--studies",
            "per-class",
        ]
    )
    assert settings.runs == [2, 41] and settings.augmentation_ratios == [0.0, 0.32]
    assert settings.dataset_paths == ["one", "two"] and settings.classifiers == ["Custom"]
    assert settings.strict and not settings.generate_plots
    assert [k for k, v in settings.config["studies"].items() if v] == ["per_class"]


@pytest.mark.parametrize(
    "args",
    [
        ["--runs", "0"],
        ["--augmentation-ratios", "nan"],
        ["--studies", "bad"],
        ["--workers", "0"],
        ["--confidence-level", "1"],
    ],
)
def test_invalid_arguments(args, tmp_path: Path, monkeypatch) -> None:
    """Reject invalid scientific and execution controls."""
    monkeypatch.chdir(tmp_path)
    assert ablation.main(args) == 2


def test_default_and_explicit_roots(tmp_path: Path, monkeypatch, capsys) -> None:
    """Discover all available roots and honor narrower user input without runtime imports."""
    monkeypatch.chdir(tmp_path)
    for name in ("one", "second site"):
        stage = Path("Datasets") / name / "Stacking"
        stage.mkdir(parents=True)
        (stage / "example_Results.csv").write_text(
            "model_name,feature_set,execution_mode,accuracy\ncustom,all,combined_files,0.5\n"
        )
    assert ablation.main(["--dry-run"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 2
    assert ablation.main(["--dataset-path", "Datasets/second site", "--output-dir", "exports"]) == 0
    assert capsys.readouterr().out.startswith("Ablation completed")
    assert ablation.main(["--dataset-path", "Datasets/second site", "--output-dir", "exports", "--verbose"]) == 0
    assert json.loads(capsys.readouterr().out)["observations"] == 1
    assert not list((tmp_path / "Datasets").rglob("ablation"))
    assert len(list((tmp_path / "exports").rglob("manifest.json"))) == 1
    source = Path(ablation.__file__).parent
    script = f"""import sys
sys.path.insert(0,{str(source)!r})
from ablation import main
assert main(['--list-classifiers'])==0
assert not set(sys.modules).intersection({{'main','stacking','wgangp','torch','tensorflow'}})
"""
    subprocess.run([sys.executable, "-W", "error", "-c", script], check=True, capture_output=True)


def test_success_hook_is_opt_in(tmp_path: Path, monkeypatch, capsys) -> None:
    """Gate explicit post-processing without importing a recovery-sensitive entry point."""
    monkeypatch.chdir(tmp_path)
    args = ["--after-workflow", "--list-studies"]
    assert ablation.main(args) == 0 and not capsys.readouterr().out
    path = tmp_path / "config.yaml"
    path.write_text("ablation: {after_workflow: false}")
    assert ablation.main(args) == 0 and not capsys.readouterr().out
    path.write_text("ablation: {after_workflow: true}")
    assert ablation.main(args) == 0 and "augmentation" in capsys.readouterr().out


def test_combined_mode_migration(tmp_path: Path, monkeypatch) -> None:
    """Only configurations explicitly requesting compact output should select it."""
    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    assert resolve([]).combined_report_mode == "standard"
    for name in ("config.yaml", "config.yaml.example"):
        args = ["--config", str(root / name)]
        assert resolve(args).combined_report_mode == "compact"
        assert resolve([*args, "--combined-report-mode", "full"]).combined_report_mode == "full"
    Path("config.yaml").write_text("ablation: {reporting: {combined_report_mode: unspecified}}")
    with pytest.raises(ValueError, match="report mode"):
        resolve([])


def test_command_configuration_contract(tmp_path, monkeypatch):
    """Select one configuration, preserve historical modes and reject invalid repetitions."""
    import yaml

    root = Path(ablation.__file__).parent
    active, example = [
        yaml.safe_load((root / name).read_text())["ablation"] for name in ("config.yaml", "config.yaml.example")
    ]
    assert active == example
    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text("ablation: {reporting: {export_csv: false}, execution: {benchmark_repetitions: 9}}")
    selected = Path("explicit settings.yaml")
    selected.write_text("ablation: {execution: {benchmark_repetitions: 2, mode: disk}}")
    assert resolve([]).benchmark_repetitions == 9
    settings = resolve(["--config", str(selected)])
    assert settings.export_csv and settings.benchmark_repetitions == 2 and settings.execution_strategy == "disk"
    over = resolve(
        [
            "--config",
            str(selected),
            "--benchmark-repetitions",
            "1",
            "--benchmark",
            "--execution-mode",
            "combined_files",
            "--execution-strategy",
            "streaming",
            "--no-json",
            "--csv",
            "--no-markdown",
            "--plot-format",
            "svg",
            "--no-progress",
        ]
    )
    assert over.mode == "benchmark" and over.execution_modes == ["combined_files"]
    assert over.benchmark_repetitions == 1 and over.execution_strategy == "streaming"
    assert over.export_csv and not over.export_json and not over.export_markdown
    assert over.plot_formats == ["svg"] and not over.progress
    with pytest.raises(ValueError, match="repetitions"):
        resolve(["--benchmark-repetitions", "101"])


def test_benchmark_archive_selection(tmp_path, monkeypatch, capsys):
    """A filesystem output name must never filter matching archive dataset names."""
    from zipfile import ZipFile

    monkeypatch.chdir(tmp_path)
    with ZipFile("evidence.zip", "w") as handle:
        for name in ("reports", "other"):
            handle.writestr(
                f"{name}/Stacking/custom_Results.csv",
                "model_name,feature_set,execution_mode,accuracy\nexample,all,combined_files,0.5\n",
            )
    args = [
        "--benchmark",
        "--benchmark-repetitions",
        "1",
        "--no-plots",
        "--archive",
        "evidence.zip",
        "--output-dir",
        "reports",
    ]
    assert ablation.main(args) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["datasets"] == 2
    assert not Path("reports").exists()
    assert ablation.main([*args, "--exclude-dataset", "reports"]) == 0
    assert json.loads(capsys.readouterr().out)["runs"][0]["datasets"] == 1


def test_benchmark_requires_machine_output(tmp_path, monkeypatch, capsys):
    """Do not claim equivalence when both machine-readable formats are disabled."""
    monkeypatch.chdir(tmp_path)
    assert ablation.main(["--benchmark", "--no-json", "--no-csv"]) == 2
    assert "CSV or JSON" in capsys.readouterr().err


def test_verbose_precedence(tmp_path, monkeypatch):
    """Only explicit opt-in enables detailed analysis output."""
    monkeypatch.chdir(tmp_path)
    assert not resolve([]).verbose
    Path("config.yaml").write_text("ablation: {execution: {verbose: true}}")
    assert resolve([]).verbose and not resolve(["--no-verbose"]).verbose
    assert not resolve(["--quiet"]).verbose
    assert "verbose" not in resolve([]).config["execution"]


def test_empty_verbose_analysis(tmp_path, monkeypatch, capsys):
    """No datasets means zero JSON records, with the explanation on stderr."""
    monkeypatch.chdir(tmp_path)
    Path("Datasets").mkdir()
    assert ablation.main(["--verbose"]) == 0
    log = capsys.readouterr()
    assert not log.out and "No result artifacts found." in log.err
