"""Exercise baseline help using a minimal checkout with no application dependencies."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

from Scripts.help_main import options, section
from Scripts.help_probe import state


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Copy only offline helpers and fail immediately on an operational import."""
    source = Path(__file__).resolve().parents[1]
    root = tmp_path / "offline checkout"
    for name in (
        "main.py",
        "pca.py",
        "utils/pca_cli.py",
        "Scripts/help_pca.py",
        "rfe.py",
        "utils/rfe_cli.py",
        "Scripts/help_rfe.py",
        "extratrees.py",
        "Scripts/help_extratrees.py",
        "utils/extratrees_cli.py",
        "genetic_algorithm.py",
        "Scripts/help_ga.py",
        "utils/ga_cli.py",
        "hyperparameters_optimization.py",
        "Scripts/help_search.py",
        "Scripts/help_scheduling.py",
        "utils/hpo_cli.py",
        "utils/hpo_controls.py",
        "utils/stacking/__init__.py",
        "utils/stacking/target_resolution.py",
        "utils/label_detection.py",
        "classifiers/__init__.py",
        "classifiers/catalog.py",
        "dataset_converter.py",
        "Scripts/help_converter.py",
        "utils/converter_cli.py",
        "dataset_descriptor.py",
        "Scripts/help_descriptor.py",
        "utils/descriptor_cli.py",
        "Scripts/help_main.py",
        "Scripts/help_arguments.py",
        "Scripts/help_pages.py",
        "Scripts/help_recovery.py",
        "Scripts/parser_metadata.py",
        "utils/__init__.py",
        "utils/baseline_cli.py",
        "utils/oom_policy.py",
        "utils/boot_policy.py",
        "utils/provenance_options.py",
    ):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((source / name).read_bytes())
    for name in ("setproctitle", "utils/oom_supervisor", "telegram_bot", "numpy"):
        (root / f"{name}.py").write_text(
            '"Reject imports before help exits."\nraise RuntimeError("unexpected operational import")\n',
            encoding="utf-8",
        )
    (root / "config.yaml").write_bytes(b"\xff")
    return root


def invoke(root: Path, *args: str, script: str = "main.py") -> subprocess.CompletedProcess[str]:
    """Ignore interpreter environment overrides and site packages while allowing bytecode writes."""
    before = state(root)
    result = subprocess.run(
        [sys.executable, "-ES", script, *args],
        cwd=root,
        env={
            key: value
            for key, value in os.environ.items()
            if key.upper() in {"SYSTEMROOT", "COLUMNS", "LANG", "LC_ALL", "LC_MESSAGES"}
        },
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert before == state(root)
    return result


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_standalone_help(checkout: Path, flag: str) -> None:
    """Print native usage and the reviewed argument section without reading configuration."""
    result = invoke(checkout, flag)
    assert result.returncode == 0 and not result.stderr
    mixed = invoke(checkout, "--config", "missing.yaml", flag)
    assert (mixed.returncode, mixed.stdout, mixed.stderr) == (0, result.stdout, "")
    arguments = options()
    assert result.stdout == arguments.parser.format_help() + "\nArgument details\n" + section(arguments) + "\n"


@pytest.mark.parametrize("argv", [("--config", "--help"), ("--help=value",)])
def test_invalid_help(checkout: Path, argv: tuple[str, ...]) -> None:
    """Reject missing values and malformed help flags before any operational import."""
    result = invoke(checkout, *argv)
    assert result.returncode == 2 and not result.stdout
    assert argv[0].split("=")[0] in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("flag", ["-h", "--help", "--hel", "-vh", "-hfoo"])
def test_converter_help(checkout: Path, flag: str) -> None:
    """Check normal, abbreviated and grouped help without worker dependencies."""
    from Scripts import help_converter

    result = invoke(checkout, "--config", "missing.yaml", flag, script="dataset_converter.py")
    assert result.returncode == 0 and not result.stderr
    args = help_converter.options()
    assert result.stdout == args.parser.format_help() + "\nArgument details\n" + help_converter.section(args) + "\n"


@pytest.mark.parametrize("argv", [("--config", "--help"), ("--help=value",)])
def test_invalid_converter_help(checkout: Path, argv: tuple[str, ...]) -> None:
    """Keep argument errors offline and on stderr."""
    result = invoke(checkout, *argv, script="dataset_converter.py")
    assert result.returncode == 2 and not result.stdout
    assert "error:" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_descriptor_help(checkout: Path, flag: str) -> None:
    """Render every descriptor setting before naming the process or opening configuration."""
    from Scripts import help_descriptor

    result = invoke(checkout, "--config", "missing.yaml", flag, script="dataset_descriptor.py")
    assert result.returncode == 0 and not result.stderr
    args = help_descriptor.options()
    assert result.stdout == args.parser.format_help() + "\nArgument details\n" + help_descriptor.section(args) + "\n"


@pytest.mark.parametrize("flag", ["-h=value", "--help=value"])
def test_invalid_descriptor_help(checkout: Path, flag: str) -> None:
    """Reject help values without entering analysis."""
    result = invoke(checkout, flag, script="dataset_descriptor.py")
    assert result.returncode == 2 and not result.stdout
    assert "help takes no value" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("flag", ["-h", "--help", "--h", "--he", "--hel", "-hh"])
def test_search_discovery(checkout: Path, flag: str) -> None:
    """Print native search usage and all reviewed settings before runtime imports or file writes."""
    from Scripts import help_search

    args = help_search.options()
    expected = args.parser.format_help() + "\nArgument details\n" + help_search.section(args) + "\n"
    for prefix in ((), ("--config", "config.yaml", "--models", "Decision Tree")):
        result = invoke(checkout, *prefix, flag, script="hyperparameters_optimization.py")
        assert result.returncode == 0 and not result.stderr
        assert result.stdout == expected


@pytest.mark.parametrize(
    "argv", [("--config", "--help"), ("--help=value",), ("-h=value",), ("--he=value",), ("--", "--help")]
)
def test_invalid_search_discovery(checkout: Path, argv: tuple[str, ...]) -> None:
    """Reject malformed requests before any search, supervisor, naming or logging setup."""
    result = invoke(checkout, *argv, script="hyperparameters_optimization.py")
    assert result.returncode == 2 and not result.stdout
    assert "error:" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("flag", ["-h", "--help", "--he", "--hel", "-hh"])
def test_feature_search_discovery(checkout: Path, flag: str) -> None:
    """Show every GA setting before process initialization, even with explicit input paths."""
    from Scripts import help_ga

    args = help_ga.options()
    expected = args.parser.format_help() + "\nArgument details\n" + help_ga.section(args) + "\n"
    for prefix in ((), ("--config", "config.yaml", "--csv-path", "missing.csv", "--no-resume")):
        result = invoke(checkout, *prefix, flag, script="genetic_algorithm.py")
        assert result.returncode == 0 and not result.stderr
        assert result.stdout == expected


@pytest.mark.parametrize(
    "argv", [("--h",), ("--config", "--help"), ("--help=value",), ("-h=value",), ("--he=value",), ("--", "--help")]
)
def test_invalid_feature_search_discovery(checkout: Path, argv: tuple[str, ...]) -> None:
    """Reject malformed requests and the ambiguous hybrid budget prefix without starting the worker."""
    result = invoke(checkout, *argv, script="genetic_algorithm.py")
    assert result.returncode == 2 and not result.stdout
    assert "error:" in result.stderr and "Traceback" not in result.stderr


@pytest.mark.parametrize("script", ["extratrees.py", "pca.py", "rfe.py"])
@pytest.mark.parametrize("flag", ["-h", "--help", "--h", "--he", "--hel", "-hh"])
def test_selector_discovery(checkout: Path, script: str, flag: str) -> None:
    """Show the complete selector page before supervisor, naming or dataset access."""
    from Scripts import help_extratrees, help_pca, help_rfe

    guidance, switch = {
        "extratrees.py": (help_extratrees, "--combined-files"),
        "pca.py": (help_pca, "--no-scale_data"),
        "rfe.py": (help_rfe, "--caching_enabled=false"),
    }[script]
    args = guidance.options()
    expected = args.parser.format_help() + "\nArgument details\n" + guidance.section(args) + "\n"
    for prefix in ((), ("--config", "config.yaml", "--dataset_path", "missing data.csv", switch)):
        result = invoke(checkout, *prefix, flag, script=script)
        assert result.returncode == 0 and not result.stderr
        assert result.stdout == expected


@pytest.mark.parametrize("script", ["extratrees.py", "pca.py", "rfe.py"])
@pytest.mark.parametrize(
    "argv", [("--config", "--help"), ("--help=value",), ("-h=value",), ("--he=value",), ("--", "--help")]
)
def test_invalid_selector_discovery(checkout: Path, script: str, argv: tuple[str, ...]) -> None:
    """Reject missing values, malformed help and separated tokens without operational imports."""
    result = invoke(checkout, *argv, script=script)
    assert result.returncode == 2 and not result.stdout
    assert "error:" in result.stderr and "Traceback" not in result.stderr
