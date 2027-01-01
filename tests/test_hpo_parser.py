"""Pin the search parser and scheduling rules without importing the optimizer."""

import argparse
import ast
from hashlib import sha256
from pathlib import Path
import sys
from typing import Any

import pytest

from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils import hpo_controls
from utils.oom_policy import add_oom_recovery_arguments

_SOURCE = "6a6c7c9c232b30e255125a432f8afe111c5bccbf3df8f3c29a246aebbd8a3df9"
_METADATA = "98c55be05e70669092f9a5e186edab41e037057667f55f179e0e863f590bdd0d"


@pytest.fixture
def search_parser(monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """Load only the reviewed builder and supply its three offline dependencies."""
    path = Path(__file__).resolve().parents[1] / "hyperparameters_optimization.py"
    data = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != _SOURCE:
        pytest.fail("review optimizer declarations before extracting the builder")
    (factory,) = [n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef) and n.name == "build_cli_parser"]
    monkeypatch.setattr(sys, "argv", [path.name])
    scope: dict[str, Any] = {
        "argparse": argparse,
        "hpo_controls": hpo_controls,
        "add_oom_recovery_arguments": add_oom_recovery_arguments,
    }
    exec(compile(ast.Module(body=[factory], type_ignores=[]), str(path), "exec"), scope)
    return scope["build_cli_parser"]()


def test_search_contract(search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Preserve exact action metadata, default suppression and native help streams."""
    assert sha256(snapshot(search_parser).encode()).hexdigest() == _METADATA
    assert len(search_parser._actions) == 44
    assert sum(len(action.option_strings) for action in search_parser._actions) == 60
    defaults = vars(search_parser.parse_args([]))
    assert "target_column" not in defaults and all(value is None for value in defaults.values())
    assert hpo_controls.controls({}, []) is None
    for flag in ("-h", "--help"):
        with pytest.raises(SystemExit) as error:
            search_parser.parse_args([flag])
        assert error.value.code == 0
        out, err = capsys.readouterr()
        assert out == search_parser.format_help() and not err


def test_search_overrides(search_parser: argparse.ArgumentParser) -> None:
    """Keep repeated identical targets, alias order and explicit false values."""
    args = search_parser.parse_args(
        [
            "--target-column=Class",
            "--target-column",
            "Class",
            "--n-jobs=1",
            "--n_jobs=3",
            "--low_memory",
            "--no-low-memory",
            "--no-verbose",
            "--results_dir",
            "search results",
        ]
    )
    assert (args.target_column, args.n_jobs, args.results_dir) == ("Class", 3, "search results")
    assert args.low_memory is False and args.verbose is False


def test_search_budgets(search_parser: argparse.ArgumentParser) -> None:
    """Merge explicit classifier limits over normalized profile keys and preserve other models."""
    args = search_parser.parse_args(
        [
            "--classifier-cpu-budget=-2",
            "--classifier-workers=-1",
            "--classifier-memory-budget-mb=512",
            "--classifier-threads-by-model=rf=2",
            "--trial-workers-by-model=rf=3",
            "--trial-workers-by-model=SVM=1",
            "--no-adaptive-trials",
            "--adaptive-trials",
        ]
    )
    execution = {"classifier_threads_by_model": {"Random Forest": 1, "SVM": 2}}
    hpo_controls.apply_overrides(execution, args)
    assert hpo_controls.controls(
        {"hyperparameters_optimization": {"execution": execution}}, ["Random Forest", "SVM"]
    ) == {
        "classifier_cpu_budget": -2,
        "classifier_workers": -1,
        "classifier_threads": -1,
        "classifier_memory_budget_mb": 512,
        "classifier_threads_by_model": {"Random Forest": 2, "SVM": 2},
        "trial_workers_by_model": {"Random Forest": 3, "SVM": 1},
        "adaptive_trials": True,
    }


@pytest.mark.parametrize(
    "argv",
    [
        ["--target-column=A", "--target-column=B"],
        ["--classifier-workers=0"],
        ["--classifier-threads=-2"],
        ["--classifier-memory-budget-mb=-1"],
        ["--classifier-cpu-budget=-3"],
        ["--trial-workers-by-model=rf=0"],
        ["--classifier-threads-by-model=rf"],
        ["--unknown"],
    ],
)
def test_invalid_search(
    argv: list[str], search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]
) -> None:
    """Reject invalid tokens before resolving runtime configuration."""
    with pytest.raises(SystemExit) as error:
        search_parser.parse_args(argv)
    assert error.value.code == 2
    out, err = capsys.readouterr()
    assert not out and "error:" in err


def test_duplicate_search_model(search_parser: argparse.ArgumentParser) -> None:
    """Reject duplicate model aliases at configuration merge after preserving both occurrences."""
    args = search_parser.parse_args(["--trial-workers-by-model=rf=2", "--trial-workers-by-model=Random Forest=3"])
    assert len(args.trial_workers_by_model) == 2
    with pytest.raises(ValueError, match="Duplicate trial_workers_by_model"):
        hpo_controls.apply_overrides({}, args)


def test_search_notes(search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Pin redirected search guidance and pair exact model selection with its worker alias."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_search import search_notes

    expected = snapshot(search_parser)
    notes = search_notes()
    assert {note.key for note in notes} == {(action.option_strings[0],) for action in search_parser._actions}
    page = render_arguments(search_parser, expected, notes)
    assert capsys.readouterr() == ("", "")
    assert sha256(page.encode()).hexdigest() == "34256f98709a4beaccdf3dc3be409312f2628d8950aaacb1e5c881efae77f54c"
    assert page == render_arguments(search_parser, expected, reversed(notes))
    assert 'Use --models "MLP (Neural Net)" with the scheduler alias --trial-workers-by-model mlp=2' in page
    args = search_parser.parse_args(["--models", "MLP (Neural Net)", "--trial-workers-by-model", "mlp=2"])
    execution: dict[str, Any] = {}
    hpo_controls.apply_overrides(execution, args)
    assert execution["trial_workers_by_model"] == {args.models: 2}


def test_missing_search_notes(search_parser: argparse.ArgumentParser) -> None:
    """Reject an omitted search option even when all shared options have notes."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_search import search_notes

    notes = [note for note in search_notes() if note.key != ("--csv",)]
    with pytest.raises(ValueError, match="missing argument note.*--csv"):
        render_arguments(search_parser, snapshot(search_parser), notes)


def test_changed_search_action(search_parser: argparse.ArgumentParser) -> None:
    """Reject a new declaration before publishing a stale search section."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_search import search_notes

    expected = snapshot(search_parser)
    search_parser.add_argument("--unreviewed")
    with pytest.raises(ValueError, match="parser metadata differs from the reviewed snapshot"):
        render_arguments(search_parser, expected, search_notes())


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build the search CLI without importing the optimizer or resolving runtime settings.

    Leave prog unset to use argparse's invocation name. Preserve the worker's
    registration order, suppressed target and tri-state switches for YAML merging.
    """
    from utils.stacking.target_resolution import TargetColumn

    parser = argparse.ArgumentParser(prog=prog, description="Hyperparameters optimization runner")
    parser.add_argument(
        "--target-column", action=TargetColumn, default=argparse.SUPPRESS, help="Override dataset.target_column for HPO"
    )
    parser.add_argument("--config", type=str, help="Path to config.yaml file")
    parser.add_argument("--process-name", type=str, help="Process title displayed by htop and similar tools")
    parser.add_argument("--verbose", action="store_true", default=None, help="Enable verbose output (overrides config)")
    parser.add_argument(
        "--no-verbose", dest="verbose", action="store_false", help="Disable verbose output (overrides config)"
    )
    parser.add_argument("--n-jobs", "--n_jobs", type=int, help="Number of parallel jobs (overrides config)")
    parser.add_argument(
        "--skip-train-if-model-exists",
        "--skip_train_if_model_exists",
        action="store_true",
        default=None,
        help="Skip training if model exists (overrides config)",
    )
    parser.add_argument(
        "--no-skip-train-if-model-exists",
        "--no-skip_train_if_model_exists",
        dest="skip_train_if_model_exists",
        action="store_false",
        help="Disable skip training if model exists (overrides config)",
    )
    parser.add_argument(
        "--low-memory",
        "--low_memory",
        action="store_true",
        default=None,
        help="Enable low memory mode (overrides config)",
    )
    parser.add_argument(
        "--no-low-memory",
        "--no-low_memory",
        dest="low_memory",
        action="store_false",
        help="Disable low memory mode (overrides config)",
    )
    parser.add_argument("--results-dir", "--results_dir", type=str, help="Results directory (overrides config)")
    parser.add_argument(
        "--results-filename", "--results_filename", type=str, help="Results CSV filename (overrides config)"
    )
    parser.add_argument(
        "--model-export-base-dir",
        "--model_export_base_dir",
        type=str,
        help="Model export base directory (overrides config)",
    )
    parser.add_argument("--cache-prefix", "--cache_prefix", type=str, help="Cache file prefix (overrides config)")
    parser.add_argument(
        "--svm-max-iter", "--svm_max_iter", type=int, help="Maximum SVC solver iterations (overrides config)"
    )
    parser.add_argument(
        "--sample-fraction",
        "--sample_fraction",
        type=float,
        help="Subsample fraction for grid-search training data (overrides config)",
    )
    parser.add_argument(
        "--use-linear-svc-for-linear-kernel",
        action="store_true",
        default=None,
        help="Enable LinearSVC substitution for linear kernel (overrides config)",
    )
    parser.add_argument(
        "--no-use-linear-svc-for-linear-kernel",
        dest="use_linear_svc_for_linear_kernel",
        action="store_false",
        help="Disable LinearSVC substitution for linear kernel (overrides config)",
    )
    parser.add_argument(
        "--enable-parallel-for-non-n-jobs-classifiers",
        "--enable_parallel_for_non_n_jobs_classifiers",
        action="store_true",
        default=None,
        help="Enable parallel execution for non-n_jobs classifiers (overrides config)",
    )
    parser.add_argument(
        "--disable-parallel-for-non-n-jobs-classifiers",
        "--no-enable_parallel_for_non_n_jobs_classifiers",
        dest="enable_parallel_for_non_n_jobs_classifiers",
        action="store_false",
        help="Disable parallel execution for non-n_jobs classifiers (overrides config)",
    )
    parser.add_argument(
        "--dataset-path", "--dataset_path", type=str, help="Path to a dataset directory or single CSV file to process"
    )
    parser.add_argument("--csv", type=str, help="Path to a single CSV file to process")
    parser.add_argument(
        "--feature-sets",
        help="Comma-separated independent strategies: full,ga,rfe,pca,extra_trees,explicit; default full",
    )
    parser.add_argument(
        "--explicit-features",
        help='Ordered JSON array of feature names, e.g. ["Flow Duration","Packet Length"]',
    )
    parser.add_argument("--models", help="Comma-separated enabled classifier names (overrides YAML)")
    hpo_controls.add_arguments(parser)
    add_oom_recovery_arguments(parser)
    return parser


def test_offline_search_factory(search_parser: argparse.ArgumentParser) -> None:
    """Compare native text, ordered metadata and effective defaults with the pinned worker builder."""
    candidate = build_cli_parser()
    assert snapshot(candidate) == snapshot(search_parser)
    assert candidate.format_help() == search_parser.format_help()
    assert candidate.parse_args([]) == search_parser.parse_args([])


def options(prog: str) -> Arguments:
    """Pair a fresh search parser with the offline notes for discovery."""
    from Scripts.help_search import search_notes

    cli = build_cli_parser(prog)
    return Arguments(cli, snapshot(cli), search_notes())


def test_offline_search_guidance(search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]) -> None:
    """Render every option without printing or reusing mutable parser state."""
    from Scripts.help_arguments import render_arguments
    from Scripts.help_search import search_notes

    reference = render_arguments(search_parser, snapshot(search_parser), search_notes())
    first = options(search_parser.prog)
    second = options(search_parser.prog)
    assert first.parser is not second.parser
    for arguments in (first, second):
        assert render_arguments(arguments.parser, arguments.snapshot, arguments.notes) == reference
    assert options("alternate.py").parser.prog == "alternate.py"
    assert capsys.readouterr() == ("", "")


def test_offline_search_overrides(search_parser: argparse.ArgumentParser) -> None:
    """Keep paired flags, aliases, explicit zero and repeated model budgets identical."""
    argv = [
        "--n_jobs=-2",
        "--target-column",
        "Attack Type",
        "--sample_fraction=0.25",
        "--svm_max_iter=0",
        "--low_memory",
        "--no-low-memory",
        "--skip_train_if_model_exists",
        "--no-skip-train-if-model-exists",
        "--trial-workers-by-model=rf=2",
        "--trial-workers-by-model=mlp=3",
        "--no-adaptive-trials",
        "--no-enable_parallel_for_non_n_jobs_classifiers",
        "--disable-provenance",
        "--oom-restart-delay=0",
    ]
    assert build_cli_parser().parse_args(argv) == search_parser.parse_args(argv)


@pytest.mark.parametrize(
    "argv,code",
    [
        (["-h"], 0),
        (["--help"], 0),
        (["--unknown"], 2),
        (["--target-column=A", "--target-column=B"], 2),
        (["--enable-provenance", "--disable-provenance"], 2),
        (["--classifier-workers=0"], 2),
    ],
)
def test_offline_search_streams(
    argv: list[str], code: int, search_parser: argparse.ArgumentParser, capsys: pytest.CaptureFixture[str]
) -> None:
    """Preserve exit status and exact redirected output for native help and rejected arguments."""

    def capture(parser: argparse.ArgumentParser) -> tuple[str, str]:
        """Exercise argparse without invoking a worker."""
        with pytest.raises(SystemExit) as result:
            parser.parse_args(argv)
        assert result.value.code == code
        out, err = capsys.readouterr()
        return out, err

    assert capture(build_cli_parser()) == capture(search_parser)
