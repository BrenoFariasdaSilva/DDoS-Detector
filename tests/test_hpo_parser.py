"""Pin the search parser and scheduling rules without importing the optimizer."""

import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from Scripts import help_search
from Scripts.help_pages import Arguments
from Scripts.help_search import section
from Scripts.parser_metadata import snapshot
from utils import hpo_controls
from utils import hpo_cli

_METADATA = "98c55be05e70669092f9a5e186edab41e037057667f55f179e0e863f590bdd0d"


def build_cli_parser() -> argparse.ArgumentParser:
    """Check that the worker's implicit invocation name preserves the pinned parser contract."""
    parser = hpo_cli.build_cli_parser()
    assert parser.prog == "hyperparameters_optimization.py"
    assert sha256(snapshot(parser).encode()).hexdigest() == _METADATA
    return parser


def options(prog: str) -> Arguments:
    """Require discovery to match the production declarations and use the requested program name."""
    arguments = help_search.options(prog)
    assert arguments.parser.prog == prog
    assert arguments.snapshot == snapshot(hpo_cli.build_cli_parser(prog))
    return arguments


@pytest.fixture
def search_parser(monkeypatch: pytest.MonkeyPatch) -> argparse.ArgumentParser:
    """Use the original invocation name and compare discovery with the pre-migration snapshot."""
    monkeypatch.setattr(sys, "argv", ["hyperparameters_optimization.py"])
    return options(sys.argv[0]).parser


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


def test_offline_search_factory(search_parser: argparse.ArgumentParser) -> None:
    """Compare native text, ordered metadata and effective defaults between implicit and explicit program names."""
    candidate = build_cli_parser()
    assert snapshot(candidate) == snapshot(search_parser)
    assert candidate.format_help() == search_parser.format_help()
    assert candidate.parse_args([]) == search_parser.parse_args([])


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
    parsed = build_cli_parser().parse_args(argv)
    assert parsed == search_parser.parse_args(argv)
    assert (parsed.target_column, parsed.sample_fraction, parsed.svm_max_iter) == ("Attack Type", 0.25, 0)
    assert parsed.low_memory is False and parsed.skip_train_if_model_exists is False
    assert parsed.enable_parallel_for_non_n_jobs_classifiers is False and parsed.oom_restart_delay == 0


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


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_search_help_output(flag: str, tmp_path: Path) -> None:
    """Expose the verified section once on stdout without loading the requested configuration."""
    script = Path(__file__).resolve().parents[1] / "hyperparameters_optimization.py"
    config = tmp_path / "broken.yaml"
    config.write_text("[invalid", encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-BS", str(script), "--config", config.name, flag],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
        check=True,
    )
    assert result.stderr == ""
    usage, details = result.stdout.split("\nArgument details\n")
    assert "usage:" in usage and "--target-column" in usage
    assert details == section(options(script.name)) + "\n"
    assert list(tmp_path.iterdir()) == [config] and config.read_bytes() == b"[invalid"


def test_search_help_error(tmp_path: Path) -> None:
    """Preserve a missing value error before help and leave the working directory untouched."""
    script = Path(__file__).resolve().parents[1] / "hyperparameters_optimization.py"
    result = subprocess.run(
        [sys.executable, "-BS", str(script), "--config", "--help"],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        timeout=30,
    )
    assert result.returncode == 2 and not result.stdout
    assert "--config" in result.stderr and "Argument details" not in result.stderr
    assert not list(tmp_path.iterdir())
