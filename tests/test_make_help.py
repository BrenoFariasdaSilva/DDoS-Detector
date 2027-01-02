"""Verify Make help independently of normal launchers and prerequisites."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from Scripts.help_evidence import routes
from Scripts.help_expectations import expected_body, legacy_lines, root_expectations
from Scripts.help_probe import guarded, prepare, state
from Scripts.make_rules import public_rules, tracked_rules
from utils.ablation.configuration import parser

MAKEFILE = Path(__file__).resolve().parents[1] / "Makefile"


def test_ablation_usage() -> None:
    """Require the offline ablation options to retain every parser action in order."""
    cli = parser()
    formatter = cli._get_formatter()
    expected = []
    for action in cli._actions:
        expected.append(formatter._format_action_invocation(action))
        if action.help:
            expected.append(action.help)
    source = MAKEFILE.read_text(encoding="utf-8")
    usage = source.split("override define ABLATION_USAGE\n")[1].split("\nendef")[0]
    assert usage.split() == " ".join(expected).split()


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    """Isolate Make from project dependencies and record any shell invocation."""
    if os.name != "posix" or not shutil.which("make"):
        pytest.skip("The shell sentinel requires POSIX and GNU Make")
    return prepare(tmp_path, MAKEFILE.read_bytes())


def _state(root: Path) -> dict[str, tuple[int, int, int, int]]:
    """Detect new, removed or rewritten fixture entries, including transient directory changes."""
    return state(root)


def invoke(root: Path, *args: str, executable: str = "make") -> subprocess.CompletedProcess[str]:
    """Run with no executable search path outside the fixture and fail on shell use."""
    return guarded(root, *args, executable=executable)


def _legacy_lines(source: str, opening: str, goal: str) -> str:
    """Extract consecutive literal lines by content without trusting their routing condition."""
    return legacy_lines(source, opening, goal)


def _expected_body(goal: str) -> str:
    """Use the offline checker for family text while asserting headers independently."""
    return expected_body(MAKEFILE.read_text(encoding="utf-8"), goal)


def test_legacy_blocks() -> None:
    """Reject missing, repeated and unterminated content anchors independently of Make."""
    line = "$(info Example $(HELP_PAGE))\n"
    assert _legacy_lines(line, "Example", "clean") == "Example clean\n"
    for malformed in ("", line + line, line + "$(info broken"):
        with pytest.raises(ValueError):
            _legacy_lines(malformed, "Example", "clean")


@pytest.mark.parametrize("goal", sorted(public_rules(MAKEFILE.read_text(encoding="utf-8"), "Makefile")))
def test_help_routes(checkout: Path, goal: str) -> None:
    """Resolve all spellings identically without evaluating operational variables."""
    baseline = invoke(checkout, "help", f"TARGET={goal}")
    assert baseline.returncode == 0 and not baseline.stderr
    header = f"make {goal}\n" f'Use make help TARGET={goal} or make {goal} ARGS="--help" without operational options.\n'
    if goal == "help":
        menu = invoke(checkout, "help")
        assert menu.returncode == 0 and not menu.stderr and menu.stdout == baseline.stdout
        names = sorted(public_rules(MAKEFILE.read_text(encoding="utf-8"), "Makefile"))
        assert "Public commands: " + " ".join(names) in menu.stdout.splitlines()
    else:
        header += f"Ordinary invocation: make {goal}\n"
    assert baseline.stdout == header + _expected_body(goal), "unexpected help content"
    for args in (
        (goal, "help"),
        ("help", goal),
        ("help", f"TARGET={goal}"),
        (goal, "ARGS=--help"),
        (goal, "ARGS=-h"),
        (goal, 'ARGS="--help"'),
    ):
        result = invoke(
            checkout,
            "VENV=$(shell echo probe)",
            "DETACH=True",
            "LOG_FILE=missing directory/log file.txt",
            "PYTHON=./sentinel",
            "PIP=./sentinel",
            "OS=Windows_NT",
            *args,
        )
        assert result.returncode == 0 and not result.stderr, result.stderr
        assert result.stdout == baseline.stdout
        if goal == "hyperparameters_optimization":
            assert "--trial-workers-by-model MODEL=COUNT" in result.stdout
            assert "--adaptive-trials refills" in result.stdout and "--no-adaptive-trials" in result.stdout
        if goal in {"stacking", "stacking-full"}:
            assert "--allow-generator-holdout is a CLI switch, default off" in result.stdout
            assert "GeneratorHoldout subdirectory" in result.stdout


@pytest.mark.parametrize(
    "args",
    [
        ("help", "TARGET="),
        ("help", "TARGET=clean main"),
        ("help", "TARGET=$(shell echo probe)"),
        ("help", "TARGET=unknown"),
        ("unknown", "help"),
        ("clean", "help", "main"),
        ("clean", "help", "TARGET=clean"),
        ("clean", "help", "MAKECMDGOALS=clean"),
        ("ablation-help", "clean"),
        ("clean", "ablation-help"),
        ("ablation-help", "TARGET=main"),
        ("help", "ablation-help", "ARGS=--help"),
        ("unknown", "ARGS=-h"),
        ("main", "ARGS=--help --", "DETACH=True"),
        ("ablation-help", "ARGS=--cleanup"),
        ("main", 'ARGS=--config "with spaces" --help'),
        ("clean", "ARGS=--help --force"),
        ("clean", r"ARGS=--config O\'Neil --help --name D\'Arcy"),
        ("clean", r'ARGS=--config "a\\" --help --other "b\\"'),
        ("main", "ARGS=--verbose -h"),
        ("help", "ARGS=--quiet"),
        ("ARGS=--help",),
    ],
)
def test_reject_ambiguous_help(checkout: Path, args: tuple[str, ...]) -> None:
    """Fail closed even when an operational goal precedes an invalid selector."""
    result = invoke(checkout, *args)
    assert result.returncode != 0
    assert "***" in result.stderr


def test_ordinary_dry_runs(checkout: Path) -> None:
    """Retain non-help substrings and registry destinations on the ordinary graph."""
    for goal, option, recipe in (
        ("clean", "ARGS=--helpful", "rm -rf"),
        ("clean", 'ARGS=--dataset-path "saved --help results"', "rm -rf"),
        ("clean", "ARGS=--config 'file -h name'", "rm -rf"),
        ("telegram-registry", "TARGET=user@host", "utils.telegram_registry serve"),
    ):
        result = invoke(checkout, "-n", "OS=Windows_NT", goal, option)
        assert result.returncode == 0, result.stderr
        assert recipe in result.stdout


def test_documentation_usage(checkout: Path) -> None:
    """Keep the offline regression page synchronized with every parser action and YAML key."""
    from Scripts.documentation_report import Options, parser as report_parser

    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make check-docstrings  Check for new documentation gaps" in menu.stdout
    page = invoke(checkout, "check-docstrings", "help")
    assert page.returncode == 0
    cli = report_parser(check=True)
    formatter = cli._get_formatter()
    rendered = [line for line in page.stdout.splitlines() if line.startswith("-")]
    expected = [f"{formatter._format_action_invocation(action)}  {action.help}" for action in cli._actions]
    assert rendered == expected
    assert "YAML keys: " + ", ".join(Options._fields) + "." in page.stdout
    assert "CLI overrides YAML" in page.stdout and "origin/main" in page.stdout
    assert "No prerequisites" in page.stdout and "Example: make check-docstrings ARGS=" in page.stdout


def test_check_invocation(checkout: Path) -> None:
    """Forward literal ARGS to the checker without creating an environment or swallowing failures."""
    _check_forwarding(checkout, "check-docstrings", "Scripts.check_docstrings")


def _check_forwarding(checkout: Path, target: str, module: str, variable: str = "PYTHON") -> None:
    """Check literal argument transport through the selected interpreter variable without launching a worker."""
    make = shutil.which("make")
    assert make
    probe = checkout / "python"
    probe.write_text('#!/bin/sh\nprintf "%s\\n" "$*" "$ARGS"\nexit 19\n', encoding="utf-8")
    probe.chmod(0o700)
    options = '--config "profiles/checks one.yaml" --mappings $(shell touch marker)'
    result = subprocess.run(
        [make, target, f"{variable}=./python", f"ARGS={options}"],
        cwd=checkout,
        env={"HOME": str(checkout), "PATH": os.defpath},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode != 0
    assert result.stdout.splitlines() == [f"-B -W error -m {module}", options]
    assert sorted(p.name for p in checkout.iterdir()) == ["Makefile", "python", "sentinel"]


def test_check_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Consult local history only when no explicit CLI or YAML comparison base was selected."""
    from Scripts import documentation_history
    from Scripts.documentation_report import options, parser as report_parser

    cli = report_parser(check=True)
    calls = []

    def tip(root: Path) -> str:
        """Record default resolution and supply a fixed tracking tip."""
        calls.append(root)
        return "c" * 40

    monkeypatch.setattr(documentation_history, "main_tip", tip)
    config = tmp_path / "quality.yaml"
    config.write_text("documentation: {base: '" + "a" * 40 + "'}")
    args = ["--config", str(config)]
    assert options(cli.parse_args(args), check=True).base == "a" * 40
    assert options(cli.parse_args([*args, "--base", "b" * 40]), check=True).base == "b" * 40
    assert not calls
    assert options(cli.parse_args([]), check=True).base == "c" * 40
    assert calls == [Path.cwd()]


def test_checked_dispatch(checkout: Path) -> None:
    """Require exact output and current generated bytes in the actual isolated dispatcher."""
    from Scripts.help_dispatch import verify_dispatch
    from Scripts.help_documentation import documentation_check
    from Scripts.help_pages import render_page

    verify_dispatch((checkout / "Makefile").read_bytes())
    target = "check-docstrings"
    page = render_page(target, documentation_check())
    expected = (
        f"make {target}\n"
        f'Use make help TARGET={target} or make {target} ARGS="--help" without operational options.\n'
        f"Ordinary invocation: make {target}\n{page}\n"
    )
    result = invoke(checkout, target, "help", "HELP_PAGE_check-docstrings=incorrect")
    assert result.returncode == 0 and not result.stderr
    assert result.stdout == expected


def test_synthetic_dispatch(checkout: Path) -> None:
    """Keep quoted defaults literal, reject unknown flags and expose only the selected record."""
    import argparse
    from dataclasses import replace

    from Scripts.help_arguments import Note
    from Scripts.help_dispatch import dispatch, generated_region
    from Scripts.help_documentation import documentation_check
    from Scripts.help_pages import Arguments
    from Scripts.parser_metadata import snapshot

    cli = argparse.ArgumentParser(prog="fixture", add_help=False)
    cli.add_argument("--label", default="a  b", help="Literal $(error expanded)")
    note = Note(("--label",), "string", "a  b", "last wins", "fixture.label", "CLI over YAML")
    check = documentation_check()
    fixture = replace(
        check,
        target="fixture",
        purpose="Inspect a fixture.",
        windows=None,
        examples=("make fixture ARGS='--label \"a  b\"'",),
        arguments=Arguments(cli, snapshot(cli), (note,)),
    )
    region = dispatch([("fixture", fixture), ("check-docstrings", check)])
    path = checkout / "Makefile"
    source = path.read_bytes().replace(generated_region(), region)
    path.write_bytes(source.replace(b"override PUBLIC_COMMANDS :=", b"override PUBLIC_COMMANDS := fixture", 1))
    result = invoke(checkout, "help", "fixture")
    assert result.returncode == 0 and not result.stderr
    assert "Literal $(error expanded)" in result.stdout and 'Parser default: "a  b"' in result.stdout
    assert "Precedence: CLI over YAML" in result.stdout and "Windows: Unsupported" in result.stdout
    assert "Target: check-docstrings" not in result.stdout
    assert invoke(checkout, "fixture", "help", "ARGS=--unknown").returncode != 0


@pytest.mark.parametrize(
    "command",
    [
        "probe: prerequisite\nprerequisite:\n\t@python train.py",
        "probe:\n\t@$(MAKE) child",
        "probe:\n\t@curl invalid.example",
        "probe:\n\t@pip install dummy",
        "probe:\n\t@echo cleanup",
        "probe:\n\t@$(shell echo early)",
    ],
)
def test_block_operations(checkout: Path, command: str) -> None:
    """Prove that prerequisite, recursive, network and process attempts hit the sentinel."""
    (checkout / "Makefile").write_text(command + "\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="fixture mutation"):
        invoke(checkout, "probe")
    assert (checkout / "marker").read_text().strip() == "attempted"


def test_detect_make_write(checkout: Path) -> None:
    """Detect a write by Make itself even when no process is launched."""
    source = "$(file >written,unexpected)\nprobe: ;\n"
    (checkout / "Makefile").write_text(source, encoding="utf-8")
    executable = "gmake" if shutil.which("gmake") else "make"
    version = subprocess.check_output([executable, "--version"], text=True).splitlines()[0]
    if version.startswith("GNU Make 3."):
        pytest.skip("GNU Make 3 lacks the file function")
    with pytest.raises(AssertionError, match="fixture mutation"):
        invoke(checkout, "probe", executable=executable)
    assert (checkout / "written").read_bytes() == b"unexpected\n"


def _install_probe(checkout: Path) -> None:
    """Install a stub shell that prints its command without executing it."""
    probe = checkout / "probe"
    probe.write_bytes(b"""#!/bin/sh
printf '%s\\n' "$2"
exit 0
""")
    probe.chmod(0o700)


@pytest.mark.parametrize(
    ("target", "operation"),
    [
        ("telegram-queue-status", "utils.telegram_delivery status"),
        ("telegram-queue-logs", "utils.telegram_delivery logs"),
    ],
)
def test_normal_recipe_stub(checkout: Path, target: str, operation: str) -> None:
    """Confirm ordinary forwarding with a stub shell that only prints the requested command."""
    make = shutil.which("make")
    assert make
    _install_probe(checkout)
    before = _state(checkout)
    result = subprocess.run(
        [
            make,
            "OS=Windows_NT",
            "SHELL=./probe",
            "PYTHON=./sentinel",
            target,
            'ARGS=--config "folder with spaces/file.yaml"',
        ],
        cwd=checkout,
        env={"HOME": str(checkout), "PATH": str(checkout)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0 and not result.stderr
    assert result.stdout == f'"./sentinel" -m {operation} --config "folder with spaces/file.yaml"\n'
    assert _state(checkout) == before


def test_reject_wrong_body(checkout: Path) -> None:
    """Require the route check to catch unrelated help even when every spelling agrees."""
    path = checkout / "Makefile"
    condition = "$(filter $(ABLATION_TARGETS),$(HELP_PAGE))"
    source = path.read_text(encoding="utf-8")
    assert source.count(condition) == 1
    path.write_text(source.replace(condition, "$(filter $(ABLATION_TARGETS) clean,$(HELP_PAGE))"), encoding="utf-8")
    with pytest.raises(AssertionError, match="unexpected help content"):
        test_help_routes(checkout, "clean")


def test_root_expectations() -> None:
    """Check all spellings, explicit review status and the boundary with generated reviewer help."""
    source = MAKEFILE.read_bytes()
    pages = root_expectations(source)
    assert pages == root_expectations(source.replace(b"\n", b"\r\n"))
    rules = tracked_rules(MAKEFILE.parent)
    assert set(pages) == {route for route in routes(rules) if route.path == "Makefile"}
    reviewed = {
        "benchmark-pipeline",
        "reproduction-package",
        "reproduction-verify",
        "clean",
        "all",
        "check-docstrings",
        "comments_standardizer",
        "configuration_sections_standardizer",
        "function_order_validator",
        "function_size_reporter",
        "functions_committer",
        "imports_placement",
        "imports_scanner",
        "readme_committer",
        "standalone_comments_cleaner",
        "unused_functions_finder",
        "check-build",
        "check-dependencies",
        "check-format",
        "check-lint",
        "check-syntax",
        "check-types",
        "fix-style",
        "generate_requirements",
        "check-help",
        "dataset-descriptor",
        "dataset_converter",
        "dataset_descriptor",
        "dependencies",
        "dev-dependencies",
        "download_datasets",
        "experiment-dependencies",
        "services-setup",
        "extratrees",
        "genetic_algorithm",
        "hyperparameters_optimization",
        "main",
        "pca",
        "rfe",
        "stacking",
        "stacking-full",
        "telegram_bot",
        "wgangp",
        "zenodo-bundle-all",
        "zenodo-bundle-dataset",
        "zenodo-publish",
    }
    assert {route.target for route, page in pages.items() if page.reviewed} == reviewed
    bodies = {goal: _expected_body(goal) for goal in {route.target or "help" for route in pages}}
    for route, page in pages.items():
        goal = route.target or "help"
        assert page.text.startswith(f"make {goal}\n")
        assert page.text.endswith(bodies[goal])
        assert page.reviewed == (goal in reviewed)
    for goal in {route.target for route in pages}:
        assert len({page.text for route, page in pages.items() if route.target == goal}) == 1


def test_invalid_expectations() -> None:
    """Reject stale generated text and ambiguous or truncated ablation usage before probing."""
    source = MAKEFILE.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="stale"):
        root_expectations(source.replace("HELP_PAGE_check-docstrings", "HELP_PAGE_other").encode())
    marker = "override define ABLATION_USAGE\n"
    for invalid in ("", marker * 2, marker + "truncated", marker + "\nendef\n"):
        with pytest.raises(ValueError, match="ablation"):
            expected_body(invalid, "ablation")


def test_damaged_help_delimiters() -> None:
    """Keep nested menu references and later Make blocks inside their own boundaries."""
    source = MAKEFILE.read_text(encoding="utf-8")
    menu = "$(info Public commands: $(sort $(PUBLIC_COMMANDS)))"
    for damaged in (menu[:-1], menu + " extra)", menu + ")"):
        with pytest.raises(ValueError, match="help"):
            root_expectations(source.replace(menu, damaged).encode())
    usage = "endef\n$(info $(value ABLATION_USAGE))"
    with pytest.raises(ValueError, match="invalid ablation"):
        expected_body(source.replace(usage, usage.removeprefix("endef\n")), "ablation")


def test_help_check_invocation(checkout: Path) -> None:
    """Keep the checker synchronous and forward literal text even on interpreter failure."""
    _check_forwarding(checkout, "check-help", "Scripts.make_check_help")


def test_help_check_contract(checkout: Path) -> None:
    """Verify rendered arguments, configuration scope and the fail-closed mixed request policy."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_options import options

    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make check-help  Check public help" in menu.stdout
    page = invoke(checkout, "help", "check-help", "HELP_PAGE_check-help=invalid")
    assert page.returncode == 0 and not page.stderr
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), "check-help")
    assert section in page.stdout
    for token in ("No YAML", "origin/main", "--final", "Example: make check-help ARGS=", "No prerequisites"):
        assert token in page.stdout
    assert not verify_actions("check-help", options(), section, pin).problem
    assert verify_actions("check-help", options(), section.replace("--base", "--other"), pin).problem
    assert invoke(checkout, "check-help", "ARGS=--final --help").returncode == 2
    assert invoke(checkout, "check-help", "help", "clean").returncode == 2


def test_help_check_wrapper(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify POSIX splitting, literal shell characters and rejection before dispatch."""
    from unittest.mock import patch

    from Scripts import make_check_help

    monkeypatch.setattr(make_check_help.sys, "argv", ["launcher"])
    with patch.object(make_check_help, "main", return_value=1) as verify:
        monkeypatch.setenv("ARGS", '--base "two words $(literal)" --final')
        assert make_check_help.launch() == 1
        verify.assert_called_once_with(["--base", "two words $(literal)", "--final"])
        monkeypatch.setenv("ARGS", "'incomplete")
        with pytest.raises(SystemExit) as error:
            make_check_help.launch()
        assert error.value.code == 2 and verify.call_count == 1


def test_main_help(checkout: Path) -> None:
    """Require inert baseline instructions and reject missing public options."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_main import options

    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make main  Train and evaluate" in menu.stdout
    page = invoke(checkout, "main", "ARGS=--help", "DETACH=1", "HELP_PAGE_main=invalid")
    assert page.returncode == 0 and not page.stderr
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), "main")
    assert section in page.stdout
    for token in (
        "experiment-dependencies",
        "prepare-experiment",
        "run-experiment ./main.py",
        "venv/Scripts/python.exe",
        "utils.detached launch",
        "LOG_FILE",
        "dataset.target_column",
        "main.oom_recovery.enabled",
        "telegram.enabled",
        "telegram.verify_env",
        "local completion sound",
        "Strict provenance rejects this legacy feature list even when present",
        "Results",
        "Telegram",
        "Example: make main ARGS=",
    ):
        assert token in page.stdout
    assert not verify_actions("main", options(), section, pin).problem
    missing = section.replace("--target-column", "")
    assert verify_actions("main", options(), missing, pin).problem
    assert invoke(checkout, "main", "ARGS=--help --unknown").returncode == 2


def test_default_evaluation() -> None:
    """Require the documented default to delegate without adding a recipe or changing options."""
    from Scripts.help_evaluation import default_evaluation, evaluation
    from Scripts.help_pages import render_page

    source = MAKEFILE.read_text(encoding="utf-8")
    assert "\nall: main\n\n" in source
    assert "\nmain: experiment-dependencies\n" in source
    page = render_page("all", default_evaluation())
    baseline = render_page("main", evaluation())
    assert "Default goal for bare make" in page
    assert "models section does not select baseline classifiers" in page
    assert "Example: make all ARGS=" in page
    assert page.split("\nPresets:")[1] == baseline.split("\nPresets:")[1].replace(
        "Example: make main", "Example: make all"
    )


def test_all_help(checkout: Path) -> None:
    """Check independent alias approval and catch an omitted option despite shared sources."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_main import options

    assert "make all   Run the default baseline" in invoke(checkout, "help").stdout
    page = invoke(checkout, "help", "all", "HELP_PAGE_all=invalid")
    assert page.returncode == 0 and not page.stderr
    source = MAKEFILE.read_text(encoding="utf-8")
    published, pin = reviewed_section(source, "all")
    baseline, other = reviewed_section(source, "main")
    assert published == baseline and published in page.stdout
    assert not verify_actions("all", options(), published, pin).problem
    assert verify_actions("all", options(), published, other).problem
    assert verify_actions("all", options(), published.replace("--config", ""), pin).problem
    assert invoke(checkout, "all", "ARGS=--help --unknown").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_default_recipe_parity(checkout: Path, system: str) -> None:
    """Keep bare make and all equivalent to main."""
    _compare_plans(checkout, system, "main", ([], ["all"], ["main"]))


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_descriptor_recipe_parity(checkout: Path, system: str) -> None:
    """Keep the alias on the canonical descriptor worker without injecting any options."""
    _compare_plans(checkout, system, "dataset_descriptor", (["dataset-descriptor"], ["dataset_descriptor"]))


def _compare_plans(
    checkout: Path,
    system: str,
    script: str,
    variants: tuple[list[str], ...],
    preset: str = "",
    arguments: str = '--config "local run.yaml"',
) -> None:
    """Compare ordinary launch plans with an inert shell and no installed commands."""
    make = shutil.which("make")
    assert make
    _install_probe(checkout)
    before = _state(checkout)
    plans = []
    for goals in variants:
        result = subprocess.run(
            [
                make,
                "-n",
                f"OS={system}",
                "SHELL=./probe",
                "MAKE=./sentinel",
                "PYTHON=./sentinel",
                f"ARGS={arguments}",
                *goals,
            ],
            cwd=checkout,
            env={"HOME": str(checkout), "PATH": str(checkout)},
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0 and not result.stderr
        assert f'run-experiment ./{script}.py {preset}{arguments}' in " ".join(result.stdout.split())
        assert ("prepare-experiment" in result.stdout) == (system == "Linux" and script != "telegram_bot")
        assert _state(checkout) == before
        plans.append(result.stdout)
    assert len(set(plans)) == 1


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_download_help(checkout: Path, system: str) -> None:
    """Verify offline download warnings without the script, tools, network or service setup."""
    assert not (checkout / "download_datasets.sh").exists()
    menu = invoke(checkout, "help", f"OS={system}")
    assert menu.returncode == 0 and "make download_datasets  Download" in menu.stdout
    page = invoke(checkout, "download_datasets", "ARGS=--help", f"OS={system}", "VENV=./sentinel")
    assert page.returncode == 0 and not page.stderr
    for token in (
        "No script arguments are accepted.",
        "services-setup",
        "chmod +x",
        "HTTP",
        "No checksum",
        "CSV-01-12.zip",
        "CSV-03-11.zip",
        "GeneratedLabelledFlows.zip",
        "resume",
        "unzip -o",
        "Datasets/CICIDS2017",
        "Datasets/CICDDoS2019",
        "ARGS is not forwarded",
        "No dataset YAML",
    ):
        assert token in page.stdout
    assert invoke(checkout, "download_datasets", "ARGS=--help --url").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_converter_help(checkout: Path, system: str) -> None:
    """Require complete converter help before dependencies, setup or detached launch."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_converter import options
    from Scripts.help_documentation import reviewed_section

    target = "dataset_converter"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make dataset_converter  Convert local datasets" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    assert not verify_actions(target, options(), section, pin).problem
    assert verify_actions(target, options(), section.replace("--input-file-formats", ""), pin).problem
    page = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", "HELP_PAGE_dataset_converter=invalid")
    assert page.returncode == 0 and not page.stderr and section in page.stdout
    for token in (
        "prepare-experiment",
        "experiment-dependencies",
        "run-experiment ./dataset_converter.py",
        "utils.detached launch",
        "dataset_converter.datasets",
        "dataset_converter.oom_recovery.enabled",
        "telegram.verify_env",
        "./Logs/dataset_converter.log",
        "ignore_dirs",
        "ignore_files",
        "top-level retry ignores both lists",
        ".conversion_meta.json",
        "local completion sound",
        "Example: make dataset_converter ARGS=",
    ):
        assert token in page.stdout
    assert invoke(checkout, target, "ARGS=--help --verbose").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_descriptor_help(checkout: Path, system: str) -> None:
    """Verify report settings and reject stale arguments without starting the descriptor."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_descriptor import options
    from Scripts.help_documentation import reviewed_section

    target = "dataset_descriptor"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make dataset_descriptor  Summarize CSV datasets" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    assert not verify_actions(target, options(), section, pin).problem
    assert verify_actions(target, options(), section.replace("--tsne-jobs", ""), pin).problem
    page = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", "HELP_PAGE_dataset_descriptor=invalid")
    assert page.returncode == 0 and not page.stderr and section in page.stdout
    for token in (
        "prepare-experiment",
        "experiment-dependencies",
        "run-experiment ./dataset_descriptor.py",
        "utils.detached launch",
        "dataset_descriptor.datasets",
        "dataset_descriptor.oom_recovery.enabled",
        "paths.logs_dir/dataset_descriptor.log",
        "LOG_DIR/LOG_FILE",
        "execution.cross_dataset_validate",
        "discards unknown arguments",
        "--version, -V, --dry-run and --dry_run",
        "paths.ignore_files",
        "dataset_descriptor.ignore_files",
        "execution.ignore_files",
        "explicit CSV inputs",
        "TSNE_sampling_summary.csv",
        "Data_Separability",
        "Example: make dataset_descriptor ARGS=",
    ):
        assert token in page.stdout
    assert invoke(checkout, target, "ARGS=--help --tsne-jobs=2").returncode == 2


def test_descriptor_alias_help(checkout: Path) -> None:
    """Bind both spellings to identical argument text and independent publication reviews."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_descriptor import options
    from Scripts.help_documentation import reviewed_section

    alias = "dataset-descriptor"
    source = MAKEFILE.read_text(encoding="utf-8")
    section, pin = reviewed_section(source, alias)
    canonical, other = reviewed_section(source, "dataset_descriptor")
    assert section == canonical
    assert not verify_actions(alias, options(), section, pin).problem
    assert verify_actions(alias, options(), section, other).problem
    assert verify_actions(alias, options(), section.replace("--tsne-jobs", ""), pin).problem
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make dataset-descriptor  Alias for dataset_descriptor" in menu.stdout
    result = invoke(checkout, alias, "help")
    assert result.returncode == 0 and not result.stderr and section in result.stdout
    assert "requires dataset_descriptor and has no recipe" in result.stdout
    assert "run-experiment ./dataset_descriptor.py" in result.stdout
    assert "paths.logs_dir/dataset_descriptor.log" in result.stdout
    assert "Example: make dataset-descriptor ARGS=" in result.stdout
    assert "Example: make dataset_descriptor" not in result.stdout


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_optimization_help(checkout: Path, system: str) -> None:
    """Verify command discovery, effective scheduling and rejection of edited search guidance."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_search import options

    target = "hyperparameters_optimization"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make hyperparameters_optimization  Tune classifiers" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    coverage = verify_actions(target, options(), section, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (44, 60, "")
    assert verify_actions(target, options(), section.replace("--n_jobs", ""), pin).problem
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", f"HELP_PAGE_{target}=bad")
    assert result.returncode == 0 and not result.stderr and result.stdout.count(section) == 1
    for phrase in (
        "run-experiment ./hyperparameters_optimization.py",
        "prepare-experiment",
        "hyperparameters_optimization.execution.trial_workers_by_model",
        "hyperparameters_optimization.oom_recovery.enabled",
        "Nonblank --csv then nonblank --dataset-path",
        "Hyperparameter_Optimization_Results.csv",
        "Cache_",
        "./Logs/hyperparameters_optimization.log",
        "Stop the previous writer first.",
        "Example: make hyperparameters_optimization DETACH=1",
    ):
        assert phrase in result.stdout
    assert invoke(checkout, target, "ARGS=--help --csv private.csv").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_feature_search_help(checkout: Path, system: str) -> None:
    """Require all GA options, recovery limits and effective paths without launching the experiment."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_ga import options

    target = "genetic_algorithm"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make genetic_algorithm  Select features" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    coverage = verify_actions(target, options(), section, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (43, 44, "")
    assert verify_actions(target, options(), section.replace("--hybrid-cpu-budget", ""), pin).problem
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", f"HELP_PAGE_{target}=bad")
    assert result.returncode == 0 and not result.stderr and result.stdout.count(section) == 1
    for phrase in (
        "run-experiment ./genetic_algorithm.py",
        "prepare-experiment",
        "utils.ga_cli.build_cli_parser",
        "genetic_algorithm.multiprocessing.hybrid_cpu_budget",
        "genetic_algorithm.oom_recovery.enabled",
        "execution.resume_progress",
        "Training-v1 rejects any nonempty legacy source",
        "paths.logs_dir/genetic_algorithm.log",
        "Example: make genetic_algorithm DETACH=1",
    ):
        assert phrase in result.stdout
    assert invoke(checkout, target, "ARGS=--help --runs 2").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_selection_help(checkout: Path, system: str) -> None:
    """Check the complete selector page, aliases and retry limits with operational shell calls blocked."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_extratrees import options

    target = "extratrees"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make extratrees  Rank numeric features" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    coverage = verify_actions(target, options(), section, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (27, 30, "")
    for spelling in ("--dataset_path", "--results_dir", "--disable-cv"):
        assert verify_actions(target, options(), section.replace(spelling, ""), pin).problem
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", f"HELP_PAGE_{target}=bad")
    assert result.returncode == 0 and not result.stderr and result.stdout.count(section) == 1
    for phrase in (
        "run-experiment ./extratrees.py",
        "prepare-experiment",
        "utils.extratrees_cli.build_cli_parser",
        "extra_trees.execution and extra_trees.dataset",
        "extra_trees.oom_recovery.enabled",
        "Training-v1",
        ".selection.json",
        ".oom-complete.json",
        "paths.logs_dir/extratrees.log",
        "logging.clean",
        "Example: make extratrees DETACH=1",
    ):
        assert phrase in result.stdout
    assert invoke(checkout, target, "ARGS=--help --combined-files").returncode == 2
    assert invoke(checkout, target, "help", "experiment-dependencies").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("target", ["extratrees", "pca", "rfe"])
def test_selection_recipe_parity(checkout: Path, system: str, target: str) -> None:
    """Keep all three selector launches equivalent to explicit foreground execution with quoted arguments."""
    _compare_plans(checkout, system, target, ([target], [target, "DETACH="]))


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_projection_help(checkout: Path, system: str) -> None:
    """Verify the PCA menu, argument evidence and training boundaries with every shell invocation blocked."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_pca import options

    target = "pca"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make pca  Compare PCA component counts using training folds" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    coverage = verify_actions(target, options(), section, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (33, 34, "")
    for spelling in ("--no-scale_data", "--n_components_list", "utils.pca_cli.cache_enabled"):
        assert verify_actions(target, options(), section.replace(spelling, ""), pin).problem
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", "HELP_PAGE_pca=bad")
    assert result.returncode == 0 and not result.stderr and result.stdout.count(section) == 1
    for phrase in (
        "run-experiment ./pca.py",
        "prepare-experiment",
        "utils.pca_cli.build_cli_parser",
        "mean weighted F1 across folds",
        "only the winner on the 20 percent holdout",
        "pca.oom_recovery.enabled",
        "Training-v1",
        ".selection.json",
        ".oom_recovery",
        "paths.logs_dir/pca.log",
        "logging.clean",
        """Example: make pca ARGS='--dataset_path "data set/sample.csv" --target-column Class --n_components 2'""",
        "Example: make pca DETACH=1",
    ):
        assert phrase in result.stdout
    assert invoke(checkout, target, "ARGS=--n_components 3 --help").returncode == 2
    assert invoke(checkout, target, "help", "experiment-dependencies").returncode == 2
    assert invoke(checkout, target, "help", "unknown-target").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_elimination_help(checkout: Path, system: str) -> None:
    """Check RFE menu text, complete option evidence and worker-specific behavior behind the shell sentinel."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_rfe import options

    target = "rfe"
    menu = invoke(checkout, "help")
    assert menu.returncode == 0 and "make rfe  Select predictors by recursive feature elimination" in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    coverage = verify_actions(target, options(), section, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (29, 30, "")
    for spelling in ("--n_features_to_select", "--step", "utils.rfe_cli.cache_enabled"):
        assert verify_actions(target, options(), section.replace(spelling, ""), pin).problem
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", "HELP_PAGE_rfe=bad")
    assert result.returncode == 0 and not result.stderr and result.stdout.count(section) == 1
    for phrase in (
        "run-experiment ./rfe.py",
        "prepare-experiment",
        "utils.rfe_cli.build_cli_parser",
        "a strict majority of folds",
        "rfe.selection.step",
        "rfe.oom_recovery.enabled",
        "rfe.boot_recovery.policy",
        "Root telegram.enabled",
        "Training-v1",
        ".selection.json",
        ".oom_recovery",
        "The worker clears ./Logs/rfe.log on the initial unsupervised attempt",
        (
            "Example: make rfe ARGS='--dataset_path \"data set/sample.csv\" --target-column Class "
            "--n_features_to_select 5'"
        ),
        "Example: make rfe DETACH=1",
    ):
        assert phrase in result.stdout
    assert invoke(checkout, target, "ARGS=--step 2 --help").returncode == 2
    assert invoke(checkout, target, "help", "pca").returncode == 2
    assert invoke(checkout, target, "help", "unknown-target").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("target", ["stacking", "stacking-full"])
def test_stacking_presets(checkout: Path, system: str, target: str) -> None:
    """Match the displayed preset to a guarded launch plan and reject drift in shared and dynamic arguments."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_stacking import display_options

    menu = invoke(checkout, "help")
    assert f"make {target}  " in menu.stdout
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    options = display_options()
    coverage = verify_actions(target, options, section, pin)
    assert (coverage.actions, coverage.spellings, coverage.problem) == (86, 88, "")
    for missing in ("--skip-combination ", "--sort-pending-by-f1", "--experiment-run-workers"):
        assert verify_actions(target, options, section.replace(missing, ""), pin).problem
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "DETACH=1", f"HELP_PAGE_{target}=bad")
    assert result.returncode == 0 and not result.stderr
    for detail in (
        "run-experiment ./stacking.py",
        "utils.stacking.cli_config.build_cli_parser",
        "evaluation.experiment_run_workers",
        "execution.test_data_augmentation",
        "stacking.oom_recovery.enabled",
        "GeneratorHoldout subdirectory",
        "LOG_DIR/LOG_FILE",
        f"Example: make {target} DETACH=1",
        section,
    ):
        assert detail in result.stdout
    preset = ""
    if target == "stacking-full":
        preset = (
            "--verbose --combined-files --disable-stacking --enable-augmentation --test-augmentation "
            "--enable-feature-selection --enable-hyperparameters --disable-automl --dataset-file-format=csv "
            "--augmentation-file-format=csv --enable-memory-watcher"
        )
        assert preset in result.stdout and "--enable-stacking --enable-automl" in result.stdout
        preset += " "
    else:
        assert "No injected flags" in result.stdout and "replaces execution.test_data_augmentation" in result.stdout
    _compare_plans(checkout, system, "stacking", ([target], [target, "DETACH="]), preset)


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_bot_page(checkout: Path, system: str) -> None:
    """Verify delivery warnings, ordinary launch arguments and rejection of mixed help with an inert shell."""
    target = "telegram_bot"
    result = invoke(checkout, target, "help", f"OS={system}", "DETACH=1", "HELP_PAGE_telegram_bot=bad")
    assert result.returncode == 0 and not result.stderr
    for phrase in (
        "utils.telegram_bot_cli.build_cli_parser",
        "telegram.enabled",
        "can still queue a real test",
        "DDOS_NOTIFICATIONS_DISABLED=1",
        "TELEGRAM_API_KEY",
        "CHAT_ID",
        "POSIX file locks",
        "Queue acceptance does not confirm delivery",
        "LOG_DIR/LOG_FILE",
        'Example: make telegram_bot ARGS="--send-test"',
    ):
        assert phrase in result.stdout
    for flag in ("--h", "--he", "--hel", "'--he'", '"--hel"'):
        page = invoke(checkout, target, f"ARGS={flag}")
        assert page.returncode == 0 and page.stdout == result.stdout
        assert invoke(checkout, target, f"ARGS=--send-test {flag}").returncode == 2
    for invalid in ("--help=", "--he=yes", "-hh", "'--help=x'", '--h""elp'):
        assert invoke(checkout, target, f"ARGS={invalid}").returncode == 2
    assert invoke(checkout, target, "ARGS=--help --send-test").returncode == 2
    assert invoke(checkout, target, "help", "dependencies").returncode == 2
    _compare_plans(checkout, system, target, ([target], [target, "DETACH="]), arguments="--send-test")


@pytest.mark.parametrize("system", ["Linux", "Windows"])
def test_wgangp_page(checkout: Path, system: str) -> None:
    """Guard the generator's prefixes and distinguish actual batch selection from its Make announcement."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_wgangp import options, section

    target = "wgangp"
    menu = invoke(checkout, "help", f"OS={system}")
    assert "make wgangp  Train a conditional generator" in menu.stdout
    result = invoke(checkout, target, "help", f"OS={system}", "DETACH=1", "HELP_PAGE_wgangp=bad")
    assert result.returncode == 0 and not result.stderr
    for phrase in (
        "utils.wgangp_cli.build_cli_parser",
        "run-experiment ./wgangp.py",
        "cannot run under plain cmd.exe",
        "including 0 or false",
        "Only a null effective wgangp.csv_path",
        "gradient_penalty.epsilon",
        "LOG_DIR/LOG_FILE",
        "CSV_PATH is forwarded unquoted",
        "Example: make wgangp MODE=gen N_SAMPLES=1000",
    ):
        assert phrase in result.stdout
    published, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    assert published == section(options()) and published in result.stdout
    assert verify_actions(target, options(), published.partition("--feature_dim ")[0], pin).problem
    for flag in ("--he", "--hel", "'--he'", '"--hel"'):
        page = invoke(checkout, target, f"ARGS={flag}")
        assert page.returncode == 0 and page.stdout == result.stdout
        assert invoke(checkout, target, f"ARGS=--mode gen {flag}").returncode == 2
    for invalid in (
        "--h",
        "--help=",
        '--help="bad option"',
        "--he=yes",
        "-hh",
        "'--help=x'",
        '--h""elp',
        "--help --epochs 4",
    ):
        assert invoke(checkout, target, f"ARGS={invalid}").returncode == 2
    assert invoke(checkout, target, "help", "clean").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("path", [None, "", "train.csv", "samples"])
@pytest.mark.parametrize(
    "output", ["--help results.csv", "saved --help results.csv", "saved --help", "--he directory/train.csv"]
)
def test_wgangp_forwarding(checkout: Path, system: str, path: str | None, output: str) -> None:
    """Record the actual Make prefix for defaults, batch, file and directory without executing the worker."""
    make = shutil.which("make")
    assert make
    (checkout / "samples").mkdir()
    overrides = []
    expected = ["./wgangp.py"]
    if path is not None:
        overrides = [
            f"CSV_PATH={path}",
            "MODE=train",
            "EPOCHS=4",
            "N_SAMPLES=0.5",
            "USE_AMP=0",
            "COMPILE=false",
            "FROM_SCRATCH=1",
        ]
        if path:
            expected += ["--csv_path", path]
        expected += [
            "--mode",
            "train",
            "--epochs",
            "4",
            "--n_samples",
            "0.5",
            "--use_amp",
            "--compile",
            "--from_scratch",
        ]
    before = _state(checkout)
    result = subprocess.run(
        [
            make,
            "-s",
            "-o",
            "experiment-dependencies",
            "wgangp",
            f"OS={system}",
            "CLEAR_CMD=:",
            "ENSURE_LOG_DIR=:",
            "PYTHON=./sentinel",
            "RUN_AND_LOG=printf '%s\\n' $(1)",
            *overrides,
            f'ARGS=--epochs 7 --historical-training-time-s 12 --out_file "{output}"',
        ],
        cwd=checkout,
        env={"HOME": str(checkout), "PATH": str(checkout)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0 and not result.stderr
    expected += ["--epochs", "7", "--historical-training-time-s", "12", "--out_file", output]
    lines = result.stdout.splitlines()
    assert ("Running in batch mode" in lines[0]) == (path == "")
    assert lines[3 if path == "" else 1 :] == expected
    assert _state(checkout) == before


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("target", ["dependencies", "experiment-dependencies", "dev-dependencies", "services-setup"])
def test_setup_help(checkout: Path, system: str, target: str) -> None:
    """Require fixed setup contracts before environment creation, pip or recursive Make can run."""
    menu = invoke(checkout, "help", f"OS={system}")
    assert menu.returncode == 0 and f"make {target}  " in menu.stdout
    result = invoke(checkout, target, "ARGS=--help", f"OS={system}", "VENV=my env", "PYTHON=./sentinel")
    assert result.returncode == 0 and not result.stderr
    page = result.stdout
    for term in ("No script arguments are accepted.", "ARGS is not forwarded", 'VENV="local tools"', "PYTHON"):
        assert term in page
    if target != "services-setup":
        assert "--upgrade pip" in page and "PYTHON_CMD" in page
    if target in {"experiment-dependencies", "dependencies"}:
        for term in ("utils.table_images", "--timeout-ms", "1500 seconds", "sudo -n", "Chromium"):
            assert term in page
    if target in {"services-setup", "dependencies"}:
        for term in ("utils.service_setup", "--env-file", "telegram.enabled", "boot_recovery", "XDG_CONFIG_HOME"):
            assert term in page
        assert "XDG_STATE_HOME from the selected producer or local provider" in page
        assert "then the inherited value, then ~/.local/state" in page
        assert "existing host binding blocks setup" in page
    if target == "dependencies":
        assert "experiment-dependencies" in page and "recursive make services-setup" in page
    if target == "dev-dependencies":
        assert "-c requirements.txt -r requirements-dev.txt" in page
    assert invoke(checkout, target, "ARGS=--help --install").returncode == 2
    assert invoke(checkout, "help", target, "clean").returncode == 2


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("target", ["dependencies", "experiment-dependencies", "dev-dependencies", "services-setup"])
def test_setup_recipes(checkout: Path, system: str, target: str) -> None:
    """Trace setup plans with a recording shell and ensure no worker receives ARGS."""
    make = shutil.which("make")
    assert make
    _install_probe(checkout)
    before = _state(checkout)
    plan = subprocess.run(
        [make, "-s", target, f"OS={system}", "SHELL=./probe", "MAKE=./sentinel", "VENV=my env", "ARGS=--unused"],
        cwd=checkout,
        env={"HOME": str(checkout), "PATH": str(checkout)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert plan.returncode == 0 and not plan.stderr
    assert _state(checkout) == before
    commands = plan.stdout
    assert "--unused" not in commands
    python = "Scripts/python.exe" if system == "Windows" else "bin/python3"
    assert f'"my env/{python}" -m ' in commands
    assert ('-m venv "my env"' in commands) == (target != "services-setup")
    assert ("--upgrade pip" in commands) == (target != "services-setup")
    assert ("-c requirements.txt -r requirements-dev.txt" in commands) == (target == "dev-dependencies")
    runtime = target in {"experiment-dependencies", "dependencies"}
    assert ("-r requirements.txt" in commands) == runtime
    assert ("-m utils.table_images" in commands) == runtime
    assert ("-m utils.service_setup" in commands) == (target == "services-setup")
    assert ("./sentinel services-setup" in commands) == (target == "dependencies")


_QUALITY_PLANS = {
    "check-syntax": ("compile(Path(p).read_bytes()",),
    "check-lint": ("'ruff' , 'check'", "'flake8'"),
    "check-format": ("'black' , '--check'",),
    "check-types": ("'mypy' , '--explicit-package-bases'",),
    "check-dependencies": ("-m pip check",),
    "fix-style": ("'black'", "'ruff'", "'--fix'", "'--fixable'", "W291,W292,W293"),
    "generate_requirements": ("freeze > requirements.txt",),
}


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize("target", ["check-build", *_QUALITY_PLANS])
def test_quality_plans(checkout: Path, system: str, target: str) -> None:
    """Check fixed quality invocations and serial ordering without compiling, fixing or overwriting files."""
    make = shutil.which("make")
    assert make
    (checkout / "my tools").mkdir()
    (checkout / "requirements.txt").write_bytes(b"preserve\n")
    _install_probe(checkout)
    before = _state(checkout)
    plan = subprocess.run(
        [make, "-s", target, f"OS={system}", "SHELL=./probe", "VENV=my tools", "ARGS=--unused"],
        cwd=checkout,
        env={"HOME": str(checkout), "PATH": str(checkout)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert plan.returncode == 0 and not plan.stderr and _state(checkout) == before
    commands = plan.stdout
    assert "--unused" not in commands and "-m venv" not in commands
    freeze = target == "generate_requirements"
    if system == "Windows":
        executable = "Scripts/pip.exe" if freeze else "Scripts/python.exe"
    else:
        executable = "bin/pip" if freeze else "bin/python3"
    assert f'"my tools/{executable}"' in commands
    goals = [key for key in _QUALITY_PLANS if key.startswith("check-")] if target == "check-build" else [target]
    for goal in goals:
        for token in _QUALITY_PLANS[goal]:
            assert token in commands
            commands = commands.partition(token)[2]
    assert ("'ls-files'" in plan.stdout) == (target not in {"check-dependencies", "generate_requirements"})
    assert ("--fix" in plan.stdout) == (target == "fix-style")
    assert (" > requirements.txt" in plan.stdout) == freeze


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize(
    ("target", "terms"),
    [
        (
            "check-build",
            ("check-syntax", "check-lint", "check-format", "check-types", "check-dependencies", "Parallel"),
        ),
        ("check-syntax", ("compile", "bytes", "warnings")),
        ("check-lint", ("ruff check", "flake8", ".flake8", "pyproject.toml")),
        ("check-format", ("black --check", "120", "pyproject.toml")),
        ("check-types", ("mypy --explicit-package-bases", "MYPYPATH")),
        ("check-dependencies", ("pip check", "installed", "No repair")),
        ("fix-style", ("black", "--fix --fixable W291,W292,W293", "partial edits")),
        ("generate_requirements", ("PIP", "freeze > requirements.txt", "truncates", "private URLs")),
    ],
)
def test_quality_help(checkout: Path, system: str, target: str, terms: tuple[str, ...]) -> None:
    """Verify tool-specific guidance and protect existing requirements from help and invalid mixed requests."""
    requirements = checkout / "requirements.txt"
    requirements.write_bytes(b"keep this file")
    menu = invoke(checkout, "help", f"OS={system}")
    assert menu.returncode == 0 and f"make {target}  " in menu.stdout
    result = invoke(checkout, target, "help", f"OS={system}", "PIP=./sentinel", "PYTHON=./sentinel")
    assert result.returncode == 0 and not result.stderr
    for term in (
        *terms,
        "VENV",
        "PYTHON_CMD",
        "No YAML",
        "No script arguments are accepted.",
        f"Example: make {target}",
    ):
        assert term in result.stdout
    if target not in {"check-dependencies", "generate_requirements"}:
        assert "git ls-files -z" in result.stdout
    assert invoke(checkout, target, "ARGS=--help --fix").returncode == 2
    assert invoke(checkout, target, "help", "clean").returncode == 2
    assert requirements.read_bytes() == b"keep this file"


@pytest.mark.parametrize("system", ["Linux", "Windows"])
@pytest.mark.parametrize(
    ("target", "risk"),
    [
        ("comments_standardizer", "../Logs/comments_standardizer.log"),
        ("configuration_sections_standardizer", "without redaction"),
        ("function_order_validator", "functions_order_report.json"),
        ("function_size_reporter", "function_size_report-general.json"),
        ("functions_committer", "git push"),
        ("imports_placement", "../Logs/imports_placement.log"),
        ("imports_scanner", "Skip relative imports"),
        ("readme_committer", "git push"),
        ("standalone_comments_cleaner", "19 paths in FILES"),
        ("unused_functions_finder", "unused_functions_report.json"),
    ],
)
def test_maintenance_pages(checkout: Path, system: str, target: str, risk: str) -> None:
    """Keep inspection ahead of package setup, source edits and Git commands for every maintenance goal."""
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from Scripts.help_maintenance import options

    script = "readme_sections_committer" if target == "readme_committer" else target
    assert f"make {target}  " in invoke(checkout, "help").stdout
    result = invoke(checkout, target, "ARGS=-h", f"OS={system}", "DETACH=1", "CLEAR_CMD=./sentinel")
    assert result.returncode == 0 and not result.stderr
    for term in (
        risk,
        f"./Scripts/{script}.py",
        "dependencies",
        "services-setup",
        "DETACH",
        "LOG_DIR",
        "LOG_FILE",
        "CLEAR_CMD",
        "telegram.enabled",
        "VERBOSE",
        "-h, --help",
        f"Example: make {target} help",
    ):
        assert term in result.stdout
    published, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), target)
    assert published in result.stdout
    assert not verify_actions(target, options(script), published, pin).problem
    assert verify_actions(target, options(script), published.replace("--help", ""), pin).problem
    for invalid in ("--he", "--hel", "-h=bad", "--help=yes", "--help extra", "'--help=x'", "--h"):
        assert invoke(checkout, target, f"ARGS={invalid}").returncode == 2
    assert invoke(checkout, target, "help", "clean").returncode == 2
    if target == "readme_committer":
        assert "./Logs/readme_sections_committer.log" in result.stdout
        assert "START_SECTION" in result.stdout and "END_SECTION" in result.stdout
    _maintenance_plan(checkout, system, target, script)


def _maintenance_plan(checkout: Path, system: str, target: str, script: str) -> None:
    """Record the original foreground recipe with literal help-like data in a shell that cannot run it."""
    make = shutil.which("make")
    assert make
    _install_probe(checkout)
    before = _state(checkout)
    value = '"saved --help results" --helper'
    plan = subprocess.run(
        [make, "-s", target, f"OS={system}", "SHELL=./probe", "MAKE=./sentinel", "DETACH=", f"ARGS={value}"],
        cwd=checkout,
        env={"HOME": str(checkout), "PATH": str(checkout)},
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert plan.returncode == 0 and not plan.stderr and _state(checkout) == before
    assert "./sentinel services-setup" in plan.stdout and "prepare-experiment" not in plan.stdout
    assert f"run-experiment ./Scripts/{script}.py {value}" in " ".join(plan.stdout.split())


def test_cleanup_help(checkout: Path) -> None:
    """Protect a spaced environment and nested caches even for malformed help requests."""
    environment = checkout / "my env"
    cache = environment / "__pycache__"
    cache.mkdir(parents=True)
    (cache / "example.pyc").touch()
    assert "make clean  Delete" in invoke(checkout, "help").stdout
    for system in ("Windows_NT", "Linux"):
        args = ("clean", f"OS={system}", "VENV=my env")
        result = invoke(checkout, *args, "ARGS=--help")
        assert result.returncode == 0 and not result.stderr
        for term in ("VENV", "venv", "rm", "rmdir", "find", "*.pyc", "__pycache__", "nul", "ARGS"):
            assert term in result.stdout
        assert "my env" not in result.stdout
        for flag in ("--help=yes", "-h=1", "--hel", "--help --force"):
            assert invoke(checkout, *args, f"ARGS={flag}").returncode == 2
    plan = invoke(checkout, "-n", "clean", "OS=Windows_NT", "VENV=my env")
    assert plan.returncode == 0 and not plan.stderr
    assert plan.stdout.splitlines() == [
        'rm -rf -- "my env" || rmdir /S /Q "my env" 2>nul',
        "find . -type f -name '*.pyc' -delete || del /S /Q *.pyc 2>nul",
        "find . -type d -name '__pycache__' -delete || rmdir /S /Q __pycache__ 2>nul",
    ]


@pytest.mark.parametrize(
    "goal,terms",
    [
        ("reproduction-package", ("Scripts/reviewer.sha256", "private temporary file", "No upload occurs")),
        ("reproduction-verify", ("Check reproduction.extract", "No upload occurs", "results.zip")),
        ("benchmark-pipeline", ("requirements-demo.lock", "browser smoke test", "summary.json")),
    ],
)
def test_reproduction_pages(checkout: Path, goal: str, terms: tuple[str, ...]) -> None:
    """Match each fixed action or benchmark launcher to its native options and literal argument transport."""
    from Scripts import help_benchmark, help_reproduction, reproduction
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section
    from utils import benchmark_options

    if goal == "benchmark-pipeline":
        arguments = help_benchmark.options(benchmark_options.build_parser(help_benchmark.ENTRY))
        command = "Scripts.benchmark_pipeline"
        option = "--benchmark-repetitions"
    else:
        arguments = help_reproduction.options(reproduction.build_parser(help_reproduction.ENTRY))
        command = f"Scripts.reproduction {goal}"
        option = "--reproduction-archive"
    section, pin = reviewed_section(MAKEFILE.read_text(encoding="utf-8"), goal)
    assert not verify_actions(goal, arguments, section, pin).problem
    assert verify_actions(goal, arguments, section.replace(option, ""), pin).problem
    assert f"make {goal}  " in invoke(checkout, "help").stdout
    for system in ("Linux", "Windows_NT"):
        page = invoke(checkout, goal, "ARGS=--help", f"OS={system}", "PYTHON_CMD=./sentinel")
        assert page.returncode == 0 and not page.stderr
        for term in (*terms, section, command, "POSIX shlex.split", "Windows: Unsupported", "PYTHON_CMD"):
            assert term in page.stdout
    for flag in ("--help=yes", "-hh", "--hel", "--config bad --help"):
        assert invoke(checkout, goal, f"ARGS={flag}").returncode == 2
    assert invoke(checkout, goal, "help", "clean").returncode == 2
    _check_forwarding(checkout, goal, command, "PYTHON_CMD")
