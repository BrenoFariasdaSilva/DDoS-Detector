"""Verify end-to-end argument evidence and keep partial rollout counts explicit."""

import argparse
from pathlib import Path
from unittest.mock import patch

import pytest

from Scripts.cli_coverage import ManualReview, ParserReview, Report, assess
from Scripts.cli_discovery import discover
from Scripts.cli_exposure import Decision, Entry, fingerprint
from Scripts.cli_manual import Manual, Observed, manual_digest, verify_manual
from Scripts.cli_publication_flags import publication_actions
from Scripts.cli_registration import registration_groups
from Scripts.help_documentation import documentation_check, reviewed_section
from Scripts.help_pages import Arguments

_ROOT = Path(__file__).resolve().parents[1]
_CHECK = "check-docstrings"
_REPORT = "Scripts/documentation_report.py"
_WORKER = "Scripts/benchmark_worker.py"
_WRAPPER = "Scripts/check_docstrings.py"


def _pilot(approval: str | None = None, omit: str = "") -> Report:
    """Supply a real parser and published section with synthetic ownership and transport evidence."""
    sources = {path: (_ROOT / path).read_bytes() for path in (_REPORT, _WORKER, _WRAPPER)}
    launchers = {_CHECK: _REPORT, "args": _WRAPPER}
    wrapper = Entry("args", "manual", "Transport layer", (_REPORT,))
    records: list[Entry | Decision] = [wrapper, Entry(_CHECK, "parser", "Regression parser")]
    for site in discover(sources):
        if site.path == _WORKER:
            records.append(Decision(site, (), "Private protocol"))
        else:
            owner = "args" if site.path == _WRAPPER else _CHECK
            records.append(Decision(site, (owner,), "Fixture ownership"))
    reviews = [(item, fingerprint(item, launchers, sources)) for item in records]
    if omit == "decision":
        reviews = [
            (item, pin) for item, pin in reviews if not isinstance(item, Decision) or item.site.names != ("--base",)
        ]
        omit = ""
    arguments = documentation_check().arguments
    assert isinstance(arguments, Arguments)
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    section, pin = reviewed_section(makefile)
    groups = tuple(tuple(action.option_strings) for action in arguments.parser._actions)
    observed = Observed((), ("Quoted path preserved",), _CHECK, groups)
    manual = Manual((), "POSIX shlex before argv")
    stamp = manual_digest(wrapper, launchers, sources, observed, manual)
    evidence: dict[str, ParserReview | ManualReview] = {
        "args": ManualReview(observed, manual, stamp),
        _CHECK: ParserReview(arguments, section, pin if approval is None else approval),
    }
    if omit:
        del evidence[omit]
    return assess(sources, launchers, reversed(reviews), evidence)


def test_integrated_pilot() -> None:
    """Count the parser once, preserve private reasons and report the zero-cost transport."""
    report = _pilot()
    report.require_complete()
    assert report.lines()[:2] == ("args actions=0/0 spellings=0/0", "check-docstrings actions=9/9 spellings=11/11")
    assert report.exclusions and all(_WORKER in item and "Private protocol" in item for item in report.exclusions)
    assert report.lines() == _pilot().lines()


def test_stale_destination() -> None:
    """Withhold transport credit when parser semantics are unverified."""
    report = _pilot(approval="stale")
    assert "actions=0/9 spellings=0/11" in report.lines()[0]
    assert "unsupported forwarded" in report.problems[0]
    with pytest.raises(ValueError, match="incomplete"):
        report.require_complete()


@pytest.mark.parametrize("name", ["args", _CHECK])
def test_missing_entry(name: str) -> None:
    """Never turn absent evidence into a verified empty denominator."""
    report = _pilot(omit=name)
    assert any(message.startswith(name + " unknown totals") for message in report.problems)
    with pytest.raises(ValueError, match="incomplete"):
        report.require_complete()


def test_unclassified_source() -> None:
    """List every unresolved site and refuse empty discovery or missing classifications."""
    sources = {"tool.py": b"import sys\nprint(sys.argv)"}
    report = assess(sources, {"tool": "tool.py"}, (), {})
    assert "blocked tool missing classification" in report.lines()
    assert any(item.startswith("unclassified tool.py:") for item in report.problems)
    with pytest.raises(ValueError, match="incomplete"):
        report.require_complete()
    with pytest.raises(ValueError, match="empty public"):
        assess({}, {}, (), {})


def test_registration_drift() -> None:
    """Catch a missing alias even before consulting the parser documentation digest."""
    sources = {"tool.py": b"parser.add_argument('-h', '--help', '--extra')"}
    (site,) = discover(sources)
    args = documentation_check().arguments
    assert isinstance(args, Arguments)
    with pytest.raises(ValueError, match="missing registration"):
        registration_groups(args.parser, "tool.py", (Decision(site, ("tool",), "Public"),), sources)


def test_dynamic_group() -> None:
    """Include the publication selector once and reject changed conflict rules."""
    path = "Scripts/zenodo_publish.py"
    source = (_ROOT / path).read_bytes()
    selector = publication_actions(source)
    selector.add_argument("--dataset")
    groups = registration_groups(selector, path, (), {path: source})
    assert groups == (("--draft-only",), ("--publish",), ("--dry-run",), ("--dataset",))
    selector._mutually_exclusive_groups[0].required = True
    with pytest.raises(ValueError, match="publication action"):
        registration_groups(selector, path, (), {path: source})


def test_section_boundaries() -> None:
    """Refuse duplicate pages or sections that spill into the next definition."""
    makefile = (_ROOT / "Makefile").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        reviewed_section(makefile + makefile)
    with pytest.raises(ValueError, match="invalid"):
        reviewed_section(makefile.replace("\nArguments\n", "\nendef\nArguments\n"))


def test_ablation_verbosity(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep analysis display overrides outside science settings and the restricted test runner."""
    import ablation
    from utils.ablation.configuration import parser, resolve

    monkeypatch.chdir(tmp_path)
    cli = parser()
    groups = registration_groups(cli, "ablation.py", (), {})
    assert ("--verbose", "--no-verbose") in groups and ("--quiet",) in groups
    assert not resolve([]).verbose and resolve(["--verbose"]).verbose
    (tmp_path / "config.yaml").write_text("ablation: {execution: {verbose: true}}", encoding="utf-8")
    assert resolve([]).verbose
    for flag in ("--quiet", "--no-verbose"):
        settings = resolve([flag])
        assert not settings.verbose and "verbose" not in settings.config["execution"]
    with pytest.raises(SystemExit) as conflict:
        cli.parse_args(["--verbose", "--quiet"])
    assert conflict.value.code == 2
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_ablation_fixture.py").touch()
    monkeypatch.setenv("ARGS", "-k sample -q -x")
    with patch("subprocess.run") as runner:
        runner.return_value.returncode = 0
        assert ablation.make_pytest() == 0
        assert runner.call_args.args[0][-4:-1] == ["-k=sample", "-q", "-x"]
    monkeypatch.setenv("ARGS", "--verbose")
    with patch("subprocess.run", side_effect=AssertionError), pytest.raises(SystemExit) as invalid:
        ablation.make_pytest()
    assert invalid.value.code == 2


def test_partial_classification() -> None:
    """Withhold even the verified pilot when a source decision is missing."""
    report = _pilot(omit="decision")
    assert not report.entries and report.problems[0].startswith("unclassified")
    with pytest.raises(ValueError, match="incomplete"):
        report.require_complete()


def test_nested_forwarding() -> None:
    """Allow repeated help and sibling flags only against exact destination groups."""
    parser = argparse.ArgumentParser(prog="fixture")
    commands = parser.add_subparsers()
    for name in ("read", "write"):
        commands.add_parser(name, help=name).add_argument("--file")
    groups = registration_groups(parser, "tool.py", (), {})
    assert groups.count(("-h", "--help")) == 3 and groups.count(("--file",)) == 2
    wrapper = Entry("args", "manual", "Transport", ("tool.py",))
    paths = {"args": "args.sh", "tool": "tool.py"}
    sources = dict.fromkeys(paths.values(), b"# fixture")
    observed = Observed((), ("Preserved",), "tool", groups)
    manual = Manual((), "Shell quoting")
    stamp = manual_digest(wrapper, paths, sources, observed, manual)
    assert verify_manual(wrapper, paths, sources, observed, manual, stamp, {"tool": groups}).actions == 0
    with pytest.raises(ValueError, match="unsupported forwarded"):
        verify_manual(wrapper, paths, sources, observed, manual, stamp, {"tool": groups[:-1]})
