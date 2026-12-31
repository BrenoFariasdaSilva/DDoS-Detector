"""Exercise manual command coverage with harmless observations and isolated delegates."""

from dataclasses import replace
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import pytest

from Scripts import documentation_report
from Scripts.cli_exposure import Entry
from Scripts.cli_manual import Manual, Observed, manual_digest, verify_manual
from Scripts.help_arguments import Note

_TOOL = Entry("tool", "manual", "Reads literal input.")
_PATHS = {"tool": "tool.sh"}
_SOURCES = {"tool.sh": b"# fixture"}
_NOTE = Note(("-n", "--number"), "Integer", "0", "Once", "run.limit", "CLI then YAML", "Limit")
_MANUAL = Manual((_NOTE,), "Use shell quoting")
_OBSERVED = Observed((_NOTE.key,), ("-n 0 accepted", "--number 1 accepted", "--unknown rejected"))


def _approval(observed: Observed, manual: Manual) -> str:
    """Create synthetic evidence only for the fixture's original source."""
    return manual_digest(_TOOL, _PATHS, _SOURCES, observed, manual)


def test_local_arguments() -> None:
    """Retain distinct counts for actions and spellings and reject stale inputs."""
    approved = _approval(_OBSERVED, _MANUAL)
    result = verify_manual(_TOOL, _PATHS, _SOURCES, _OBSERVED, _MANUAL, approved, {})
    assert result.report() == "tool actions=1/1 spellings=2/2"
    changed = replace(_MANUAL, notes=(replace(_NOTE, default="1"),))
    for sources, observed, manual, stamp in (
        ({"tool.sh": b"changed"}, _OBSERVED, _MANUAL, approved),
        (_SOURCES, replace(_OBSERVED, probes=("rejected",)), _MANUAL, approved),
        (_SOURCES, _OBSERVED, changed, approved),
        (_SOURCES, _OBSERVED, _MANUAL, ""),
    ):
        with pytest.raises(ValueError, match="stale manual"):
            verify_manual(_TOOL, _PATHS, sources, observed, manual, stamp, {})


@pytest.mark.parametrize(
    "manual",
    [
        Manual((), "Quoted"),
        replace(_MANUAL, no_arguments="No options"),
        replace(_MANUAL, quoting=""),
        replace(_MANUAL, notes=(replace(_NOTE, yaml=""),)),
        replace(_MANUAL, notes=(replace(_NOTE, key=("--unknown",)),)),
    ],
)
def test_invalid_notes(manual: Manual) -> None:
    """Even matching digests cannot justify unsupported or incomplete documentation."""
    with pytest.raises(ValueError):
        verify_manual(_TOOL, _PATHS, _SOURCES, _OBSERVED, manual, _approval(_OBSERVED, manual), {})


def test_explicit_empty_command() -> None:
    """Require an independent observation and a reason for an empty denominator."""
    observed = Observed((), ("empty input accepted", "unexpected token rejected"))
    manual = Manual((), "No input accepted", "Fixed command")
    approved = _approval(observed, manual)
    result = verify_manual(_TOOL, _PATHS, _SOURCES, observed, manual, approved, {})
    assert result.actions == result.spellings == 0
    with pytest.raises(ValueError, match="decision"):
        verify_manual(_TOOL, _PATHS, _SOURCES, observed, Manual((), "None"), approved, {})
    with pytest.raises(ValueError, match="observations"):
        verify_manual(_TOOL, _PATHS, _SOURCES, Observed((), ()), manual, approved, {})


def test_real_transport(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """Capture the wrapper's literal tokens and error behavior before operational dispatch."""
    monkeypatch.setattr(sys, "argv", ["check", "--limit", "0"])
    monkeypatch.setenv("ARGS", '--config "two words.yaml" --no-details')
    with patch.object(documentation_report, "main", return_value=0) as destination:
        with pytest.raises(SystemExit) as exit_ok:
            runpy.run_module("Scripts.check_docstrings", run_name="__main__")
        assert exit_ok.value.code == 0
        tokens = destination.call_args.args[0]
        destination.assert_called_once_with(["--config", "two words.yaml", "--no-details", "--limit", "0"], check=True)
        monkeypatch.setenv("ARGS", '"')
        with pytest.raises(SystemExit) as invalid:
            runpy.run_module("Scripts.check_docstrings", run_name="__main__")
        assert invalid.value.code == 2 and destination.call_count == 1
        assert "invalid quoting in ARGS" in capsys.readouterr().err

    parser = documentation_report.parser(check=True)
    parsed = parser.parse_args(tokens)
    assert parsed.details is False and parsed.limit == 0
    groups = tuple(tuple(action.option_strings) for action in parser._actions)
    assert len(groups) == 9
    paths = {"wrapper": "Scripts/check_docstrings.py", "check": "Scripts/documentation_report.py"}
    root = Path(__file__).resolve().parents[1]
    sources = {path: (root / path).read_bytes() for path in paths.values()}
    entry = Entry("wrapper", "manual", "Token transport only", (paths["check"],))
    observed = Observed((), (repr(tokens), "unmatched quote rejected"), "check", groups)
    manual = Manual((), "POSIX shlex splits ARGS before literal argv. Invalid quoting exits 2.")
    approved = manual_digest(entry, paths, sources, observed, manual)
    result = verify_manual(entry, paths, sources, observed, manual, approved, {"check": groups})
    assert result.actions == result.spellings == 0
    with pytest.raises(ValueError, match="unsupported forwarded"):
        verify_manual(entry, paths, sources, observed, manual, approved, {"check": groups[:-1]})
    duplicate = replace(observed, local=(groups[0],))
    with pytest.raises(ValueError, match="duplicate forwarded"):
        verify_manual(entry, paths, sources, duplicate, manual, approved, {"check": groups})


def test_worker_is_private() -> None:
    """Keep the internal benchmark protocol outside the supplied public entry map."""
    worker = Entry("worker", "manual", "Private positional action")
    with pytest.raises(ValueError, match="unknown entry"):
        verify_manual(worker, _PATHS, _SOURCES, _OBSERVED, _MANUAL, "", {})


def test_changed_delegate() -> None:
    """Invalidate approval when the terminal switches between two pinned dependencies."""
    entry = _TOOL._replace(dependencies=("first", "second"))
    sources = {**_SOURCES, "first": b"first", "second": b"second"}
    paths = {**_PATHS, "terminal": "first"}
    groups = (("--all",),)
    observed = replace(_OBSERVED, delegate="terminal", forwarded=groups)
    approved = manual_digest(entry, paths, sources, observed, _MANUAL)
    paths["terminal"] = "second"
    with pytest.raises(ValueError, match="stale manual"):
        verify_manual(entry, paths, sources, observed, _MANUAL, approved, {"terminal": groups})
