"""Exercise manual command coverage with harmless observations and isolated delegates."""

from dataclasses import replace

import pytest

from Scripts.cli_exposure import Entry, fingerprint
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
    return manual_digest(_TOOL, fingerprint(_TOOL, _PATHS, _SOURCES), observed, manual)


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
