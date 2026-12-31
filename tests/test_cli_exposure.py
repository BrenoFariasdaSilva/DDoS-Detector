"""Prevent silent loss of public commands, shared registrations and unresolved sites."""

import pytest

from Scripts.cli_discovery import discover
from Scripts.cli_exposure import Decision, Entry, fingerprint, reconcile

_FILES = {
    "run.py": b"import sys\nforward(sys.argv)",
    "help.py": b"p.add_argument(flag)",
    "manual.sh": b'echo "$1"',
}
_EXPECTED = {"run": "run.py", "manual": "manual.sh"}


def test_pin_context() -> None:
    """Require fresh review after changing a helper, its caller, the mapping or the reason."""
    site = discover({"help.py": _FILES["help.py"]})[0]
    decision = Decision(site, ("run",), "Shared registration used by run")
    stamp = fingerprint(decision, _EXPECTED, _FILES)
    for path in ("run.py", "help.py"):
        assert fingerprint(decision, _EXPECTED, _FILES | {path: b"changed"}) != stamp
    assert fingerprint(decision, {"run": "manual.sh"}, _FILES) != stamp
    assert fingerprint(decision._replace(reason="Updated"), _EXPECTED, _FILES) != stamp


def test_invalid_reviews() -> None:
    """Reject references outside the inventory and unexplained internal classifications."""
    site = discover({"help.py": _FILES["help.py"]})[0]
    for record in (
        Entry("run", "unknown", "Unsupported"),
        Entry("removed", "manual", "Unknown"),
        Decision(site, (), " "),
        Decision(site, ("run", "run"), "Repeated owner"),
        Decision(site, ("other",), "Unknown owner"),
    ):
        with pytest.raises(ValueError):
            fingerprint(record, _EXPECTED, _FILES)


def test_unresolved() -> None:
    """Expose omissions even when valid manual and parser entry records exist."""
    entries = (Entry("run", "parser", "Delegated"), Entry("manual", "manual", "Shell positional input"))
    result = reconcile(_FILES, _EXPECTED, [(entry, fingerprint(entry, _EXPECTED, _FILES)) for entry in entries])
    assert not result.missing_entries and len(result.missing_sites) == 2
    assert result.unbacked == ("run",)
    with pytest.raises(ValueError, match="incomplete"):
        result.require_complete()
    assert reconcile(_FILES, _EXPECTED, []).missing_entries == ("manual", "run")
