"""Prevent silent loss of public commands, shared registrations and unresolved sites."""

from pathlib import Path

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


def test_conflicts_and_drift() -> None:
    """Reject duplicate, removed and modified evidence rather than reducing the inventory."""
    entry = Entry("run", "parser", "Delegates to helper")
    site = discover({"help.py": _FILES["help.py"]})[0]
    decision = Decision(site, ("run",), "Dynamic registration for run")
    reviews = [(record, fingerprint(record, _EXPECTED, _FILES)) for record in (entry, decision)]
    for review in reviews:
        with pytest.raises(ValueError, match="duplicate"):
            reconcile(_FILES, _EXPECTED, [*reviews, review])
    with pytest.raises(ValueError, match="stale"):
        reconcile(_FILES | {"help.py": b"p.add_argument('--new')"}, _EXPECTED, reviews)
    with pytest.raises(ValueError, match="unknown entry"):
        reconcile(_FILES, {"manual": "manual.sh"}, reviews)
    with pytest.raises(ValueError, match="invalid public"):
        reconcile(_FILES, {"old": "removed.sh"}, [])
    with pytest.raises(ValueError, match="empty"):
        reconcile(_FILES, {}, [])
    unknown = Decision(site._replace(line=100), ("run",), "Incorrect line")
    with pytest.raises(ValueError, match="unknown"):
        reconcile(_FILES, _EXPECTED, [(unknown, fingerprint(unknown, _EXPECTED, _FILES))])


def test_manual_inventory() -> None:
    """Require a separate public entry even when no Python command exists."""
    files = {"manual.sh": _FILES["manual.sh"]}
    expected = {"manual": "manual.sh"}
    entry = Entry("manual", "manual", "First shell positional parameter")
    reconcile(files, expected, [(entry, fingerprint(entry, expected, files))]).require_complete()
    with pytest.raises(ValueError, match="incomplete"):
        reconcile(files, expected, []).require_complete()


def test_real_delegation() -> None:
    """Keep shared parser registrations distinct from private worker arguments in a fixture review."""
    root = Path(__file__).resolve().parents[1]
    wrapper = "Scripts/check_docstrings.py"
    report = "Scripts/documentation_report.py"
    worker = "Scripts/benchmark_worker.py"
    files = {path: (root / path).read_bytes() for path in (wrapper, report, worker)}
    expected = {"check-docstrings": wrapper, "report": report}
    records: list[Entry | Decision] = [
        Entry("check-docstrings", "parser", "Wrapper selects comparison defaults"),
        Entry("report", "parser", "Direct module execution"),
    ]
    sites = discover(files)
    for site in sites:
        if site.path == worker:
            records.append(Decision(site, (), "Private CPU benchmark subprocess protocol"))
        elif site.path == wrapper:
            records.append(Decision(site, ("check-docstrings",), "Wrapper forwards ARGS and argv"))
        elif site.kind == "guard":
            records.append(Decision(site, ("report",), "Direct module guard"))
        else:
            records.append(Decision(site, tuple(expected), "Shared parser factory and argument handling"))
    reviews = [(record, fingerprint(record, expected, files)) for record in records]
    result = reconcile(files, expected, reversed(reviews))
    result.require_complete()
    assert result == reconcile(files, expected, reviews)
    assert sum(not item.owners for item in result.decisions) == 2
    shared = [item for item in result.decisions if item.site.kind == "argument"]
    assert len(shared) == 8 and all(item.owners == tuple(expected) for item in shared)


def test_intermediary() -> None:
    """Pin re-exports that can redirect a command without adding a parser site."""
    files = {
        "run.py": b"from bridge import run\nif __name__ == '__main__': run()",
        "bridge.py": b"from public import run",
        "public.py": b"p.parse_args()",
        "private.py": b"other.parse_args()",
    }
    expected = {"run": "run.py"}
    entry = Entry("run", "parser", "Delegated through bridge")
    reviews: list[tuple[Entry | Decision, str]] = []
    for site in discover(files):
        internal = site.path == "private.py"
        decision = Decision(site, () if internal else ("run",), "Private worker" if internal else "Public launcher")
        reviews.append((decision, fingerprint(decision, expected, files)))
    incomplete = reconcile(files, expected, [*reviews, (entry, fingerprint(entry, expected, files))])
    assert incomplete.uncovered_sources == ("bridge.py",)
    with pytest.raises(ValueError, match="incomplete"):
        incomplete.require_complete()
    entry = entry._replace(dependencies=("bridge.py",))
    reviews.append((entry, fingerprint(entry, expected, files)))
    reconcile(files, expected, reviews).require_complete()
    with pytest.raises(ValueError, match="stale"):
        reconcile(files | {"bridge.py": b"from private import run"}, expected, reviews)
    del files["bridge.py"]
    with pytest.raises(ValueError, match="missing command source"):
        reconcile(files, expected, reviews)


def test_manual_python_helper() -> None:
    """Accept a pinned site-free Python dependency only with independent command evidence."""
    files = {"run.sh": b'echo "$1"; python helper.py', "helper.py": b"from generic import run\nrun()"}
    expected = {"run": "run.sh"}
    entry = Entry("run", "manual", "Shell positional input", ("helper.py",))
    reviews = [(entry, fingerprint(entry, expected, files))]
    reconcile(files, expected, reviews).require_complete()
    parser = entry._replace(mode="parser")
    with pytest.raises(ValueError, match="unsupported entries"):
        reconcile(files, expected, [(parser, fingerprint(parser, expected, files))]).require_complete()
    with pytest.raises(SyntaxError):
        reconcile(files | {"helper.py": b"run("}, expected, reviews)
