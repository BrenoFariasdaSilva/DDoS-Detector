"""Exercise reviewed converter transfers through real inventory reconciliation and removal diagnostics."""

from hashlib import sha256

import pytest

from Scripts import documentation_regressions as policy
from Scripts.documentation_totals import Summary, summarize
from Scripts.embedded_inventory import Inventory
from Scripts.language_inventory import LanguageInventory
from Scripts.python_contracts import Contract
from Scripts.python_declarations import Declaration, Status


def _report(
    revision: str,
    *,
    caller: str = "parse",
    target: str = "convert",
    doc: str | None = "Interpret an explicit value.",
    extra: tuple[str, ...] = (),
    changed: str = "",
) -> Summary:
    """Model two Python hosts, retaining actual fingerprints and independent host-only changes."""
    rows: list[Contract] = []

    def add(path: str, name: str, kind: str, text: str | None) -> None:
        """Give each declaration a distinct location and increment ordinals within the same lexical family."""
        ordinal = 1 + sum(item.site.path == path and item.site.name == name for item in rows)
        status: Status = "anonymous" if kind == "Lambda" else "documented" if text else "missing"
        site = Declaration(path, name, kind, ordinal, revision, len(rows) + 1, 0, status)
        rows.append(Contract(site, text, None))

    add("worker.py", "<module>", "Module", "Handle requests.")
    add("worker.py", caller, "FunctionDef", "Parse a request.")
    if revision == "base":
        add("worker.py", "parse.<lambda>", "Lambda", None)
    add("options.py", "<module>", "Module", "Declare options.")
    if revision != "base" and target:
        add("options.py", target, "FunctionDef", doc)
    for name in extra:
        add("options.py", name, "FunctionDef", f"Report {name} results.")
    paths = {"worker.py": "Python", "options.py": "Python"}
    digests = {}
    for path in paths:
        payload = [item for item in rows if item.site.path == path]
        digests[path] = sha256(repr((payload, changed == path)).encode()).hexdigest()
    inventory = LanguageInventory(
        revision,
        paths,
        {},
        [item.site for item in rows],
        [],
        [],
        [],
        Inventory((), (), ()),
        tuple(rows),
        source_digests=digests,
    )
    return summarize(inventory)


def _review(base: Summary, candidate: Summary) -> policy.Promotion:
    """Supply exact fixture pins even for structurally invalid transfers to test eligibility independently."""
    old = next(row for row in base.details if row.identity.kind == "Lambda")
    caller = next(
        row for row in candidate.details if row.identity.path == "worker.py" and row.identity.kind == "FunctionDef"
    )
    target = next(row for row in candidate.details if row.identity.name == "convert")
    return policy.Promotion(old.fingerprint, caller.fingerprint, target.fingerprint)


def test_exact_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only the reviewed pair clears the original diagnostic and neither snapshot loses measured sites."""
    base, candidate = _report("base"), _report("tip")
    totals = base.totals, candidate.totals
    (loss,) = policy.regressions(base, candidate)
    assert (loss.revision, loss.identity.name, loss.line, loss.code) == ("base", "parse.<lambda>", 3, "removed")
    approval = _review(base, candidate)
    monkeypatch.setattr(policy, "PROMOTIONS", (approval,))
    assert not policy.regressions(base, candidate)
    assert (base.totals, candidate.totals) == totals
    assert base.totals.total == candidate.totals.total
    assert candidate.totals.direct_present == base.totals.direct_present + 1
    assert loss in policy.regressions(_report("base", changed="worker.py"), candidate)
    for after in (
        _report("tip", changed="worker.py"),
        _report("tip", changed="options.py"),
        _report("tip", target=""),
        _report("tip", target="replacement"),
    ):
        assert loss in policy.regressions(base, after)
    for field in approval._fields:
        stale = approval._replace(**{field: "0" * 64})
        monkeypatch.setattr(policy, "PROMOTIONS", (stale,))
        assert policy.regressions(base, candidate) == (loss,)
    monkeypatch.setattr(policy, "PROMOTIONS", (approval, approval._replace(removed="a" * 64, caller="b" * 64)))
    assert policy.regressions(base, candidate) == (loss,)


def test_ineligible_promotion(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject even matching pins for missing, flagged, ambiguous, renamed, preexisting or shrinking transfers."""
    base, candidate = _report("base"), _report("tip")
    for before, after in (
        (base, _report("tip", doc=None)),
        (base, _report("tip", doc="TODO")),
        (base, _report("tip", extra=("convert",))),
        (base, _report("tip", caller="renamed")),
        (_report("base", extra=("convert",)), _report("tip", extra=("other",))),
    ):
        monkeypatch.setattr(policy, "PROMOTIONS", (_review(before, after),))
        changes = policy.regressions(before, after)
        assert any(change.code == "removed" and change.identity.kind == "Lambda" for change in changes)
    shrinking = _report("base", extra=("lost",))
    monkeypatch.setattr(policy, "PROMOTIONS", (_review(shrinking, candidate),))
    changes = policy.regressions(shrinking, candidate)
    assert {change.identity.name for change in changes if change.code == "removed"} == {"lost", "parse.<lambda>"}
