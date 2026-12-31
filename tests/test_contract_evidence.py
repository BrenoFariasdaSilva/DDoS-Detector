"""Verify one contract record per reader occurrence without executing discovered programs."""

from collections import Counter
from pathlib import Path

import pytest

from Scripts.contract_evidence import contract_evidence
from Scripts.embedded_inventory import Inventory
from Scripts.example_inventory import Program, example_sites
from Scripts.language_inventory import LanguageInventory, language_inventory
from Scripts.make_rules import REVIEWER
from Scripts.python_contracts import contracts
from Scripts.shell_inventory import ShellSite


def test_repository_evidence() -> None:
    """Reconcile native sites and callbacks without counting generated package copies."""
    report = language_inventory(Path(__file__).resolve().parents[1])
    rows = contract_evidence(report)
    assert len(rows) == len({row.identity for row in rows})
    assert Counter(row.site for row in rows) == Counter(
        [
            *report.python,
            *report.javascript,
            *report.bindings,
            *report.embedded.python,
            *(item.site for item in report.examples),
            *(callback.site for program in report.embedded.browsers for callback in program.callbacks),
        ]
    )
    javascript = [row for row in rows if row.identity.language == "JavaScript"]
    assert Counter(row.identity.path == row.identity.program for row in javascript) == {
        True: len(report.javascript),
        False: 22,
    }
    for row in rows:
        if row.identity.program == REVIEWER:
            line = report.reviewer_source.splitlines()[row.line - 1].encode()
            assert line[row.column :].startswith(row.identity.name.encode())
        assert row.identity.path not in report.generated


@pytest.fixture
def sample() -> LanguageInventory:
    """Read a stub and a module with repeated anonymous bindings and a stale field."""
    kinds = {"test.py": "Python", "test.pyi": "Python stub", "example.md": "Markdown"}
    source = b'"""Explain behavior."""\nraise RuntimeError\nx = lambda: 1\ny = lambda: 2\n'
    items = (*contracts("test.py", source, "r"), *contracts("test.pyi", b"...", "r"))
    example = Program("example.md", "python", 'def f(x):\n    """:param stale: Previous input."""', 9, 2)
    return LanguageInventory(
        "r", kinds, {}, [c.site for c in items], [], [], example_sites(example, "r"), Inventory((), (), ()), items
    )


def test_contract_policy(sample: LanguageInventory) -> None:
    """Keep stubs and anonymous records separate and retain structural diagnostics on examples."""
    rows = contract_evidence(sample)
    assert len(rows) == 6
    assert [row.text for row in rows if row.direct_required] == ["Explain behavior."]
    assert {row.identity.ordinal for row in rows if row.identity.kind == "Lambda"} == {1, 2}
    (function,) = (row for row in rows if row.identity.name == "f")
    assert (function.line, function.column) == (9, 2)
    assert ("parameters", "unknown parameter stale") in function.findings
    reverse = sample._replace(python=sample.python[::-1], contracts=sample.contracts[::-1])
    assert contract_evidence(reverse) == rows


def test_invalid_records(sample: LanguageInventory) -> None:
    """Reject inconsistent revisions, repeated identities and missing or unsupported projections."""
    with pytest.raises(ValueError, match="inconsistent Python"):
        contract_evidence(sample._replace(revision="other"))
    with pytest.raises(ValueError, match="duplicate documentation"):
        contract_evidence(sample._replace(examples=sample.examples * 2))
    with pytest.raises(ValueError, match="empty documentation"):
        contract_evidence(sample._replace(python=[], contracts=(), examples=[]))
    first = sample.examples[0]
    with pytest.raises(ValueError, match="invalid origin"):
        contract_evidence(sample._replace(examples=[first._replace(column=-1)]))
    shell = ShellSite(first.site.path, "pending", "python", 1, 1, 0, "pass")
    with pytest.raises(ValueError, match="unsupported projection"):
        contract_evidence(sample._replace(examples=[first._replace(site=shell, contract=None)]))
