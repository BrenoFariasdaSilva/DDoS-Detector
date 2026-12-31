"""Test source-bound documentation decisions against static reader results."""

from hashlib import sha256
import json

import pytest

from Scripts.contract_evidence import Evidence, contract_evidence
from Scripts.documentation_mappings import mapping_line, verify_mappings
from Scripts.embedded_inventory import Inventory
from Scripts.javascript_inventory import javascript_sites
from Scripts.language_inventory import LanguageInventory
from Scripts.make_inventory import make_sites
from Scripts.python_contracts import contracts

REASON = "Anonymous expression without a docstring slot."
PROSE = "Return the supplied index unchanged."


@pytest.fixture
def entries() -> tuple[Evidence, ...]:
    """Provide nested callbacks sharing a line, an ordinary module and two adjacent contracts."""
    python = b"identity = lambda i: (lambda j: j)(i)"
    js = "/** Read the current size. */\nconst size = () => 10;"
    make = "# Contract: Set the output directory.\nDEST = reports\n"
    files = {"a.py": python, "b.js": js.encode(), "Makefile": make.encode()}
    native = tuple(contracts("a.py", python, "r"))
    report = LanguageInventory(
        "r",
        {"a.py": "Python", "b.js": "JavaScript", "Makefile": "Make"},
        {},
        [c.site for c in native],
        javascript_sites("b.js", js),
        make_sites("Makefile", make),
        [],
        Inventory((), (), ()),
        native,
        source_digests={p: sha256(data).hexdigest() for p, data in files.items()},
    )
    return contract_evidence(report)


def test_explicit_and_adjacent(entries: tuple[Evidence, ...]) -> None:
    """Bind each callback once and keep the missing module docstring in direct diagnostics."""
    first, second = [r for r in entries if r.identity.kind == "Lambda"]
    lines = [mapping_line(first, REASON, PROSE), mapping_line(second, REASON, "Pass the index to the inner function.")]
    result = verify_mappings(entries, "\n".join(lines))
    assert result == verify_mappings(reversed(entries), "\n".join(reversed(lines)))
    assert [item.mode for item in result] == ["adjacent", "mapped", "mapped", "adjacent"]
    assert result[0].prose == "Set the output directory."
    assert result[-1].prose == "Read the current size."
    (direct,) = (r for r in entries if r.direct_required)
    with pytest.raises(ValueError, match="direct documentation"):
        verify_mappings(entries, mapping_line(direct._replace(direct_required=False), REASON, PROSE))


def test_missing_and_conflicting(entries: tuple[Evidence, ...]) -> None:
    """Allow reporting gaps while always rejecting competing claims and stale bindings."""
    with pytest.raises(ValueError, match="missing documentation"):
        verify_mappings(entries, "")
    gaps = [item.row for item in verify_mappings(entries, "", allow_missing=True) if item.mode == "missing"]
    first, second = gaps
    line = mapping_line(first, REASON, PROSE)
    with pytest.raises(ValueError, match="unbound"):
        verify_mappings([second], line)
    with pytest.raises(ValueError, match="duplicate mapping"):
        verify_mappings(entries, line + "\n" + line, allow_missing=True)
    with pytest.raises(ValueError, match="duplicate contract"):
        verify_mappings(gaps, line + "\n" + mapping_line(second, REASON, PROSE.upper()))
    with pytest.raises(ValueError, match="conflicts"):
        verify_mappings(entries, mapping_line(entries[0], REASON, PROSE), allow_missing=True)
    for changed in (first._replace(line=9), first._replace(source_digest="0" * 64)):
        with pytest.raises(ValueError, match="stale mapping"):
            verify_mappings([changed], line)
    with pytest.raises(ValueError, match="fingerprint"):
        verify_mappings([first._replace(source_digest=None)], "", allow_missing=True)


@pytest.mark.parametrize("index,value", [(0, "unrelated"), (5, True), (7, -1), (8, ""), (9, "TODO"), (10, "wrong")])
def test_tampering(entries: tuple[Evidence, ...], index: int, value: object) -> None:
    """Fail closed on altered identities, locations, missing rationale or substituted prose."""
    row = next(r for r in entries if r.identity.kind == "Lambda")
    fields = json.loads(mapping_line(row, REASON, PROSE))
    fields[index] = value
    with pytest.raises(ValueError, match="mapping line 1"):
        verify_mappings(entries, json.dumps(fields), allow_missing=True)


@pytest.mark.parametrize(
    "source",
    [
        "/** First. */\nconst f = /** Second. */ () => 1;",
        "/** First. */\n/** Second. */\nfunction f() {}",
        "/** @param {int} x */\nfunction f(x) {}",
        "/**\n * @deprecated\n */\nfunction f() {}",
    ],
)
def test_ambiguous_jsdoc(entries: tuple[Evidence, ...], source: str) -> None:
    """Reject competing documentation anchors and annotations with no descriptive summary."""
    with pytest.raises(ValueError, match="competing|invalid contract"):
        (site,) = javascript_sites("b.js", source)
        verify_mappings([entries[-1]._replace(site=site, text=site.jsdoc)], "")


def test_duplicate_make_contract(entries: tuple[Evidence, ...]) -> None:
    """Two contract headings in one block cannot both describe the same binding."""
    (binding,) = make_sites("Makefile", "# Contract: First.\n# Contract: Second.\nDEST = output\n")
    with pytest.raises(ValueError, match="competing"):
        verify_mappings([entries[0]._replace(site=binding, text=binding.contract)], "")
