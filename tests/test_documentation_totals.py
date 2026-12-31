"""Check exact coverage arithmetic and independent review evidence on mixed inputs."""

from hashlib import sha256

import pytest

from Scripts.contract_evidence import contract_evidence
from Scripts.documentation_mappings import mapping_line
from Scripts.documentation_totals import Counts, Review, summarize
from Scripts.embedded_inventory import Inventory
from Scripts.javascript_inventory import javascript_sites
from Scripts.language_inventory import LanguageInventory
from Scripts.python_contracts import contracts

REFERENCE = "https://github.com/BrenoFariasdaSilva/DDoS-Detector/issues/833"


def sample(revision: str = "a", summary: str = "Describe the input.") -> LanguageInventory:
    """Collect two native files, an anonymous expression and an excluded license."""
    source = f'"""{summary}"""\nvalue = lambda: 1'.encode()
    script = "/** Show the result. */ const show = () => 1;"
    revision *= 40
    items = tuple(contracts("a.py", source, revision))
    return LanguageInventory(
        revision,
        {"LICENSE": "reference material", "a.py": "Python", "b.js": "JavaScript"},
        {},
        [item.site for item in items],
        javascript_sites("b.js", script),
        [],
        [],
        Inventory((), (), ()),
        items,
        source_digests={"a.py": sha256(source).hexdigest(), "b.js": sha256(script.encode()).hexdigest()},
    )


def test_mixed_counts() -> None:
    """Reconcile independent coverage and review partitions, preserving stable lexical order."""
    report = sample()
    base = summarize(report)
    assert base.totals == Counts(3, 1, 1, 2, 1, 1, 0, 1, 2, 0, 0, 0, 0, 0, 3)
    assert base.excluded == 1 and base.exclusions == {"LICENSE": "reference material"}
    assert list(base.languages) == ["JavaScript", "Python"]
    assert base.languages["Python"].missing == 1
    (callback,) = (r for r in contract_evidence(report) if r.identity.kind == "Lambda")
    line = mapping_line(callback, "No direct docstring slot.", "Return the constant value.")
    complete = summarize(report, line)
    assert complete.totals == base.totals._replace(missing=0, mapped=1)
    assert summarize(report._replace(contracts=report.contracts[::-1], python=report.python[::-1]), line) == complete


def test_review_evidence() -> None:
    """Require changed prose, a prior revision and verifiable current review metadata."""
    old = sample()
    report = sample("b", "Describe the output.")
    current = summarize(report)
    (site,) = (d for d in current.details if d.direct)
    review = Review(site.identity, current.revision, site.fingerprint, "corrected", REFERENCE)
    assert summarize(report, reviews=[review], previous=old).totals.corrected == 1
    with pytest.raises(ValueError, match="unverified"):
        summarize(report, reviews=[review])
    with pytest.raises(ValueError, match="unverified"):
        summarize(report, reviews=[review], previous=sample("c", "Describe the output."))
    with pytest.raises(ValueError, match="duplicate"):
        summarize(report, reviews=[review, review])
    for invalid in (
        review._replace(reference=""),
        review._replace(fingerprint="stale"),
        review._replace(revision=old.revision),
    ):
        with pytest.raises(ValueError, match="invalid review"):
            summarize(report, reviews=[invalid], previous=old)


def test_mechanical_findings() -> None:
    """Do not silently translate possible placeholders into semantic verdicts."""
    report = sample(summary="TODO")
    base = summarize(report)
    assert base.totals.flagged == 1 and base.totals.inaccurate == 0
    (module,) = (d for d in base.details if d.direct)
    (gap,) = (d for d in base.details if d.mode == "missing")
    reviews = [
        Review(module.identity, base.revision, module.fingerprint, "inaccurate", REFERENCE),
        Review(gap.identity, base.revision, gap.fingerprint, "blocked", REFERENCE),
    ]
    assert summarize(report, reviews=reviews).totals == base.totals._replace(inaccurate=1, blocked=1, unreviewed=1)


def test_invalid_snapshots() -> None:
    """Reject missing sources, classification changes, incomplete modules and mixed revisions."""
    report = sample()
    for invalid in (
        report._replace(categories={}),
        report._replace(categories={"a.py": "media"}),
        report._replace(python=[], contracts=()),
        report._replace(revision="other"),
        report._replace(source_digests={}),
    ):
        with pytest.raises(ValueError):
            summarize(invalid)


def test_untrusted_summary() -> None:
    """Never accept edited summary fields as proof that identical wording changed."""
    from typing import cast

    old = summarize(sample())
    current = sample("b")
    (site,) = (d for d in summarize(current).details if d.direct)
    review = Review(site.identity, current.revision, site.fingerprint, "corrected", REFERENCE)
    damaged = tuple(d._replace(prose_digest="") if d.direct else d for d in old.details)
    for previous in (old._replace(details=damaged), old._replace(languages={})):
        with pytest.raises(ValueError, match="invalid prior"):
            summarize(current, reviews=[review], previous=cast(LanguageInventory, previous))
