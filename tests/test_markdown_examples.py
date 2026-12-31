"""Validate reviewed examples against their exact tracked Markdown inputs."""

from collections import Counter
from pathlib import Path

import pytest

from Scripts import markdown_examples
from Scripts.source_inventory import tracked_paths


@pytest.fixture
def documents() -> dict[str, bytes]:
    """Read tracked documents without rendering Markdown or running examples."""
    root = Path(__file__).resolve().parents[1]
    return {path: (root / path).read_bytes() for path in tracked_paths(root) if path.endswith(".md")}


def test_catalogue(documents: dict[str, bytes]) -> None:
    """Keep all fences visible and distinguish decisions even within a document."""
    fences = markdown_examples.reviewed_fences(documents)
    assert len(fences) >= 148
    counts = Counter(action for _, action in fences if action)
    assert counts["commit-template"] == 5
    assert counts["python-alias"] == 2
    assert counts.total() == 13


def test_duplicate(documents: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject contradictory or duplicated ownership before dispatch."""
    monkeypatch.setattr(markdown_examples, "_REVIEWS", markdown_examples._REVIEWS * 2)
    with pytest.raises(ValueError, match="duplicate decision"):
        markdown_examples.reviewed_fences(documents)


def test_missing(documents: dict[str, bytes]) -> None:
    """Require an explicit catalogue update when a reviewed document disappears."""
    del documents["DASHBOARDS.md"]
    with pytest.raises(ValueError, match="missing reviewed fences.*DASHBOARDS"):
        markdown_examples.reviewed_fences(documents)
