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


def test_positions(documents: dict[str, bytes]) -> None:
    """Preserve every established Markdown declaration and position relative to its fence."""
    sites = markdown_examples.markdown_sites(documents, "revision")
    assert [(s.example.path, s.line - s.example.position(0)[0] + 1, s.column, s.site.name) for s in sites] == [
        ("README.md", 4, 33, "<module>"),
        ("README.md", 4, 33, "<module>"),
        ("docs/performance.md", 4, 0, "<module>"),
        ("docs/performance.md", 8, 0, "digest"),
        ("docs/reproduce.md", 12, 10, "<module>"),
        ("docs/reproduce.md", 4, 0, "<module>"),
        ("docs/reproduce.md", 29, 0, "run_sensor"),
        ("docs/reproduce.md", 41, 0, "<module>"),
    ]


@pytest.mark.parametrize(
    ("path", "before", "after"),
    [
        ("CONTRIBUTING.md", b"FEAT: Add <FeatureName>", b"run() { :; }"),
        ("DASHBOARDS.md", b"bin/activate", b"bin/activate-changed"),
        ("README.md", b"py -3.12 --version", b"function Invoke-Action {}"),
        ("Scripts/reviewer.md", b". ../review-env/bin/activate", b"run() { :; }"),
        ("docs/architecture/README.md", b'node "$ARCHIFY_CLI"', b"other-tool"),
        ("docs/reproduce.md", b'py="$work/venv/bin/python"', b"py=node"),
    ],
)
def test_changed_bytes(documents: dict[str, bytes], path: str, before: bytes, after: bytes) -> None:
    """Reject changes to exact inputs before applying an existing disposition."""
    documents[path] = documents[path].replace(before, after)
    with pytest.raises(ValueError, match="changed fence"):
        markdown_examples.markdown_sites(documents, "revision")


def test_new_fence(documents: dict[str, bytes]) -> None:
    """Read new functions in reviewed documents and reject unrecognized programs."""
    documents["README.md"] += b"\n```sh\nadded() { :; }\n```\n"
    sites = markdown_examples.markdown_sites(documents, "revision")
    assert any(site.site.name == "added" for site in sites)
    documents["README.md"] += b"```powershell\nfunction Invoke-Action {}\n```\n"
    with pytest.raises(ValueError, match="unsupported language"):
        markdown_examples.markdown_sites(documents, "revision")


def test_no_decision(documents: dict[str, bytes], monkeypatch: pytest.MonkeyPatch) -> None:
    """Send a block without evidence through the original strict language reader."""
    monkeypatch.setattr(markdown_examples, "_REVIEWS", markdown_examples._REVIEWS[1:])
    with pytest.raises(ValueError, match="CONTRIBUTING.md:fence:2.*unsupported language"):
        markdown_examples.markdown_sites(documents, "revision")


def test_external_line() -> None:
    """Preserve the complete original block and later command locations after projection."""
    source = "```sh\n. ./env/bin/activate\ninside() { :; }\n```"
    (fence,) = markdown_examples.markdown_fences("fixture.md", source)
    (site,) = markdown_examples._analyze(fence, "dashboard-activation", "revision")
    assert site.example == fence
    assert (site.line, site.column, site.site.name) == (3, 0, "inside")
    with pytest.raises(ValueError, match="unsupported disposition"):
        markdown_examples._analyze(fence, "unknown", "revision")
