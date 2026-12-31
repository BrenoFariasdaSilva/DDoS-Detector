"""Check that generated help stays literal without Make expansion or shell use."""

import pytest

from Scripts.help_literals import encode_pages, page_reference, verify_pages


def test_canonical_pages() -> None:
    """Require stable order, exact encoding and byte-level freshness."""
    pages = [("z", "last"), ("first.name-1", "Résumé  #1")]
    encoded = encode_pages(pages)
    assert (
        encoded
        == (
            "override define HELP_PAGE_first.name-1\nRésumé  #1\nendef\noverride define HELP_PAGE_z\nlast\nendef\n"
        ).encode()
    )
    verify_pages(encoded, reversed(pages))
    for changed in (encoded[:-1], encoded.replace(b"\n", b"\r\n"), encoded + b" "):
        with pytest.raises(ValueError, match="stale"):
            verify_pages(changed, pages)


def test_unique_pages() -> None:
    """Require a nonempty set of unique target definitions."""
    with pytest.raises(ValueError, match="no help"):
        encode_pages([])
    with pytest.raises(ValueError, match="duplicate"):
        encode_pages([("a", "one"), ("a", "two")])


@pytest.mark.parametrize("target", ["", "a b", "a\nb", "a)", "-f", "$(error expanded)", "a:b", "a#b"])
def test_invalid_target(target: str) -> None:
    """Reject target injection in both declarations and output directives."""
    with pytest.raises(ValueError, match="target"):
        page_reference(target)
    with pytest.raises(ValueError, match="target"):
        encode_pages([(target, "usage")])
