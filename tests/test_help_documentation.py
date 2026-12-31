"""Verify the documentation check pilot against the regression parser."""

import pytest

from Scripts import help_documentation
from Scripts.help_pages import render_page


def test_checked_page() -> None:
    """Keep native help and effective defaults together without resolving Git history."""
    page = render_page("check-docstrings", help_documentation.documentation_check())
    assert "tracked working files including local edits" in page and "HEAD or --revision for ancestry" in page
    assert "Maximum displayed diagnostics" in page and "One site can have several" in page
    assert "--details, --no-details" in page
    assert "Default: true" in page and "Default: 0" in page
    assert "Default: Local origin/main" in page and "YAML: documentation.base_mappings" in page


def test_parser_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Require review when the declaration fingerprint changes."""
    monkeypatch.setattr(help_documentation, "_PARSER", "stale")
    with pytest.raises(ValueError, match="review"):
        help_documentation.documentation_check()
