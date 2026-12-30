"""Verify dispatch, nested occurrence identity and physical coordinates."""

import pytest

from Scripts.example_inventory import example_sites
from Scripts.markdown_inventory import markdown_fences


def test_nested() -> None:
    """Map an aliased heredoc and a quoted program through list indentation."""
    code = """  ```sh
  run() {
    "$py" - <<'END'
  def digest(): pass
  END
  }
  node -e 'function run() {}'
  ```
"""
    (block,) = markdown_fences("guide.md", code)
    with pytest.raises(ValueError, match="unknown heredoc"):
        example_sites(block, "rev")
    sites = example_sites(block, "rev", aliases={"$py": "python"})
    assert [(s.site.name, s.line, s.column) for s in sites] == [
        ("run", 2, 2),
        ("<module>", 4, 2),
        ("digest", 4, 2),
        ("run", 7, 11),
    ]


@pytest.mark.parametrize("label", ["powershell", "", "sh"])
def test_unresolved(label: str) -> None:
    """Reject unsupported executable languages and dynamic interpreter input."""
    (block,) = markdown_fences("guide.md", f'```{label}\npython -c "$input"\n```')
    with pytest.raises(ValueError, match="guide.md:fence:1"):
        example_sites(block, "rev")
