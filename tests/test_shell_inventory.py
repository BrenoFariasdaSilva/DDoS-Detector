"""Exercise static shell inventory with synthetic scripts and nested commands."""

import pytest

from Scripts.shell_inventory import shell_sites


def test_function_forms() -> None:
    """Keep lexical scope and source order without treating comment text as code."""
    source = """# fake() { echo no; }
function sample {
  inner() { :; }
  function inner() { :; }
}
echo 'quoted() { :; }'
"""
    sites = shell_sites("sample.sh", source)
    assert [(s.path, s.name, s.ordinal, s.line, s.column) for s in sites] == [
        ("sample.sh", "sample", 1, 2, 0),
        ("sample.sh", "sample.inner", 1, 3, 2),
        ("sample.sh", "sample.inner", 2, 4, 2),
    ]


@pytest.mark.parametrize("source", [" ", "unfinished() {", "python - <<'END'\nprint(1)\n"])
def test_invalid_shell(source: str) -> None:
    """Reject whitespace and incomplete syntax with a path diagnostic."""
    with pytest.raises(ValueError, match="broken.sh"):
        shell_sites("broken.sh", source)
