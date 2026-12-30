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


def test_interpreter_arguments() -> None:
    """Separate interpreter literals from downloader switches and pip constraints."""
    source = """wget -c "$URL"
python -m pip install -c requirements.txt
run() { env X=y /bin/bash -ec 'inner() { :; }'; }
"$py" -c "import example"
exec node -e 'function draw() {}'
"""
    sites = shell_sites("example.sh", source, aliases={"$py": "python"})
    assert [(s.name, s.kind, s.source) for s in sites] == [
        ("run", "function", None),
        ("run.<shell>", "shell", "inner() { :; }"),
        ("<python>", "python", "import example"),
        ("<javascript>", "javascript", "function draw() {}"),
    ]


@pytest.mark.parametrize("source", ['bash -c "$code"', "python -c", 'eval "$command"', '"$tool" -c code'])
def test_unknown_programs(source: str) -> None:
    """Prevent silently accepting computed script arguments."""
    with pytest.raises(ValueError, match="example.sh:1"):
        shell_sites("example.sh", source)
