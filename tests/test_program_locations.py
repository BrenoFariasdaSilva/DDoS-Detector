"""Check nested script offsets without launching any interpreters."""

import pytest

from Scripts.example_inventory import Program, example_sites


def test_program_offsets() -> None:
    """Anchor shell functions and nested Python definitions after multibyte characters."""
    text = "écho() { :; }\npython -c 'def résumé(): pass'"
    program = Program("build.sh", "shell", text, 12, 7)
    shell, module, function = example_sites(program, "revision")
    assert (shell.line, shell.column, shell.site.name) == (12, 7, "écho")
    assert (module.line, module.column) == (13, 11)
    assert (function.line, function.column, function.site.name) == (13, 11, "résumé")
    assert program.position(text.encode().index(b"()")) == (12, 12)


@pytest.mark.parametrize("language, text", [("shell", ""), ("text", "ignored"), ("python", "if")])
def test_invalid_program(language: str, text: str) -> None:
    """Reject empty, unsupported and invalid executable source instead of returning partial results."""
    with pytest.raises((ValueError, SyntaxError), match="example"):
        example_sites(Program("example", language, text), "revision")
