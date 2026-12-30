"""Check source locations and strict browser program selection."""

import ast

import pytest

from Scripts.browser_inventory import _literal


def test_adjacent_tokens() -> None:
    """Keep original byte columns across comments, escapes and multibyte text."""
    code = r'''call("é\"x"  # continuation
     "abc"
     """y
z""")'''
    node = ast.parse(code, mode="eval").body
    assert isinstance(node, ast.Call)
    text = _literal("host.py", code, node.args[0])
    assert text.source == 'é"xabcy\nz'
    assert text.positions == ((1, 6), (1, 7), (1, 8), (1, 10), (2, 6), (2, 7), (2, 8), (3, 8), (3, 9), (4, 0))


@pytest.mark.parametrize("code", ["dynamic", 'f"{value}"', '""', r'"\x61"'])
def test_unsupported(code: str) -> None:
    """Reject computed, blank and unsupported encoded input before dispatch."""
    with pytest.raises(ValueError, match="host.py:1:0"):
        _literal("host.py", code, ast.parse(code, mode="eval").body)
