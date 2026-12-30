"""Check source locations and strict browser program selection."""

import ast

import pytest

from Scripts.browser_inventory import _literal, browser_programs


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


def test_callbacks() -> None:
    """Separate expressions, nested callbacks and repeated calls on one line."""
    code = '''requirement.marker.evaluate()
page.evaluate("6*7")
target.evaluate(expression="x => [x].map("
                           "y => y)")
page.evaluate("x => x"); page.evaluate("x => x")
'''
    empty, nested, first, second = browser_programs("host.py", code)
    assert not empty.callbacks
    assert [(item.line, item.column) for item in nested.callbacks] == [(3, 28), (4, 28)]
    assert (first.ordinal, second.ordinal) == (3, 4)
    assert first.callbacks[0].site.path != second.callbacks[0].site.path
