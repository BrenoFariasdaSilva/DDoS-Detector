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


@pytest.mark.parametrize(
    "call",
    [
        'page.eval_on_selector("main", "x => x")',
        'page.eval_on_selector_all("div", expression="x => x")',
        'page.add_init_script(script="x => x")',
        'page.add_script_tag(content="x => x")',
        'target.evaluate_handle("x => x")',
        'nodes.evaluate_all("x => x")',
        'page.wait_for_function("x => x")',
    ],
)
def test_shapes(call: str) -> None:
    """Select the program instead of a selector or runtime argument."""
    (program,) = browser_programs("host.py", call)
    (callback,) = program.callbacks
    assert callback.column == call.index("x => x")
    assert program.literal.source == "x => x"


@pytest.mark.parametrize(
    "call",
    [
        "page.evaluate()",
        "page.evaluate(value)",
        'page.evaluate(f"{name} => x")',
        "page.evaluate(*args)",
        "page.evaluate(**kwargs)",
        'page.evaluate("x", expression="y")',
        'page.add_init_script(path="test.js")',
        'page.add_script_tag(url="external")',
        'page.wait_for_function(" ")',
        'page.evaluate("x => {")',
    ],
)
def test_unresolved(call: str) -> None:
    """Never return partial evidence when a subsequent expression cannot be read."""
    with pytest.raises(ValueError, match="host.py:2:"):
        browser_programs("host.py", 'page.evaluate("x => x")\n' + call)


def test_multiline_callback() -> None:
    """Map raw multiline programs and decoded newlines to the correct physical token."""
    code = r'''page.evaluate(r"""[
  1].map(x => x)""")
page.evaluate("[1].map(\ny => y)")'''
    first, second = browser_programs("host.py", code.replace("\n", "\r\n"))
    assert first.callbacks[0].line == 2
    callback = second.callbacks[0]
    assert callback.line == 3
    assert callback.column == code.splitlines()[2].index("y =>")
    assert not browser_programs("empty.py", "")


def test_chained_calls() -> None:
    """Order by the actual method token rather than the shared receiver start."""
    code = 'café.evaluate_handle("a => a").evaluate("b => b")'
    inner, outer = browser_programs("host.py", code)
    assert [inner.literal.source, outer.literal.source] == ["a => a", "b => b"]
    assert inner.column == code.encode().index(b"evaluate_handle")
    assert outer.column == code.encode().index(b".evaluate(") + 1
    assert (inner.ordinal, outer.ordinal) == (1, 2)


@pytest.mark.parametrize(
    "call",
    [
        'page.add_script_tag("x => x")',
        'page.eval_on_selector(expression="x => x")',
        'page.evaluate("x => x", 1, 2)',
        'page.evaluate("x => x", unknown=True)',
        'page.wait_for_function("x => x", 1)',
        'page.evaluate("x => x", 1, arg=2)',
        'page.eval_on_selector_all("a", "x => x", strict=True)',
    ],
)
def test_invalid_signature(call: str) -> None:
    """Reject invalid call shapes even when the expression itself is valid."""
    with pytest.raises(ValueError, match="host.py:1:5"):
        browser_programs("host.py", call)
