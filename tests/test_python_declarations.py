"""Contract tests for declaration accounting without importing inventoried code."""

import pytest

from Scripts.python_declarations import declarations


def test_repeated_scopes() -> None:
    """Keep every overload, accessor and nested declaration with a stable ordinal."""
    source = b'''"""Test module."""
raise RuntimeError("must never execute")
class Service:
    @property
    def state(self):
        """Return the state."""

    @state.setter
    def state(self, value): ...

    @overload
    def run(self, x: int): ...
    @overload
    def run(self, x: str): ...
    async def run(self, x):
        """Dispatch a request."""
        def _callback():
            yield x
        return lambda: _callback()
'''
    sites = list(declarations("api.py", source, "abc"))
    assert [(s.name, s.kind, s.ordinal, s.status) for s in sites] == [
        ("<module>", "Module", 1, "documented"),
        ("Service", "ClassDef", 1, "missing"),
        ("Service.state", "FunctionDef", 1, "documented"),
        ("Service.state", "FunctionDef", 2, "missing"),
        ("Service.run", "FunctionDef", 1, "missing"),
        ("Service.run", "FunctionDef", 2, "missing"),
        ("Service.run", "AsyncFunctionDef", 1, "documented"),
        ("Service.run._callback", "FunctionDef", 1, "missing"),
        ("Service.run.<lambda>", "Lambda", 1, "anonymous"),
    ]
    assert all(site.path == "api.py" and site.revision == "abc" for site in sites)
    assert (sites[2].line, sites[2].column) == (5, 4)


def test_first_statement_only() -> None:
    """Blank strings, late literals and byte strings cannot satisfy coverage."""
    source = b'class C:\n    "  "\n    def __init__(self): pass; "late"\n    def __str__(self): b"bytes"'
    sites = list(declarations("example.py", source, "abc"))
    assert len(sites) == 4 and all(s.status == "missing" for s in sites)


def test_syntax_error() -> None:
    """Fail visibly at the source path rather than publishing partial totals."""
    with pytest.raises(SyntaxError) as error:
        list(declarations("broken.py", b"def incomplete(", "abc"))
    assert error.value.filename == "broken.py"


def test_stub_and_anonymous_bindings() -> None:
    """Stub declarations remain visible and lambda defaults use the outer scope."""
    source = b"""@wrap(lambda: 1)
def check(value=lambda: 2):
    return lambda: value()
"""
    sites = list(declarations("contract.pyi", source, "abc"))
    assert [(s.name, s.ordinal) for s in sites if s.status == "anonymous"] == [
        ("<lambda>", 1),
        ("<lambda>", 2),
        ("check.<lambda>", 1),
    ]
    assert [s.name for s in sites if s.status == "missing"] == ["<module>", "check"]


def test_repeated_parent_and_same_line_lambdas() -> None:
    """Multiple parents and same-line anonymous sites must not overwrite one another."""
    source = b"""def f():
    def child(): ...
def f():
    def child(): ...
pair = lambda: 1, lambda: 2
"""
    sites = list(declarations("sample.py", source, "abc"))
    assert [s.ordinal for s in sites if s.name == "f.child"] == [1, 2]
    assert [(s.column, s.ordinal) for s in sites if s.status == "anonymous"] == [(7, 1), (18, 2)]


def test_stub_discovery() -> None:
    """Stub files use Python syntax but need separate runtime documentation rules."""
    from Scripts.source_inventory import classify

    assert classify("utils/api.pyi") == "Python stub"
