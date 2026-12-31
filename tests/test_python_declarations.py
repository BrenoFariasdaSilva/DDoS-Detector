"""Contract tests for declaration accounting without importing inventoried code."""

from pathlib import Path
import subprocess

import pytest

from Scripts.python_declarations import declarations, revision_declarations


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


@pytest.mark.parametrize("source", [b"def incomplete(", b"\x00", b"# coding: unknown-encoding\n"])
def test_syntax_error(source: bytes) -> None:
    """Fail visibly at the source path rather than publishing partial totals."""
    with pytest.raises(SyntaxError) as error:
        list(declarations("broken.py", source, "abc"))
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


def test_revision_blobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Read duplicate blob IDs under separate paths, ignoring unrelated checkout bytes."""
    (tmp_path / "app.py").write_bytes(b"invalid syntax")
    source = b'# coding: latin-1\n"""Caf\xe9"""\n'
    blob = b"abc blob %d\n" % len(source) + source + b"\n"
    entries = b"100644 blob abc\tapp.py\x00100644 blob abc\twith spaces.pyi\x00"

    def read(args, *, cwd, env, input, stdout, check):
        """Model immutable Git replies and require resolution before reading content."""
        assert cwd == tmp_path and check and stdout == subprocess.PIPE
        assert env["GIT_NO_LAZY_FETCH"] == "1"
        assert env["GIT_ALLOW_PROTOCOL"] == ""
        assert args[:2] == ["git", "--no-replace-objects"]
        if args[2] == "rev-parse":
            assert args[-2:] == ["--end-of-options", "HEAD^{commit}"]
            data = b"resolved\n"
        elif args[2] == "ls-tree":
            assert args[-1] == "resolved"
            data = entries
        else:
            assert args[2:] == ["cat-file", "--batch"] and input == b"abc\nabc\n"
            data = blob * 2
        return subprocess.CompletedProcess(args, 0, stdout=data)

    monkeypatch.setattr(subprocess, "run", read)
    sites = revision_declarations(tmp_path, "HEAD")
    assert [s.path for s in sites] == ["app.py", "with spaces.pyi"]
    assert all(s.revision == "resolved" and s.status == "documented" for s in sites)


@pytest.mark.parametrize(
    "tree, message",
    [
        (b"", "No Python sources"),
        (b"100644 blob def\tREADME.md\x00", "No Python sources"),
        (b"100644 blob a\tA.py\x00100644 blob b\ta.py\x00", "ambiguous"),
        (b"120000 blob def\tlink.py\x00", "link.py"),
        (b"100644 blob def\tmodule.rb\x00", "module.rb"),
        (b"100644 blob def\tmissing.py\x00", "missing.py"),
    ],
)
def test_invalid_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tree: bytes, message: str) -> None:
    """Neither an incomplete tree nor a missing blob may shrink the denominator."""
    outputs = iter([b"revision\n", tree, b"def missing\n"])

    def read(args, **kwargs):
        """Return the supplied metadata in Git command order."""
        return subprocess.CompletedProcess(args, 0, stdout=next(outputs))

    monkeypatch.setattr(subprocess, "run", read)
    with pytest.raises(ValueError, match=message):
        revision_declarations(tmp_path, "HEAD")
