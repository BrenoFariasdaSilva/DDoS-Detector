"""Characterize the Stacking title and boot preamble without executing application imports."""

import ast
from pathlib import Path
from types import CodeType, SimpleNamespace

import pytest

_SOURCE = Path(__file__).resolve().parents[1] / "stacking.py"
_SCRIPT = "/project with spaces/a.b/stacking.py"
_TITLE = "setproctitle"
_BOOT = "utils.boot_recovery"
_REVIEWED = """
'Request a title for Stacking workers and boot recovery only in the main script.'
if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle
        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass

if __name__ == "__main__":
    from utils.boot_recovery import maybe_stacking_boot_launch
    maybe_stacking_boot_launch(__file__)
""".encode()


def _preamble(source: bytes) -> CodeType:
    """Compile only the two reviewed guards from the actual file, failing closed on syntax changes.

    Ignore the module docstring and comments. Check the next import and final
    script boundary without executing either. Never compile the workload.
    """
    tree = ast.parse(source, filename=str(_SOURCE))
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    expected = ast.parse(_REVIEWED).body[1:]
    if len(expected) != 2:
        raise ValueError("expected two reviewed guards")
    for index, statement in enumerate(expected):
        if index >= len(body):
            raise ValueError(f"{_SOURCE}: missing guard {index + 1}")
        actual = body[index]
        if ast.dump(actual) != ast.dump(statement):
            raise ValueError(f"{_SOURCE}:{actual.lineno}:{actual.col_offset}: changed guard {index + 1}")
    if len(body) < 4 or not isinstance(body[2], ast.ImportFrom) or body[2].module != "utils.oom_supervisor":
        raise ValueError(f"{_SOURCE}: unexpected runtime boundary after boot")
    last = body[-1]
    if not isinstance(last, ast.If) or ast.unparse(last.test) != "__name__ == '__main__'" or last.orelse:
        raise ValueError(f"{_SOURCE}:{last.lineno}: changed final script guard")
    for statement in body[2:]:
        for node in ast.walk(statement):
            if isinstance(node, ast.ImportFrom) and node.module in (_TITLE, _BOOT):
                symbol = _TITLE if node.module == _TITLE else "maybe_stacking_boot_launch"
                for alias in node.names:
                    if alias.name in (symbol, "*"):
                        raise ValueError(f"{_SOURCE}:{alias.lineno}:{alias.col_offset}: duplicate startup import")
            if isinstance(node, (ast.Name, ast.Attribute)):
                name = node.id if isinstance(node, ast.Name) else node.attr
                if name in (_TITLE, "maybe_stacking_boot_launch"):
                    raise ValueError(f"{_SOURCE}:{node.lineno}:{node.col_offset}: duplicate startup reference")
    return compile(ast.Module(body=body[:2], type_ignores=[]), str(_SOURCE), "exec", dont_inherit=True)


@pytest.fixture(scope="module")
def preamble() -> CodeType:
    """Read the tracked script once and reuse its validated preamble in fresh namespaces."""
    from hashlib import sha256

    source = _SOURCE.read_bytes()
    guard = ast.parse(source).body[1]
    digest = sha256(ast.dump(guard).encode()).hexdigest()
    assert digest == "beae982e8c384d4ff57449c4d09e77cb2a119b43d657e0167e689b882bed2905"
    # The subprocess tests exercise the help guard. Compile only the original startup pair here.
    lines = source.splitlines(keepends=True)
    return _preamble(b"".join(lines[: guard.lineno - 1] + lines[guard.end_lineno :]))


def _run(code: CodeType, name: str, events: list[str], failure: str = "") -> None:
    """Record imports and calls through inert modules, optionally raising at one selected step."""

    def title(value: str) -> None:
        """Capture the requested initial title without changing process state."""
        events.append(value)
        if failure == "title":
            raise RuntimeError("title")
        if failure == "extension":
            raise ImportError("extension")

    def launch(path: str) -> None:
        """Record the exact script argument and emulate a fatal launch failure on request."""
        events.append(path)
        if failure == "launch":
            raise RuntimeError("launch")

    def resolve(
        module: str, globals_: object, locals_: object, symbols: tuple[str, ...], level: int
    ) -> SimpleNamespace:
        """Allow only the two reviewed absolute imports and validate requested symbols."""
        events.append(module)
        assert level == 0
        if module == _TITLE:
            assert symbols == (_TITLE,)
            if failure == "missing":
                raise ModuleNotFoundError(_TITLE)
            return SimpleNamespace(setproctitle=title)
        assert module == _BOOT and symbols == ("maybe_stacking_boot_launch",)
        if failure == "boot":
            raise ImportError(_BOOT)
        return SimpleNamespace(maybe_stacking_boot_launch=launch)

    builtins = {"__import__": resolve, "ImportError": ImportError}
    exec(code, {"__name__": name, "__file__": _SCRIPT, "__builtins__": builtins})


@pytest.mark.parametrize("name", ["stacking", "package.stacking", "__mp_main__", "__main__"])
@pytest.mark.parametrize("failure", ["", "missing", "extension"])
def test_startup_sequence(preamble: CodeType, name: str, failure: str) -> None:
    """Exercise script, worker and import contexts with optional title support present or unavailable."""
    events: list[str] = []
    _run(preamble, name, events, failure)
    title = [_TITLE] if failure == "missing" else [_TITLE, "DDoS-stacking"]
    expected = {
        "stacking": [],
        "package.stacking": [],
        "__mp_main__": title,
        "__main__": [*title, _BOOT, _SCRIPT],
    }
    assert events == expected[name]


@pytest.mark.parametrize(
    ("name", "failure", "error", "expected"),
    [
        ("__main__", "title", RuntimeError, [_TITLE, "DDoS-stacking"]),
        ("__mp_main__", "title", RuntimeError, [_TITLE, "DDoS-stacking"]),
        ("__main__", "boot", ImportError, [_TITLE, "DDoS-stacking", _BOOT]),
        ("__main__", "launch", RuntimeError, [_TITLE, "DDoS-stacking", _BOOT, _SCRIPT]),
    ],
)
def test_startup_failure(
    preamble: CodeType, name: str, failure: str, error: type[Exception], expected: list[str]
) -> None:
    """Ensure unexpected title or mandatory boot errors propagate without retry or later calls."""
    events: list[str] = []
    with pytest.raises(error) as raised:
        _run(preamble, name, events, failure)
    assert str(raised.value) == (_BOOT if failure == "boot" else failure)
    assert events == expected


_BOUNDARY = b"\nfrom utils.oom_supervisor import sentinel\n"
_FINAL = b"if __name__ == '__main__':\n    raise AssertionError\n"


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (b"", "missing guard"),
        (b"import os\n" + _REVIEWED, "changed guard 1"),
        (_REVIEWED.replace(b"__mp_main__", b"stacking"), "changed guard 1"),
        (_REVIEWED.replace(b"except ImportError", b"except Exception"), "changed guard 1"),
        (_REVIEWED.replace(b'__name__ == "__main__"', b"True"), "changed guard 2"),
        (_REVIEWED.replace(b"launch(__file__)", b"launch(None)"), "changed guard 2"),
        (_REVIEWED + _REVIEWED + _BOUNDARY + _FINAL, "runtime boundary"),
        (_REVIEWED + _BOUNDARY + b"maybe_stacking_boot_launch(__file__)\n" + _FINAL, "duplicate startup"),
        (_REVIEWED + _BOUNDARY + b"if True:\n    pass", "final script guard"),
    ],
)
def test_reject_changed_preamble(source: bytes, reason: str) -> None:
    """Fail before execution for added work, weakened conditions and duplicate startup calls."""
    with pytest.raises(ValueError, match=reason) as raised:
        _preamble(source)
    assert str(_SOURCE) in str(raised.value)


def test_boundary() -> None:
    """Exclude all later work, including the main body, and identify malformed source by path."""
    events: list[str] = []
    _run(_preamble(_REVIEWED + _BOUNDARY + _FINAL), "__main__", events)
    assert events == [_TITLE, "DDoS-stacking", _BOOT, _SCRIPT]
    with pytest.raises(SyntaxError) as raised:
        _preamble(b"if (")
    assert raised.value.filename == str(_SOURCE)


@pytest.mark.parametrize(
    "extra",
    [
        b"from utils.boot_recovery import maybe_stacking_boot_launch as launch\nlaunch(__file__)\n",
        b"from setproctitle import setproctitle as title\ntitle('unexpected')\n",
        b"from utils.boot_recovery import *\n",
    ],
)
def test_reject_duplicate_imports(extra: bytes) -> None:
    """Reject renamed and wildcard startup imports before compiling even the guarded prefix."""
    with pytest.raises(ValueError, match="duplicate startup import"):
        _preamble(_REVIEWED + _BOUNDARY + extra + _FINAL)
