"""Characterize the Stacking title and boot preamble without executing application imports."""

import ast
from pathlib import Path
from types import CodeType, SimpleNamespace

import pytest

_SOURCE = Path(__file__).resolve().parents[1] / "stacking.py"
_SCRIPT = "/project with spaces/a.b/stacking.py"
_TITLE = "setproctitle"
_BOOT = "utils.boot_recovery"
_REVIEWED = b"""
if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle
        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass

if __name__ == "__main__":
    from utils.boot_recovery import maybe_stacking_boot_launch
    maybe_stacking_boot_launch(__file__)
"""


def _preamble(source: bytes) -> CodeType:
    """Compile only the two reviewed guards from the actual file, failing closed on syntax changes.

    Ignore the module docstring and comments. Check the next import and final
    script boundary without executing either. Never compile the workload.
    """
    tree = ast.parse(source, filename=str(_SOURCE))
    body = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
    expected = ast.parse(_REVIEWED).body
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
            if isinstance(node, (ast.Name, ast.Attribute)):
                name = node.id if isinstance(node, ast.Name) else node.attr
                if name in (_TITLE, "maybe_stacking_boot_launch"):
                    raise ValueError(f"{_SOURCE}:{node.lineno}:{node.col_offset}: duplicate startup reference")
    return compile(ast.Module(body=body[:2], type_ignores=[]), str(_SOURCE), "exec", dont_inherit=True)


@pytest.fixture(scope="module")
def preamble() -> CodeType:
    """Read the tracked script once and reuse its validated preamble in fresh namespaces."""
    return _preamble(_SOURCE.read_bytes())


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
