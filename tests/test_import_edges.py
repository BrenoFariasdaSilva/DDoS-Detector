"""Check static dependency evidence independently of installed modules and runtime setup."""

import ast
from pathlib import Path

import pytest

from Scripts.import_edges import Context, module_names, static_imports
from Scripts.source_inventory import tracked_paths


def test_relative_aliases() -> None:
    """Resolve initializers and namespace children without executing the source or collapsing aliases."""
    files = {
        "p/__init__.py": b"from . import child",
        "p/child.py": b"raise AssertionError",
        "p/ns/a.py": b"from .. import child as c, child as d\nimport other.sub, p.ns.b\nfrom .b import *",
        "p/ns/b.py": b"",
    }
    rows = list(static_imports(files))
    assert rows == list(static_imports(dict(reversed(files.items()))))
    init, first, second, external, direct, star = rows
    assert init.source == first.module == "p"
    assert init.local == first.local == second.local == ("p", "p.child")
    assert first.member == second.member == "child" and (first.alias, second.alias) == ("c", "d")
    assert first.column < second.column
    assert external.module == "other.sub" and not external.local
    assert direct.module == star.module == "p.ns.b" and star.member == "*"
    assert direct.local == star.local == ("p", "p.ns.b")
    assert (star.line, star.column) == (3, 15)


def test_execution_contexts() -> None:
    """Distinguish class bodies, nested functions, conditional branches and optional packages."""
    code = b"""class Reader:
    import eager
    async def load(self):
        def resolve():
            try:
                import optional
            except (ImportError, ValueError):
                import fallback
            finally:
                import cleanup
if typing.TYPE_CHECKING:
    import types_only
else:
    import runtime
if __name__ == "__main__":
    import script
match mode:
    case 0:
        import special
"""
    where = {edge.module: edge.context for edge in static_imports({"a.py": code})}
    assert where["eager"] == Context()
    assert where["optional"].functions == ("load", "resolve")
    assert where["optional"].guards == ("try except (ImportError, ValueError)",)
    assert where["fallback"].guards == ("except (ImportError, ValueError)",)
    assert where["cleanup"] == Context(("load", "resolve"))
    assert where["types_only"].guards == ("if typing typing.TYPE_CHECKING",)
    assert where["runtime"].guards == ("else of typing typing.TYPE_CHECKING",)
    assert where["script"].guards == ("if entry __name__ == '__main__'",)
    assert where["special"].guards == ("match_case.body",)


@pytest.mark.parametrize(
    "paths",
    [
        [],
        ["a.py", "a.py"],
        ["a.py", "a/b.py"],
        ["p.py", "p/__init__.py"],
        ["stub.pyi"],
        ["a.b.py"],
        ["../escape.py"],
        ["/a.py"],
        ["__init__.py"],
    ],
)
def test_invalid_import_sources(paths: list[str]) -> None:
    """Reject ambiguous or unsupported source layouts before graph construction."""
    with pytest.raises(ValueError):
        module_names(paths)


def test_invalid_import_statements() -> None:
    """Reject invalid relative ascents and report the path for unparseable source."""
    with pytest.raises(ValueError, match="p/a.py:1"):
        list(static_imports({"p/a.py": b"from .. import other"}))
    with pytest.raises(SyntaxError) as failure:
        list(static_imports({"broken.py": b"import ("}))
    assert failure.value.filename == "broken.py"


def test_tracked_edges() -> None:
    """Match every tracked import alias and preserve both known deferred reverse edges."""
    root = Path(__file__).resolve().parents[1]
    files = {p: (root / p).read_bytes() for p in tracked_paths(root) if p.endswith(".py")}
    expected = sum(
        len(node.names)
        for path, data in files.items()
        for node in ast.walk(ast.parse(data, filename=path))
        if isinstance(node, (ast.Import, ast.ImportFrom))
    )
    rows = list(static_imports(files))
    assert len(rows) == expected
    edges = {(r.source, target, r.context.functions) for r in rows for target in r.local}
    assert ("utils.boot_policy", "utils.oom_policy", ()) in edges
    assert ("utils.oom_policy", "utils.boot_policy", ("add_oom_recovery_arguments",)) in edges
    assert ("utils.ablation.streaming", "utils.ablation.readers", ()) in edges
    assert ("utils.ablation.readers", "utils.ablation.streaming", ("read_directory",)) in edges


def test_guard_spellings() -> None:
    """Separate script checks from package names and keep explicit typing aliases in their suite."""
    code = b"""import typing as t
def load():
    from typing import TYPE_CHECKING as TC
    if not TC:
        import runtime
    if t.TYPE_CHECKING:
        import types
if TC:
    import unrelated
if __name__ == 'pkg':
    import normal
if '__main__' != __name__:
    import library
if __name__ in {'__main__', '__mp_main__'}:
    import spawn
"""
    where = {edge.module: edge.context.guards for edge in static_imports({"a.py": code})}
    assert where["runtime"] == ("if typing not TC",)
    assert where["types"] == ("if typing t.TYPE_CHECKING",)
    assert where["unrelated"] == ("if TC",)
    assert where["normal"] == ("if __name__ == 'pkg'",)
    assert where["library"] == ("if entry '__main__' != __name__",)
    assert where["spawn"] == ("if entry __name__ in {'__main__', '__mp_main__'}",)
