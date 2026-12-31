"""Trace lexical Python loader calls without importing any inspected code."""

import ast
from collections.abc import Iterator
from typing import NamedTuple

from Scripts.import_edges import Context, statements

_IMPORT = "importlib.import_module"
_BUILTIN = "builtins.__import__"
_FILE = "importlib.util.spec_from_file_location"


class Load(NamedTuple):
    """Describe a loader call by path, one-based line and zero-based byte column.

    Targets are absolute requests, including external dependencies. An empty
    tuple requires separate review of the expression. File specifications
    alone do not prove execution. Guards describe syntax, not reachability.
    """

    path: str
    line: int
    column: int
    context: Context
    loader: str
    expression: str
    targets: tuple[str, ...]


def _aliases(node: ast.stmt, names: dict[str, str]) -> None:
    """Track import spellings within a suite, including aliases of loader modules."""
    if isinstance(node, ast.Import):
        for item in node.names:
            root = item.name.split(".")[0]
            names[item.asname or root] = item.name if item.asname else root
    if isinstance(node, ast.ImportFrom):
        for item in node.names:
            names[item.asname or item.name] = "." * node.level + f"{node.module}.{item.name}"


def _loader(node: ast.expr, names: dict[str, str]) -> str:
    """Expand a dotted function reference through its imported root."""
    if isinstance(node, ast.Name):
        return names.get(node.id, "")
    if isinstance(node, ast.Attribute):
        return f"{_loader(node.value, names)}.{node.attr}"
    return ""


def _calls(node: ast.AST, context: Context) -> Iterator[tuple[ast.Call, Context]]:
    """Visit expressions in one statement, leaving nested suites to the statement reader."""
    if isinstance(node, ast.Call):
        yield node, context
    for field, value in ast.iter_fields(node):
        inner = context
        if isinstance(node, ast.IfExp) and field != "test":
            inner = context._replace(guards=(*context.guards, f"{field} of {ast.unparse(node.test)}"))
        if isinstance(node, ast.Lambda) and field == "body":
            inner = context._replace(functions=(*context.functions, "<lambda>"))
        for child in value if isinstance(value, list) else [value]:
            if isinstance(child, ast.AST) and not isinstance(child, ast.stmt):
                yield from _calls(child, inner)


def _target(call: ast.Call, loader: str) -> tuple[str, ...]:
    """Keep absolute literal names and leave relative, computed and file loads unresolved."""
    if loader == _FILE or any(k.arg is None for k in call.keywords):
        return ()
    if loader == _BUILTIN and (len(call.args) >= 5 or any(k.arg == "level" for k in call.keywords)):
        return ()
    name = call.args[0] if call.args else next((k.value for k in call.keywords if k.arg == "name"), None)
    if isinstance(name, ast.Constant) and isinstance(name.value, str) and name.value and not name.value.startswith("."):
        return (name.value,)
    return ()


def _sites(tree: ast.Module, path: str) -> Iterator[Load]:
    """Follow preceding imports in each suite without inferring assignments or runtime rebinding."""
    contexts = dict(statements(tree))

    def visit(node: ast.AST, inherited: dict[str, str]) -> Iterator[Load]:
        """Inherit loader spellings on suite entry and discard local changes on return."""
        for _, children in ast.iter_fields(node):
            if not isinstance(children, list):
                continue
            names = inherited.copy()
            for child in children:
                if isinstance(child, ast.stmt):
                    _aliases(child, names)
                    for call, context in _calls(child, contexts[child]):
                        loader = _loader(call.func, names)
                        if loader in (_IMPORT, _BUILTIN, _FILE):
                            yield Load(
                                path,
                                call.lineno,
                                call.col_offset,
                                context,
                                loader,
                                ast.unparse(call),
                                _target(call, loader),
                            )
                if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                    yield from visit(child, names)

    yield from visit(tree, {"__import__": _BUILTIN})
