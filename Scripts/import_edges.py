"""Collect lexical imports without executing inspected modules or consulting installed packages."""

import ast
from collections.abc import Iterable, Iterator, Mapping
from typing import NamedTuple


class Context(NamedTuple):
    """Keep lexical guards in outer-to-inner order, separate from deferred function bodies.

    Conditions describe syntax, not runtime truth. A class body executes in its
    enclosing context. Entering a function defers its body, even when the
    definition itself is conditional. Call sites require separate analysis.
    """

    functions: tuple[str, ...] = ()
    guards: tuple[str, ...] = ()


def _condition(test: ast.expr) -> str:
    """Label type and script conditions while preserving exact operators and negation."""
    names = {node.id for node in ast.walk(test) if isinstance(node, ast.Name)}
    attrs = {node.attr for node in ast.walk(test) if isinstance(node, ast.Attribute)}
    labels = []
    if "TYPE_CHECKING" in names | attrs:
        labels.append("typing")
    if "__name__" in names:
        labels.append("entry")
    return " ".join([*labels, ast.unparse(test)])


def _guard(node: ast.AST, field: str) -> str:
    """Describe the controlling branch, including the exception types around optional imports."""
    if isinstance(node, ast.If):
        return ("if " if field == "body" else "else of ") + _condition(node.test)
    if isinstance(node, (ast.Try, ast.TryStar)):
        if field == "finalbody":
            return ""
        if field == "body":
            catches = [ast.unparse(h.type) if h.type else "*" for h in node.handlers]
            return "try except " + ", ".join(catches) if catches else ""
        return "try else" if field == "orelse" else ""
    if isinstance(node, ast.ExceptHandler):
        return "except " + (ast.unparse(node.type) if node.type else "*")
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.match_case)):
        return f"{type(node).__name__}.{field}"
    return ""


def statements(node: ast.AST, context: Context = Context()) -> Iterator[tuple[ast.stmt, Context]]:
    """Yield nested statements with syntactic context, skipping expression subtrees.

    Traverse suites without evaluating decorators, conditions or function
    calls. Preserve the ordering of statements within each suite.
    """
    if isinstance(node, ast.stmt):
        yield node, context
    for field, values in ast.iter_fields(node):
        if not isinstance(values, list):
            continue
        inner = context
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and field == "body":
            inner = context._replace(functions=(*context.functions, node.name))
        elif guard := _guard(node, field):
            inner = context._replace(guards=(*context.guards, guard))
        for child in values:
            if isinstance(child, (ast.stmt, ast.ExceptHandler, ast.match_case)):
                yield from statements(child, inner)


class Edge(NamedTuple):
    """Identify a directed request and the tracked modules it may load, in package order.

    An empty local tuple denotes no tracked executable dependency. Keep the
    requested module and imported member even for namespace packages, wildcard
    imports and external names. A matching submodule is a potential dependency
    because a package attribute may shadow it at runtime.
    """

    source: str
    path: str
    line: int
    column: int
    module: str
    member: str | None
    alias: str | None
    local: tuple[str, ...]
    context: Context


def module_names(paths: Iterable[str]) -> dict[str, str]:
    """Index repository-relative Python paths under a single root without probing sys.path.

    Retain script stems including hyphens. Reject duplicate names, ambiguous
    package boundaries and invalid paths before reading any source.
    """
    modules = {}
    packages = set()
    for path in sorted(paths):
        parts = path.split("/")
        if not path.endswith(".py") or "\\" in path or ":" in path:
            raise ValueError(f"{path}: expected a relative Python path")
        parts[-1] = parts[-1][:-3]
        if not all(part and "." not in part for part in parts):
            raise ValueError(f"{path}: invalid module path")
        if parts[-1] == "__init__":
            parts.pop()
            packages.add(".".join(parts))
        name = ".".join(parts)
        if not name or name in modules:
            raise ValueError(f"{path}: ambiguous module {name}")
        modules[name] = path
    if not modules:
        raise ValueError("empty import inventory")
    for name, path in modules.items():
        for parent in _prefixes(name):
            if parent != name and parent in modules and parent not in packages:
                raise ValueError(f"{path}: shadowed by {modules[parent]}")
    return modules


def _prefixes(name: str) -> Iterator[str]:
    """Yield each package prefix followed by the full dotted name."""
    parts = name.split(".")
    for stop in range(1, len(parts) + 1):
        yield ".".join(parts[:stop])


def _origin(node: ast.ImportFrom, package: str, path: str) -> str:
    """Resolve a relative import in its containing package or report an invalid ascent."""
    if not node.level:
        return node.module or ""
    parts = package.split(".")
    if not package or node.level > len(parts):
        raise ValueError(f"{path}:{node.lineno}: import beyond top-level package")
    base = ".".join(parts[: len(parts) + 1 - node.level])
    return base + "." + node.module if node.module else base


def static_imports(sources: Mapping[str, bytes]) -> Iterator[Edge]:
    """Read a complete tracked Python mapping and yield one edge per explicit alias.

    Order by path and lexical traversal. Lines are one-based and columns are
    zero-based UTF-8 byte offsets. Propagate syntax and resolution failures.
    Model repository-root lookup only. Dynamic imports and runtime path
    modifications require separate evidence.
    """
    modules = module_names(sources)
    for source, path in modules.items():
        package = source if path.endswith("/__init__.py") else source.rpartition(".")[0]
        tree = ast.parse(sources[path], filename=path)
        for node, context in statements(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            origin = _origin(node, package, path) if isinstance(node, ast.ImportFrom) else None
            for item in node.names:
                module = origin or item.name
                member = item.name if origin else None
                candidate = f"{module}.{member}" if member else module
                local = tuple(part for part in _prefixes(candidate) if part in modules)
                yield Edge(source, path, item.lineno, item.col_offset, module, member, item.asname, local, context)
