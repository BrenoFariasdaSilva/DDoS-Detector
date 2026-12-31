"""Locate potential Python command interfaces without importing or executing their sources."""

import ast
from collections.abc import Iterator, Mapping
from typing import NamedTuple

from Scripts.import_edges import _entry


class Site(NamedTuple):
    """Record an AST span and literal name candidates, never a count of runtime arguments.

    Lines start at one. Columns are zero-based UTF-8 byte offsets with an
    exclusive end. The complete span distinguishes calls with a shared start.
    Unresolved names need a parser probe or manual review.
    """

    path: str
    line: int
    column: int
    end_line: int
    end_column: int
    kind: str
    names: tuple[str, ...] = ()
    unresolved: bool = False


def _site(
    path: str, node: ast.expr | ast.stmt, kind: str, names: tuple[str, ...] = (), unresolved: bool = False
) -> Site:
    """Require a complete location before accepting evidence for a decision."""
    if node.end_lineno is None or node.end_col_offset is None:
        raise ValueError(f"missing source location in {path}")
    return Site(path, node.lineno, node.col_offset, node.end_lineno, node.end_col_offset, kind, names, unresolved)


def _registration(path: str, call: ast.Call, kind: str) -> Site:
    """Retain known positional spellings and subparser aliases without evaluating expressions."""
    args = list(call.args)
    dynamic = False
    for keyword in call.keywords:
        if keyword.arg is None:
            dynamic = True
        elif kind == "command" and keyword.arg == "name":
            args.insert(0, keyword.value)
        elif kind == "command" and keyword.arg == "aliases":
            if isinstance(keyword.value, (ast.List, ast.Tuple)):
                args.extend(keyword.value.elts)
            else:
                dynamic = True
    names = tuple(arg.value for arg in args if isinstance(arg, ast.Constant) and isinstance(arg.value, str))
    return _site(path, call, kind, names, dynamic or not names or len(args) != len(names))


_METHODS = {
    "ArgumentParser": "parser",
    "add_subparsers": "selector",
    "add_parser": "command",
    "add_argument": "argument",
    "add_argument_group": "group",
    "add_mutually_exclusive_group": "conflict",
    "set_defaults": "defaults",
    "parse_args": "parse",
    "parse_known_args": "parse",
    "parse_intermixed_args": "parse",
    "parse_known_intermixed_args": "parse",
    "getopt": "manual",
    "gnu_getopt": "manual",
}


def _label(expr: ast.expr) -> str:
    """Match method names on arbitrary receivers, including chained constructors."""
    if isinstance(expr, ast.Name):
        return expr.id
    return expr.attr if isinstance(expr, ast.Attribute) else ""


def _bindings(tree: ast.Module) -> tuple[dict[str, set[str]], set[str]]:
    """Overapproximate file-wide aliases and subclasses, retaining ambiguous bindings."""
    methods = {name: {kind} for name, kind in _METHODS.items()}
    argv = set()
    edges = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for item in node.names:
                name = item.asname or item.name
                if node.module == "sys" and item.name in {"argv", "orig_argv"}:
                    argv.add(name)
                if item.asname:
                    edges.append((name, item.name))
        if isinstance(node, ast.ClassDef):
            edges.extend((node.name, _label(base)) for base in node.bases)
        if isinstance(node, ast.Assign):
            edges.extend((_label(target), _label(node.value)) for target in node.targets)
        if isinstance(node, (ast.AnnAssign, ast.NamedExpr)) and node.value:
            edges.append((_label(node.target), _label(node.value)))
    changed = True
    while changed:
        changed = False
        for name, original in edges:
            if name and original in methods and not methods[original] <= methods.get(name, set()):
                methods.setdefault(name, set()).update(methods[original])
                changed = True
    return methods, argv


def _string(node: ast.expr) -> str:
    """Return a literal string only, without resolving application variables."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else ""


def _module(path: str, source: bytes) -> Iterator[Site]:
    """Find syntactic evidence in all branches and scopes, including dormant helpers."""
    tree = ast.parse(source, filename=path)
    methods, argv = _bindings(tree)
    callees = {node.func for node in ast.walk(tree) if isinstance(node, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load) and node not in callees:
            # Values may escape through unpacking, containers or helper parameters.
            # Keep their locations even when a later direct call is also known.
            if possible := methods.get(_label(node)):
                yield _site(path, node, "reference", tuple(sorted(possible)), True)
        if isinstance(node, ast.Compare) and _entry(node):
            yield _site(path, node, "guard")
        if isinstance(node, ast.ImportFrom) and any(item.name == "*" for item in node.names):
            yield _site(path, node, "wildcard", unresolved=True)
        if isinstance(node, ast.Name) and node.id in argv and isinstance(node.ctx, ast.Load):
            yield _site(path, node, "argv")
        if isinstance(node, ast.Attribute) and node.attr in {"argv", "orig_argv"}:
            yield _site(path, node, "argv")
        if isinstance(node, ast.Subscript) and _string(node.slice) == "ARGS":
            yield _site(path, node, "forwarding")
        if not isinstance(node, ast.Call):
            continue
        name = _label(node.func)
        if name in {"get", "getenv", "pop"} and node.args and _string(node.args[0]) == "ARGS":
            yield _site(path, node, "forwarding")
        if name == "getattr" and len(node.args) >= 2:
            key = _string(node.args[1])
            if not key or key in methods or key in {"argv", "orig_argv"}:
                yield _site(path, node, "reflection", unresolved=True)
        kinds = methods.get(name, set())
        if len(kinds) > 1:
            yield _site(path, node, "ambiguous", tuple(sorted(kinds)), True)
        elif kinds:
            kind = next(iter(kinds))
            if kind in {"argument", "command"}:
                yield _registration(path, node, kind)
            else:
                yield _site(path, node, kind)


def discover(files: Mapping[str, bytes], *, allow_empty: bool = False) -> tuple[Site, ...]:
    """Return sorted command evidence for supplied Python modules without importing them.

    Scan method names regardless of receiver type, conservatively retaining
    shadowed imports and unrelated methods for review. This is not runtime
    resolution. Dynamic code and unfamiliar CLI frameworks need independent
    entry point review. Propagate parsing errors. Reject empty discovery by
    default. Use allow_empty only with a separate command inventory that
    accounts for manual entry points and site-free helpers.
    """
    sites = sorted(site for path, source in files.items() for site in _module(path, source))
    if not sites and not allow_empty:
        raise ValueError("no Python command evidence")
    return tuple(sites)
