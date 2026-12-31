"""Locate potential Python command interfaces without importing or executing their sources."""

import ast
from typing import NamedTuple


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
