"""Inventory Python declarations without executing decorators, imports or module code."""

import ast
from collections import Counter
from collections.abc import Iterator
from typing import Literal, NamedTuple

Status = Literal["documented", "missing", "anonymous"]


class Declaration(NamedTuple):
    """Identify a lexical site independently of its position within a revision."""

    path: str
    name: str
    kind: str
    ordinal: int
    revision: str
    line: int
    column: int
    status: Status


def declarations(path: str, source: bytes, revision: str) -> Iterator[Declaration]:
    """Yield each declaration once with a one-based line and zero-based UTF-8 byte column.

    Ordinals start at one within a qualified name and kind. Source order breaks
    ties between repeated names. Decorators and defaults use the enclosing scope.
    Syntax and encoding errors propagate with the original filename.
    """
    tree = ast.parse(source, filename=path)
    sites: list[tuple[int, int, str, str, Status]] = []

    def visit(node: ast.AST, prefix: str) -> None:
        """Collect sites under their lexical body, including anonymous bindings."""
        inner = prefix
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            status: Status
            if isinstance(node, ast.Lambda):
                name, status = "<lambda>", "anonymous"
            else:
                name = "<module>" if isinstance(node, ast.Module) else node.name
                status = "documented" if (ast.get_docstring(node, clean=False) or "").strip() else "missing"
            qualified = prefix + name
            sites.append(
                (getattr(node, "lineno", 1), getattr(node, "col_offset", 0), qualified, type(node).__name__, status)
            )
            if not isinstance(node, ast.Module):
                inner = qualified + "."
        for field, value in ast.iter_fields(node):
            scope = inner if field == "body" else prefix
            if isinstance(value, ast.AST):
                visit(value, scope)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        visit(child, scope)

    visit(tree, "")
    counts: Counter[tuple[str, str]] = Counter()
    for line, column, name, kind, state in sorted(sites, key=lambda site: site[:2]):
        counts[name, kind] += 1
        yield Declaration(path, name, kind, counts[name, kind], revision, line, column, state)
