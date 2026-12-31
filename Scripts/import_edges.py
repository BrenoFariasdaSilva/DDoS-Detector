"""Collect lexical imports without executing inspected modules or consulting installed packages."""

import ast
from collections.abc import Iterator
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
