"""Inspect callable contracts statically, keeping mechanical evidence separate from semantic review."""

import ast
from collections.abc import Iterator
from typing import NamedTuple

from Scripts.python_declarations import Declaration, declaration_nodes


class Signature(NamedTuple):
    """Store explicit parameter names in signature order and any implicitly supplied receiver."""

    names: tuple[str, ...]
    receiver: str | None


class Contract(NamedTuple):
    """Retain raw presence on the site and cleaned first-statement prose for structural checks."""

    site: Declaration
    text: str | None
    signature: Signature | None


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef, method: bool) -> Signature:
    """Include collectors and keyword-only arguments without evaluating defaults or decorators."""
    arguments = node.args
    positional = [*arguments.posonlyargs, *arguments.args]
    parameters = positional.copy()
    if arguments.vararg:
        parameters.append(arguments.vararg)
    parameters.extend(arguments.kwonlyargs)
    if arguments.kwarg:
        parameters.append(arguments.kwarg)
    static = any(ast.unparse(item) in {"staticmethod", "builtins.staticmethod"} for item in node.decorator_list)
    receiver = positional[0].arg if method and positional and not static else None
    return Signature(tuple(arg.arg for arg in parameters), receiver)


def contracts(path: str, source: bytes, revision: str) -> Iterator[Contract]:
    """Read lexical contracts, using an explicit initializer for a class parameter list.

    Inherited, generated or overloaded initializers lack a single local signature.
    Leave those class signatures unresolved for review. Lambdas have no direct text.
    """
    for site, node, method in declaration_nodes(path, source, revision):
        signature = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            signature = _signature(node, method)
        elif isinstance(node, ast.ClassDef):
            constructors = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"]
            if len(constructors) == 1:
                signature = _signature(constructors[0], True)
        text = None if isinstance(node, ast.Lambda) else ast.get_docstring(node)
        yield Contract(site, text, signature)
