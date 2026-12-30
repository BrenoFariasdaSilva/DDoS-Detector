"""Inventory shell functions and program inputs without launching interpreters."""

from collections import Counter
from typing import NamedTuple

from tree_sitter import Language, Node, Parser
import tree_sitter_bash


class ShellSite(NamedTuple):
    """Identify a lexical function or an embedded program by path and occurrence."""

    path: str
    name: str
    kind: str
    ordinal: int
    line: int
    column: int
    source: str | None


def shell_sites(path: str, source: str) -> list[ShellSite]:
    """Locate sites in source order using one-based lines and zero-based UTF-8 columns."""
    if not source.strip():
        raise ValueError(f"{path}: empty shell input")
    data = source.encode()
    root = Parser(Language(tree_sitter_bash.language())).parse(data).root_node
    if root.has_error:
        raise ValueError(f"{path}: malformed shell input")
    counts: Counter[tuple[str, str]] = Counter()
    sites: list[ShellSite] = []

    def record(node: Node, name: str, kind: str, program: str | None = None) -> None:
        """Disambiguate repeated names of the same kind within this file."""
        key = name, kind
        counts[key] += 1
        row, column = node.start_point
        sites.append(ShellSite(path, name, kind, counts[key], row + 1, column, program))

    def visit(node: Node, prefix: str) -> None:
        """Carry the enclosing function name through nested compound statements."""
        if node.type == "function_definition":
            binding = node.child_by_field_name("name")
            if binding is None or binding.type != "word":
                raise ValueError(f"{path}: unresolved shell function")
            name = prefix + data[binding.start_byte : binding.end_byte].decode()
            record(node, name, "function")
            prefix = name + "."
        for child in node.named_children:
            visit(child, prefix)

    visit(root, "")
    return sites
