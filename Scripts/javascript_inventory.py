"""Locate JavaScript declarations without loading dashboard code or running scripts."""

from collections import Counter
from collections.abc import Iterator
from typing import NamedTuple

from tree_sitter import Language, Node, Parser
import tree_sitter_javascript

_CALLABLES = {
    "class",
    "class_declaration",
    "function_expression",
    "function_declaration",
    "generator_function",
    "generator_function_declaration",
    "arrow_function",
    "method_definition",
}


class JavaScriptSite(NamedTuple):
    """Identify a lexical occurrence by path, qualified name, grammar kind and ordinal."""

    path: str
    name: str
    kind: str
    ordinal: int
    line: int
    column: int
    jsdoc: str | None


def _jsdoc(node: Node, data: bytes) -> str | None:
    """Extract adjacent JSDoc evidence without judging its semantic adequacy.

    A declaration comment can describe a single binding or export. Reject
    ambiguous groups, detached blocks and comments with no readable body.
    """
    anchor = node
    parent = node.parent
    if parent and parent.type == "variable_declarator" and parent.parent:
        group = parent.parent
        if sum(child.type == "variable_declarator" for child in group.named_children) == 1:
            anchor = group
    if anchor.parent and anchor.parent.type == "export_statement":
        anchor = anchor.parent
    for target in (node, anchor):
        comment = target.prev_named_sibling
        if not comment or comment.type != "comment":
            continue
        gap = data[comment.end_byte : target.start_byte]
        if gap.strip() or gap.count(b"\n") > 1:
            continue
        block = data[comment.start_byte : comment.end_byte].decode()
        if block.startswith("/**") and block.endswith("*/") and block[3:-2].replace("*", "").strip():
            return block
    return None


def _bindings(node: Node, data: bytes, prefix: str = "") -> Iterator[tuple[Node, str]]:
    """Visit every nested site in source order, retaining direct variable bindings."""
    if node.type in _CALLABLES:
        name = node.child_by_field_name("name")
        if name is None and node.parent and node.parent.type == "variable_declarator":
            binding = node.parent.child_by_field_name("name")
            if binding and binding.type == "identifier":
                name = binding
        qualified = prefix + (data[name.start_byte : name.end_byte].decode() if name else "<anonymous>")
        yield node, qualified
        prefix = qualified + "."
    for child in node.named_children:
        yield from _bindings(child, data, prefix)


def javascript_sites(path: str, source: str) -> list[JavaScriptSite]:
    """Return one-based lines and zero-based UTF-8 columns, rejecting partial parses."""
    if not source.strip():
        raise ValueError(f"{path}: empty source")
    parser = Parser(Language(tree_sitter_javascript.language()))
    counts: Counter[tuple[str, str]] = Counter()
    sites = []
    data = source.encode()
    root = parser.parse(data).root_node
    if root.has_error:
        raise ValueError(f"{path}: malformed JavaScript")
    for node, name in _bindings(root, data):
        key = name, node.type
        counts[key] += 1
        row, column = node.start_point
        sites.append(JavaScriptSite(path, name, node.type, counts[key], row + 1, column, _jsdoc(node, data)))
    return sites
