"""Locate JavaScript declarations without loading dashboard code or running scripts."""

from collections import Counter
from collections.abc import Iterator
from html.parser import HTMLParser
from typing import NamedTuple
from xml.etree import ElementTree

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


def _binding(node: Node) -> tuple[Node | None, Node]:
    """Return the nearest explicit binding and its unambiguous documentation anchor."""
    anchor = node
    while anchor.parent and anchor.parent.type == "parenthesized_expression":
        anchor = anchor.parent
    parent = anchor.parent
    name = node.child_by_field_name("name")
    if parent and parent.type == "variable_declarator" and parent.parent:
        binding = parent.child_by_field_name("name")
        if binding and binding.type == "identifier":
            name = name or binding
        group = parent.parent
        if sum(child.type == "variable_declarator" for child in group.named_children) == 1:
            anchor = group
    elif parent and parent.type == "assignment_expression" and parent.child_by_field_name("right") == anchor:
        left = parent.child_by_field_name("left")
        if left and left.type in {"identifier", "member_expression"}:
            name = name or left
        if parent.parent and parent.parent.type == "expression_statement":
            anchor = parent.parent
    elif parent and parent.type in {"field_definition", "pair"} and parent.child_by_field_name("value") == anchor:
        key = parent.child_by_field_name("property" if parent.type == "field_definition" else "key")
        if key and key.type != "computed_property_name":
            name = name or key
        anchor = parent
    if anchor.parent and anchor.parent.type == "export_statement":
        anchor = anchor.parent
    return name, anchor


def _jsdoc(node: Node, anchor: Node, data: bytes) -> str | None:
    """Extract adjacent nonempty JSDoc evidence without judging semantic adequacy."""
    blocks: dict[int, str] = {}
    for target in (node, anchor):
        while (comment := target.prev_named_sibling) and comment.type == "comment":
            gap = data[comment.end_byte : target.start_byte]
            if gap.strip() or gap.count(b"\n") > 1:
                break
            block = data[comment.start_byte : comment.end_byte].decode()
            if not block.startswith("/**") or not block.endswith("*/"):
                break
            if block[3:-2].replace("*", "").strip():
                blocks[comment.start_byte] = block
            target = comment
    if len(blocks) > 1:
        line, column = node.start_point
        raise ValueError(f"competing JSDoc blocks at {line + 1}:{column}")
    return next(iter(blocks.values()), None)


def _bindings(node: Node, data: bytes, prefix: str = "") -> Iterator[tuple[Node, str, str | None]]:
    """Visit every nested site in source order, retaining direct variable bindings."""
    if node.type in _CALLABLES:
        name, anchor = _binding(node)
        qualified = prefix + (data[name.start_byte : name.end_byte].decode() if name else "<anonymous>")
        yield node, qualified, _jsdoc(node, anchor, data)
        prefix = qualified + "."
    for child in node.named_children:
        yield from _bindings(child, data, prefix)


def _check_attributes(path: str, attributes: list[tuple[str, str | None]]) -> None:
    """Reject inline event handlers, nested documents and script URLs."""
    for key, value in attributes:
        name = key.rsplit("}", 1)[-1].lower()
        compact = "".join((value or "").lower().split())
        if name.startswith("on") or name == "srcdoc" or compact.startswith("javascript:"):
            raise ValueError(f"{path}: unsupported executable attribute {key}")


class _Scripts(HTMLParser):
    """Extract inline JavaScript blocks at their original UTF-8 offsets."""

    def __init__(self, path: str, source: str) -> None:
        """Keep unmodified input lines for non-ASCII column conversion."""
        super().__init__(convert_charrefs=False)
        self.path = path
        self.lines = source.split("\n")
        self.blocks: list[str] = []
        self.active = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        """Accept only inline script elements with known JavaScript types."""
        _check_attributes(self.path, attrs)
        if tag == "script":
            allowed = ("", "module", "text/javascript", "application/javascript")
            for key, value in attrs:
                if key in ("src", "href", "xlink:href") or (
                    key == "type" and (value or "").strip().lower() not in allowed
                ):
                    raise ValueError(f"{self.path}: unsupported script attribute {key}")
            if (self.get_starttag_text() or "").endswith("/>"):
                raise ValueError(f"{self.path}: self-closing script")
            self.active = True

    def handle_data(self, data: str) -> None:
        """Pad the script with whitespace to preserve the original coordinates."""
        if self.active:
            line, column = self.getpos()
            width = len(self.lines[line - 1][:column].encode())
            self.blocks.append("\n" * (line - 1) + " " * width + data)

    def handle_endtag(self, tag: str) -> None:
        """End a script without mixing its syntax tree with later blocks."""
        if tag == "script":
            self.active = False


def _blocks(path: str, source: str) -> list[str]:
    """Reject active SVG content and unsupported formats instead of omitting sites."""
    if path.endswith(".js"):
        return [source]
    if path.endswith(".html"):
        reader = _Scripts(path, source)
        reader.feed(source)
        # close() can downgrade an unfinished opening tag to plain text.
        if reader.rawdata:
            raise ValueError(f"{path}: incomplete markup")
        reader.close()
        if reader.active:
            raise ValueError(f"{path}: unterminated script")
        return reader.blocks
    if path.endswith(".svg"):
        try:
            root = ElementTree.fromstring(source)
        except ElementTree.ParseError as error:
            raise ValueError(f"{path}: malformed SVG") from error
        for element in root.iter():
            if element.tag.rsplit("}", 1)[-1].lower() in {"script", "foreignobject"}:
                raise ValueError(f"{path}: unsupported SVG element {element.tag}")
            _check_attributes(path, list(element.items()))
        return []
    raise ValueError(f"{path}: unsupported format")


def javascript_sites(path: str, source: str) -> list[JavaScriptSite]:
    """Return one-based lines and zero-based UTF-8 columns, rejecting partial parses."""
    if not source.strip():
        raise ValueError(f"{path}: empty source")
    parser = Parser(Language(tree_sitter_javascript.language()))
    counts: Counter[tuple[str, str]] = Counter()
    sites = []
    for block in _blocks(path, source):
        data = block.encode()
        root = parser.parse(data).root_node
        if root.has_error:
            raise ValueError(f"{path}: malformed JavaScript")
        try:
            bindings = list(_bindings(root, data))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        for node, name, jsdoc in bindings:
            key = name, node.type
            counts[key] += 1
            row, column = node.start_point
            sites.append(JavaScriptSite(path, name, node.type, counts[key], row + 1, column, jsdoc))
    return sites
