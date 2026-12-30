"""Inventory shell functions and program inputs without launching interpreters."""

from collections import Counter
from collections.abc import Mapping
import re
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


def _text(node: Node) -> str:
    """Read an unedited token from the parse tree."""
    if node.text is None:
        raise ValueError("Missing shell source")
    return node.text.decode()


def _command(node: Node, aliases: Mapping[str, str], location: str) -> tuple[str, list[Node]]:
    """Resolve interpreter names through simple wrappers and explicit caller aliases."""
    name = node.child_by_field_name("name")
    if not name:
        raise ValueError(f"{location}: missing command")
    words = [name, *node.children_by_field_name("argument")]
    while words:
        token = _text(words.pop(0)).strip("'\"")
        if token in {"env", "exec", "command"}:
            if token == "env":
                while words and "=" in _text(words[0]):
                    words.pop(0)
            if words and _text(words[0]) == "--":
                words.pop(0)
            continue
        tool = aliases.get(token, token).rsplit("/", 1)[-1]
        if tool in {"sh", "bash", "dash", "zsh"}:
            return "shell", words
        if re.fullmatch(r"python(?:[23](?:\.\d+)?)?", tool):
            return "python", words
        if tool in {"node", "nodejs"}:
            return "javascript", words
        if tool == "eval" or ("$" in tool and any(_text(w) == "-c" for w in words)):
            raise ValueError(f"{location}: unresolved interpreter")
        break
    return "", []


def _argument(kind: str, words: list[Node], location: str) -> tuple[Node, str] | None:
    """Read a literal program before the script path or module argument."""
    while words:
        option = _text(words.pop(0)).strip("'\"")
        if option in {"-", "--", "-m"} or not option.startswith("-"):
            break
        if kind == "python" and option in {"-W", "-X"} and words:
            words.pop(0)
            continue
        if kind == "javascript":
            inline = option in {"-e", "--eval", "-p", "--print"}
        else:
            inline = bool(re.fullmatch(r"-[a-zA-Z]*c", option))
        if inline:
            if words:
                value = words[0]
                raw = _text(value)
                if value.type == "raw_string" or (value.type == "string" and not re.search(r"[\\$`]", raw)):
                    if raw[1:-1].strip():
                        return value, raw[1:-1]
            raise ValueError(f"{location}: unresolved {kind} program")
    return None


def shell_sites(path: str, source: str, *, aliases: Mapping[str, str] | None = None) -> list[ShellSite]:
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
        elif node.type == "command":
            location = f"{path}:{node.start_point.row + 1}"
            kind, arguments = _command(node, aliases or {}, location)
            if literal := _argument(kind, arguments, location):
                record(literal[0], prefix + f"<{kind}>", kind, literal[1])
        for child in node.named_children:
            visit(child, prefix)

    visit(root, "")
    return sites
