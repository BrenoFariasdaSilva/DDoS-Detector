"""Inventory shell functions and program inputs without launching interpreters."""

from collections import Counter
from collections.abc import Mapping
import re
from typing import NamedTuple

from tree_sitter import Language, Node, Parser, Point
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
        tool = aliases.get(token, token).rsplit("/", 1)[-1]
        if tool in {"env", "exec", "command"}:
            if tool == "env":
                while words:
                    arg = _text(words[0])
                    if arg in {"-u", "--unset"} and len(words) >= 2:
                        del words[:2]
                    elif arg in {"-i", "--ignore-environment"} or re.match(r"^(?:--unset=|[a-zA-Z_]\w*=)", arg):
                        words.pop(0)
                    else:
                        break
            if words and _text(words[0]) == "--":
                words.pop(0)
            elif words and _text(words[0]).startswith("-"):
                if tool == "command" and _text(words[0]) in {"-v", "-V"}:
                    return "", []
                raise ValueError(f"{location}: unsupported {tool} option")
            continue
        if tool in {"sh", "bash", "dash", "zsh"}:
            return "shell", words
        if re.fullmatch(r"python(?:[23](?:\.\d+)?)?", tool):
            return "python", words
        if tool in {"node", "nodejs"}:
            return "javascript", words
        if tool in {"eval", "source", "."} or ("$" in tool and any(_text(w).startswith(("-c", "-e")) for w in words)):
            raise ValueError(f"{location}: unresolved interpreter")
        break
    return "", []


_OPERANDS = {
    "python": {"-W", "-X", "--check-hash-based-pycs"},
    "shell": {"-o", "-O", "--rcfile", "--init-file"},
    "javascript": {"-r", "--require", "--input-type"},
}
_FLAGS = {
    "python": {"-B", "-u", "-E", "-I", "-S", "-s", "-O", "-OO", "-q", "-v", "-V", "--version"},
    "shell": {"-e", "-i", "-l", "-u", "-x", "--noprofile", "--norc"},
    "javascript": {"--version", "-v", "--no-warnings"},
}


def _argument(kind: str, words: list[Node], location: str) -> tuple[Node, str] | None:
    """Read a literal program before the script path or module argument."""
    while words:
        option = _text(words.pop(0)).strip("'\"")
        if "$" in option or "`" in option or option.startswith("<("):
            raise ValueError(f"{location}: unresolved interpreter argument")
        if option in {"-", "--"} or (kind == "python" and option == "-m") or not option.startswith("-"):
            break
        if option in _FLAGS[kind]:
            continue
        if option in _OPERANDS[kind] and words:
            words.pop(0)
            continue
        if kind == "javascript":
            inline = option in {"-e", "--eval", "-p", "--print"}
        else:
            inline = bool(re.fullmatch(r"-[a-zA-Z]*c", option))
        if not inline:
            raise ValueError(f"{location}: unsupported {kind} option")
        if words:
            value = words[0]
            if words[1:] and value.end_point.row < words[1].start_point.row and words[1].start_point.column == 0:
                raise ValueError(f"{location}: ambiguous line continuation")
            raw = _text(value)
            if value.type == "raw_string" or (value.type == "string" and not re.search(r"[\\$`]", raw)):
                if raw[1:-1].strip():
                    return value, raw[1:-1]
        raise ValueError(f"{location}: unresolved {kind} program")
    return None


def _heredoc(node: Node, aliases: Mapping[str, str], location: str) -> tuple[Point, str, str]:
    """Accept one quoted, untransformed program directed to a known interpreter."""
    parent = node.parent
    command = parent.child_by_field_name("body") if parent else None
    if not command or command.type != "command" or not parent or len(parent.children_by_field_name("redirect")) != 1:
        raise ValueError(f"{location}: ambiguous heredoc destination")
    kind, words = _command(command, aliases, location)
    if not kind:
        raise ValueError(f"{location}: unknown heredoc language")
    while words:
        option = _text(words.pop(0))
        if option == "-":
            break
        if kind == "python" and option in {"-W", "-X"} and words:
            words.pop(0)
        elif option not in {"-u", "-B", "-I", "-s", "-e"} or (option == "-e" and kind != "shell"):
            raise ValueError(f"{location}: unsupported heredoc arguments")
    parts = node.named_children
    if [part.type for part in parts] != ["heredoc_start", "heredoc_body", "heredoc_end"]:
        raise ValueError(f"{location}: unsupported heredoc structure")
    start, _, end = parts
    marker = _text(start)
    if _text(node).startswith("<<-") or marker not in {f"'{_text(end)}'", f'"{_text(end)}"'}:
        raise ValueError(f"{location}: expanding or indented heredoc")
    # Bash grammar tokens omit leading whitespace, including blank lines.
    program = _text(node).partition("\n")[2].removesuffix(_text(end))
    if not program.strip():
        raise ValueError(f"{location}: empty heredoc program")
    return Point(start.end_point.row + 1, 0), kind, program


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

    def record(point: Point, name: str, kind: str, program: str | None = None) -> None:
        """Disambiguate repeated names of the same kind within this file."""
        key = name, kind
        counts[key] += 1
        row, column = point
        sites.append(ShellSite(path, name, kind, counts[key], row + 1, column, program))

    def visit(node: Node, prefix: str) -> None:
        """Carry the enclosing function name through nested compound statements."""
        location = f"{path}:{node.start_point.row + 1}"
        if node.type == "function_definition":
            binding = node.child_by_field_name("name")
            if binding is None or binding.type != "word":
                raise ValueError(f"{path}: unresolved shell function")
            name = prefix + data[binding.start_byte : binding.end_byte].decode()
            record(node.start_point, name, "function")
            prefix = name + "."
        elif node.type == "command":
            kind, arguments = _command(node, aliases or {}, location)
            if kind and node.parent and node.parent.type == "redirected_statement":
                for redirect in node.parent.children_by_field_name("redirect"):
                    if redirect.type == "file_redirect" and re.match(r"^(?:0)?<", _text(redirect)):
                        raise ValueError(f"{location}: unresolved input redirect")
            if literal := _argument(kind, arguments, location):
                record(literal[0].start_point, prefix + f"<{kind}>", kind, literal[1])
            elif kind and node.parent and node.parent.type == "pipeline" and node.prev_named_sibling:
                raise ValueError(f"{location}: unresolved pipeline input")
        elif node.type == "heredoc_redirect":
            body, kind, program = _heredoc(node, aliases or {}, location)
            record(body, prefix + f"<{kind}>", kind, program)
            return
        elif node.type == "herestring_redirect":
            raise ValueError(f"{location}: unsupported here string")
        for child in node.named_children:
            visit(child, prefix)

    visit(root, "")
    return sites
