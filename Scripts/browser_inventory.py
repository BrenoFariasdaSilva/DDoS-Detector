"""Locate static browser programs in reviewed Python check modules."""

import ast
import io
from operator import attrgetter
import tokenize
from typing import NamedTuple

from Scripts.javascript_inventory import JavaScriptSite, javascript_sites


class Literal(NamedTuple):
    """Map every decoded UTF-8 byte to its host line and zero-based UTF-8 column."""

    source: str
    positions: tuple[tuple[int, int], ...]


def _literal(path: str, source: str, node: ast.expr) -> Literal:
    """Recover unchanged bytes and simple escapes across adjacent Python string tokens."""
    where = f"{path}:{node.lineno}:{node.col_offset}"
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        raise ValueError(f"{where}: dynamic browser input")
    segment = ast.get_source_segment(source, node)
    if not segment or not node.value.strip():
        raise ValueError(f"{where}: missing browser source")
    # An implicit concatenation can cross lines inside the call parentheses.
    stream = io.StringIO("(" + segment + ")")
    lines = stream.getvalue().split("\n")
    positions = []
    for token in tokenize.generate_tokens(stream.readline):
        if token.type != tokenize.STRING:
            continue
        row, index = token.start
        column = len(lines[row - 1][:index].encode()) + (node.col_offset - 1 if row == 1 else 0)
        text = token.string
        prefix = text[:1].lower() in {"r", "u"}
        raw = text[:1].lower() == "r"
        quoted = text[int(prefix) :]
        width = 3 if quoted.startswith(('"' * 3, "'" * 3)) else 1
        column += int(prefix) + width
        body = iter(quoted[width:-width])
        for char in body:
            if char == '\\' and not raw:
                escaped = next(body, "")
                if escaped not in {"n", "r", "t", "'", '"', '\\'}:
                    raise ValueError(f"{where}: unsupported string escape")
                positions.append((node.lineno + row - 1, column))
                column += 2
            else:
                for _ in char.encode():
                    positions.append((node.lineno + row - 1, column))
                    column += 1
                if char == "\n":
                    row += 1
                    column = 0
    if len(positions) != len(node.value.encode()):
        raise ValueError(f"{where}: incomplete string mapping")
    return Literal(node.value, tuple(positions))


class Callback(NamedTuple):
    """Retain the JavaScript declaration evidence and its physical Python start."""

    site: JavaScriptSite
    line: int
    column: int


class BrowserProgram(NamedTuple):
    """Describe one expression by host, method position and source-order occurrence."""

    path: str
    ordinal: int
    method: str
    line: int
    column: int
    literal: Literal
    callbacks: tuple[Callback, ...]


# Supported positional names and keyword-only options across browser receivers.
_EVALUATE = ("expression", "arg")
_SELECTOR = ("selector", *_EVALUATE)
_SHAPES = {
    "evaluate": (_EVALUATE, {"timeout"}),
    "evaluate_handle": (_EVALUATE, {"timeout"}),
    "evaluate_all": (_EVALUATE, set()),
    "eval_on_selector": (_SELECTOR, {"strict"}),
    "eval_on_selector_all": (_SELECTOR, set()),
    "wait_for_function": (("expression",), {"arg", "timeout", "polling"}),
    "add_init_script": (("script",), set()),
    "add_script_tag": ((), {"content", "type"}),
}


def is_browser_method(name: str) -> bool:
    """Recognize the same browser API names in reviewed hosts and unresolved candidates."""
    return name in _SHAPES


def _argument(call: ast.Call, method: str, where: str) -> ast.expr:
    """Bind the supported subset without importing the browser or resolving receiver types."""
    positional, options = _SHAPES[method]
    if len(call.args) > len(positional) or any(isinstance(arg, ast.Starred) for arg in call.args):
        raise ValueError(f"{where}: unsupported positional arguments")
    bound = dict(zip(positional, call.args))
    for key in call.keywords:
        if key.arg is None or key.arg in bound or (key.arg not in positional and key.arg not in options):
            raise ValueError(f"{where}: unsupported keyword argument {key.arg!r}")
        bound[key.arg] = key.value
    if "selector" in positional and "selector" not in bound:
        raise ValueError(f"{where}: missing selector")
    label = {"add_init_script": "script", "add_script_tag": "content"}.get(method, "expression")
    if label not in bound:
        raise ValueError(f"{where}: missing {label}")
    return bound[label]


def browser_programs(path: str, source: str) -> list[BrowserProgram]:
    """Inspect a caller-selected browser check without importing its dependencies.

    Treat matching methods as browser APIs in the supplied module. The demo
    verifier also checks package requirements with a zero-argument marker call.
    """
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    tree = ast.parse(source, filename=path)
    programs: list[BrowserProgram] = []
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    for call in sorted(calls, key=attrgetter("func.end_lineno", "func.end_col_offset")):
        if not isinstance(call.func, ast.Attribute):
            continue
        method = call.func.attr
        if not is_browser_method(method):
            continue
        if (
            method == "evaluate"
            and not call.args
            and not call.keywords
            and ast.unparse(call.func.value) == "requirement.marker"
        ):
            continue
        ordinal = len(programs) + 1
        line = call.func.end_lineno
        end = call.func.end_col_offset
        if line is None or end is None:
            raise ValueError(f"{path}: missing method position")
        column = end - len(method.encode())
        where = f"{path}:{line}:{column}:{method}:{ordinal}"
        literal = _literal(path, source, _argument(call, method, where))
        callbacks = []
        lines = literal.source.encode().split(b"\n")
        for site in javascript_sites(where + ".js", literal.source):
            offset = sum(len(line) + 1 for line in lines[: site.line - 1]) + site.column
            callbacks.append(Callback(site, *literal.positions[offset]))
        programs.append(BrowserProgram(path, ordinal, method, line, column, literal, tuple(callbacks)))
    return programs
