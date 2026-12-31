"""Reconcile reviewed script inputs across Python host modules."""

import ast
from collections.abc import Mapping
from hashlib import sha256
import re
from typing import NamedTuple

from Scripts.browser_inventory import BrowserProgram, browser_programs
from Scripts.fragment_inventory import FragmentKey, Hole, Review, fragment_at, reviewed_declarations
from Scripts.python_declarations import Declaration


class Location(NamedTuple):
    """Identify a mapped expression or method by its physical host byte position."""

    path: str
    line: int
    column: int


class Inventory(NamedTuple):
    """Separate checked declarations from unresolved host positions requiring review."""

    python: tuple[Declaration, ...]
    browsers: tuple[BrowserProgram, ...]
    unresolved: tuple[Location, ...]

    def require_complete(self) -> None:
        """Block coverage claims while any potential source lacks a disposition."""
        if self.unresolved:
            raise ValueError(f"unresolved embedded inputs: {self.unresolved}")


def _catalogue(text: str) -> dict[Location, tuple[str, str]]:
    """Read path, line, byte column, reader mode and exact SHA-256 from tab-separated rows."""
    entries: dict[Location, tuple[str, str]] = {}
    for number, row in enumerate(text.splitlines(), 1):
        if not row or row.startswith("#"):
            continue
        try:
            path, line, column, mode, digest = row.split("\t")
            location = Location(path, int(line), int(column))
        except ValueError as error:
            raise ValueError(f"invalid mapping row {number}") from error
        if location in entries:
            raise ValueError(f"duplicate mapping for {location}")
        entries[location] = mode, digest
    return entries


def _candidates(path: str, host: str, mapped: set[Location]) -> set[Location]:
    """Flag unreviewed declaration syntax and direct generation or execution inputs.

    Keep unresolved names visible rather than attempting runtime data flow. These
    conservative candidates may include inert parser fixtures and replacement text.
    """
    tree = ast.parse(host, filename=path)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    found: set[Location] = set()

    def record(expr: ast.expr) -> None:
        """Keep one diagnostic per physical operand even when several rules match."""
        location = Location(path, expr.lineno, expr.col_offset)
        # A larger dynamic expression may start at the same byte as a mapped literal.
        if location not in mapped or not isinstance(expr, (ast.Constant, ast.JoinedStr)):
            found.add(location)

    scripts = {
        target.id
        for statement in parents
        if isinstance(statement, (ast.Assign, ast.AnnAssign))
        and statement.value
        and ".py" in ast.unparse(statement.value)
        for target in (statement.targets if isinstance(statement, ast.Assign) else [statement.target])
        if isinstance(target, ast.Name)
    }
    for node, parent in parents.items():
        if isinstance(node, (ast.Constant, ast.JoinedStr)) and not isinstance(parent, (ast.JoinedStr, ast.Expr)):
            parts = node.values if isinstance(node, ast.JoinedStr) else [node]
            text = "".join(
                p.value if isinstance(p, ast.Constant) and isinstance(p.value, str) else "INPUT" for p in parts
            )
            if re.search(r"\b(?:lambda(?=\s|:)|(?:def|class)\s+\w+\s*[(\[:])", text):
                record(node)
        if isinstance(node, (ast.List, ast.Tuple)):
            if node.elts and isinstance(node.elts[0], ast.Constant) and node.elts[0].value == "zstd":
                continue
            for index, word in enumerate(node.elts):
                if isinstance(word, ast.Constant) and word.value == "-c":
                    record(node.elts[index + 1] if index + 1 < len(node.elts) else word)
                elif isinstance(word, ast.Constant) and isinstance(word.value, str) and word.value.startswith("-c"):
                    record(word)
                elif isinstance(word, (ast.BinOp, ast.JoinedStr)) and "-c" in ast.unparse(word):
                    record(word)
        if not isinstance(node, ast.Call):
            continue
        function = ast.unparse(node.func)
        name = function.split(".")[-1]
        if function.removeprefix("builtins.") in {"exec", "eval", "compile"}:
            if node.args:
                record(node.args[0])
            else:
                record(next((kw.value for kw in node.keywords if kw.arg == "source"), node))
        if name in {"write_text", "write_bytes"} and isinstance(node.func, ast.Attribute):
            target = ast.unparse(node.func.value)
            if (
                target in scripts
                or ".py" in target
                or re.search("script|runner|worker|controller|experiment", target, re.I)
            ):
                data = node.args[0] if node.args else next((kw.value for kw in node.keywords if kw.arg == "data"), node)
                if isinstance(data, ast.Call) and ast.unparse(data.func) == "textwrap.dedent" and data.args:
                    data = data.args[0]
                record(data)
        if name in {"run", "Popen", "check_call", "check_output", "call", "system"}:
            command = (
                node.args[0]
                if node.args
                else next((kw.value for kw in node.keywords if kw.arg in {"args", "command"}), None)
            )
            shell = any(
                kw.arg in {"shell", None} and not (isinstance(kw.value, ast.Constant) and kw.value.value is False)
                for kw in node.keywords
            )
            if command and (function == "os.system" or shell):
                if isinstance(command, (ast.List, ast.Tuple)) and command.elts:
                    command = command.elts[0]
                record(command)
        if not path.startswith(("Dashboards/", "Scripts/")) and name in {
            "evaluate",
            "evaluate_handle",
            "evaluate_all",
            "wait_for_function",
            "add_script_tag",
            "add_init_script",
            "eval_on_selector",
            "eval_on_selector_all",
        }:
            record(node)
    return found


def embedded_inventory(sources: Mapping[str, bytes], revision: str, catalogue: str) -> Inventory:
    """Check mapped program bytes against one revision without importing host modules.

    Python digests cover the entire host expression including interpolation syntax.
    Browser digests cover the decoded JavaScript input at the selected method.
    """
    entries = _catalogue(catalogue)
    python: list[Declaration] = []
    browsers: list[BrowserProgram] = []
    pending: set[Location] = set()
    for path in sorted(sources):
        host = sources[path].decode()
        pending.update(_candidates(path, host, set(entries)))
        if path.startswith(("Dashboards/", "Scripts/")):
            for program in browser_programs(path, host):
                location = Location(path, program.line, program.column)
                digest = sha256(program.literal.source.encode()).hexdigest()
                if entries.pop(location, None) != ("browser", digest):
                    raise ValueError(f"missing or stale browser mapping for {location}")
                browsers.append(program)
        for key in sorted(k for k in entries if k.path == path):
            mode, expected = entries.pop(key)
            fragment = fragment_at(path, host, key.line, key.column)
            inputs = tuple(part for part in fragment.parts if isinstance(part, Hole))
            review = Review(FragmentKey(*key, expected), inputs, mode)
            python.extend(reviewed_declarations(path, host, revision, review))
    if entries:
        raise ValueError(f"missing host for {sorted(entries)}")
    return Inventory(tuple(python), tuple(browsers), tuple(sorted(pending)))
