"""Inspect generated Python fixture text without evaluating host expressions."""

import ast
from hashlib import sha256
import re
from textwrap import dedent
from typing import NamedTuple

from Scripts.python_contracts import Contract, contracts
from Scripts.python_declarations import Declaration
from Scripts.shell_inventory import shell_sites


class FragmentKey(NamedTuple):
    """Bind a review to the exact host expression, path and UTF-8 start position."""

    path: str
    line: int
    column: int
    digest: str


class Hole(NamedTuple):
    """Record an interpolation as syntax, including its conversion and formatting."""

    expression: str


class Fragment(NamedTuple):
    """Retain adjacent literal content and substitution boundaries in source order."""

    key: FragmentKey
    parts: tuple[str | Hole, ...]


def fragment_at(path: str, host: str, line: int, column: int) -> Fragment:
    """Select a complete string expression by one-based line and zero-based byte column.

    Never select a constant inside an f-string as a separate source. Digest the
    original expression including quote style, comments and physical newlines.
    """
    where = f"{path}:{line}:{column}"
    tree = ast.parse(host, filename=path)
    pieces = {piece for node in ast.walk(tree) if isinstance(node, ast.JoinedStr) for piece in node.values}
    matches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, (ast.Constant, ast.JoinedStr))
        and node not in pieces
        and (node.lineno, node.col_offset) == (line, column)
    ]
    if len(matches) != 1:
        raise ValueError(f"{where}: expected one string expression")
    node = matches[0]
    raw = ast.get_source_segment(host, node)
    if not raw:
        raise ValueError(f"{where}: missing expression bytes")
    key = FragmentKey(path, line, column, sha256(raw.encode()).hexdigest())
    parts: list[str | Hole] = []
    for item in node.values if isinstance(node, ast.JoinedStr) else [node]:
        if isinstance(item, ast.Constant) and isinstance(item.value, str):
            parts.append(item.value)
        elif isinstance(item, ast.FormattedValue) and item.format_spec is None:
            parts.append(Hole(ast.unparse(item)))
        else:
            raise ValueError(f"{where}: unsupported fragment or format specification")
    return Fragment(key, tuple(parts))


class Review(NamedTuple):
    """Pin a host expression and the ordered substitutions reviewed as data inputs."""

    key: FragmentKey
    inputs: tuple[Hole, ...] = ()
    mode: str = "python"


_DATA_ARGUMENTS = {
    "Path": (0,),
    "pathlib.Path": (0,),
    "open": (0,),
    "sys.path.insert": (1,),
    "sys.exit": (0,),
    "schedule_detached_restart": (0, 1),
    "supervise": (0, 1),
    "oom_supervisor.supervise": (0, 1),
    "q.queue_paths": (0, 1),
    "q.worker_next_due": (0, 1),
}


def _check_operands(text: str, names: list[str], where: str) -> None:
    """Verify each placeholder at its own byte position in a supported data role."""
    tree = ast.parse(text, filename=where)
    positions = {}
    for node in ast.walk(tree):
        values: list[ast.expr] = []
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if name.rsplit(".", 1)[-1] in {"exec", "eval", "compile"}:
                raise ValueError(f"{where}: unresolved executable operands")
            values = [arg for i, arg in enumerate(node.args) if i in _DATA_ARGUMENTS.get(name, ())]
            if name == "enroll":
                values.extend(key.value for key in node.keywords if key.arg == "boot")
        elif isinstance(node, ast.Raise) and isinstance(node.exc, ast.Call):
            call = node.exc
            if (
                isinstance(call.func, ast.Name)
                and call.func.id == "SystemExit"
                and len(call.args) == 1
                and not call.keywords
            ):
                values = call.args
        elif isinstance(node, (ast.Assign, ast.Return)) and node.value is not None:
            values = [node.value]
        elif isinstance(node, ast.Compare):
            values = [node.left, *node.comparators]
        elif isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "argv" and isinstance(value, ast.List):
                    values.extend(value.elts)
        for value in values:
            if isinstance(value, ast.Name) and isinstance(value.ctx, ast.Load):
                positions[value.lineno, value.col_offset] = value.id
    for name in names:
        prefix = text.partition(name)[0].encode()
        location = prefix.count(b"\n") + 1, len(prefix.rpartition(b"\n")[2])
        if positions.get(location) != name:
            raise ValueError(f"{where}: expected standalone data operands")


def _program(fragment: Fragment, review: Review, where: str) -> str:
    """Model reviewed data operands with inert names, checking their parsed roles."""
    holes = tuple(part for part in fragment.parts if isinstance(part, Hole))
    if fragment.key != review.key or holes != review.inputs:
        raise ValueError(f"{where}: stale or incomplete fragment mapping")
    names = [f"__fixture_operand_{i}" for i in range(len(holes))]
    if names and any(isinstance(part, str) and "__fixture_operand_" in part for part in fragment.parts):
        raise ValueError(f"{where}: reserved data operands")
    operands = iter(names)
    text = "".join(next(operands) if isinstance(part, Hole) else part for part in fragment.parts)
    if review.mode == "dedent":
        text = dedent(text)
    elif review.mode in {"shell", "shell-forward"} and not holes:
        alias = "$TEST_PYTHON"
        if review.mode == "shell-forward":
            # The boot sandbox binds REAL_PYTHON to sys.executable. Its last
            # command forwards caller argv verbatim and has no inline source.
            forward = '\nexec "$REAL_PYTHON" "$@"\n'
            if not text.endswith(forward):
                raise ValueError(f"{where}: unexpected forwarding command")
            text = text.removesuffix(forward) + "\n"
            alias = "$REAL_PYTHON"
        sites = shell_sites(where, text, aliases={alias: "python"})
        if len(sites) != 1 or sites[0].kind != "python" or not sites[0].source:
            raise ValueError(f"{where}: expected one embedded Python program")
        text = sites[0].source
    elif review.mode == "replacement" and not holes:
        # The main entry point fixture ends partway through a boilerplate string.
        if not text.endswith('    """\n    This is the standard boilerplate'):
            raise ValueError(f"{where}: expected an incomplete boilerplate string")
        text += '"' * 3
    elif review.mode != "python":
        raise ValueError(f"{where}: unsupported fragment mode")
    if not text.strip():
        raise ValueError(f"{where}: empty fragment")
    if names:
        _check_operands(text, names, where)
    return text


def _program_contracts(where: str, program: str, revision: str) -> list[Contract]:
    """Include literal Python children in generated interpreter argument vectors."""
    for line in program.replace("\r\n", "\n").replace("\r", "\n").split("\n", 2)[:2]:
        cookie = re.match(r"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)", line)
        if cookie and cookie[1].lower() not in {"utf-8", "utf8", "utf_8"}:
            raise ValueError(f"{where}: unsupported source encoding")
    sites = list(contracts(where, program.encode(), revision))
    for node in ast.walk(ast.parse(program, where)):
        if not isinstance(node, (ast.List, ast.Tuple)) or not node.elts:
            continue
        interpreter, *args = node.elts
        if ast.unparse(interpreter) != "sys.executable":
            if isinstance(interpreter, ast.Constant) and isinstance(interpreter.value, str):
                executable = interpreter.value.replace("\\", "/").rsplit("/", 1)[-1]
                if not re.fullmatch(r"(?:pythonw?|py)(?:[23](?:\.\d+)?)?(?:\.exe)?", executable, re.I):
                    continue
            elif any(
                isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("-c")
                for arg in args
            ):
                raise ValueError(f"{where}:{node.lineno}: unresolved nested interpreter")
            else:
                continue
        if len(args) == 1 and isinstance(args[0], ast.Starred) and ast.unparse(args[0].value) == "sys.argv":
            continue  # Restart the same script with its original arguments.
        for index, arg in enumerate(args):
            if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
                raise ValueError(f"{where}:{arg.lineno}: unresolved nested interpreter option")
            if not arg.value.startswith("-") or arg.value in {"--", "-m", "-"}:
                break
            if arg.value in {"-B", "-I", "-s", "-S", "-u", "-O", "-OO", "-E"}:
                continue
            if not arg.value.startswith("-c"):
                raise ValueError(f"{where}:{arg.lineno}: unsupported nested option")
            child = arg if arg.value != "-c" else args[index + 1] if index + 1 < len(args) else None
            if not isinstance(child, ast.Constant) or not isinstance(child.value, str):
                raise ValueError(f"{where}:{arg.lineno}: unresolved nested command")
            text = child.value[2:] if child is arg else child.value
            if not text.strip() or "\x00" in text:
                raise ValueError(f"{where}:{arg.lineno}: invalid nested command")
            sites.extend(_program_contracts(f"{where}:{child.lineno}:{child.col_offset}", text, revision))
            break
    return sites


def reviewed_declarations(path: str, host: str, revision: str, review: Review) -> list[Declaration]:
    """Return declaration identities for consumers that need no signature or prose."""
    return [item.site for item in reviewed_contracts(path, host, revision, review)]


def reviewed_contracts(path: str, host: str, revision: str, review: Review) -> list[Contract]:
    """Check the host bytes again before returning declarations local to the parsed template.

    The path carries the host location. Lines and columns inside the generated
    program refer to the inert template, never to an assumed runtime expansion.
    """
    key = review.key
    where = f"{path}:{key.line}:{key.column}"
    fragment = fragment_at(path, host, key.line, key.column)
    program = _program(fragment, review, where)
    return _program_contracts(where, program, revision)
