"""Inventory Python declarations without executing decorators, imports or module code."""

import ast
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
import subprocess
from typing import Literal, NamedTuple

from Scripts.documentation_history import local_git_environment
from Scripts.source_inventory import classify, register_path

Status = Literal["documented", "missing", "anonymous"]


class Declaration(NamedTuple):
    """Identify a lexical site independently of its position within a revision."""

    path: str
    name: str
    kind: str
    ordinal: int
    revision: str
    line: int
    column: int
    status: Status


def declarations(path: str, source: bytes, revision: str) -> Iterator[Declaration]:
    """Yield lexical identities and raw presence without retaining syntax trees in the result."""
    for site, _, _ in declaration_nodes(path, source, revision):
        yield site


Definition = ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda


def declaration_nodes(path: str, source: bytes, revision: str) -> Iterator[tuple[Declaration, Definition, bool]]:
    """Pair each lexical site with its syntax and whether it is in a class namespace.

    Locations use one-based lines and zero-based UTF-8 byte columns.

    Ordinals start at one within a qualified name and kind. Source order breaks
    ties between repeated names. Decorators and defaults use the enclosing scope.
    Syntax and encoding errors propagate with the original filename.
    """
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as error:
        if error.filename is None:  # NUL bytes can fail before the parser attaches a location.
            error.filename = path
        raise
    sites: list[tuple[int, int, str, str, Status, Definition, bool]] = []

    def visit(node: ast.AST, prefix: str, in_class: bool) -> None:
        """Collect sites under their lexical body, including anonymous bindings."""
        inner = prefix
        body_in_class = in_class
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            status: Status
            if isinstance(node, ast.Lambda):
                name, status = "<lambda>", "anonymous"
            else:
                name = "<module>" if isinstance(node, ast.Module) else node.name
                status = "documented" if (ast.get_docstring(node, clean=False) or "").strip() else "missing"
            qualified = prefix + name
            sites.append(
                (
                    getattr(node, "lineno", 1),
                    getattr(node, "col_offset", 0),
                    qualified,
                    type(node).__name__,
                    status,
                    node,
                    in_class,
                )
            )
            body_in_class = isinstance(node, ast.ClassDef)
            if not isinstance(node, ast.Module):
                inner = qualified + "."
        for field, value in ast.iter_fields(node):
            scope = inner if field == "body" else prefix
            namespace = body_in_class if field == "body" else in_class
            if isinstance(value, ast.AST):
                visit(value, scope, namespace)
            elif isinstance(value, list):
                for child in value:
                    if isinstance(child, ast.AST):
                        visit(child, scope, namespace)

    visit(tree, "", False)
    counts: Counter[tuple[str, str]] = Counter()
    for line, column, name, kind, state, definition, method in sorted(sites, key=lambda site: site[:2]):
        counts[name, kind] += 1
        yield Declaration(path, name, kind, counts[name, kind], revision, line, column, state), definition, method


def revision_sources(root: Path, revision: str, *, all_files: bool = False) -> tuple[str, dict[str, bytes]]:
    """Read Python blobs or all tracked files from one resolved commit without using working files.

    Return its full object ID and a path-to-bytes mapping. Reject non-regular
    files and unknown categories instead of silently losing coverage.
    """

    def git(*arguments: str, data: bytes | None = None) -> bytes:
        """Read local metadata and objects without fetching missing blobs. Propagate Git failures."""
        return subprocess.run(
            ["git", "--no-replace-objects", *arguments],
            cwd=root,
            env=local_git_environment(),
            input=data,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout

    commit = git("rev-parse", "--verify", "--end-of-options", revision + "^{commit}").decode("ascii").strip()
    entries = git("ls-tree", "--full-tree", "-r", "-z", commit)
    seen: dict[str, str] = {}
    selected = {}
    for record in entries.split(b"\0"):
        if not record:
            continue
        metadata, raw = record.split(b"\t", 1)
        mode, kind, oid = metadata.split()
        name = raw.decode("utf-8")
        register_path(name, mode.decode("ascii"), seen)
        if kind != b"blob":
            raise ValueError(f"Unsupported Git entry {name!r}")
        if classify(name) in {"Python", "Python stub"} or all_files:
            selected[name] = oid
    if not selected:
        raise ValueError(f"No Python sources at {commit}")
    content = git("cat-file", "--batch", data=b"\n".join(selected.values()) + b"\n")
    sources = {}
    offset = 0
    for path, expected in selected.items():
        end = content.index(b"\n", offset)
        header = content[offset:end].split()
        if len(header) != 3 or header[:2] != [expected, b"blob"]:
            raise ValueError(f"Missing Git blob for {path!r} at {commit}")
        offset = end + 1 + int(header[2])
        if content[offset : offset + 1] != b"\n":
            raise ValueError(f"Incomplete Git blob for {path!r} at {commit}")
        sources[path] = content[end + 1 : offset]
        offset += 1
    return commit, sources


def revision_declarations(root: Path, revision: str) -> list[Declaration]:
    """Return the complete Python inventory or fail without returning partial results."""
    commit, sources = revision_sources(root, revision)
    return [site for path, source in sources.items() for site in declarations(path, source, commit)]
