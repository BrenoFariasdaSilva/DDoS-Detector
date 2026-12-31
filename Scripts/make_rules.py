"""Inventory public commands without executing Make or consulting its help registry.

Read both sides of platform conditions. Extend the supported grammar and its
fixtures before introducing new rule generators, special targets or exclusions.
"""

import ast
from collections.abc import Iterator, Mapping
from pathlib import Path, PurePosixPath
import re

from Scripts.make_inventory import _ASSIGN, _DEFINE
from Scripts.source_inventory import tracked_paths

_EVAL = re.compile(r"\$[({]\s*(?:call\s+)?eval\b")


def _statements(source: str, path: str) -> Iterator[tuple[str, str]]:
    """Join continuations and skip recipe bodies and multiline definitions."""
    lines = iter(enumerate(source.splitlines(), 1))
    for number, raw in lines:
        where = f"{path}:{number}"
        while (len(raw) - len(raw.rstrip("\\"))) % 2:
            continuation = next(lines, None)
            if continuation is None:
                raise ValueError(f"{where}: incomplete continuation")
            raw = raw[:-1] + " " + continuation[1].lstrip()
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        if _EVAL.search(line):
            raise ValueError(f"{where}: unsupported rule generation")
        if raw.startswith("\t"):
            # A tab can also indent a conditional assignment. Its binding is
            # unsafe to use for target expansion without knowing the branch.
            if line.split()[0] in {"include", "-include", "sinclude", "define"}:
                raise ValueError(f"{where}: ambiguous tab-indented directive")
            if assignment := _ASSIGN.match(line):
                yield where, assignment[1] + " ?="
            continue
        if definition := _DEFINE.fullmatch(line):
            yield where, definition[1] + " ?="
            for _, body in lines:
                if body.partition("#")[0].strip() == "endef":
                    break
                if _EVAL.search(body):
                    raise ValueError(f"{where}: unsupported rule generation")
                if _DEFINE.fullmatch(body.strip()):
                    raise ValueError(f"{where}: nested definition")
            else:
                raise ValueError(f"{where}: unterminated definition")
            continue
        yield where, line


def _names(targets: str, bindings: Mapping[str, str], where: str) -> set[str]:
    """Expand literal lists only, rejecting unresolved or computed target names."""
    names = set()
    for word in targets.split():
        if match := re.fullmatch(r"\$\(([\w.-]+)\)", word):
            word = bindings.get(match[1], "")
        if not re.fullmatch(r"[\w-][\w.-]*(?:\s+[\w-][\w.-]*)*", word):
            raise ValueError(f"{where}: unsupported target list {targets!r}")
        names.update(word.split())
    if not names:
        raise ValueError(f"{where}: empty rule")
    return names


def _included(
    path: str, files: Mapping[str, str], visited: set[str], stack: tuple[str, ...] = ()
) -> Iterator[tuple[str, str]]:
    """Resolve literal includes from the invocation root, preserving assignment order."""
    if path in stack:
        raise ValueError(f"{path}: cyclic include")
    visited.add(path)
    for where, line in _statements(files[path], path):
        directive, *names = line.split()
        if directive not in {"include", "sinclude", "-include"}:
            yield where, line
            continue
        if not names:
            raise ValueError(f"{where}: empty include")
        for name in names:
            name = str(PurePosixPath(stack[0] if stack else path).parent / name)
            if name not in files or not re.fullmatch(r"[\w./-]+", name):
                raise ValueError(f"{where}: unresolved include {name!r}")
            yield from _included(name, files, visited, (*stack, path))


def _commands(statements: Iterator[tuple[str, str]]) -> set[str]:
    """Return explicit commands, aliases and generated commands for one entry point."""
    bindings: dict[str, str] = {}
    commands: set[str] = set()
    selector = ""
    for where, line in statements:
        if match := _ASSIGN.match(line):
            name = match[1]
            if name == "HELP_REQUEST" and match[0].rstrip().endswith(":="):
                selector = line[match.end() :]
            if name in bindings or match[0].rstrip().endswith(("+=", "?=")):
                bindings[name] = "<unresolved>"
            else:
                bindings[name] = line[match.end() :]
            continue
        if line.split()[0] in {"ifeq", "ifneq", "ifdef", "ifndef", "else", "endif", "export", "unexport"}:
            continue
        if line.startswith(("$(info ", "$(error ")) and line.endswith(")"):
            continue
        if where.startswith("Makefile:") and line == "$(VENV_TARGET):":
            expected = {
                "VENV": "venv",
                "empty": "",
                "space": "$(empty) $(empty)",
                "VENV_TARGET": r"$(subst $(space),\$(space),$(VENV))",
            }
            if any(bindings.get(key) != value for key, value in expected.items()):
                raise ValueError(f"{where}: unverified directory exclusion")
            continue
        if where.startswith("Makefile:") and line == "Makefile: ;":
            continue
        if line in {".SUFFIXES:", ".SILENT:"} or line.startswith(".PHONY:"):
            continue
        if line == "$(sort $(MAKECMDGOALS)): ; @":
            # The dispatcher implements the explicit help goals, including help itself.
            goals = re.fullmatch(r"\$\(filter ([\w -]+),\$\(MAKECMDGOALS\)\)", selector)
            if not goals:
                raise ValueError(f"{where}: unsupported help selector")
            commands.update(_names(goals[1], {}, where))
            continue
        targets, colon, rest = line.partition(":")
        if not colon:
            raise ValueError(f"{where}: unsupported statement {line!r}")
        if _ASSIGN.match(rest.strip()):
            continue
        commands.update(_names(targets.removesuffix("&").strip(), bindings, where))
    return commands


def public_rules(source: str, path: str) -> set[str]:
    """Read a standalone Makefile without following external files."""
    return _commands(_statements(source, path))


REVIEWER = "utils/reviewer.py:MAKE"


def reviewer_template(source: str) -> str:
    """Read the reviewer template as one literal byte string without imports."""
    tree = ast.parse(source, filename=REVIEWER)
    writes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "MAKE" and isinstance(node.ctx, ast.Store)
    ]
    for node in tree.body:
        if isinstance(node, ast.Assign) and node.targets == writes and len(writes) == 1:
            if isinstance(node.value, ast.Constant) and isinstance(node.value.value, bytes):
                return node.value.value.decode()
    raise ValueError(f"{REVIEWER}: expected one literal template")


def repository_rules(files: Mapping[str, str]) -> set[tuple[str, str]]:
    """Identify public commands by entry point, including the generated reviewer package.

    Supply the tracked Makefiles, fragments, literal include inputs and reviewer
    source. Unreferenced fragments need classification before coverage can pass.
    """
    visited: set[str] = set()
    rules = {
        (entry, name)
        for entry in sorted(files)
        if PurePosixPath(entry).name.lower() in {"makefile", "gnumakefile"}
        for name in _commands(_included(entry, files, visited))
    }
    for path in sorted(files):
        if path.lower().endswith((".mk", ".mak")) and path not in visited:
            raise ValueError(f"{path}: unclassified Make fragment")
    if "Makefile" not in visited or not rules:
        raise ValueError("Missing repository Makefile or commands")
    template = reviewer_template(files["utils/reviewer.py"])
    reviewer = public_rules(template, REVIEWER)
    if not reviewer:
        raise ValueError(f"{REVIEWER}: empty Makefile")
    return rules | {(REVIEWER, name) for name in reviewer}


def make_input(name: str) -> bool:
    """Identify the tracked Make and package sources accepted by the independent rule reader."""
    path = PurePosixPath(name)
    return (
        name == "utils/reviewer.py"
        or path.name.lower() in {"makefile", "gnumakefile"}
        or name.lower().endswith((".mk", ".mak"))
    )


def tracked_rules(root: Path) -> set[tuple[str, str]]:
    """Read tracked Make inputs and the reviewer template from a complete Git checkout."""
    return repository_rules(
        {path: (root / path).read_text(encoding="utf-8") for path in tracked_paths(root) if make_input(path)}
    )


def require_pages(rules: set[tuple[str, str]], pages: Mapping[tuple[str, str], str]) -> None:
    """Require exact nonempty rendered page membership before semantic and route checks.

    Pass the full tracked_rules result and the separately rendered page map.
    No caller-supplied exclusions are accepted. Presence alone cannot certify
    option accuracy or safe dispatch.
    """
    if not rules:
        raise ValueError("Empty command inventory")
    problems = []
    for key in sorted(rules | pages.keys()):
        path, target = key
        if key not in rules:
            problems.append(f"{path}: stale page for {target}")
        elif not pages.get(key, "").strip():
            problems.append(f"{path}: missing page for {target}")
    if problems:
        raise ValueError("\n".join(problems))
