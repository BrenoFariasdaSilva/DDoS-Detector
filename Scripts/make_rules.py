"""Inventory public commands without executing Make or consulting its help registry.

Read both sides of platform conditions. Extend the supported grammar and its
fixtures before introducing new rule generators, special targets or exclusions.
"""

from collections.abc import Iterator, Mapping
import re

from Scripts.make_inventory import _ASSIGN, _DEFINE


def _statements(source: str, path: str) -> Iterator[tuple[str, str]]:
    """Join continuations and skip recipe bodies and multiline definitions."""
    lines = iter(enumerate(source.splitlines(), 1))
    for number, raw in lines:
        where = f"{path}:{number}"
        while raw.endswith("\\"):
            continuation = next(lines, None)
            if continuation is None:
                raise ValueError(f"{where}: incomplete continuation")
            raw = raw[:-1] + " " + continuation[1].lstrip()
        if raw.startswith("\t"):
            continue
        line = raw.partition("#")[0].strip()
        if not line:
            continue
        if _DEFINE.fullmatch(line):
            for _, body in lines:
                if body.partition("#")[0].strip() == "endef":
                    break
                if _DEFINE.fullmatch(body.strip()):
                    raise ValueError(f"{where}: nested definition")
            else:
                raise ValueError(f"{where}: unterminated definition")
            continue
        if re.search(r"\$[({]\s*eval\b", line):
            raise ValueError(f"{where}: unsupported rule generation")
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


def public_rules(source: str, path: str) -> set[str]:
    """Return explicit commands, aliases and statically generated commands for one source."""
    bindings: dict[str, str] = {}
    commands: set[str] = set()
    selector = ""
    for where, line in _statements(source, path):
        if match := _ASSIGN.match(line):
            name = match[1]
            if name == "HELP_REQUEST" and match[0].rstrip().endswith(":="):
                selector = line[match.end() :]
            if name in bindings or match[0].rstrip().endswith(("+=", "?=")):
                bindings[name] = ""
            else:
                bindings[name] = line[match.end() :]
            continue
        if line.split()[0] in {"ifeq", "ifneq", "ifdef", "ifndef", "else", "endif", "export", "unexport"}:
            continue
        if line.startswith(("$(info ", "$(error ")) and line.endswith(")"):
            continue
        if path == "Makefile" and line in {"Makefile: ;", "$(VENV_TARGET):"}:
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
