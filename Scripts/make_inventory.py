"""Read Make definitions as source without evaluating variables or invoking Make."""

from collections import Counter
import re
from typing import NamedTuple

from Scripts.shell_inventory import ShellSite, shell_sites


class MakeSite(NamedTuple):
    """Identify one textual binding or program, retaining unexpanded source and evidence."""

    path: str
    name: str
    kind: str
    ordinal: int
    line: int
    column: int
    source: str
    contract: str | None
    references: tuple[str, ...] = ()


_NAME = r"[A-Za-z_][\w.-]*"
_ASSIGN = re.compile(rf"(?:(?:export|override|private)\s+)*({_NAME})\s*(?:::?=|[+?]?=)\s*")
_DEFINE = re.compile(rf"(?:(?:export|override|private)\s+)*define\s+({_NAME})(?:\s*[:+?]?=)?")


def _expressions(text: str, where: str) -> list[tuple[int, int]]:
    """Balance nested Make references, leaving double dollars for the recipe shell."""
    spans = []
    stack: list[tuple[int, str]] = []
    index = 0
    while index < len(text):
        pair = text[index : index + 2]
        if pair == "$$":
            index += 2
            continue
        if pair in {"$(", "${"}:
            stack.append((index, ")" if pair == "$(" else "}"))
            index += 2
            continue
        if stack and (text[index], stack[-1][1]) in {("(", ")"), ("{", "}")}:
            stack.append((-1, stack[-1][1]))
        elif stack and text[index] == stack[-1][1]:
            start, _ = stack.pop()
            if start >= 0:
                spans.append((start, index + 1))
        index += 1
    if stack:
        raise ValueError(f"{where}: unclosed expansion")
    return sorted(spans)


def _blank_prefix(match: re.Match[str]) -> str:
    """Hide all Make recipe modifiers without shifting shell token positions."""
    return " " * len(match[0].encode())


def _programs(path: str, text: str, line: int, spans: list[tuple[int, int]]) -> list[ShellSite]:
    """Mask Make syntax by byte width before shell parsing and restore original literals."""
    if "<<" in text:
        raise ValueError(f"{path}:{line}: unsupported Make heredoc")
    switch = re.compile(r"""\s["']?-(?:[A-Za-z]*[cep]|-eval|-print)""")
    if not switch.search(text):
        return []
    aliases: dict[str, str] = {}
    chunks = []
    cursor = 0
    for start, end in spans:
        if start < cursor:
            continue
        token = text[start:end]
        width = len(token.encode())
        marker = "M" + str(start).zfill(width - 1)
        if len(marker) != width or marker in text or "\n" in token:
            raise ValueError(f"{path}:{line}: ambiguous interpreter expansion")
        name = token[2:-1]
        aliases[marker] = "python" if name in {"PYTHON", "PYTHON_CMD", "DASHBOARD_PYTHON"} else "$" + name
        if aliases[marker].startswith("$") and switch.search(re.split(r"[;&|]", text[end:], maxsplit=1)[0]):
            raise ValueError(f"{path}:{line}: unresolved interpreter options")
        chunks.extend([text[cursor:start], marker])
        cursor = end
    masked = "".join(chunks) + text[cursor:]
    masked = re.sub(r"(?m)^[ \t]*[@+-]+", _blank_prefix, masked)
    originals = text.encode().split(b"\n")
    results = []
    for site in shell_sites(f"{path}:{line}", masked, aliases=aliases):
        if site.source is None or "\n" in site.source:
            raise ValueError(f"{path}:{line}: unsupported embedded command")
        start = site.column + 1
        original = originals[site.line - 1][start : start + len(site.source.encode())].decode()
        results.append(site._replace(source=original, line=line + site.line - 1))
    return results


def make_sites(path: str, source: str) -> list[MakeSite]:
    """Collect definitions from all conditional branches with one-based lines and UTF-8 byte columns.

    Adjacent comments are review evidence only. Preserve command continuations
    and distinguish repeated definitions by source order.
    """
    if not source.strip():
        raise ValueError(f"{path}: empty Make source")
    lines = iter(enumerate(source.split("\n"), 1))
    counts: Counter[str] = Counter()
    sites: list[MakeSite] = []
    comments: list[str] = []
    branches: list[bool] = []
    calls: list[tuple[str, str]] = []

    def inspect(text: str, line: int, owner: str) -> None:
        """Validate static call names and record unevaluated shell probes."""
        spans = _expressions(text, f"{path}:{line}")
        for start, end in spans:
            before = text[:start]
            row = line + before.count("\n")
            column = len(before.rsplit("\n", 1)[-1].encode())
            expression = text[start + 2 : end - 1].split(None, 1)
            if not expression or expression[0] == "eval":
                raise ValueError(f"{path}:{row}: unsupported expansion")
            if expression[0] == "call":
                name = expression[-1].partition(",")[0].strip()
                calls.append((name, f"{path}:{row}"))
            if expression[0] == "shell" and len(expression) == 2:
                key = owner + ".<shell>"
                counts[key] += 1
                sites.append(MakeSite(path, key, "shell", counts[key], row, column, expression[1], None))

        programs = _programs(path, text, line, spans)
        if programs:
            for start, end in spans:
                alias = text[start + 2 : end - 1]
                if alias in {"PYTHON", "PYTHON_CMD", "DASHBOARD_PYTHON"}:
                    calls.append((alias, f"{path}:{line}"))
        for site in programs:
            code = site.source or ""
            location = f"{path}:{site.line}"
            references = tuple(code[a + 2 : b - 1] for a, b in _expressions(code, location))
            calls.extend((ref, location) for ref in references if owner == "<recipe>" or not ref.isdecimal())
            key = owner + "." + site.name
            counts[key] += 1
            sites.append(MakeSite(path, key, site.kind, counts[key], site.line, site.column, code, None, references))

    recipe = False
    for number, raw in lines:
        line = raw.strip()
        where = f"{path}:{number}"
        if line.startswith("#"):
            comments.append(line[1:].strip())
            continue
        contract = "\n".join(comments).strip() or None
        comments.clear()
        if not line:
            continue
        while raw.endswith("\\"):
            _, continuation = next(lines, (0, None))
            if continuation is None:
                raise ValueError(f"{where}: incomplete continuation")
            raw += "\n" + continuation
        directive = line.partition("#")[0].strip()
        keyword = directive.split()[0]
        if not raw.startswith("\t"):
            if keyword in {"ifdef", "ifndef", "ifeq", "ifneq"}:
                if len(directive.split()) == 1:
                    raise ValueError(f"{where}: missing condition")
                inspect(directive, number, "<condition>")
                branches.append(False)
                continue
            if keyword in {"else", "endif"}:
                if not branches or (keyword == "else" and branches[-1]):
                    raise ValueError(f"{where}: unmatched {keyword}")
                if keyword == "endif":
                    branches.pop()
                else:
                    inspect(directive, number, "<condition>")
                    branches[-1] = directive == "else"
                continue
        if recipe and raw.startswith("\t"):
            inspect(raw, number, "<recipe>")
            continue
        raw = re.split(r"(?<!\\)#", raw, maxsplit=1)[0]
        target = re.match(r"([^:=]+):\s+", raw)
        offset = target.end() if target else len(raw) - len(raw.lstrip())
        define = _DEFINE.fullmatch(directive)
        if match := define:
            body = []
            for _, text in lines:
                if not text.startswith("\t") and text.partition("#")[0].strip() == "endef":
                    break
                if _DEFINE.fullmatch(text.strip()):
                    raise ValueError(f"{where}: nested define")
                body.append(text)
            else:
                raise ValueError(f"{where}: missing endef")
            value = "\n".join(body)
        elif match := _ASSIGN.match(raw, offset):
            value = raw[match.end() :]
        elif keyword in {"define", "endef", "include", "-include", "sinclude"}:
            raise ValueError(f"{where}: unsupported {keyword}")
        else:
            if re.match(r"^\s*[^: ]+\s*!?[:?+]?=", raw):
                raise ValueError(f"{where}: unsupported assignment")
            if ":" in raw:
                recipe = True
                if ";" in raw:
                    raw = " " * (raw.index(";") + 1) + raw.partition(";")[2]
            elif not raw.startswith(("$(", "${", "export ", "unexport ")):
                raise ValueError(f"{where}: unsupported statement")
            inspect(raw, number, "<recipe>")
            continue
        recipe = False
        name = (target[1].strip() + "." if target else "") + match[1]
        counts[name] += 1
        column = len(raw[: match.start(1)].encode())
        sites.append(MakeSite(path, name, "binding", counts[name], number, column, value, contract))
        prefix = " " * len(raw[: match.end()].encode())
        inspect(value if define else prefix + value, number + int(bool(define)), name)
    for called, location in calls:
        if not re.fullmatch(_NAME, called) or called not in counts:
            raise ValueError(f"{location}: unresolved call {called}")
    if branches:
        raise ValueError(f"{path}: missing endif")
    return sorted(sites, key=lambda site: (site.line, site.column))
