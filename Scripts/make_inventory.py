"""Read Make definitions as source without evaluating variables or invoking Make."""

from collections import Counter
import re
from typing import NamedTuple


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
        if stack and text[index] == stack[-1][1]:
            start, _ = stack.pop()
            spans.append((start, index + 1))
        index += 1
    if stack:
        raise ValueError(f"{where}: unclosed expansion")
    return sorted(spans)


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
        for start, end in _expressions(text, f"{path}:{line}"):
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
                branches.append(False)
                continue
            if keyword in {"else", "endif"}:
                if not branches or (keyword == "else" and branches[-1]):
                    raise ValueError(f"{where}: unmatched {keyword}")
                if keyword == "endif":
                    branches.pop()
                else:
                    branches[-1] = directive == "else"
                continue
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
        elif match := _ASSIGN.match(raw.lstrip()):
            value = raw.lstrip()[match.end() :]
        elif keyword in {"define", "endef", "include", "-include", "sinclude"}:
            raise ValueError(f"{where}: unsupported {keyword}")
        else:
            inspect(raw, number, "<recipe>")
            continue
        name = match[1]
        counts[name] += 1
        column = len(raw[: raw.index(name)].encode())
        sites.append(MakeSite(path, name, "binding", counts[name], number, column, value, contract))
        inspect(value if define else raw, number + int(bool(define)), name)
    for called, location in calls:
        if not re.fullmatch(_NAME, called) or called not in counts:
            raise ValueError(f"{location}: unresolved call {called}")
    if branches:
        raise ValueError(f"{path}: missing endif")
    return sorted(sites, key=lambda site: (site.line, site.column))
