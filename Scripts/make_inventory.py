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
        if match := _DEFINE.fullmatch(directive):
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
            continue
        name = match[1]
        counts[name] += 1
        column = len(raw[: raw.index(name)].encode())
        sites.append(MakeSite(path, name, "binding", counts[name], number, column, value, contract))
    if branches:
        raise ValueError(f"{path}: missing endif")
    return sites
