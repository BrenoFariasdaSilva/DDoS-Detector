"""Normalize documentation evidence independently of coverage policy or report formatting."""

from typing import NamedTuple

from Scripts.javascript_inventory import JavaScriptSite
from Scripts.language_inventory import LanguageInventory
from Scripts.make_inventory import MakeSite
from Scripts.make_rules import REVIEWER, reviewer_template
from Scripts.python_contracts import Contract
from Scripts.python_declarations import Declaration
from Scripts.shell_inventory import ShellSite

Site = Declaration | JavaScriptSite | MakeSite | ShellSite


class Identity(NamedTuple):
    """Distinguish physical hosts and lexical programs even when local declarations coincide."""

    path: str
    language: str
    program: str
    name: str
    kind: str
    ordinal: int


class Evidence(NamedTuple):
    """Locate a contract at a physical anchor, retaining the original reader offsets.

    For generated Python the anchor is the reviewed expression. The program
    carries any nested interpreter offsets. The site uses template coordinates.
    Only ordinary named Python definitions require direct text unconditionally.
    """

    identity: Identity
    revision: str
    line: int
    column: int
    site: Site
    direct_required: bool
    text: str | None
    findings: tuple[tuple[str, str], ...] = ()


def _record(
    report: LanguageInventory,
    path: str,
    site: Site,
    line: int,
    column: int,
    contract: Contract | None = None,
) -> Evidence:
    """Check source ownership and retain only the native evidence recognized by the reader."""
    where = f"{path}:{line}:{column}"
    if path not in report.categories or line < 1 or column < 0 or site.ordinal < 1:
        raise ValueError(f"{where}: invalid origin for {site.name}")
    if site.path != path and not site.path.startswith(path + ":"):
        raise ValueError(f"{where}: unrelated program {site.path}")
    required = False
    if isinstance(site, Declaration):
        if contract is None or contract.site != site or site.revision != report.revision:
            raise ValueError(f"{where}: inconsistent Python evidence for {site.name}")
        language, text = "Python", contract.text
        required = site.path == path and report.categories[path] == "Python" and site.status != "anonymous"
    elif isinstance(site, JavaScriptSite):
        language, text = "JavaScript", site.jsdoc
    elif isinstance(site, MakeSite) and site.kind == "binding":
        language, text = "Make", site.contract
    elif isinstance(site, ShellSite) and site.kind == "function" and site.source is None:
        language, text = "Shell", None
    else:
        raise ValueError(f"{where}: unsupported projection for {site.name}")
    identity = Identity(path, language, site.path, site.name, site.kind, site.ordinal)
    return Evidence(identity, report.revision, line, column, site, required, text)


def _reviewer_position(report: LanguageInventory, line: int, column: int) -> tuple[str, int, int]:
    """Map the pinned package template, rejecting offsets after escaped bytes."""
    path = REVIEWER.removesuffix(":MAKE")
    marker = 'MAKE = b"""'
    before, found, _ = report.reviewer_source.partition(marker)
    if not found or report.reviewer_source.count(marker) != 1:
        raise ValueError(f"{path}: unsupported template anchor")
    row = before.count("\n") + line
    offset = len(marker) if line == 1 else 0
    rows = report.reviewer_source.split("\n")
    template = reviewer_template(report.reviewer_source).split("\n")
    if line < 1 or line > len(template) or row > len(rows) or column < 0:
        raise ValueError(f"{path}:{row}: invalid template coordinates")
    raw = rows[row - 1].encode()[offset:]
    decoded = template[line - 1].encode()
    if raw[: column + 1] != decoded[: column + 1] or column >= len(decoded):
        raise ValueError(f"{path}:{row}: unsupported template position")
    return path, row, offset + column
