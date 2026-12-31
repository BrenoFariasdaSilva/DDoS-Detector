"""Normalize documentation evidence independently of coverage policy or report formatting."""

from collections import defaultdict
from collections.abc import Iterator
import re
from typing import NamedTuple

from Scripts.javascript_inventory import JavaScriptSite
from Scripts.language_inventory import LanguageInventory
from Scripts.make_inventory import MakeSite
from Scripts.make_rules import REVIEWER, reviewer_template
from Scripts.python_contracts import Contract, diagnostics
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
    source_digest: str | None = None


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
    digest = report.source_digests.get(path) if report.source_digests is not None else None
    return Evidence(identity, report.revision, line, column, site, required, text, source_digest=digest)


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


def _records(report: LanguageInventory) -> Iterator[Evidence]:
    """Project each supported occurrence once without expanding generated output copies."""
    report.embedded.require_complete()
    for direct, item in zip(report.python, report.contracts, strict=True):
        if report.categories.get(direct.path) not in {"Python", "Python stub"}:
            raise ValueError(f"{direct.path}: unsupported Python source")
        yield _record(report, direct.path, direct, direct.line, direct.column, item)
    for js in report.javascript:
        yield _record(report, js.path, js, js.line, js.column)
    for binding in report.bindings:
        path, line, column = binding.path, binding.line, binding.column
        if path == REVIEWER:
            path, line, column = _reviewer_position(report, line, column)
        yield _record(report, path, binding, line, column)
    for example in report.examples:
        path, line, column = example.example.path, example.line, example.column
        if path == REVIEWER:
            path, line, column = _reviewer_position(report, line, column)
        yield _record(report, path, example.site, line, column, example.contract)
    for program in report.embedded.browsers:
        for callback in program.callbacks:
            yield _record(report, program.path, callback.site, callback.line, callback.column)
    for site, item in zip(report.embedded.python, report.embedded.contracts, strict=True):
        match = re.fullmatch(r"(.+?\.pyi?):(\d+):(\d+)(?::\d+:\d+)*", site.path)
        if match is None:
            raise ValueError(f"{site.path}: unsupported embedded origin")
        yield _record(report, match[1], site, int(match[2]), int(match[3]), item)


def contract_evidence(report: LanguageInventory) -> tuple[Evidence, ...]:
    """Return deterministic evidence and structural findings before mapping or semantic review.

    Missing text is still a raw finding on sites eligible for separate mappings.
    Only a later policy decision can accept a verified alternative contract.
    """
    rows: dict[Identity, Evidence] = {}
    for record in _records(report):
        if record.identity in rows:
            raise ValueError(f"duplicate documentation identity {record.identity}")
        rows[record.identity] = record
    if not rows:
        raise ValueError(f"{report.revision}: empty documentation inventory")
    python = [*report.contracts, *report.embedded.contracts]
    python.extend(entry.contract for entry in report.examples if entry.contract is not None)
    issues: dict[Declaration, list[tuple[str, str]]] = defaultdict(list)
    for finding in diagnostics(python):
        issues[finding.site].append((finding.code, finding.detail))
    for key, row in rows.items():
        if isinstance(row.site, Declaration):
            rows[key] = row._replace(findings=tuple(issues.get(row.site, ())))
    return tuple(rows[key] for key in sorted(rows))
