"""Inspect callable contracts statically, keeping mechanical evidence separate from semantic review."""

import ast
from collections import Counter
from collections.abc import Iterable, Iterator
from enum import Enum, auto
import re
from typing import NamedTuple

from Scripts.python_declarations import Declaration, declaration_nodes


class Signature(NamedTuple):
    """Store explicit parameter names in signature order and any implicitly supplied receiver."""

    names: tuple[str, ...]
    receiver: str | None


class Contract(NamedTuple):
    """Retain raw presence on the site and cleaned first-statement prose for structural checks."""

    site: Declaration
    text: str | None
    signature: Signature | None


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef, method: bool) -> Signature:
    """Include collectors and keyword-only arguments without evaluating defaults or decorators."""
    arguments = node.args
    positional = [*arguments.posonlyargs, *arguments.args]
    parameters = positional.copy()
    if arguments.vararg:
        parameters.append(arguments.vararg)
    parameters.extend(arguments.kwonlyargs)
    if arguments.kwarg:
        parameters.append(arguments.kwarg)
    static = any(ast.unparse(item) in {"staticmethod", "builtins.staticmethod"} for item in node.decorator_list)
    receiver = positional[0].arg if method and positional and not static else None
    return Signature(tuple(arg.arg for arg in parameters), receiver)


def contracts(path: str, source: bytes, revision: str) -> Iterator[Contract]:
    """Read lexical contracts, using an explicit initializer for a class parameter list.

    Inherited, generated or overloaded initializers lack a single local signature.
    Leave those class signatures unresolved for review. Lambdas have no direct text.
    """
    for site, node, method in declaration_nodes(path, source, revision):
        signature = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            signature = _signature(node, method)
        elif isinstance(node, ast.ClassDef):
            constructors = [item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == "__init__"]
            if len(constructors) == 1:
                signature = _signature(constructors[0], True)
        text = None if isinstance(node, ast.Lambda) else ast.get_docstring(node)
        yield Contract(site, text, signature)


class Field(Enum):
    """Keep section boundaries and explicit absence distinct from user-provided names."""

    START = auto()
    NONE = auto()


def _field_names(text: str) -> Iterator[str | Field]:
    """Yield field names in reStructuredText, Google or NumPy parameter lists.

    An empty name denotes a malformed field. The repository also uses explicit
    no-argument markers. Descriptions and indented continuation lines are prose.
    """
    headings = {"Returns:", "Raises:", "Yields:", "Notes:", "Examples:", "Example:", "See Also:", "Attributes:"}
    lines = text.splitlines()
    section = None
    level = None
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        field = line.strip()
        if field in {"Args:", "Arguments:", "Parameters:", "Keyword Args:"}:
            section, level = "google", None
            yield Field.START
            continue
        if field == "Parameters" and index + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[index + 1].strip()):
            section, level = "numpy", None
            yield Field.START
            continue
        if re.match(r"^:(?:param|parameter|arg|argument)\b", field):
            section = None
            yield Field.START
            if field.casefold() in {":param: none", ":param: no parameters."}:
                yield Field.NONE
                continue
            header, separator, description = field[1:].partition(":")
            words = header.split()
            if not separator or len(words) < 2:
                yield ""
                continue
            yield words[-1].lstrip("*")
            if not _description(description, lines, index):
                yield ""
            continue
        if not section:
            continue
        if section == "numpy" and re.fullmatch(r"-{3,}", field):
            continue
        indent = len(line) - len(line.lstrip())
        if (section == "google" and not indent and (level or field in headings)) or (
            section == "numpy" and index + 1 < len(lines) and re.fullmatch(r"-{3,}", lines[index + 1].strip())
        ):
            section = None
            continue
        if level is None:
            level = indent
        if indent != level:
            continue
        head, separator, tail = field.partition(":")
        if not separator or not _description(tail, lines, index):
            yield ""
        elif section == "google":
            yield head.partition("(")[0].strip().lstrip("*")
        else:
            yield from (name.strip().lstrip("*") for name in head.split(","))


def _description(text: str, lines: list[str], index: int) -> bool:
    """Require text on the field or next indented line and reject standalone placeholders."""
    if not text.strip():
        if index + 1 == len(lines):
            return False
        current, text = lines[index : index + 2]
        if len(text) - len(text.lstrip()) <= len(current) - len(current.lstrip()):
            return False
    return text.strip().casefold().rstrip(".") not in {"", "todo", "tbd", "fixme", "placeholder"}


def parameter_problems(contract: Contract) -> Iterator[str]:
    """Check explicit lists against declared names, allowing an omitted method receiver.

    Leave concise prose without a list alone. Report unavailable signatures
    separately so inherited constructors cannot silently pass validation.
    """
    text = contract.text or ""
    typed = Counter(re.findall(r"(?m)^[ \t]*:type[ \t]+\**(\w+)[ \t]*:", text))
    for name, count in typed.items():
        if count > 1:
            yield f"repeated type field {name}"
        if contract.signature is None or name not in contract.signature.names:
            yield f"unknown typed parameter {name}"
    items = list(_field_names(text))
    if not items:
        return
    fields = Counter(item for item in items if isinstance(item, str))
    none = items.count(Field.NONE)
    if fields.pop("", 0) or (not fields and not none) or none > 1 or (none and fields):
        yield "empty or malformed parameter list"
    if contract.signature is None:
        yield "parameter list without a local signature"
        return
    for name, count in fields.items():
        if count > 1:
            yield f"repeated parameter {name}"
        if name not in contract.signature.names:
            yield f"unknown parameter {name}"
    for name in contract.signature.names:
        if name != contract.signature.receiver and name not in fields:
            yield f"undocumented parameter {name}"


class Diagnostic(NamedTuple):
    """Identify a structural finding by lexical occurrence, category and review detail."""

    site: Declaration
    code: str
    detail: str


def _normalize(text: str) -> str:
    """Compare contract wording independently of indentation, line wrapping and case."""
    return " ".join(text.casefold().split())


def diagnostics(entries: Iterable[Contract]) -> Iterator[Diagnostic]:
    """Flag missing, placeholder, repeated and structurally stale prose in lexical order.

    Supply a single revision. Identical wording is a review finding on every
    occurrence, even if later semantic review justifies the shared description.
    Anonymous sites require separate binding evidence. No finding certifies accuracy.
    """
    ordered = sorted(entries, key=lambda item: item.site)
    seen = set()
    for item in ordered:
        site = item.site
        identity = site.path, site.name, site.kind, site.ordinal
        if identity in seen or site.revision != ordered[0].site.revision:
            raise ValueError(f"{site.path}:{site.line}: duplicate site or mixed revisions for {site.name}")
        seen.add(identity)
    texts = Counter(_normalize(item.text) for item in ordered if item.text and item.text.strip())
    for item in ordered:
        site = item.site
        if site.status == "anonymous":
            continue
        if item.text is None:
            yield Diagnostic(site, "missing", "no first-statement docstring")
            continue
        normalized = _normalize(item.text)
        if not normalized:
            yield Diagnostic(site, "blank", "empty docstring")
            continue
        summary = _normalize(item.text.strip().splitlines()[0])
        name = site.name.rsplit(".", 1)[-1].strip("_").casefold()
        if (
            re.match(r"^(?:todo|tbd|fixme|placeholder|not implemented|insert docstring)\b", summary)
            or summary in {"...", "…", "?", "pass"}
            or summary.rstrip(".") in {name, name.replace("_", " "), name + "()", name + " function"}
        ):
            yield Diagnostic(site, "placeholder", "replace placeholder or restated name")
        if texts[normalized] > 1:
            yield Diagnostic(site, "duplicate", f"same wording at {texts[normalized]} sites")
        for detail in parameter_problems(item):
            yield Diagnostic(site, "parameters", detail)
