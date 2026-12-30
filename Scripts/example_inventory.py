"""Route extracted examples to static language readers with physical source locations."""

from collections.abc import Mapping
import re
from typing import NamedTuple

from Scripts.container_inventory import ContainerCommand
from Scripts.javascript_inventory import JavaScriptSite, javascript_sites
from Scripts.markdown_inventory import Fence
from Scripts.python_declarations import Declaration, declarations
from Scripts.shell_inventory import ShellSite, shell_sites
from Scripts.workflow_inventory import WorkflowProgram

Example = Fence | WorkflowProgram | ContainerCommand


class ExampleSite(NamedTuple):
    """Pair a declaration with its original block, nested program offsets and physical position."""

    example: Example
    offsets: tuple[int, ...]
    site: Declaration | JavaScriptSite | ShellSite
    line: int
    column: int


def _offset(source: str, line: int, column: int) -> int:
    """Convert a reader location to a UTF-8 byte offset without normalizing line endings."""
    return sum(len(row) + 1 for row in source.encode().split(b"\n")[: line - 1]) + column


def _container_source(example: ContainerCommand, where: str) -> str:
    """Project literal JSON words to quoted shell tokens at identical byte offsets.

    Reject escape decoding and expansion syntax before replacing array punctuation
    outside strings. This keeps JSON arguments atomic for the shared option reader.
    """
    if example.argv is None:
        return example.source
    if re.search(r"[\\$`]", example.source):
        raise ValueError(f"{where}: unsupported exec argument mapping")

    def mask(match: re.Match[str]) -> str:
        """Leave quoted words intact and replace each separator with one space."""
        return match[0] if match[0].startswith('"') else " "

    return re.sub(r'"[^"]*"|[\[\],]', mask, example.source)


def example_sites(
    example: Example,
    revision: str,
    *,
    aliases: Mapping[str, str] | None = None,
) -> list[ExampleSite]:
    """Inspect one example, rejecting unresolved programs rather than returning partial sites.

    Only pass aliases verified for the enclosing document. Offsets identify the start
    of each nested program within the outer block, in order from outermost to innermost.
    """
    found: list[ExampleSite] = []
    if isinstance(example, WorkflowProgram):
        where = f"{example.path}:{example.job}:{example.step}"
    elif isinstance(example, Fence):
        where = f"{example.path}:fence:{example.ordinal}"
    else:
        where = f"{example.path}:{example.stage}:{example.instruction}:{example.ordinal}"

    def read(language: str, source: str, offsets: tuple[int, ...]) -> None:
        """Dispatch a complete program and project each reader position to the outer source."""
        base = offsets[-1]
        path = f"{where}@{base}"
        if not source.strip():
            raise ValueError(f"{path}: empty program")
        records: list[Declaration | JavaScriptSite | ShellSite] = []
        if language in {"python", "python3", "py"}:
            records.extend(declarations(path, source.encode(), revision))
        elif language in {"javascript", "js"}:
            records.extend(javascript_sites(path + ".js", source))
        elif language in {"sh", "bash", "shell"}:
            records.extend(shell_sites(path, source, aliases=aliases))
        else:
            raise ValueError(f"{path}: unsupported language {language!r}")
        for site in records:
            local = _offset(source, site.line, site.column)
            offset = base + local
            if isinstance(site, ShellSite) and site.source is not None:
                if not source.encode().startswith(site.source.encode(), local):
                    offset += 1  # Inline literals start at the opening quote.
                if isinstance(example, WorkflowProgram) and any(
                    offset < end and start < offset + len(site.source.encode()) for start, end in example.expressions
                ):
                    raise ValueError(f"{path}: unresolved embedded expression")
                read(site.kind, site.source, (*offsets, offset))
            else:
                if isinstance(example, WorkflowProgram) and site.kind == "Module":
                    # AST modules have no token. YAML spans exclude leading blank lines.
                    offset += len(source.encode()) - len(source.lstrip().encode())
                found.append(ExampleSite(example, offsets, site, *example.position(offset)))

    if isinstance(example, WorkflowProgram):
        read(example.shell, example.analysis_source(), (0,))
    elif isinstance(example, ContainerCommand):
        read("shell", _container_source(example, where), (0,))
    elif example.language not in {"text", "yaml", "yml", "bibtex", "json", "dotenv"}:
        read(example.language, example.source, (0,))
    return found
