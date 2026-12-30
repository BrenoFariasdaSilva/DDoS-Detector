"""Extract embedded workflow programs from YAML syntax without executing actions."""

from typing import NamedTuple

from tree_sitter import Language, Parser
import tree_sitter_bash
import yaml
from yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode


class SourceSpan(NamedTuple):
    """Associate a half-open program byte range with its physical source origin."""

    start: int
    end: int
    line: int
    column: int


class WorkflowProgram(NamedTuple):
    """Identify a run block by workflow path, job key and one-based step number."""

    path: str
    job: str
    step: int
    shell: str
    source: str
    spans: tuple[SourceSpan, ...]
    expressions: tuple[tuple[int, int], ...]

    def analysis_source(self) -> str:
        """Mask known context tokens with inert bytes of the same length for static readers."""
        data = bytearray(self.source.encode())
        for start, end in self.expressions:
            data[start:end] = b"X/" + b"X" * (end - start - 2)
        return data.decode()

    def position(self, offset: int) -> tuple[int, int]:
        """Map a decoded UTF-8 byte offset to a one-based line and zero-based byte column."""
        for span in self.spans:
            if span.start <= offset < span.end:
                return span.line, span.column + offset - span.start
        raise ValueError(f"{self.path}:{self.job}:{self.step}: unmapped byte offset {offset}")


def _expressions(text: str, where: str, shell: str) -> tuple[tuple[int, int], ...]:
    """Bound repository expressions without evaluating contexts or reading secrets."""
    data = text.encode()
    cursor = 0
    ranges = []
    while (start := data.find(b"${{", cursor)) >= 0:
        end = data.find(b"}}", start + 3)
        # Only the repository path fragment in shell commands has a reviewed shape.
        if (
            end < 0
            or data[start + 3 : end].strip(b" \t") != b"github.repository"
            or shell == "python"
            or not data[:start].endswith(b"/")
        ):
            raise ValueError(f"{where}: unresolved workflow expression")
        cursor = end + 2
        ranges.append((start, cursor))
    return tuple(ranges)


def _check_bindings(program: WorkflowProgram) -> None:
    """Allow repository substitutions only in reviewed data arguments, never in executable names."""
    if not program.expressions:
        return
    root = Parser(Language(tree_sitter_bash.language())).parse(program.analysis_source().encode()).root_node
    where = f"{program.path}:{program.job}:{program.step}"
    if root.has_error:
        raise ValueError(f"{where}: ambiguous shell expression")
    for start, end in program.expressions:
        node = root.descendant_for_byte_range(start, end)
        while node and node.type != "command":
            node = node.parent
        if not node:
            raise ValueError(f"{where}: unresolved expression outside a command")
        name = node.child_by_field_name("name")
        arguments = node.children_by_field_name("argument")
        if name and name.text == b"git" and [arg.text for arg in arguments[:3]] == [b"remote", b"add", b"origin"]:
            arguments = arguments[3:4]
        elif not name or name.text not in {b"echo", b"printf"}:
            raise ValueError(f"{where}: unresolved expression in command")
        if not any(arg.start_byte <= start and end <= arg.end_byte for arg in arguments):
            raise ValueError(f"{where}: unresolved expression outside a path argument")


def _spans(source: str, run: ScalarNode, where: str) -> tuple[SourceSpan, ...]:
    """Map unchanged physical fragments and reject unsupported YAML transformations.

    Folded separators and blank lines have no program token. Quoted escapes that
    rewrite source bytes require an explicit decoder before they can be mapped.
    """
    mark = run.start_mark
    raw = source[mark.index : run.end_mark.index]
    decoded = run.value.encode()
    if run.style not in {"|", ">"}:
        quote = int(run.style in {"'", '"'})
        if raw[quote : len(raw) - quote] != run.value or "\n" in raw:
            raise ValueError(f"{where}: unsupported scalar escape or folding")
        prefix = source[source.rfind("\n", 0, mark.index) + 1 : mark.index]
        return (SourceSpan(0, len(decoded), mark.line + 1, len(prefix.encode()) + quote),)
    spans = []
    offset = 0
    for line, text in enumerate(raw.split("\n")[1:], mark.line + 2):
        physical = text.removesuffix("\r").encode()
        fragment = physical.lstrip(b" ")
        if not fragment:
            continue
        start = decoded.find(fragment, offset)
        if start < 0 or decoded[offset:start].strip():
            raise ValueError(f"{where}: unmapped block line {line}")
        offset = start + len(fragment)
        spans.append(SourceSpan(start, offset, line, len(physical) - len(fragment)))
    if not spans or decoded[offset:].strip():
        raise ValueError(f"{where}: incomplete block mapping")
    return tuple(spans)


def _mapping(node: Node | None, where: str) -> dict[str, Node]:
    """Read a mapping without collapsing duplicate keys or accepting YAML merges."""
    if not isinstance(node, MappingNode):
        raise ValueError(f"{where}: expected mapping")
    result: dict[str, Node] = {}
    for key, value in node.value:
        if not isinstance(key, ScalarNode) or key.value in result or key.value in {"", "<<"}:
            raise ValueError(f"{where}: invalid or duplicate key")
        result[key.value] = value
    return result


def _defaults(fields: dict[str, Node], where: str) -> Node | None:
    """Return the local run shell override, leaving inheritance to the caller."""
    if "defaults" not in fields:
        return None
    defaults = _mapping(fields["defaults"], where)
    return _mapping(defaults.get("run"), where).get("shell")


def _shell(choice: Node | None, job: dict[str, Node], where: str) -> str:
    """Select supported explicit shells or the default for a known Linux runner."""
    if choice is not None:
        if isinstance(choice, ScalarNode) and choice.value in {"bash", "sh", "python"}:
            return choice.value
        raise ValueError(f"{where}: unsupported shell")
    runner = job.get("runs-on")
    if isinstance(runner, ScalarNode) and runner.value.startswith("ubuntu-") and "$" not in runner.value:
        return "sh" if "container" in job else "bash"
    raise ValueError(f"{where}: unresolved runner shell")


def workflow_programs(path: str, source: str) -> list[WorkflowProgram]:
    """Read workflow run blocks in document order, excluding external action steps."""
    try:
        document = yaml.compose(source, Loader=yaml.BaseLoader)
        root = _mapping(document, path)
        if not isinstance(document, MappingNode) or "jobs" not in root:
            raise ValueError(f"{path}: missing jobs")
        jobs_node = root["jobs"]
        key = next(key for key, _ in document.value if key.value == "jobs")
        if jobs_node.start_mark.index < key.end_mark.index:
            raise ValueError(f"{path}: unsupported jobs alias")
        for token in yaml.scan(source, Loader=yaml.BaseLoader):
            if isinstance(token, yaml.tokens.AliasToken):
                if jobs_node.start_mark.index <= token.start_mark.index < jobs_node.end_mark.index:
                    raise ValueError(f"{path}: unsupported job alias")
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: malformed workflow") from error
    jobs = _mapping(root.get("jobs"), path)
    if not jobs:
        raise ValueError(f"{path}: empty jobs")
    default = _defaults(root, path)
    programs = []
    for name, node in jobs.items():
        where = f"{path}:{name}"
        job = _mapping(node, where)
        if "uses" in job and "steps" not in job:
            continue
        if "runs-on" not in job:
            raise ValueError(f"{where}: missing runner")
        steps = job.get("steps")
        if not isinstance(steps, SequenceNode) or not steps.value or "uses" in job:
            raise ValueError(f"{where}: invalid steps")
        inherited = _defaults(job, where) or default
        for index, step in enumerate(steps.value, 1):
            location = f"{where}:{index}"
            fields = _mapping(step, location)
            run = fields.get("run")
            if run is None and "uses" in fields:
                continue
            if not isinstance(run, ScalarNode) or not run.value.strip() or "uses" in fields:
                raise ValueError(f"{location}: invalid run block")
            shell = _shell(fields.get("shell", inherited), job, location)
            spans = _spans(source, run, location)
            expressions = _expressions(run.value, location, shell)
            program = WorkflowProgram(path, name, index, shell, run.value, spans, expressions)
            _check_bindings(program)
            programs.append(program)
    return programs
