"""Locate Dockerfile programs without loading images or running build steps."""

from collections import Counter
from collections.abc import Iterator
import json
import re
from typing import NamedTuple

from Scripts.shell_inventory import shell_sites


class ContainerCommand(NamedTuple):
    """Identify a command by path, stage and occurrence within its instruction kind."""

    path: str
    stage: int
    instruction: str
    ordinal: int
    line: int
    column: int
    end_line: int
    options: tuple[str, ...]
    source: str
    argv: tuple[str, ...] | None
    shell: tuple[str, ...] | None
    continuations: tuple[tuple[int, int], ...]

    def position(self, offset: int) -> tuple[int, int]:
        """Map a byte of the joined command back to its Dockerfile line and byte column."""
        if not 0 <= offset < len(self.source.encode()):
            raise ValueError(f"{self.path}:{self.line}: invalid command offset")
        for start, number in reversed(self.continuations):
            if start <= offset:
                return number, offset - start
        return self.line, self.column + offset


def _argv(source: str, where: str) -> tuple[str, ...]:
    """Reject invalid JSON commands instead of interpreting broken arrays as shell."""
    try:
        words = json.loads(source)
    except json.JSONDecodeError as error:
        raise ValueError(f"{where}: malformed command array") from error
    if (
        not isinstance(words, list)
        or not words
        or not all(isinstance(word, str) and "\0" not in word for word in words)
    ):
        raise ValueError(f"{where}: expected a nonempty string array")
    if not words[0].strip():
        raise ValueError(f"{where}: empty executable")
    return tuple(words)


def _instructions(path: str, source: str) -> Iterator[tuple[str, list[tuple[int, int]]]]:
    """Join continued Dockerfile lines and retain the character offset of each fragment."""
    text = ""
    positions: list[tuple[int, int]] = []
    for number, raw in enumerate(source.split("\n"), 1):
        if "\0" in raw:
            raise ValueError(f"{path}:{number}: NUL in Dockerfile")
        line = raw.removesuffix("\r")
        if not line.strip() or line.lstrip().startswith("#"):
            if re.match(r"\s*#\s*escape\s*=", line, re.I):
                raise ValueError(f"{path}:{number}: unsupported escape directive")
            continue
        positions.append((len(text), number))
        continued = re.search(r"(?<!\\)\\[ \t]*$", line)
        if continued:
            text += line[: continued.start()]
            continue
        yield text + line, positions
        text = ""
        positions = []
    if positions:
        raise ValueError(f"{path}:{positions[0][1]}: unfinished continuation")


_FLAGS = {
    "RUN": {"--mount", "--network", "--security", "--device"},
    "HEALTHCHECK": {"--interval", "--timeout", "--start-period", "--start-interval", "--retries"},
}
_DEFAULT = ("/bin/sh", "-c")


def _options(kind: str, body: str, where: str) -> tuple[list[str], str]:
    """Separate supported build flags and the health check CMD marker from command text."""
    options: list[str] = []
    if kind in {"RUN", "HEALTHCHECK"}:
        while body.startswith("--"):
            option = re.match(r"""--[\w-]+=[^\s"'$]+(?=\s)""", body)
            if not option or option[0].partition("=")[0] not in _FLAGS[kind]:
                raise ValueError(f"{where}: unsupported instruction option")
            options.append(option[0])
            body = body[option.end() :].lstrip()
    if kind == "HEALTHCHECK":
        marker = re.match(r"CMD\s+", body, re.I)
        if not marker:
            raise ValueError(f"{where}: expected health check command")
        body = body[marker.end() :]
    if not body or "<<" in body:
        raise ValueError(f"{where}: unsupported command")
    return options, body


def _check_shell(body: str, where: str) -> None:
    """Reject runtime substitutions before checking the static shell grammar."""
    if "$" in body or "`" in body:
        raise ValueError(f"{where}: unresolved shell expansion")
    shell_sites(where, body)


def container_commands(path: str, source: str) -> list[ContainerCommand]:
    """Collect executable instructions with one-based lines and zero-based byte columns."""
    commands: list[ContainerCommand] = []
    stage = 0
    counts: Counter[str] = Counter()
    shell: tuple[str, ...] = _DEFAULT
    stages: dict[str, tuple[str, ...]] = {}
    alias = ""
    for raw, positions in _instructions(path, source):
        where = f"{path}:{positions[0][1]}"
        match = re.match(r"\s*([A-Za-z]+)\s+(.+)", raw)
        if not match or not match[2].strip():
            raise ValueError(f"{where}: malformed instruction")
        instruction = match[1].upper()
        body = match[2].rstrip()
        if instruction == "FROM":
            base = re.fullmatch(r"([\w./:@-]+)(?:\s+AS\s+([\w.-]+))?", body, re.I)
            if not base:
                raise ValueError(f"{where}: unsupported stage")
            shell = stages.get(base[1].lower(), _DEFAULT)
            alias = (base[2] or "").lower()
            if alias:
                if alias in stages:
                    raise ValueError(f"{where}: duplicate stage")
                stages[alias] = shell
            stage += 1
            counts.clear()
            continue
        if not stage and instruction != "ARG":
            raise ValueError(f"{where}: missing build stage")
        if instruction in {"ADD", "COPY"} and "<<" in body:
            raise ValueError(f"{where}: unsupported build heredoc")
        if instruction in {"ARG", "COPY", "WORKDIR", "ENV", "USER", "LABEL", "EXPOSE", "VOLUME", "ADD", "STOPSIGNAL"}:
            continue
        if instruction == "SHELL":
            shell = _argv(body, where)
            if shell[0] not in {"sh", "bash", "/bin/sh", "/bin/bash"} or shell[1:] not in {
                ("-c",),
                ("-o", "pipefail", "-c"),
            }:
                raise ValueError(f"{where}: unsupported shell")
            if alias:
                stages[alias] = shell
            continue
        if instruction == "HEALTHCHECK" and body.upper() == "NONE":
            continue
        if instruction not in {"RUN", "CMD", "ENTRYPOINT", "HEALTHCHECK"}:
            raise ValueError(f"{where}: unsupported instruction {instruction}")
        options, body = _options(instruction, body, where)
        arguments = _argv(body, where) if body.startswith("[") else None
        if arguments is None:
            _check_shell(body, where)
        elif arguments[0].rsplit("/", 1)[-1] == "env":
            raise ValueError(f"{where}: unsupported environment wrapper")
        elif arguments[0].rsplit("/", 1)[-1] in {"sh", "bash", "dash", "zsh"}:
            if len(arguments) < 3 or not re.fullmatch(r"-[eux]*c", arguments[1]):
                raise ValueError(f"{where}: unsupported shell invocation")
            _check_shell(arguments[2], where)
        counts[instruction] += 1
        start = len(raw.rstrip()) - len(body)
        offset, number = next(point for point in reversed(positions) if point[0] <= start)
        column = len(raw[offset:start].encode())
        commands.append(
            ContainerCommand(
                path,
                stage,
                instruction,
                counts[instruction],
                number,
                column,
                positions[-1][1],
                tuple(options),
                body,
                arguments,
                None if arguments else shell,
                tuple((len(raw[start:i].encode()), row) for i, row in positions if i > start),
            )
        )
    if not stage:
        raise ValueError(f"{path}: missing build stage")
    return commands
