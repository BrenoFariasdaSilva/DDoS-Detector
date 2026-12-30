"""Locate Dockerfile programs without loading images or running build steps."""

from collections import Counter
import json
import re
from typing import NamedTuple


class ContainerCommand(NamedTuple):
    """Identify a command by path, stage and occurrence within its instruction kind."""

    path: str
    stage: int
    instruction: str
    ordinal: int
    line: int
    column: int
    source: str
    argv: tuple[str, ...] | None
    shell: tuple[str, ...] | None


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


def container_commands(path: str, source: str) -> list[ContainerCommand]:
    """Collect executable instructions with one-based lines and zero-based byte columns."""
    commands: list[ContainerCommand] = []
    stage = 0
    counts: Counter[str] = Counter()
    shell = ("/bin/sh", "-c")
    for number, raw in enumerate(source.splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        where = f"{path}:{number}"
        match = re.match(r"\s*([A-Za-z]+)\s+(.+)", raw)
        if not match or not match[2].strip():
            raise ValueError(f"{where}: malformed instruction")
        instruction = match[1].upper()
        body = match[2].rstrip()
        if instruction == "FROM":
            stage += 1
            counts.clear()
            continue
        if not stage and instruction != "ARG":
            raise ValueError(f"{where}: missing build stage")
        if instruction in {"ARG", "COPY", "WORKDIR", "ENV", "USER", "LABEL", "EXPOSE", "VOLUME", "ADD", "STOPSIGNAL"}:
            continue
        if instruction not in {"RUN", "CMD", "ENTRYPOINT"}:
            raise ValueError(f"{where}: unsupported instruction {instruction}")
        arguments = _argv(body, where) if body.startswith("[") else None
        counts[instruction] += 1
        column = len(raw[: match.start(2)].encode())
        commands.append(
            ContainerCommand(
                path,
                stage,
                instruction,
                counts[instruction],
                number,
                column,
                body,
                arguments,
                None if arguments else shell,
            )
        )
    if not stage:
        raise ValueError(f"{path}: missing build stage")
    return commands
