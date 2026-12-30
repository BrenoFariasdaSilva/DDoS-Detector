"""Check Dockerfile command discovery without invoking a build or runtime."""

import pytest

from Scripts.container_inventory import container_commands


def test_command_forms() -> None:
    """Keep JSON argument boundaries distinct from shell syntax and repeated instructions."""
    source = """FROM scratch
  RUN echo 'two words'
RUN ["echo", "two words"]
ENTRYPOINT ["make", "--no-print-directory"]
CMD ["demo"]
"""
    first, second, entry, default = container_commands("demo.Dockerfile", source)
    assert (first.line, first.column, first.ordinal) == (2, 6, 1)
    assert (first.shell, first.source) == (("/bin/sh", "-c"), "echo 'two words'")
    assert second.ordinal == 2 and second.shell is None
    assert second.argv == ("echo", "two words")
    assert entry.argv == ("make", "--no-print-directory")
    assert default.argv == ("demo",)


@pytest.mark.parametrize(
    "text", ["", "RUN echo bad", "FROM scratch\nRUN", "FROM scratch\nCMD [broken", "FROM x\nRUN [1]"]
)
def test_invalid_instruction(text: str) -> None:
    """Block malformed execution forms with the originating path."""
    with pytest.raises(ValueError, match="demo.Dockerfile"):
        container_commands("demo.Dockerfile", text)


def test_multiline_commands() -> None:
    """Preserve original command locations after options and skipped continuation comments."""
    source = """FROM scratch
RUN --network=none --mount=type=cache,target=/tmp \\
  # comment
  echo sample \\
    && echo again
HEALTHCHECK --timeout=1s CMD ["probe", "two words"]
HEALTHCHECK NONE
"""
    run, health = container_commands("demo.Dockerfile", source)
    assert run.options == ("--network=none", "--mount=type=cache,target=/tmp")
    assert (run.line, run.column, run.end_line) == (4, 2, 5)
    assert run.source == "echo sample     && echo again"
    assert health.options == ("--timeout=1s",)
    assert health.argv == ("probe", "two words")


@pytest.mark.parametrize(
    "line", ["RUN --network=none", "RUN bad\\", "RUN <<EOF", "HEALTHCHECK echo bad", "ONBUILD RUN x"]
)
def test_unsupported_command(line: str) -> None:
    """Reject incomplete or deferred executable text without executing it."""
    with pytest.raises(ValueError, match="demo.Dockerfile:2"):
        container_commands("demo.Dockerfile", "FROM scratch\n" + line)


def test_stage_shell_selection() -> None:
    """Follow shell overrides across inherited stages and reset on independent images."""
    source = """FROM scratch AS base
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN echo one
FROM base AS derived
RUN echo two
FROM scratch
RUN echo three
"""
    first, second, third = container_commands("demo.Dockerfile", source)
    assert first.shell == second.shell == ("/bin/bash", "-o", "pipefail", "-c")
    assert third.shell == ("/bin/sh", "-c")
    assert [(s.stage, s.ordinal) for s in (first, second, third)] == [(1, 1), (2, 1), (3, 1)]


@pytest.mark.parametrize(
    "source",
    [
        "FROM $BASE",
        "FROM x\nRUN $SCRIPT",
        "FROM x\nRUN echo `command`",
        "FROM x\nRUN echo 'incomplete",
        "FROM x\nSHELL [\"unknown\", \"-c\"]",
        "FROM x AS build\nFROM y AS BUILD",
        "FROM x\nRUN --unknown=x echo value",
    ],
)
def test_unknown_execution_context(source: str) -> None:
    """Reject unknown shells, ambiguous stages and computed command text."""
    with pytest.raises(ValueError, match="demo.Dockerfile"):
        container_commands("demo.Dockerfile", source)


def test_program_position() -> None:
    """Map byte positions across Unicode text, skipped comments and continued lines."""
    source = """FROM scratch
RUN echo café && \\
  # comment
  echo two
"""
    (command,) = container_commands("demo.Dockerfile", source)
    assert command.position(0) == (2, 4)
    assert command.position(command.source.encode().index(b"two")) == (4, 7)
    with pytest.raises(ValueError, match="demo.Dockerfile"):
        command.position(-1)


@pytest.mark.parametrize(
    "body",
    [
        'RUN ["sh", "-c", "$code"]',
        'RUN ["/bin/bash", "-ec", "echo `generate`"]',
        'RUN ["sh", "-c"]',
        'SHELL ["bash", "-c", "extra", "-c"]',
        "COPY <<EOF /app.py\nRUN artificial\nEOF",
    ],
)
def test_ambiguous_shell_input(body: str) -> None:
    """Reject dynamic shell payloads and disguised instructions in heredocs."""
    with pytest.raises(ValueError, match="demo.Dockerfile"):
        container_commands("demo.Dockerfile", "FROM scratch\n" + body)


@pytest.mark.parametrize(
    "body",
    [
        'RUN ["/usr/bin/env", "sh", "-c", "$code"]',
        'RUN ["env", "-i", "/bin/bash", "-ec", "echo `generate`"]',
        "RUN echo ok\x00bad",
        "ENV KEY=bad\x00input",
    ],
)
def test_hidden_command_inputs(body: str) -> None:
    """Reject indirect exec wrappers and embedded NULs before accepting program text."""
    with pytest.raises(ValueError, match="demo.Dockerfile:2"):
        container_commands("demo.Dockerfile", "FROM x\n" + body)
