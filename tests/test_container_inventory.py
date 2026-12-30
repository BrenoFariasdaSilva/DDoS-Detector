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
