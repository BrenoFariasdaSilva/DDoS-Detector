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
