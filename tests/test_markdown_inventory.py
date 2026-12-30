"""Exercise static fence extraction without invoking example programs."""

import pytest

from Scripts.markdown_inventory import markdown_fences


def test_duplicate_examples() -> None:
    """Identify equal examples by file, opening line and lexical occurrence."""
    block = "``` bash\ntouch forbidden\n```\n"
    first, second = markdown_fences("guide.md", block * 2)
    assert first.source == second.source == "touch forbidden\n"
    assert first.path == second.path == "guide.md"
    assert first.language == second.language == "bash"
    assert (first.ordinal, first.line, second.ordinal, second.line) == (1, 1, 2, 4)


def test_nested_list() -> None:
    """Keep shorter and mismatched delimiters inside a longer list example."""
    example = "- one\n  - two\n    ~~~~TEXT\n    ~~~\n    ```\n     x\n    ~~~~~  "
    (fence,) = markdown_fences("list.md", example)
    assert (fence.indent, fence.language, fence.source) == (4, "text", "~~~\n```\n x\n")


@pytest.mark.parametrize("label", ["", "yaml", "dotenv", "powershell", "python", "javascript"])
def test_empty_body(label: str) -> None:
    """Keep blank examples distinct from the absence of any fence."""
    assert not markdown_fences("empty.md", "")
    (fence,) = markdown_fences("guide.md", f"```{label}\n```")
    assert fence.language == label and not fence.source


@pytest.mark.parametrize("source", ["~~~sh\n```", "```ruby\n```", "```sh\n``` extra"])
def test_invalid(source: str) -> None:
    """Diagnose unsupported languages and missing closing markers at the opener."""
    with pytest.raises(ValueError, match="guide.md:2:"):
        markdown_fences("guide.md", "title\n" + source)


def test_coordinates() -> None:
    """Map partially indented content, blank lines and CRLF without splitting Unicode."""
    original = "  ```sh\r\n  é\r\n x\n\n    z\n  ```\r\n"
    (block,) = markdown_fences("guide.md", original)
    assert block.source == "é\r\nx\n\n  z\n"
    assert block.columns == (2, 1, 0, 2)
    lines = original.encode().splitlines(keepends=True)
    for offset, byte in enumerate(block.source.encode()):
        line, column = block.position(offset)
        assert lines[line - 1][column] == byte
    assert block.position(1) == (2, 3)
    assert block.position(4) == (3, 1)
    for invalid in (-1, len(block.source.encode())):
        with pytest.raises(ValueError, match="guide.md:1:"):
            block.position(invalid)


@pytest.mark.parametrize("prefix", ["> ", ">> ", "- ", "1. ", "  > - ", "\t", "+\t", "  *  > "])
def test_unsupported_prefix(prefix: str) -> None:
    """Report unhandled container syntax instead of silently omitting nested fences."""
    with pytest.raises(ValueError, match="nested.md:2: unsupported fence prefix"):
        markdown_fences("nested.md", f"header\n{prefix}~~~ruby\n{prefix}~~~")


@pytest.mark.parametrize("opening", ["> ~~~python", "\t~~~python", "- ~~~python"])
def test_nested_opener(opening: str) -> None:
    """Diagnose executable nested openers before a closer can appear as another opener."""
    with pytest.raises(ValueError, match="list.md:2: unsupported fence prefix"):
        markdown_fences("list.md", f"- nested\n{opening}\n  def example(): pass\n  ~~~")
