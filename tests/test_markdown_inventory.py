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
