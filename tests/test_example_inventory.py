"""Verify dispatch, nested occurrence identity and physical coordinates."""

import pytest

from Scripts.container_inventory import container_commands
from Scripts.example_inventory import example_sites
from Scripts.markdown_inventory import markdown_fences
from Scripts.python_declarations import Declaration
from Scripts.workflow_inventory import workflow_programs


def test_nested() -> None:
    """Map an aliased heredoc and a quoted program through list indentation."""
    code = """  ```sh
  run() {
    "$py" - <<'END'
  def digest(): pass
  END
  }
  node -e 'function run() {}'
  ```
"""
    (block,) = markdown_fences("guide.md", code)
    with pytest.raises(ValueError, match="unknown heredoc"):
        example_sites(block, "rev")
    sites = example_sites(block, "rev", aliases={"$py": "python"})
    assert [(s.site.name, s.line, s.column) for s in sites] == [
        ("run", 2, 2),
        ("<module>", 4, 2),
        ("digest", 4, 2),
        ("run", 7, 11),
    ]


@pytest.mark.parametrize("label", ["powershell", "", "sh"])
def test_unresolved(label: str) -> None:
    """Reject unsupported executable languages and dynamic interpreter input."""
    (block,) = markdown_fences("guide.md", f'```{label}\npython -c "$input"\n```')
    with pytest.raises(ValueError, match="guide.md:fence:1"):
        example_sites(block, "rev")


def test_workflow() -> None:
    """Preserve repeated steps, interpreter choice and expression boundaries."""
    source = """jobs:
  checks:
    runs-on: ubuntu-latest
    steps:
      - shell: python
        run: |

          def check(): pass
      - run: |
          echo /${{ github.repository }}
          check() { true; }
      - run: check() { true; }
"""
    programs = workflow_programs("ci.yml", source)
    sites = [s for program in programs for s in example_sites(program, "rev")]
    assert [(s.site.name, s.line, s.column) for s in sites] == [
        ("<module>", 8, 10),
        ("check", 8, 10),
        ("check", 11, 10),
        ("check", 12, 13),
    ]
    assert sites[2].example == programs[1] and programs[1].expressions
    assert sites[2].site.path != sites[3].site.path


@pytest.mark.parametrize(
    "command",
    [
        """python -c 'print("/${{ github.repository }}")'""",
        '/bin/${{ github.repository }} -c "$input"',
        'env /bin/${{ github.repository }} -c "echo test"',
        'echo "$(tools/${{ github.repository }} -c test)"',
    ],
)
def test_dynamic_program(command: str) -> None:
    """Do not treat masked workflow expressions as Python syntax."""
    source = """jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: |
          COMMAND
"""
    with pytest.raises(ValueError, match="ci.yml:test:1.*expression"):
        workflow_programs("ci.yml", source.replace("COMMAND", command))


@pytest.mark.parametrize(
    ("body", "name"),
    [
        ('["python", "-c", "def check(a,b): pass"]', "check"),
        ('["node", "-e", "function check() {}"]', "check"),
        ('["sh", "-c", "check() { true; }"]', "check"),
        ("check() { true; }", "check"),
    ],
)
def test_container(body: str, name: str) -> None:
    """Map program positions through both shell syntax and JSON arrays."""
    line = "RUN " + body
    (command,) = container_commands("Dockerfile", "FROM base\n" + line)
    result = example_sites(command, "rev")[-1]
    assert (result.site.name, result.line) == (name, 2)
    assert line[result.column :].startswith(("def check", "function check", "check()"))


def test_escaped_json() -> None:
    """Reject escapes that would move declarations away from source positions."""
    source = r'RUN ["python","-c","pass\ndef f(): pass"]'
    (command,) = container_commands("Dockerfile", "FROM base\n" + source)
    with pytest.raises(ValueError, match="Dockerfile:1:RUN:1: unsupported exec"):
        example_sites(command, "rev")


def test_blank_heredoc_prefix() -> None:
    """Anchor synthetic modules at their first mapped byte after blank lines."""
    source = """jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: |
          python - <<'END'

          def f(): pass
          END
"""
    (program,) = workflow_programs("ci.yml", source)
    module, function = example_sites(program, "rev")
    assert (module.line, module.column) == (8, 10)
    assert (function.line, function.column) == (8, 10)


def test_repeated_python() -> None:
    """Keep occurrence identity and revision across otherwise identical fences."""
    blocks = markdown_fences("guide.md", "```py\ndef check(): pass\n```\n" * 2)
    first, second = [example_sites(block, "rev")[-1] for block in blocks]
    assert isinstance(first.site, Declaration) and first.site.revision == "rev"
    assert first.site.name == second.site.name == "check"
    assert first.site.path != second.site.path
    assert (first.line, second.line) == (2, 5)


def test_invalid_programs() -> None:
    """Keep non-code examples separate from malformed or empty executable blocks."""
    text, blank, invalid = markdown_fences("guide.md", "```text\n```\n```js\n```\n```python\ndef\n```")
    assert example_sites(text, "rev") == []
    with pytest.raises(ValueError, match="guide.md:fence:2.*empty"):
        example_sites(blank, "rev")
    with pytest.raises(SyntaxError) as error:
        example_sites(invalid, "rev")
    assert error.value.filename == "guide.md:fence:3@0"
