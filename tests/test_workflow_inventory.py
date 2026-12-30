"""Check workflow source extraction without loading actions or dispatching jobs."""

import pytest

from Scripts.workflow_inventory import workflow_programs


def test_shell_precedence() -> None:
    """Respect step, job and workflow choices while counting action steps."""
    source = """defaults: {run: {shell: sh}}
jobs:
  first:
    runs-on: ubuntu-latest
    steps:
      - uses: example/action@v1
      - run: echo ok
  second:
    defaults: {run: {shell: bash}}
    runs-on: ubuntu-latest
    steps:
      - run: echo ok
      - shell: python
        run: print(1)
"""
    sites = workflow_programs("ci.yml", source)
    assert [(s.job, s.step, s.shell, s.source) for s in sites] == [
        ("first", 2, "sh", "echo ok"),
        ("second", 1, "bash", "echo ok"),
        ("second", 2, "python", "print(1)"),
    ]


@pytest.mark.parametrize("source", ["", "[", "jobs: {}", "jobs: {test: {steps: [{run: x, run: y}]}}"])
def test_invalid_workflow(source: str) -> None:
    """A partial, duplicated or empty workflow cannot supply the denominator."""
    with pytest.raises(ValueError, match="ci.yml"):
        workflow_programs("ci.yml", source)


def test_source_positions() -> None:
    """Preserve original byte columns through YAML quoting, indentation and folding."""
    source = """jobs:
  x:
    runs-on: ubuntu-latest
    steps:
      - run: 'echo café'
      - run: >-
          echo café
          second
      - run: |
          first

            indented
"""
    inline, folded, literal = workflow_programs("ci.yml", source)
    assert inline.position(0) == (5, 14)
    assert folded.source == "echo café second"
    assert folded.position(len("echo café ".encode())) == (8, 10)
    assert literal.position(literal.source.index("indented")) == (12, 12)
    with pytest.raises(ValueError, match="ci.yml"):
        folded.position(len("echo café".encode()))


def test_repository_expression() -> None:
    """Keep context expressions distinct from shell substitutions and preserve offsets."""
    source = """jobs:
  x:
    runs-on: ubuntu-latest
    steps:
      - run: echo café ${HOME}/${{ github.repository }}.git
"""
    (program,) = workflow_programs("ci.yml", source)
    ((start, end),) = program.expressions
    assert program.source.encode()[start:end] == b"${{ github.repository }}"
    assert program.analysis_source().startswith("echo café ${HOME}/")
    assert program.analysis_source().encode()[end:] == b".git"
    assert program.position(start) == (5, len("      - run: echo café ${HOME}/".encode()))


@pytest.mark.parametrize(
    "step",
    [
        "run: echo ${{ inputs.code }}",
        "run: echo ${{ github.repository",
        "run: {value: x}",
        "run: echo hello\n        uses: action@v1",
        "run: echo hello\n        shell: ${{ inputs.shell }}",
        "run: echo hello\n        shell: unknown",
    ],
)
def test_unresolved_input(step: str) -> None:
    """Never treat unreviewed expressions or shell templates as literal programs."""
    with pytest.raises(ValueError, match="ci.yml"):
        workflow_programs("ci.yml", "jobs:\n  x:\n    runs-on: ubuntu-latest\n    steps:\n      - " + step)


@pytest.mark.parametrize(
    "source",
    [
        "template: &ex {x: {runs-on: ubuntu-latest, steps: [{run: echo hi}]}}\njobs: *ex",
        "jobs: {x: {steps: [{run: test, shell: sh}]}}",
        "jobs: {x: {runs-on: ubuntu-latest, steps: [{run: x, run: y}]}}",
        "jobs: {x: {runs-on: windows-latest, steps: [{run: echo hi}]}}",
    ],
)
def test_ambiguous_jobs(source: str) -> None:
    """Block aliases that shift locations, duplicate keys and unsupported runner defaults."""
    with pytest.raises(ValueError, match="ci.yml"):
        workflow_programs("ci.yml", source)


def test_trigger_alias_and_container_shell() -> None:
    """Allow reused trigger paths outside jobs and use sh for container defaults."""
    source = """on:
  push: {paths: &paths [app.py]}
  pull_request: {paths: *paths}
jobs:
  linux:
    runs-on: ubuntu-latest
    container: python
    steps:
      - run: echo ok
"""
    (program,) = workflow_programs("ci.yml", source)
    assert program.shell == "sh"


@pytest.mark.parametrize(
    "shell, body",
    [
        ("bash", 'echo "/${{\n          github.repository }}"\n          fn() { :; }'),
        ("python", "def ${{ github.repository }}(): pass"),
        ("bash", "${{ github.repository }}() { :; }"),
        ("bash", "tools/${{ github.repository }}() { :; }"),
        ("bash", "function tools/${{ github.repository }} { :; }"),
        ("bash", "function tools/${{ github.repository }}.git { :; }"),
    ],
)
def test_unsafe_expression_boundaries(shell: str, body: str) -> None:
    """Masking must never remove a newline or manufacture an executable binding."""
    source = f"""jobs:
  x:
    runs-on: ubuntu-latest
    steps:
      - shell: {shell}
        run: |
          {body}
"""
    with pytest.raises(ValueError, match="ci.yml"):
        workflow_programs("ci.yml", source)
