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
