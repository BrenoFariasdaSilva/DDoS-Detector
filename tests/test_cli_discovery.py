"""Verify conservative CLI discovery without invoking application code."""

import ast

import pytest

from Scripts.cli_discovery import _bindings, _registration


@pytest.mark.parametrize(
    ("source", "kind", "names", "dynamic"),
    [
        ("p.add_argument('items')", "argument", ("items",), False),
        ("p.add_argument('-v', '--verbose')", "argument", ("-v", "--verbose"), False),
        ("p.add_argument('--known', *more)", "argument", ("--known",), True),
        ("p.add_argument(flag, **options)", "argument", (), True),
        ("s.add_parser(name='run', aliases=['go', 'start'])", "command", ("run", "go", "start"), False),
        ("s.add_parser('run', aliases=aliases)", "command", ("run",), True),
    ],
)
def test_registration(source: str, kind: str, names: tuple[str, ...], dynamic: bool) -> None:
    """Keep positional names, aliases and unresolved dynamic inputs separate."""
    call = ast.parse(source, mode="eval").body
    assert isinstance(call, ast.Call)
    site = _registration("sample.py", call, kind)
    assert site.names == names and site.unresolved is dynamic
    assert (site.line, site.column, site.end_line, site.end_column) == (1, 0, 1, len(source))


def test_import_aliases() -> None:
    """Resolve alias chains and keep competing meanings instead of picking a last assignment."""
    tree = ast.parse(
        "from argparse import ArgumentParser as AP\n"
        "from sys import argv as tokens\n"
        "reader = alias\nalias = AP\n"
        "register = p.add_argument\nregister = sub.add_parser"
    )
    methods, argv = _bindings(tree)
    assert methods["reader"] == {"parser"}
    assert methods["register"] == {"argument", "command"}
    assert argv == {"tokens"}
