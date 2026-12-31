"""Verify conservative CLI discovery without invoking application code."""

import ast

import pytest

from Scripts.cli_discovery import _bindings, _registration, discover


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


def test_unexecuted_commands() -> None:
    """Find nested actions and aliases without evaluating imports, loops or guard expressions."""
    source = (
        b"import argparse as ap, sys as system\n"
        b"import definitely_missing_cli_dependency\n"
        b"raise RuntimeError('must never execute')\n"
        b"if '__main__' == __name__:\n"
        b"    p = ap.ArgumentParser()\n"
        b"    sub = p.add_subparsers().add_parser('run', aliases=['go'])\n"
        b"    for flag in names: sub.add_argument(flag)\n"
        b"    p.parse_known_args(system.argv[1:])\n"
    )
    sites = discover({"demo.py": source})
    assert [site.kind for site in sites] == ["guard", "parser", "selector", "command", "argument", "parse", "argv"]
    assert sites[3].names == ("run", "go") and sites[4].unresolved


def test_input_validation() -> None:
    """Fail on absent evidence and malformed modules even alongside valid ones."""
    for files in ({}, {"x.py": b"# sys.argv\n'cli.add_argument(flag)'\n"}):
        with pytest.raises(ValueError, match="no Python command evidence"):
            discover(files)
    with pytest.raises(SyntaxError) as error:
        discover({"ok.py": b"sys.argv", "broken.py": b"parser.parse_args("})
    assert error.value.filename == "broken.py"


def test_manual_and_dynamic_evidence() -> None:
    """Retain manual access, forwarding, wildcard imports and unsupported reflection."""
    files = {
        "z.py": b"from sys import argv as tokens\nconsume(tokens, system.orig_argv, env.get('ARGS'))",
        "a.py": b"from argparse import *\ngetattr(parser, method)()\ngetattr(cli, 'add_argument')('--name')",
    }
    sites = discover(files)
    assert sites == discover(dict(reversed(files.items())))
    assert [s.kind for s in sites] == ["wildcard", "reflection", "reflection", "argv", "argv", "forwarding"]
    assert [s.unresolved for s in sites] == [True, True, True, False, False, False]


def test_positions() -> None:
    """Distinguish chained calls and count UTF-8 byte columns even for other source encodings."""
    source = b"# coding: latin-1\nx = '\xe9'; parser.add_subparsers().add_parser(\n  'go')"
    selector, command = discover({"fixture.py": source})
    assert selector.column == command.column == len("x = 'é'; ".encode())
    assert selector.line == command.line == 2
    assert selector.end_line == 2 and command.end_line == 3


def test_repository_evidence() -> None:
    """Locate the publication loop, forwarding adapter and reviewer subclass without importing them."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    paths = ("Scripts/zenodo_publish.py", "Scripts/check_docstrings.py", "Scripts/reproduction.py")
    sites = discover({path: (root / path).read_bytes() for path in paths})
    assert any(s.path == paths[0] and s.kind == "argument" and s.unresolved for s in sites)
    assert {"argv", "forwarding"} <= {s.kind for s in sites if s.path == paths[1]}
    assert any(s.kind == "parser" and s.path == paths[2] for s in sites)


def test_indirect_methods() -> None:
    """Expose unresolved method values even alongside successfully discovered calls."""
    source = (
        b"p = ArgumentParser()\n"
        b"register, parse = p.add_argument, p.parse_args\n"
        b"register('--hidden')\n"
        b"parse()\n"
        b"helper(p.add_argument)\n"
        b"handlers = {'read': p.parse_known_args}\n"
    )
    parser, *references = discover({"example.py": source})
    assert parser.kind == "parser"
    assert [(site.line, site.names) for site in references] == [
        (2, ("argument",)),
        (2, ("parse",)),
        (5, ("argument",)),
        (6, ("parse",)),
    ]
    assert all(site.kind == "reference" and site.unresolved for site in references)


@pytest.mark.parametrize(
    "condition",
    [
        "__name__ in {'__main__', '__mp_main__'}",
        "__name__ not in ['__main__']",
        "__name__ in ('__mp_main__',)",
        "'__mp_main__' != __name__",
    ],
)
def test_script_guards(condition: str) -> None:
    """Use the same startup sentinel rules for CLI and import discovery."""
    (guard,) = discover({"example.py": f"if {condition}: pass".encode()})
    assert guard.kind == "guard" and guard.line == 1 and guard.column == 3
