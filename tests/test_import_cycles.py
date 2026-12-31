"""Require review for cyclic dependencies and changes to their execution contexts."""

import ast
from pathlib import Path

import pytest

from Scripts.import_cycle_baseline import CYCLES
from Scripts.import_graph import Request, cycle_edges, local_requests
from Scripts.source_inventory import tracked_paths


def _signature(sites: tuple[Request, ...]) -> tuple[int, int, int]:
    """Separate unconditional and guarded module requests from deferred function requests."""
    deferred = sum(site.deferred for site in sites)
    guarded = sum(not site.deferred and bool(site.context.guards) for site in sites)
    return len(sites) - guarded - deferred, guarded, deferred


def test_cycle_edges() -> None:
    """Include self loops, overlapping cycles and duplicate requests while excluding one-way bridges."""
    files = {
        "a.py": b"import a, b, b",
        "b.py": b"import c",
        "c.py": b"import a, b, d",
        "d.py": b"import e",
        "e.py": b"import d, external",
    }
    rows = list(local_requests(files))
    cycles = cycle_edges(rows)
    assert cycles == cycle_edges(reversed(rows))
    assert set(cycles) == {("a", "a"), ("a", "b"), ("b", "c"), ("c", "a"), ("c", "b"), ("d", "e"), ("e", "d")}
    first, second = cycles["a", "b"]
    assert first.line == second.line == 1 and first.column < second.column
    assert not cycle_edges([])
    assert not cycle_edges(local_requests({"p/__init__.py": b"from . import child", "p/child.py": b""}))


def test_loader_cycle() -> None:
    """Include initializers and optional dynamic loads and detect newly eager reverse requests."""
    files = {
        "a.py": b"from importlib import import_module as load\ntry:\n    load('pkg.b')\nexcept ImportError:\n    pass",
        "pkg/__init__.py": b"from . import b",
        "pkg/b.py": b"def later():\n    import a",
    }
    sites = list(local_requests(files))
    cycles = cycle_edges(sites)
    assert set(cycles) == {("a", "pkg"), ("a", "pkg.b"), ("pkg", "pkg.b"), ("pkg.b", "a")}
    assert _signature(cycles["a", "pkg.b"]) == (0, 1, 0)
    assert _signature(cycles["pkg.b", "a"]) == (0, 0, 1)
    assert not cycle_edges(site for site in sites if not site.deferred)
    files["pkg/b.py"] = b"import a"
    assert cycle_edges(site for site in local_requests(files) if not site.deferred)


def test_registration_cycle() -> None:
    """Expose a deferred edge introduced by a registered implementation importing its catalog."""
    files = {
        "classifiers/catalog.py": (
            b"""from importlib import import_module
MODULES = {'A':'a'}
def module_for(name):
    return import_module(f"classifiers.{MODULES[name]}")
"""
        ),
        "classifiers/a.py": b"from . import catalog",
    }
    catalog, model = "classifiers.catalog", "classifiers.a"
    cycles = cycle_edges(local_requests(files))
    assert set(cycles) == {(catalog, model), (model, catalog)}
    assert cycles[catalog, model][0].context.functions == ("module_for",)


@pytest.mark.parametrize("source", [b"import (", b"from .. import bad"])
def test_graph_diagnostics(source: bytes) -> None:
    """Propagate malformed source and unsupported relative imports without dropping a path."""
    with pytest.raises((SyntaxError, ValueError), match="invalid.py"):
        cycle_edges(local_requests({"invalid.py": source}))


def test_repository_cycles() -> None:
    """Pin every cyclic edge, its execution profile and the sole guarded module-level exception."""
    root = Path(__file__).resolve().parents[1]
    files = {p: (root / p).read_bytes() for p in tracked_paths(root) if p.endswith(".py")}
    requests = list(local_requests(files))
    cycles = cycle_edges(requests)
    expected = {}
    for line in CYCLES.strip().splitlines():
        source, target, eager, conditional, deferred = line.split()
        assert (source, target) not in expected
        expected[source, target] = (int(eager), int(conditional), int(deferred))
    assert cycles.keys() == expected.keys()
    for edge, sites in cycles.items():
        assert _signature(sites) == expected[edge], (edge, sites)
    assert not cycle_edges(site for site in requests if not site.deferred and not site.context.guards)

    retention = "utils.ablation.snapshots.retention"
    (typing_edge,) = cycles[retention, "utils.ablation.snapshots.inventory"]
    assert typing_edge.context.guards == ("if typing TYPE_CHECKING",)
    path = "utils/ablation/snapshots/retention.py"
    tree = ast.parse(files[path], filename=path)
    assert any(
        isinstance(n, ast.ImportFrom)
        and n.module == "typing"
        and not n.level
        and any(a.name == "TYPE_CHECKING" and not a.asname for a in n.names)
        for n in tree.body
    )
    assert not any(
        isinstance(n, ast.Name) and n.id == "TYPE_CHECKING" and isinstance(n.ctx, ast.Store) for n in ast.walk(tree)
    )
