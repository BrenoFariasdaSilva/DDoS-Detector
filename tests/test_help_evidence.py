"""Check platform and revision isolation without launching Make or operational targets."""

import json

import pytest

from Scripts.help_evidence import Observation, Outcome, Route, reconcile_routes, routes

_REVISION = "a" * 40
_RULES = {("Makefile", "help"), ("Makefile", "run"), ("package/Makefile", "run")}
_HOSTS = {"host-a", "host-b"}


def _observations() -> list[Observation]:
    """Return a complete synthetic matrix for two independent Make entry points."""
    return [
        Observation(_REVISION, host, route, Outcome.VERIFIED) for host in sorted(_HOSTS) for route in routes(_RULES)
    ]


def test_required_forms() -> None:
    """Keep overlapping names separate by path and count each global index once."""
    expected = routes(_RULES)
    assert len(expected) == 17
    assert [route.arguments() for route in expected if not route.target] == [("help",), ("help",)]
    assert {route.arguments() for route in expected if route.target == "run"} == {
        ("run", "help"),
        ("help", "run"),
        ("help", "TARGET=run"),
        ("run", "ARGS=--help"),
        ("run", "ARGS=-h"),
    }
    assert len([route for route in expected if route.arguments() == ("help", "help")]) == 2


def test_verified_matrix(capsys: pytest.CaptureFixture[str]) -> None:
    """Allow complete evidence and keep reports deterministic and redirectable."""
    rows = _observations()
    matrix = reconcile_routes(_RULES, _HOSTS, _REVISION, rows)
    matrix.require_complete()
    assert matrix.report() == reconcile_routes(_RULES, _HOSTS, _REVISION, reversed(rows)).report()
    data = json.loads(matrix.report())
    assert len(data["observations"]) == 34
    assert all(row["revision"] == _REVISION for row in data["observations"])
    assert data["platforms"]["host-b"]["pages"] == [3, 3]
    assert data["platforms"]["host-b"]["indexes"] == [2, 2]
    assert capsys.readouterr() == ("", "")


def test_missing_host() -> None:
    """Never infer supported environments from jobs that happened to report."""
    rows = [row for row in _observations() if row.platform == "host-b"]
    matrix = reconcile_routes(_RULES, _HOSTS, _REVISION, rows)
    hosts = json.loads(matrix.report())["platforms"]
    assert hosts["host-a"]["untested"] == 17
    assert hosts["host-a"]["verified"] == [0, 17]
    assert hosts["host-b"]["verified"] == [17, 17]
    with pytest.raises(ValueError, match="incomplete"):
        matrix.require_complete()


def test_partial_routes() -> None:
    """Separate routing, unsupported claims, missing menus and failed checks."""
    rows = _observations()
    rows[1] = rows[1]._replace(outcome=Outcome.ROUTED, reason="legacy")
    rows[2] = rows[2]._replace(outcome=Outcome.FAILED, reason="wrong text")
    rows[3] = rows[3]._replace(outcome=Outcome.UNTESTED, reason="unsupported host")
    matrix = reconcile_routes(_RULES, _HOSTS, _REVISION, rows[1:])
    summary = json.loads(matrix.report())["platforms"]["host-a"]
    assert summary == {
        "indexes": [1, 2],
        "pages": [2, 3],
        "safe_routes": [14, 17],
        "verified": [13, 17],
        "untested": 2,
        "failed": 1,
    }
    with pytest.raises(ValueError, match="incomplete"):
        matrix.require_complete()


def test_untrusted_results() -> None:
    """Reject wrong revisions, duplicate claims, missing reasons and unknown keys."""
    row = _observations()[0]
    for extra in (
        row,
        row._replace(revision="b" * 40),
        row._replace(platform="unknown"),
        row._replace(route=Route("Makefile", "stale", "selector")),
        row._replace(platform="host-b", outcome=Outcome.FAILED),
        row._replace(platform="host-b", outcome=json.loads('"verified"')),
    ):
        with pytest.raises(ValueError):
            reconcile_routes(_RULES, _HOSTS, _REVISION, [row, extra])


def test_empty_denominators() -> None:
    """Require real rule and host identities and a full revision before counting."""
    with pytest.raises(ValueError, match="rule"):
        reconcile_routes(set(), _HOSTS, _REVISION, ())
    with pytest.raises(ValueError, match="platforms"):
        reconcile_routes(_RULES, set(), _REVISION, ())
    with pytest.raises(ValueError, match="revision"):
        reconcile_routes(_RULES, _HOSTS, "main", ())


def test_missing_short_help() -> None:
    """Block full coverage if only the short spelling is missing on one host."""
    rows = _observations()
    missing = Route("Makefile", "run", "short")
    partial = [row for row in rows if not (row.platform == "host-a" and row.route == missing)]
    matrix = reconcile_routes(_RULES, _HOSTS, _REVISION, partial)
    assert [row.route for row in matrix.rows if row.outcome is Outcome.UNTESTED] == [missing]
    with pytest.raises(ValueError, match="incomplete"):
        matrix.require_complete()
