"""Test identity-preserving rollout checks separately from final help acceptance."""

from pathlib import Path
from unittest.mock import patch

import pytest

from Scripts.help_baseline import Inventory, compare, compare_checkout, inventory
from Scripts.help_evidence import Observation, Outcome, routes
from Scripts.make_rules import REVIEWER

_BASE = "a" * 40
_HEAD = "b" * 40
_ROOT = ("Makefile", "demo")
_ALIAS = ("Makefile", "alias")
_PACKAGE = (REVIEWER, "demo")
_RULES = {_ROOT, _ALIAS, _PACKAGE, (REVIEWER, "demo-analysis")}
_BEFORE = Inventory(_RULES, {_ROOT})


def _results(state: Inventory) -> list[Observation]:
    """Provide safe routing for legacy responses and verified output for fixture pages."""
    rows = []
    for route in routes(state.rules):
        if (route.path, route.target) in state.pages:
            rows.append(Observation(_HEAD, "local", route, Outcome.VERIFIED))
        else:
            rows.append(Observation(_HEAD, "local", route, Outcome.ROUTED, "legacy"))
    return rows


def test_pending_package() -> None:
    """Expose both reviewer commands as pending without losing the root name collision."""
    observed = [row for row in _results(_BEFORE) if row.route.path != REVIEWER]
    result = compare(_BASE, _BEFORE, _BEFORE, {"local"}, _HEAD, observed)
    result.require_valid(final=False)
    assert set(result.pending) == _RULES - {_ROOT}
    assert sum(row.outcome is Outcome.UNTESTED for row in result.matrix.rows) == 11
    with pytest.raises(ValueError, match="incomplete"):
        result.require_valid(final=True)


def test_equal_size_changes() -> None:
    """Never let an added page or rule compensate for a different removal."""
    changed = Inventory(_RULES, {_ALIAS})
    result = compare(_BASE, _BEFORE, changed, {"local"}, _HEAD, _results(changed))
    assert result.regressions == ("missing required page Makefile demo",)
    renamed = Inventory((_RULES - {_ALIAS}) | {("Makefile", "new")}, {_ROOT})
    result = compare(_BASE, _BEFORE, renamed, {"local"}, _HEAD, _results(renamed))
    assert result.regressions == ("removed command Makefile alias", "missing required page Makefile new")
    with pytest.raises(ValueError, match="removed command"):
        result.require_valid(final=False)


def test_missing_routes() -> None:
    """Reject lost root routing, downgraded pages and failed reviewer attempts."""
    rows = _results(_BEFORE)
    for index, row in enumerate(rows):
        if row.route.path == REVIEWER:
            rows[index] = row._replace(outcome=Outcome.FAILED, reason="unsafe")
        elif row.route.target == "demo":
            rows[index] = row._replace(outcome=Outcome.ROUTED, reason="downgraded")
    result = compare(_BASE, _BEFORE, _BEFORE, {"local", "other"}, _HEAD, rows)
    for reason in ("unsafe", "downgraded", "missing observation"):
        assert any(reason in problem for problem in result.regressions)


def test_complete_evidence() -> None:
    """Require every menu, page and spelling for strict acceptance."""
    after = Inventory(_RULES, _RULES)
    rows = [row._replace(outcome=Outcome.VERIFIED, reason="") for row in _results(after)]
    compare(_BASE, _BEFORE, after, {"local"}, _HEAD, rows).require_valid(final=True)
    partial = compare(_BASE, _BEFORE, after, {"local"}, _HEAD, _results(after))
    with pytest.raises(ValueError, match="incomplete"):
        partial.require_valid(final=True)


def test_stale_registration() -> None:
    """Read historical definitions as data and reject orphaned generated pages."""
    files = {"Makefile": "demo:\n", "utils/reviewer.py": 'MAKE = b"demo:"'}
    files["Makefile"] += "override define HELP_PAGE_demo\nBody\nendef\n"
    assert inventory(files).pages == {_ROOT}
    files["Makefile"] = files["Makefile"].replace("PAGE_demo", "PAGE_other")
    with pytest.raises(ValueError, match="stale"):
        inventory(files)


def test_history_required(tmp_path: Path) -> None:
    """Reject stale revision labels and missing history before granting any coverage."""
    with patch("Scripts.help_baseline.subprocess.check_output", return_value=_HEAD.encode()):
        with pytest.raises(ValueError, match="invalid checkout"):
            compare_checkout(tmp_path, _BASE, "stale", {"local"}, ())
        with patch("Scripts.help_baseline.merge_base", side_effect=ValueError("missing history")):
            with pytest.raises(ValueError, match="missing history"):
                compare_checkout(tmp_path, _BASE, _HEAD, {"local"}, ())


def test_reviewed_index() -> None:
    """Keep the global menu verified even when every target-specific form passes."""
    help_page = {("Makefile", "help")}
    reviewed = Inventory(help_page, help_page)
    comparison = compare(_BASE, reviewed, reviewed, {"local"}, _HEAD, _results(reviewed))
    assert len(comparison.regressions) == 1
    with pytest.raises(ValueError, match="index"):
        comparison.require_valid(final=False)
