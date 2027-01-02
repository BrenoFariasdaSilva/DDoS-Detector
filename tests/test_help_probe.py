"""Check exact help observations and fail closed on unsafe Make execution."""

import os
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

import pytest

from Scripts.help_documentation import documentation_check
from Scripts.help_evidence import Outcome, Route, reconcile_routes, routes
from Scripts.help_pages import render_page
from Scripts.help_probe import Expected, observe
from Scripts.help_setup import clean
from Scripts.make_rules import tracked_rules

_ROOT = Path(__file__).resolve().parents[1]
_SHA = "a" * 40
_POSIX = pytest.mark.skipif(os.name != "posix" or not shutil.which("make"), reason="requires POSIX Make")


def _source() -> bytes:
    """Read the actual tracked dispatcher without expanding Make expressions."""
    return (_ROOT / "Makefile").read_bytes()


@_POSIX
def test_isolated_pilot() -> None:
    """Accept all pilot forms and leave missing reviewer evidence visible."""
    target = "check-docstrings"
    page = render_page(target, documentation_check())
    text = (
        f"make {target}\n"
        f'Use make help TARGET={target} or make {target} ARGS="--help" without operational options.\n'
        f"Ordinary invocation: make {target}\n{page}\n"
    )
    rules = tracked_rules(_ROOT)
    expected = {route: Expected(text, True) for route in routes({("Makefile", target)}) if route.target}
    observations = observe(_source(), expected, _SHA, "local")
    verified = {row.route for row in observations if row.outcome is Outcome.VERIFIED}
    assert len(verified) == 5 and verified == set(expected)
    matrix = reconcile_routes(rules, {"local"}, _SHA, observations)
    assert all(row.outcome is Outcome.UNTESTED for row in matrix.rows if row.route.path != "Makefile")
    with pytest.raises(ValueError, match="incomplete"):
        matrix.require_complete()


@_POSIX
def test_legacy_response() -> None:
    """Separate correct routing from semantic verification and detect wrong bodies."""
    header = (
        'make clean\nUse make help TARGET=clean or make clean ARGS="--help" without operational options.\n'
        f'Ordinary invocation: make clean\n{render_page("clean", clean())}\n'
    )
    prefix = Route("Makefile", "clean", "prefix")
    suffix = Route("Makefile", "clean", "suffix")
    expected = {prefix: Expected(header, False), suffix: Expected(header + "Wrong body\n", True)}
    outcomes = {row.route: row.outcome for row in observe(_source(), expected, _SHA, "local")}
    assert outcomes[prefix] is Outcome.ROUTED and outcomes[suffix] is Outcome.FAILED


def test_stale_makefile() -> None:
    """Refuse unreviewed source and unknown request keys before any child launch."""
    with patch("subprocess.run", side_effect=AssertionError):
        with pytest.raises(ValueError, match="review Makefile"):
            observe(_source() + b"# changed", {}, _SHA, "local")
        with pytest.raises(ValueError, match="unexpected root"):
            observe(_source(), {Route("Makefile", "unknown", "selector"): Expected("?", False)}, _SHA, "local")


@_POSIX
@pytest.mark.parametrize("error", [subprocess.TimeoutExpired("make", 10), AssertionError("fixture mutation")])
def test_unsafe_probe(error: Exception) -> None:
    """Abort on timeouts or side effects and remove only the disposable project."""
    with patch("Scripts.help_probe.guarded", side_effect=error) as probe:
        with pytest.raises(ValueError, match="unsafe"):
            observe(_source(), {}, _SHA, "local")
    assert probe.call_count == 1 and not probe.call_args.args[0].exists()


@_POSIX
def test_unexpected_success() -> None:
    """Never certify a Make program which returns success for invalid help."""
    with patch("Scripts.help_probe.guarded", return_value=subprocess.CompletedProcess([], 0, "", "")):
        with pytest.raises(ValueError, match="unsafe"):
            observe(_source(), {}, _SHA, "local")


def test_unavailable_host() -> None:
    """Mark every root request untested when a guarded Make probe is unavailable."""
    with patch("shutil.which", return_value=None):
        results = observe(_source(), {}, _SHA, "local")
    assert results and all(row.outcome is Outcome.UNTESTED for row in results)
