"""Validate explicit parameter lists independently of imports and semantic review."""

import pytest

from Scripts.python_contracts import Contract, Signature, parameter_problems
from Scripts.python_declarations import Declaration


def problems(text: str, signature: Signature | None = Signature(("x", "y"), None)) -> list[str]:
    """Return only structural parameter diagnostics for a synthetic contract."""
    site = Declaration("sample.py", "f", "FunctionDef", 1, "revision", 1, 0, "documented")
    return list(parameter_problems(Contract(site, text, signature)))


@pytest.mark.parametrize(
    "text",
    [
        "Return the distance between two points.",
        ":param float x: Horizontal.\n:param y:\n    Vertical.",
        "Args:\n    x (float): Horizontal.\n    y: Vertical.\nReturns:\n    Distance.",
        "Parameters\n----------\nx, y : float\n    Coordinates.\nReturns\n-------\nfloat",
    ],
)
def test_parameter_styles(text: str) -> None:
    """Leave concise prose and matching grouped, typed and multiline fields intact."""
    assert not problems(text)


def test_signature_drift() -> None:
    """Distinguish optional receivers from static parameters and reject repeated and stale names."""
    text = ":param *items: Inputs.\n:param **options: Settings."
    names = ("self", "items", "options")
    assert not problems(text, Signature(names, "self"))
    assert problems(text, Signature(names, None)) == ["undocumented parameter self"]
    assert problems(":param x: A.\n:param x: B.\n:param old: C.") == [
        "repeated parameter x",
        "unknown parameter old",
        "undocumented parameter y",
    ]
    assert not problems(":param: None", Signature((), None))
    assert problems(":param: None") == ["undocumented parameter x", "undocumented parameter y"]
    assert problems(text, None) == ["parameter list without a local signature"]
