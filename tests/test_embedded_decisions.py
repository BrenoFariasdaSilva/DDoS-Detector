"""Verify exact decision scope without executing host or reviewed inputs."""

import pytest

from Scripts.embedded_decisions import Decision, Location, decisions, fingerprint

HOST = "host.py"
SOURCES = {HOST: b"exec(code)", "owned.py": b"payload = 1"}
OPERAND = Location(HOST, 1, 5)
ORIGIN = Location("owned.py", 1, 0)


def row(decision: Decision, sources: dict[str, bytes]) -> str:
    """Serialize one synthetic review, keeping the expected digest fixed across mutations."""
    path, line, column = decision.operand
    mode = "source" if decision.origin else "data"
    target = ":".join(map(str, decision.origin)) if decision.origin else "-"
    return f"{path}\t{line}\t{column}\t{mode}\t{target}\t{decision.reason}\t{fingerprint(decision, sources)}\n"


def test_pinned_inputs() -> None:
    """Catch changed context, reasoning, selection and referenced source bytes."""
    review = Decision(OPERAND, ORIGIN, "The fixture copies the maintained assignment.")
    text = row(review, SOURCES)
    assert decisions(text, SOURCES) == {OPERAND: review}
    for path in SOURCES:
        with pytest.raises(ValueError, match="stale"):
            decisions(text, {**SOURCES, path: SOURCES[path] + b"\nnew_call()"})
        with pytest.raises(ValueError, match="missing"):
            decisions(text, {p: data for p, data in SOURCES.items() if p != path})
    for edit in (text.replace("maintained", "other"), text.replace("\t5\t", "\t6\t")):
        with pytest.raises(ValueError, match="stale"):
            decisions(edit, SOURCES)
    with pytest.raises(ValueError, match="duplicate"):
        decisions(text * 2, SOURCES)


@pytest.mark.parametrize("field", ["*", "01", "1:5", "-1", ""])
def test_invalid_coordinates(field: str) -> None:
    """Require a single unambiguous operand per decision."""
    with pytest.raises(ValueError, match="invalid decision row"):
        decisions(f"host.py\t{field}\t0\tdata\t-\tSome reason\tinvalid", SOURCES)
