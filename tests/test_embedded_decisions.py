"""Verify exact decision scope without executing host or reviewed inputs."""

from hashlib import sha256

import pytest

from Scripts.embedded_decisions import Decision, Location, decisions, fingerprint
from Scripts.embedded_inventory import embedded_inventory

HOST = "host.py"
SOURCES = {HOST: b"exec(code)", "owned.py": b"payload = 1"}
OPERAND = Location(HOST, 1, 5)
ORIGIN = Location("owned.py", 1, 0)


def row(decision: Decision, sources: dict[str, bytes]) -> str:
    """Serialize one synthetic review, keeping the expected digest fixed across mutations."""
    path, line, column = decision.operand
    mode = "source" if decision.origin else "data"
    target = "|".join(":".join(map(str, location)) for location in decision.origins()) or "-"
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


def test_data_decisions() -> None:
    """Clear one option without dropping identical-looking adjacent candidates."""
    sources = {HOST: b'options = ["-clean", "-copy"]'}
    baseline = embedded_inventory(sources, "rev", "")
    first, second = baseline.unresolved
    text = row(Decision(first, None, "A menu label in the option list."), sources)
    result = embedded_inventory(sources, "rev", "", evidence=text)
    assert result.unresolved == (second,)
    with pytest.raises(ValueError, match="unresolved"):
        result.require_complete()
    text += row(Decision(second, None, "The second menu label."), sources)
    embedded_inventory(sources, "rev", "", evidence=text).require_complete()
    with pytest.raises(ValueError, match="outside pending"):
        extra = row(Decision(Location(HOST, 1, 0), None, "The assignment target."), sources)
        embedded_inventory(sources, "rev", "", evidence=extra)


def test_language_reader() -> None:
    """Keep a verified Python program counted when the caller links to its literal."""
    sources = {HOST: b'code = "pass"\nexec(code)'}
    origin = Location(HOST, 1, 7)
    review = Decision(Location(HOST, 2, 5), origin, "Execution uses the mapped literal above.")
    text = row(review, sources)
    mapping = "host.py\t1\t7\tpython\t" + sha256(b'"pass"').hexdigest()
    result = embedded_inventory(sources, "rev", mapping, evidence=text)
    result.require_complete()
    assert [item.kind for item in result.python] == ["Module"]
    with pytest.raises(ValueError, match="unverified maintained"):
        embedded_inventory(sources, "rev", "", evidence=text)
    with pytest.raises(ValueError, match="stale|changed"):
        embedded_inventory(sources, "rev", mapping[:-1] + "x", evidence=text)


@pytest.mark.parametrize("host", [b'exec("pass")', b"exec(code)", b'run(["python", "-c", code])'])
def test_program_as_data(host: bytes) -> None:
    """Prohibit data-only decisions on known interpreter inputs."""
    sources = {HOST: host}
    (operand,) = embedded_inventory(sources, "rev", "").unresolved
    text = row(Decision(operand, None, "Invalid data claim."), sources)
    with pytest.raises(ValueError, match="program needs"):
        embedded_inventory(sources, "rev", "", evidence=text)


def test_python_origin() -> None:
    """Allow a link to a specific maintained declaration without inventing another site."""
    sources = {HOST: b"exec(code)", "owned.py": b"factory = lambda: 1"}
    origin = Location("owned.py", 1, 10)
    review = Decision(OPERAND, origin, "The fixture copies the maintained lambda.")
    result = embedded_inventory(sources, "rev", "", evidence=row(review, sources))
    result.require_complete()
    assert not result.python
    with pytest.raises(ValueError, match="unverified maintained"):
        embedded_inventory(sources, "rev", "", evidence=row(review._replace(origin=ORIGIN), sources))


def test_overlapping_operand() -> None:
    """Prevent a decision from clearing a suffix outside a mapped literal."""
    sources = {HOST: b'exec("pass" + extra)'}
    review = Decision(OPERAND, None, "This claim overlaps the mapped literal.")
    mapping = "host.py\t1\t5\tpython\t" + sha256(b'"pass"').hexdigest()
    with pytest.raises(ValueError, match="ambiguous"):
        embedded_inventory(sources, "rev", mapping, evidence=row(review, sources))


@pytest.mark.parametrize("flag", [b'"-cprint(1)"', b'"-c" + extra', b'f"-c{value}"'])
def test_joined_option(flag: bytes) -> None:
    """Treat joined Python command strings as program inputs, including interpolations."""
    sources = {HOST: b"run([sys.executable, " + flag + b"])"}
    (operand,) = embedded_inventory(sources, "rev", "").unresolved
    text = row(Decision(operand, None, "Claimed option text."), sources)
    with pytest.raises(ValueError, match="program needs"):
        embedded_inventory(sources, "rev", "", evidence=text)


def test_compound_decision() -> None:
    """Verify every maintained declaration in a parameterized source selection."""
    sources = {HOST: b"exec(code)", "first.py": b"x = lambda: 1", "other.py": b"y = lambda: 2"}
    first = Location("first.py", 1, 4)
    other = Location("other.py", 1, 4)
    review = Decision(OPERAND, first, "Selection uses both maintained expressions.", (other,))
    text = row(review, sources)
    embedded_inventory(sources, "rev", "", evidence=text).require_complete()
    with pytest.raises(ValueError, match="stale"):
        decisions(text.replace("|other.py:1:4", ""), sources)
    with pytest.raises(ValueError, match="duplicate origin"):
        decisions(text.replace("other.py", "first.py"), sources)
    with pytest.raises(ValueError, match="unverified maintained"):
        bad = review._replace(additional=(other._replace(column=0),))
        embedded_inventory(sources, "rev", "", evidence=row(bad, sources))
    with pytest.raises(ValueError, match="stale"):
        decisions(text, {**sources, "other.py": b"y = lambda: 3"})
