"""Exercise exact host selection and reviewed fixture boundaries."""

from hashlib import sha256

import pytest

from Scripts.fragment_inventory import Hole, fragment_at


def test_adjacent() -> None:
    """Keep interpolation syntax and original CRLF bytes despite string folding."""
    expression = """'start'  # one
  f'{danger()!r}end'""".replace("\n", "\r\n")
    host = f"é=({expression})"
    fragment = fragment_at("host.py", host, 1, 4)
    assert fragment.key.digest == sha256(expression.encode()).hexdigest()
    assert fragment.parts == ("start", Hole("{danger()!r}"), "end")


@pytest.mark.parametrize("expression", ["name", "42", "b'bytes'", "f'{value:02}'"])
def test_reject_input(expression: str) -> None:
    """Require ordinary text literals or supported interpolation syntax."""
    with pytest.raises(ValueError, match="host.py:1:0"):
        fragment_at("host.py", expression, 1, 0)
