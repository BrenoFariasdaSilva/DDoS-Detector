"""Check Make source discovery without expanding variables or invoking recipes."""

import pytest

from Scripts.make_inventory import make_sites


def test_conditional_definitions() -> None:
    """Retain both branches, repeated bindings, continuation text and adjacent evidence."""
    source = """ifdef OS
# Run the configured program.
RUN = echo $(1) \\
  $(2)
else
define RUN
echo fallback
endef
endif
"""
    first, second = make_sites("Makefile", source)
    assert (first.name, first.line, first.ordinal) == ("RUN", 3, 1)
    assert first.contract == "Run the configured program."
    assert "$(2)" in first.source
    assert (second.name, second.line, second.ordinal, second.source) == ("RUN", 6, 2, "echo fallback")
    assert second.contract is None


@pytest.mark.parametrize("source", ["", "define X\nx", "endef", "ifdef X", "else", "endif", "define $(name)\nx\nendef"])
def test_invalid_make(source: str) -> None:
    """Block incomplete structures and dynamic declaration names."""
    with pytest.raises(ValueError, match="review.mk"):
        make_sites("review.mk", source)
