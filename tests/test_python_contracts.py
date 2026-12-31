"""Exercise structural review without importing the inspected fixture."""

import pytest

from Scripts.python_contracts import Signature, contracts, diagnostics
from Scripts.python_declarations import declarations

SOURCE = '''"""Exercise contracts."""
raise AssertionError("never import")
class Reader:
    """:param value: First item."""
    def __init__(self, value):
        """Bind the first item."""
    @staticmethod
    async def stream(self, /, *args, limit=1, **kwargs):
        """Return selected records."""
        def nested(self):
            """TODO: explain."""
        return lambda: None

def repeated(): """Return selected
records."""
def repeated(): """  """
def absent(): ...
def name_only(): """Name only."""
'''.encode()


def test_lexical_contracts() -> None:
    """Preserve all locations while distinguishing implicit and explicitly named receivers."""
    entries = list(contracts("fixture.py", SOURCE, "revision"))
    assert [item.site for item in entries] == list(declarations("fixture.py", SOURCE, "revision"))
    assert entries[1].signature == entries[2].signature == Signature(("self", "value"), "self")
    assert entries[3].signature == Signature(("self", "args", "limit", "kwargs"), None)
    assert entries[4].signature == Signature(("self",), None)
    findings = list(diagnostics(entries))
    assert list(diagnostics(reversed(entries))) == findings
    assert [(d.site.name, d.site.ordinal, d.code) for d in findings] == [
        ("Reader.stream", 1, "duplicate"),
        ("Reader.stream.nested", 1, "placeholder"),
        ("absent", 1, "missing"),
        ("name_only", 1, "placeholder"),
        ("repeated", 1, "duplicate"),
        ("repeated", 2, "blank"),
    ]


def test_conflicting_contracts() -> None:
    """Reject duplicate identities and mixed snapshots before reporting coverage."""
    first, second, *_ = contracts("fixture.pyi", SOURCE, "revision")
    for other in (first, second._replace(site=second.site._replace(revision="other"))):
        with pytest.raises(ValueError, match="fixture.pyi"):
            list(diagnostics([first, other]))
    with pytest.raises(SyntaxError):
        list(contracts("invalid.py", b"if", "revision"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Args:\n    value:\n        First item.", []),
        ("Args:\n    value: First item.\n    old:\n        Removed.", ["unknown parameter old"]),
        (":param value: First item.\n:type value: int", []),
        (":param value: First item.\n:type old: int", ["unknown typed parameter old"]),
        (":param value: TODO", ["empty or malformed parameter list"]),
    ],
)
def test_cleaned_fields(text: str, expected: list[str]) -> None:
    """Retain multiline parameters after cleaning and check type fields independently."""
    source = SOURCE.replace(b":param value: First item.", text.encode())
    entry = list(contracts("class.py", source, "revision"))[1]
    assert [item.detail for item in diagnostics([entry])] == expected
