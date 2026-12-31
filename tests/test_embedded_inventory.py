"""Check exact catalogue matches across Python and browser programs."""

from hashlib import sha256

import pytest

from Scripts.embedded_inventory import embedded_inventory


def test_joint_inventory() -> None:
    """Keep nested program identities distinct from the corresponding host."""
    js = b"x => x"
    py = b"'def f(): pass'"
    sources = {"Scripts/check.py": b'page.evaluate("x => x")', "tests/host.py": py}
    rows = (
        f"Scripts/check.py\t1\t5\tbrowser\t{sha256(js).hexdigest()}\n"
        f"tests/host.py\t1\t0\tpython\t{sha256(py).hexdigest()}\n"
    )
    found = embedded_inventory(sources, "revision", rows)
    found.require_complete()
    assert [item.name for item in found.python] == ["<module>", "f"]
    assert len(found.browsers[0].callbacks) == 1
    for invalid in ("", rows * 2, rows.replace("check.py", "missing.py"), rows + "invalid"):
        with pytest.raises(ValueError):
            embedded_inventory(sources, "rev", invalid)


@pytest.mark.parametrize(
    "host",
    [
        'snippet = "def test(): pass"',
        'source = f"class Test: {body}"',
        'exec(payload)',
        'eval("lambda: 1")',
        'compile(source=text, filename="f", mode="exec")',
        'script.write_text(f"{body}")',
        'Path("example.py").write_bytes(data)',
        'run(["python", "-c", code])',
    ],
)
def test_review_required(host: str) -> None:
    """Surface unknown script inputs even if the catalogue was not updated."""
    inventory = embedded_inventory({"host.py": host.encode()}, "revision", "")
    assert len(inventory.unresolved) == 1
    with pytest.raises(ValueError, match="host.py"):
        inventory.require_complete()
