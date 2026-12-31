"""Check exact catalogue matches across Python and browser programs."""

from collections import Counter
from hashlib import sha256
from pathlib import Path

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


@pytest.mark.parametrize(
    "host",
    [
        'output = root / "job.py"\noutput.write_text(payload)',
        'source = f"def {name}(): pass"',
        'page.evaluate("x => x")',
        'subprocess.run(cmd, shell=True)',
        'os.system(command)',
    ],
)
def test_dynamic_boundaries(host: str) -> None:
    """Expose unresolved program boundaries beyond the original fixture files."""
    assert embedded_inventory({"new.py": host.encode()}, "rev", "").unresolved


def test_non_programs() -> None:
    """Distinguish model evaluation and compression options from Python inputs."""
    host = b'model.eval()\nrun(["zstd", "-c", filename])'
    embedded_inventory({"host.py": host}, "rev", "").require_complete()


def test_reviewed_sources() -> None:
    """Reconcile the pinned host inputs without running their browser or Python code."""
    root = Path(__file__).resolve().parents[1]
    text = (root / "Scripts/embedded_sources.tsv").read_text(encoding="utf-8")
    paths = {row.split("\t")[0] for row in text.splitlines() if row and not row.startswith("#")}
    assert all((root / path).resolve().is_relative_to(root) and path.endswith(".py") for path in paths)
    sources = {path: (root / path).read_bytes() for path in paths}
    found = embedded_inventory(sources, "checkout", text)
    counts = Counter(d.kind for d in found.python)
    assert counts == {"Module": 124, "Lambda": 47, "ClassDef": 3, "FunctionDef": 29}
    assert len(found.browsers) == 26
    assert sum(bool(b.callbacks) for b in found.browsers) == 19
    assert sum(len(b.callbacks) for b in found.browsers) == 22


def test_stale_mapping() -> None:
    """Reject changed interpolation syntax, missing hosts and duplicate keys."""
    host = b'f"x = {old!r}"'
    row = f"host.py\t1\t0\tpython\t{sha256(host).hexdigest()}\n"
    with pytest.raises(ValueError, match="missing host"):
        embedded_inventory({}, "rev", row)
    with pytest.raises(ValueError, match="stale"):
        embedded_inventory({"host.py": host.replace(b"old", b"new")}, "rev", row)
    with pytest.raises(ValueError, match="duplicate"):
        embedded_inventory({"host.py": host}, "rev", row * 2)


def test_dynamic_suffix() -> None:
    """A reviewed leading literal cannot clear the outer concatenation at its location."""
    digest = sha256(b'"pass"').hexdigest()
    row = f"host.py\t1\t5\tpython\t{digest}"
    embedded_inventory({"host.py": b'exec("pass")'}, "rev", row).require_complete()
    with pytest.raises(ValueError, match="unresolved"):
        embedded_inventory({"host.py": b'exec("pass" + extra)'}, "rev", row).require_complete()


@pytest.mark.parametrize(
    "host",
    [
        'output: Path = root / "job.py"\noutput.write_text(payload)',
        'subprocess.run([sys.executable, "-c" + code])',
        'subprocess.run([sys.executable, f"-c{code}"])',
        "os.system(command=cmd)",
    ],
)
def test_indirect_input(host: str) -> None:
    """Carry annotated paths and inline command construction into unresolved evidence."""
    with pytest.raises(ValueError, match="unresolved"):
        embedded_inventory({"host.py": host.encode()}, "rev", "").require_complete()


@pytest.mark.parametrize(
    "host",
    [
        'subprocess.run(["python", "-cpass"])',
        "subprocess.run([cmd], shell=True)",
        "subprocess.Popen(args=(script, arg), shell=enabled)",
        "subprocess.check_call([cmd], **options)",
    ],
)
def test_shell_commands(host: str) -> None:
    """Inspect joined flags and the first sequence argument passed to a shell."""
    with pytest.raises(ValueError, match="unresolved"):
        embedded_inventory({"host.py": host.encode()}, "rev", "").require_complete()


def test_conditional_write() -> None:
    """Require both reviewed branches before clearing the outer conditional input."""
    host = b'script.write_text("pass" if ready else "stop()")'
    sources = {"host.py": host}
    rows = [f"host.py\t1\t{host.index(arm)}\tpython\t{sha256(arm).hexdigest()}" for arm in (b'"pass"', b'"stop()"')]
    found = embedded_inventory(sources, "rev", "\n".join(rows))
    found.require_complete()
    assert len(found.python) == 2
    for partial in rows:
        with pytest.raises(ValueError, match="unresolved"):
            embedded_inventory(sources, "rev", partial).require_complete()
    changed = host.replace(b'"stop()"', b'"stop()" + suffix')
    with pytest.raises(ValueError, match="unresolved"):
        embedded_inventory({"host.py": changed}, "rev", "\n".join(rows)).require_complete()
