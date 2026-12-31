"""Check source ownership independently of the reviewer archive builder."""

from pathlib import Path

import pytest

from Scripts.generated_sources import generated_sources
from Scripts.source_inventory import classify, tracked_paths


def test_generated_inputs() -> None:
    """Reject missing, redirected and stale inputs without rebuilding any artifact."""
    root = Path(__file__).resolve().parents[1]
    files = {p: (root / p).read_bytes() for p in tracked_paths(root) if classify(p) != "media"}
    origins = generated_sources(files)
    assert origins["reviewer/Makefile"] == "utils/reviewer.py:MAKE"
    assert origins["reviewer/README.md"] == "Scripts/reviewer.md"
    assert origins["reviewer/demo.py"] == "demo.py"
    diagram = origins["docs/architecture/experimental-path/index.html"]
    for path in ("demo.py", diagram, "Scripts/reviewer.sha256"):
        with pytest.raises(ValueError, match=path):
            generated_sources({k: v for k, v in files.items() if k != path})
    with pytest.raises(ValueError, match="demo.py"):
        generated_sources({**files, "demo.py": b""})
    with pytest.raises(ValueError, match="inconsistent source"):
        generated_sources({**files, diagram: files[diagram].replace(b"index.html", b"other.html")})
    viewer = "docs/architecture/experimental-path/index.html"
    with pytest.raises(ValueError, match="index.html"):
        generated_sources({**files, viewer: files[viewer] + b"<script>function extra(){}</script>"})
    generator = "utils/reviewer.py"
    changed = files[generator].replace(b"    return files", b"    files['extra.py'] = b'pass'\n    return files")
    with pytest.raises(ValueError, match="reviewer.py"):
        generated_sources({**files, generator: changed})


def test_revision_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept only reviewed pin files and retain independent artifact and checkout checks."""
    from hashlib import sha256

    from Scripts import generated_sources as evidence

    root = Path(__file__).resolve().parents[1]
    files = {p: (root / p).read_bytes() for p in tracked_paths(root) if classify(p) != "media"}
    origins = generated_sources(files)
    assert generated_sources(files, revision=True) == origins
    module = "Scripts/generated_pins.py"
    checker = "Scripts/generated_sources.py"
    for path in (checker, module, "utils/reviewer.py", "docs/architecture/experimental-path/index.html"):
        with pytest.raises(ValueError, match=path):
            generated_sources({k: v for k, v in files.items() if k != path}, revision=True)
        with pytest.raises(ValueError, match=path):
            generated_sources({**files, path: b""}, revision=True)

    for value in (files[module] * 2, b"raise AssertionError", files[module].replace(b"VIEWER", b"OTHER")):
        with pytest.raises(ValueError, match="unreviewed"):
            generated_sources({**files, module: value}, revision=True)
    for value in (b"(", b"if False:\n    from Scripts import generated_pins", b"raise AssertionError"):
        with pytest.raises(ValueError, match=checker):
            generated_sources({**files, checker: value}, revision=True)

    current = evidence._checkout_pins(files)
    with monkeypatch.context() as later:
        later.setattr(evidence.generated_pins, "VIEWER", "0" * 64)
        assert generated_sources(files, revision=True) == origins
        with pytest.raises(ValueError, match="checkout evidence"):
            generated_sources(files)
        later.setattr(evidence, "_CURRENT_DIGEST", "1" * 64)
        assert generated_sources(files, revision=True) == origins
    with pytest.raises(ValueError, match="checkout evidence"):
        generated_sources({**files, module: files[module] + b" "})

    legacy = b"raise AssertionError"
    digest = sha256(legacy).hexdigest()
    monkeypatch.setitem(evidence._INLINE, digest, current)
    files[checker] = legacy
    with pytest.raises(ValueError, match="duplicate"):
        generated_sources(files, revision=True)
    standalone = files.pop(module)
    assert generated_sources(files, revision=True) == origins
    monkeypatch.setitem(evidence._INLINE, digest, ("0" * 64, current[1]))
    with pytest.raises(ValueError, match="index.html"):
        generated_sources(files, revision=True)
    assert generated_sources({**files, module: standalone}) == origins
    files[checker] += b" "
    with pytest.raises(ValueError, match=module):
        generated_sources(files, revision=True)
