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
