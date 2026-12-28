"""Check immutable exports and the separation of evidence from publication paths."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import ablation
from utils.ablation.publication import escape
from utils.ablation.reporting import SCHEMA
from utils.stacking.statistics_identity import token


def _source(root: Path) -> Path:
    stage = root / "Stacking"
    stage.mkdir(parents=True)
    source = stage / "example_Results.csv"
    source.write_text("model_name,feature_set,execution_mode,accuracy\n=example,all,combined_files,0.5\n")
    return source


def _snapshot(folder: Path) -> Path:
    pointer = json.loads((folder / "current.json").read_text())
    snapshot = folder / "snapshots" / pointer["snapshot"]
    manifest = json.loads((snapshot / "manifest.json").read_text())
    assert pointer["schema"] == manifest["schema"] == SCHEMA
    assert token(manifest) == pointer["digest"]
    for name, digest in manifest["files"].items():
        assert sha256((snapshot / name).read_bytes()).hexdigest() == digest
    return snapshot


def test_publish_and_reconcile(tmp_path: Path, monkeypatch) -> None:
    """Read a complete cross-site publication and independently verify row provenance."""
    monkeypatch.chdir(tmp_path)
    roots = [Path("Datasets") / name for name in ("alpha_&", "two")]
    sources = [_source(root) for root in roots]
    original = [p.read_bytes() for p in sources]
    assert ablation.main(["--no-plots"]) == 0
    joint = _snapshot(Path("Datasets/ablation"))
    inventory = json.loads((joint / "Datasets.json").read_text())
    assert sum(row["observations"] for row in inventory) == 2
    assert len({row["publication"]["snapshot"] for row in inventory}) == 2
    assert "alpha&#95;&amp;" in (joint / "Summary.md").read_text()
    assert r"\_" in (joint / "Summary.tex").read_text()
    assert r"\input" not in escape(r"\input{bad}", True)
    for root, raw in zip(roots, original, strict=True):
        snapshot = _snapshot(root / "ablation")
        rows = json.loads((snapshot / "Observations.json").read_text())
        assert len(rows) == 1 and rows[0]["model_name"] == "=example" and rows[0]["accuracy"] == 0.5
        assert rows[0]["origins"][0]["digest"] == sha256(raw).hexdigest()
        with (snapshot / "Observations.csv").open(newline="") as stream:
            record = next(csv.DictReader(stream))
        assert record["model_name"] == "'=example" and record["macro_f1_score"] == ""
        assert json.loads(record["origins"]) == rows[0]["origins"]
    assert [p.read_bytes() for p in sources] == original


def test_output_protection(tmp_path: Path, monkeypatch) -> None:
    """Reject redirected output and preserve prior snapshots after publication failure."""
    monkeypatch.chdir(tmp_path)
    _source(Path("Datasets/site"))
    root = Path("Datasets/site/ablation")
    for mode in ("--dry-run", "--list-datasets", "--coverage-only", "--missing-only"):
        assert ablation.main([mode]) == 0 and not root.exists()
    root.symlink_to(tmp_path, target_is_directory=True)
    assert ablation.main([]) == 2 and not (tmp_path / "current.json").exists()
    root.unlink()
    root.mkdir()
    pointer = root / "current.json"
    pointer.write_text("{}")
    assert ablation.main([]) == 2 and pointer.read_text() == "{}"
    pointer.unlink()
    Path("config.yaml").write_text("ablation: {reporting: {export_csv: false, export_latex: false}}")
    assert ablation.main(["--no-plots"]) == 0
    before = _snapshot(root)
    assert not list(before.glob("*.csv")) and not list(before.glob("*.tex"))

    def fail(*args, **kwargs):
        raise OSError("interrupted write")

    monkeypatch.setattr("utils.ablation.reporting.write_table", fail)
    assert ablation.main(["--force"]) == 2 and _snapshot(root) == before
