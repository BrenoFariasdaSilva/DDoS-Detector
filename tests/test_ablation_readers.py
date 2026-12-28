"""Compare bounded archive and directory evidence without executing any stored objects."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from utils.ablation.archives import read_archive
from utils.ablation.discovery import discover
from utils.ablation.readers import Limits, decode, read_directory

CACHE = "Stacking/Cache_Results/Cache-X_Results_Run_37.csv"
CSV = b"model_name,feature_set,execution_mode,accuracy\nunknown,custom,combined_files,0.85\n"


def test_archive_directory_parity(tmp_path: Path) -> None:
    """Preserve paths, backup roles, unknown factor names, raw values and hashes."""
    archive = tmp_path / "results.zip"
    root = tmp_path / "site"
    sources = {
        CACHE: CSV,
        CACHE + ".bak": CSV,
        "Stacking/Results.csv": CSV,
        "Stacking/Statistics/Within_Runs/Observations.csv": CSV,
        "Stacking/Models/object.pkl": b"unreadable",
        "Stacking/Dashboard_Plans/plan.json": b'{"plan_kind":"grid","records":[]}',
        "raw.csv": b"irrelevant",
    }
    with ZipFile(archive, "w", ZIP_DEFLATED) as handle:
        for name, payload in sources.items():
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)
            handle.writestr("site/" + name, payload)
    directory = {a.source: a for a in read_directory(root, discover([root]).datasets[root])}
    zipped = {a.source: a for a in read_archive(archive)}
    assert directory.keys() == zipped.keys()
    assert {a.kind for a in directory.values()} == {"cache", "backup_cache", "consolidated", "derived", "plan"}
    for name, member in zipped.items():
        assert member.dataset == f"{archive}!/site"
        assert member.digest == directory[name].digest
        assert member.records == directory[name].records
    assert directory[CACHE].records[0][1]["accuracy"] == "0.85"
    assert directory[CACHE].priority < directory["Stacking/Results.csv"].priority


@pytest.mark.parametrize("unsafe", ["../outside.csv", "/tmp/file.csv", "D:/file.csv", "folder\\bad", CACHE.upper()])
def test_unsafe_archive_is_rejected_before_first_record(tmp_path: Path, unsafe: str) -> None:
    """Reject ambiguous names and traversal even after a valid member."""
    path = tmp_path / "unsafe.zip"
    with ZipFile(path, "w") as handle:
        handle.writestr(CACHE, CSV)
        handle.writestr(unsafe, CSV)
    with pytest.raises(ValueError, match="Unsafe"):
        next(read_archive(path))


def test_bounded_inputs(tmp_path: Path) -> None:
    """Reject oversize, linked, malformed, binary and unknown inputs explicitly."""
    path = tmp_path / "large.zip"
    with ZipFile(path, "w") as handle:
        handle.writestr(CACHE, CSV)
    with pytest.raises(ValueError, match="limit"):
        next(read_archive(path, Limits(member_bytes=12)))
    link = tmp_path / "unsafe_Results.csv"
    link.symlink_to(path)
    assert next(read_directory(tmp_path, [Path(link.name)])).errors
    for data in (b"x,x\n1,2", b'key\n"broken', b"\x00", b"unknown\nvalue"):
        assert decode("test", Path(CACHE), data, Limits()).errors
    partial = decode("test", Path(CACHE), CSV + b"short,row", Limits())
    assert partial.errors and len(partial.records) == 1
    for data in (b'{"a":1,"a":2}', b'{"b":NaN}', b"[1]"):
        assert decode("test", Path("event.json"), data, Limits()).errors


@pytest.mark.parametrize(
    "name,data,expected",
    [
        ("PCA_Results.csv", b"model,test_accuracy\nA,0.75", "evaluation"),
        ("training.json", b'{"model":"custom","accuracy":0.5}', "evaluation"),
        ("trial.json", b'{"index":0,"params":{},"metrics":{}}', "trial"),
        ("history.json", b'{"steps":[0],"loss_G":[1]}', "generator_history"),
        ("importance.csv", b"feature,importance\nx,2", "importance"),
        ("matrix.csv", b"true_label,x\nx,1", "matrix"),
        ("normalized.csv", b"true_label,x\nx,1", "normalized_matrix"),
        ("Data_Separability/S.csv", b"metric,value\na,1", "context"),
        ("model-features.json", b'["a","b"]', "metadata"),
        ("rows.csv", b"id,score\n", "empty"),
    ],
)
def test_evidence_roles(name: str, data: bytes, expected: str) -> None:
    """Keep contextual records distinct from classifier measurements."""
    assert decode("test", Path(name), data, Limits()).kind == expected


@pytest.mark.parametrize(
    "name,payload,number",
    [
        (CACHE, CSV + b'"unfinished', 3),
        ("results.jsonl", b'{"model":"m","accuracy":0.7}\n{"model":', 2),
    ],
)
def test_incomplete_writes_preserve_complete_prefix(name: str, payload: bytes, number: int) -> None:
    """Retain completed measurements and identify the first unreadable record."""
    result = decode("test", Path(name), payload, Limits())
    assert len(result.records) == 1
    assert result.errors[0].startswith(f"Record {number} ")


def test_quarantine_mixed_evidence_roles() -> None:
    """A plan following a measurement must never become a second measurement."""
    result = decode(
        "test", Path("results.json"), b'[{"model":"m","accuracy":0.7},{"plan_kind":"grid","records":[]}]', Limits()
    )
    assert result.kind == "invalid"
    assert not result.records
    assert result.errors == ("Mixed evidence roles at record 2",)
