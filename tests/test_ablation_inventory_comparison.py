"""Offline reconciliation against bounded manifest declarations, never archive contents."""

import json
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

import ablation
from utils.ablation import inventory_comparison as comparison
from utils.ablation.configuration import resolve
from utils.ablation.readers import Limits

MODE = "--compare-inventories"


def manifest(**changes):
    return (
        dict(
            mode="results-only",
            selected=["A"],
            prepared_utc="2026-12-21T02:30:00+02:00",
            revision="1" * 40,
            sha256="a" * 64,
            included={"A/table.csv": entry()},
            excluded={},
        )
        | changes
    )


def entry(value="1", size=12):
    return dict(size=size, sha256=value * 64)


def save(path, data):
    path.write_text(json.dumps(data), encoding="utf8")
    return path


def test_differences_and_scope(tmp_path):
    a = save(
        tmp_path / "a.json",
        manifest(
            included={
                "A/table.csv": entry(),
                "A/local": entry(),
                "A/changed": entry(),
                "A/private": entry(),
                "L/extra": entry(),
            },
            selected=["A", "L"],
            excluded={"A/new": dict(size=2, reason="policy")},
        ),
    )
    b = save(
        tmp_path / "b.json",
        manifest(
            included={
                "A/table.csv": entry(),
                "A/pub": entry(),
                "A/changed": entry("2"),
                "A/new": entry(),
                "P/extra": entry(),
            },
            sha256="b" * 64,
            selected=["P", "A"],
            excluded={"A/private": dict(size=12, reason="review"), "A/old\nfile": dict(size=0, reason="ignored")},
        ),
    )
    result = comparison.compare(a, b, Limits())
    assert result["counts"] == dict(
        matched=1,
        local_only=1,
        publication_only=1,
        changed=1,
        excluded_locally=1,
        excluded_from_publication=1,
        outside_shared_scope=2,
    )
    assert result["shared_scopes"] == ["A"]
    assert result["differences"][0]["publication_sha256"] == "2" * 64
    assert result["local"]["prepared_utc"] == "2026-12-21T00:30:00+00:00"
    assert result["local"]["manifest_sha256"] != result["publication"]["manifest_sha256"]
    assert result["publication"]["revision"] == "1" * 40
    assert set(tmp_path.iterdir()) == {a, b}


@pytest.mark.parametrize(
    "changes",
    [
        dict(selected=["A", "a"]),
        dict(selected=["B"]),
        dict(mode="full"),
        dict(revision="bad"),
        dict(prepared_utc="2026-12-21"),
        dict(started_utc="2027-01-01T00:00:00Z"),
        dict(sha256="z" * 64),
        dict(included={"A/a": entry(), "A/A": entry()}),
        dict(included={"A/../b": entry()}),
        dict(included={"A/x": entry(size=True)}),
        dict(included={"A/x": entry("x")}),
        dict(excluded={"A/table.csv": dict(size=1, reason="duplicate")}),
        dict(excluded={"A/m": dict(size=1)}),
        dict(excluded=None),
        dict(parts=[]),
        dict(archive="x.tar.zst", format="tar.zst", parts=[dict(name="x.tar.zst", **entry())]),
        dict(archive="x.tar.zst", format="tar.zst", parts=[dict(name="x.tar.zst.part002", **entry("a"))]),
    ],
)
def test_malformed_or_partial(tmp_path, changes):
    path = save(tmp_path / "a.json", manifest(**changes))
    with pytest.raises(ValueError, match="Invalid results-only"):
        comparison.compare(path, path, Limits())


def test_partial_and_disjoint_scopes(tmp_path):
    a = save(
        tmp_path / "a.json",
        manifest(
            archive="x.tar.zst",
            format="tar.zst",
            parts=[dict(name=f"x.tar.zst.part{i:03}", **entry(str(i))) for i in (1, 2)],
        ),
    )
    b = save(tmp_path / "b.json", manifest(sha256="b" * 64, selected=["B"], included={}))
    report = comparison.compare(a, b, Limits())
    assert report["shared_scopes"] == [] and report["counts"] == {"outside_shared_scope": 1}
    assert report["local"]["declared_parts"] == 2
    assert comparison.compare(b, b, Limits())["counts"] == {}


def test_limits_and_conflicts(tmp_path):
    a = save(tmp_path / "a.json", manifest())
    b = save(tmp_path / "b.json", manifest(included={}))
    with pytest.raises(ValueError, match="same archive"):
        comparison.compare(a, b, Limits())
    save(b, manifest(included={"A/table.csv": entry(size=0)}, sha256="2" * 64))
    with pytest.raises(ValueError, match="sizes"):
        comparison.compare(a, b, Limits())
    with pytest.raises(ValueError, match="byte limit"):
        comparison.compare(a, a, Limits(member_bytes=32))
    b.write_text('{"mode": "results-only", "mode": "results-only",' + a.read_text()[1:])
    with pytest.raises(ValueError, match="Invalid"):
        comparison.compare(a, b, Limits())


def test_make_yaml_and_cli(tmp_path, monkeypatch, capsys):
    root = Path(ablation.__file__).parent
    monkeypatch.chdir(tmp_path)
    a = save(Path("one file.json"), manifest())
    b = save(Path("two ; files.json"), manifest())
    config = Path("settings.yaml")
    config.write_text(
        yaml.safe_dump(
            dict(
                ablation=dict(
                    inventory=dict(local_inventory=str(a), publication_inventory=str(b), inventory_output="out.json")
                )
            )
        )
    )
    opts = ["--config", str(config)]
    assert ablation.main([MODE, *opts]) == 0
    out = Path("out.json")
    raw = out.read_bytes()
    assert json.loads(raw)["counts"] == {"matched": 1}
    assert ablation.main([MODE, *opts]) == 2 and out.read_bytes() == raw
    assert ablation.main([MODE, *opts, "--inventory-output", "-"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(raw)
    assert ablation.main([MODE, *opts, "--inventory-output", str(a)]) == 2
    assert json.loads(a.read_text()) == manifest()
    assert ablation.main([MODE]) == 2
    assert ablation.main(["--local-inventory", str(a)]) == 2
    options = resolve([MODE, *opts, "--publication-inventory", str(a), "--local-inventory", str(b)])
    assert options.publication_inventory == a and options.local_inventory == b
    assert "inventory" not in options.config
    args = '--config settings.yaml --local-inventory "one file.json" --publication-inventory "two ; files.json"'
    # The isolated working directory contains only the supplied manifests and configuration.
    monkeypatch.setenv("PYTHONPATH", str(root))
    proc = subprocess.run(
        [
            "make",
            "-f",
            str(root / "Makefile"),
            "ablation-compare",
            f"PYTHON={sys.executable}",
            f'ARGS={args} --inventory-output "new report.json"',
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert Path("new report.json").read_bytes() == raw


def test_changed_input_and_links(tmp_path, monkeypatch):
    a = save(tmp_path / "a.json", manifest())
    link = tmp_path / "link.json"
    link.symlink_to(a)
    with pytest.raises(OSError):
        comparison.compare(link, a, Limits())
    with pytest.raises(OSError):
        comparison._save(link, b"")
    with pytest.raises(ValueError):
        comparison._save(tmp_path / "a.csv", b"")
    with pytest.raises(ValueError):
        comparison.compare(tmp_path / "archive.tar.zst", a, Limits())
    monkeypatch.setattr(comparison, "_checksum", lambda *_: "0" * 64)
    with pytest.raises(ValueError, match="changed"):
        comparison.compare(a, a, Limits())
    assert not list(tmp_path.glob(".comparison-*"))


def test_reject_conflicting_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="Conflicting paths"):
        resolve([MODE, "--local-inventory", "a.json", "--local-inventory", "b.json"])


def test_contradictory_lengths_and_parts(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save(a, manifest())
    save(b, manifest(sha256="b" * 64, included={"A/renamed": entry(size=1)}))
    with pytest.raises(ValueError, match="sizes"):
        comparison.compare(a, b, Limits())

    def parts(*hashes, size=12):
        return manifest(
            format="tar.zst",
            archive="x.tar.zst",
            parts=[dict(name=f"x.tar.zst.part{i:03}", **entry(value, size=size)) for i, value in enumerate(hashes, 1)],
        )

    save(a, parts("5", "6"))
    for bad in (parts("5", "7"), parts("3", "4", size=10)):
        save(b, bad)
        with pytest.raises(ValueError, match="Contradictory"):
            comparison.compare(a, b, Limits())
