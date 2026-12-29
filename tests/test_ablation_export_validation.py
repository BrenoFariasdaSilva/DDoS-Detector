"""Independently verify local JSON publications without reopening source experiments.

Run `python tests/test_ablation_export_validation.py ROOT` on a trusted, isolated
output parent with the default JSON and CSV exports. The verifier prints aggregate
counts only. It checks recorded arithmetic, not the validity of the original split.
"""

from collections import Counter
import csv
from hashlib import file_digest, sha256
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean
from typing import Any

import pytest

Row = dict[str, Any]


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _score(row: Row, metric: str, label: str | None) -> float:
    if label is None:
        return float(row[metric])
    _check(metric == "f1_score", "Unexpected class metric")
    scores = [entry["f1_score"] for entry in row["per_class_f1_scores"] if str(entry["class_label"]) == label]
    _check(len(scores) == 1, "Ambiguous class identity")
    return float(scores[0])


def verify_effects(records: list[Row], effects: list[Row]) -> int:
    """Resolve reported pairs and independently recompute each signed group mean."""
    index = {row["identity"]: row for row in records}
    _check(len(index) == len(records), "Repeated observation identity")
    count = 0
    for effect in effects:
        deltas = []
        pairs = set()
        for pair in effect["pairs"]:
            left, right = pair["reference"], pair["candidate"]
            _check(left != right and (left, right) not in pairs, "Repeated or self pair")
            pairs.add((left, right))
            a, b = index[left], index[right]
            _check(a["experiment_run"] == b["experiment_run"] == pair["run"], "Different runs")
            metric, label = effect["metric"], effect["label"]
            if metric.endswith("_s"):
                _check(bool(a["Hardware"]) and a["Hardware"] == b["Hardware"], "Inconsistent timing hardware")
            deltas.append(_score(b, metric, label) - _score(a, metric, label))
        _check(len(deltas) == effect["Sample Count"] > 0, "Inconsistent sample count")
        _check(isclose(mean(deltas), effect["Mean"], rel_tol=1e-12, abs_tol=1e-13), "Incorrect effect mean")
        count += len(deltas)
    return count


def _snapshot(pointer: Path) -> tuple[Path, Row, Row]:
    record = json.loads(pointer.read_bytes())
    version = record["snapshot"]
    _check(bool(re.fullmatch("[0-9a-f]{32}", version)), "Invalid version")
    folder = pointer.parent / record["locator"]["directory"]
    manifest = json.loads((folder / "manifest.json").read_bytes())
    encoded = json.dumps(manifest, sort_keys=True, allow_nan=False).encode()
    _check(sha256(encoded).hexdigest() == record["digest"], "Manifest mismatch")
    _check(record["schema"] == manifest["schema"] == "ablation-v1" and version == manifest["snapshot"], "Wrong version")
    for name, digest in manifest["files"].items():
        _check(Path(name).name == name and not (folder / name).is_symlink(), "Unexpected export path")
        with (folder / name).open("rb") as stream:
            _check(file_digest(stream, "sha256").hexdigest() == digest, "Corrupt export")
    for name, spec in manifest["tables"].items():
        _check(bool(re.fullmatch("[A-Za-z0-9_]+", name)), "Unexpected table name")
        for suffix in (".json", ".csv"):
            _check(name + suffix in manifest["files"], "Both JSON and CSV required")
        data = json.loads((folder / (name + ".json")).read_bytes())
        with (folder / (name + ".csv")).open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            _check(reader.fieldnames == spec["columns"], "Unexpected CSV columns")
            _check(sum(1 for _ in reader) == len(data) == spec["rows"], "Unexpected record count")
    return folder, manifest, record


def verify(root: Path) -> dict[str, int]:
    """Check fresh exports, avoiding double counting the combined summary."""
    previous = csv.field_size_limit(32 * 1024 * 1024)
    try:
        return _verify(root)
    finally:
        csv.field_size_limit(previous)


def _verify(root: Path) -> dict[str, int]:
    pointers = sorted(p for p in root.rglob("current.json") if p.parent.name != "resources")
    _check(bool(pointers), "No reports found")
    totals = dict(datasets=0, observations=0, effects=0, differences=0, exports=0)
    selected = {}
    joint = []
    individual: Counter[bytes] = Counter()
    combined: Counter[bytes] = Counter()
    compare_effects = True
    local_records: list[Row] = []
    shared_effects: list[Row] = []
    for pointer in pointers:
        folder, manifest, record = _snapshot(pointer)
        totals["exports"] += len(manifest["files"])
        sites = manifest["datasets"]
        linked = any("publication" in site for site in sites)
        standalone = manifest["settings"]["reporting"].get("individual_reports") is False
        mode = manifest["settings"]["reporting"].get("combined_report_mode", "standard")
        if linked and mode in ("compact", "index"):
            _check(
                "Effects" not in manifest["tables"] and "Observations" not in manifest["tables"],
                "Duplicated local tables",
            )
            if mode == "compact" and manifest["settings"]["studies"]["cross_dataset"]:
                details = json.loads((folder / "Cross_Dataset_Effects.json").read_bytes())
                summaries = json.loads((folder / "Cross_Dataset_Summary.json").read_bytes())
                for detail, summary in zip(details, summaries, strict=True):
                    _check(len(detail["means"]) == summary["dataset_count"] >= 2, "Invalid dataset count")
                    _check(isclose(mean(detail["means"].values()), summary["mean_delta"]), "Incorrect shared effect")
            compare_effects = False
            joint.extend(sites)
            continue
        effects = json.loads((folder / "Effects.json").read_bytes())
        subsets = manifest["settings"].get("cross_dataset", {}).get("publish_individual_subsets", True)
        signatures = (
            sha256(
                json.dumps(
                    row if subsets else {k: v for k, v in row.items() if k != "inference"},
                    sort_keys=True,
                    allow_nan=False,
                ).encode()
            ).digest()
            for row in effects
        )
        if standalone:
            _check(mode == "full", "Independent arithmetic verification requires observations")
            records = json.loads((folder / "Observations.json").read_bytes())
            _check(len(records) == sum(site["observations"] for site in sites), "Full observation count mismatch")
            totals["datasets"] += len(sites)
            totals["observations"] += len(records)
            totals["effects"] += len(effects)
            totals["differences"] += verify_effects(records, effects)
            continue
        if linked:
            if mode == "full":
                records = json.loads((folder / "Observations.json").read_bytes())
                _check(len(records) == sum(site["observations"] for site in sites), "Full observation count mismatch")
                verify_effects(records, effects)
            if not subsets:
                shared_effects.extend(effects)
            combined.update(signatures)
            joint.extend(sites)
            continue
        (site,) = manifest["datasets"]
        _check(site["dataset"] not in selected, "Repeated dataset")
        selected[site["dataset"]] = record
        records = json.loads((folder / "Observations.json").read_bytes())
        individual.update(signatures)
        _check(len(records) == site["observations"], "Observation count mismatch")
        totals["datasets"] += 1
        if not subsets:
            local_records.extend(records)
        totals["observations"] += len(records)
        totals["effects"] += len(effects)
        totals["differences"] += verify_effects(records, effects)
    _check(totals["datasets"] > 0, "No observation reports")
    if joint:
        if shared_effects:
            verify_effects(local_records, shared_effects)
            _check(individual <= combined, "Missing local effects")
        elif compare_effects:
            _check(individual == combined, "Combined effects differ")
        _check(len(joint) == len(selected), "Missing datasets")
        _check({row["dataset"]: row["publication"] for row in joint} == selected, "Mixed snapshots")
    return totals


def test_independent_effect_check() -> None:
    """Reject wrong sign, repeated measurements and incompatible runs."""
    records = [dict(identity=name, experiment_run=19, accuracy=value) for name, value in (("r", 0.5), ("c", 0.75))]
    pair = dict(reference="r", candidate="c", run=19)
    effect = {"pairs": [pair], "Sample Count": 1, "metric": "accuracy", "label": None, "Mean": 0.25}
    assert verify_effects(records, [effect]) == 1
    for bad in (dict(Mean=-0.25), dict(pairs=[pair, pair]), dict(pairs=[dict(pair, run=8)])):
        with pytest.raises(ValueError):
            verify_effects(records, [effect | bad])


def test_verify_export_integrity(tmp_path: Path, monkeypatch) -> None:
    """Check a fresh joint report, reject corruption and restore CSV parser limits."""
    import ablation

    monkeypatch.chdir(tmp_path)
    for site in ("one", "two"):
        directory = tmp_path / "Datasets" / site / "Stacking"
        directory.mkdir(parents=True)
        (directory / "example_Results.csv").write_text(
            "model_name,feature_set,execution_mode,accuracy\nProbe,All,combined_files,0.5\n"
        )
    root = tmp_path / "exports"
    with pytest.raises(ValueError, match="No reports"):
        verify(root)
    assert ablation.main(["--output-dir", str(root), "--no-plots"]) == 0
    previous = csv.field_size_limit()
    totals = verify(root)
    assert totals["datasets"] == totals["observations"] == 2 and not totals["differences"]
    next(root.rglob("Effects.json")).write_text("damaged")
    with pytest.raises(ValueError, match="Corrupt export"):
        verify(root)
    assert csv.field_size_limit() == previous


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(verify(parser.parse_args().root)))
