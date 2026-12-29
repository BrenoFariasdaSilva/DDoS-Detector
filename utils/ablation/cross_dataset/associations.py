"""Relate recorded dataset descriptors to compatible within-dataset changes."""

from argparse import Namespace
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
from scipy.stats import kendalltau, rankdata

from utils.augmentation_ablation import holm
from utils.stacking.statistics_analysis import DIRECTIONS
from utils.stacking.statistics_identity import token
from utils.stacking.statistics_summary import finite_number

from ..effects import Record
from ..observations import Result
from ..readers import Artifact

TABLE = "CD16_Dataset_Associations"
FEATURES = (
    "samples",
    "features",
    "classes",
    "minority_fraction",
    "size_gb",
    "original_num_rows",
    "original_num_features",
)


def _count(value: object) -> int | None:
    text = str(value).strip()
    if re.fullmatch(r"[1-9][0-9]{0,14}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,4}", text):
        return int(text.replace(",", ""))
    return None


def descriptors(artifacts: list[Artifact]) -> dict[str, Record]:
    """Read per-file Dataset Descriptor rows only. Never reconstruct missing inputs."""
    found: dict[str, list[Record]] = defaultdict(list)
    for a in artifacts:
        if a.kind != "context" or a.errors or Path(a.source).name.lower().startswith("cross_"):
            continue
        for number, row in a.records:
            name = row.get("Dataset Name")
            if not isinstance(name, str) or not name or "Number of Samples" not in row:
                continue
            samples = _count(row.get("Number of Samples"))
            fields: Record = dict(samples=samples, features=_count(row.get("Number of Features")))
            for k in ("original_num_rows", "original_num_features"):
                fields[k] = _count(row.get(k))
            size = finite_number(row.get("Size (GB)"))
            fields["size_gb"] = size if size and size > 0 else None
            labels = [s.strip() for s in str(row.get("Classes") or "").split(",")]
            if all(labels) and len(set(labels)) == len(labels):
                fields["classes"] = len(labels)
                parts = re.findall(
                    r"(?:^|,\s*)([^,:]+):\s*(\d{1,15})\s*\([\d.]+%\)", str(row.get("Class Distribution"))
                )
                counts = {k.strip(): int(v) for k, v in parts}
                if (
                    samples
                    and set(counts) == set(labels)
                    and len(parts) == len(labels)
                    and sum(counts.values()) == samples
                ):
                    fields["minority_fraction"] = min(counts.values()) / samples
            found[name].append(dict(values=fields, source=a.source, digest=a.digest, row=number))
    return {name: rows[0] for name, rows in found.items() if len(rows) == 1}


def _rho(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(rankdata(x).astype(float), rankdata(y).astype(float))[0, 1])


def _analyze(row: Record, minimum: int, enabled: bool) -> None:
    """Keep the site-level scatter descriptive and guard source-level rank inference."""
    points = row["points"]
    if len(points) < 2:
        row.update(status="insufficient matched descriptors")
        return
    x, y = (np.array([p[k] for p in points], dtype=float) for k in ("value", "improvement"))
    if not np.ptp(x) or not np.ptp(y):
        row.update(status="constant characteristic or effect")
        return
    rho = _rho(x, y)
    tau = kendalltau(x, y)
    row.update(spearman=rho, kendall_tau_b=float(tau.statistic), status="descriptive")
    if (
        not enabled
        or row["grade"] != "A"
        or row["compatibility"] != "exact"
        or not all(p["validation"] for p in points)
    ):
        row["reason"] = "requires enabled verified exact validation"
        return
    for key in ("unit", "fingerprint"):
        labels = {p[key] for p in points}
        if not all(labels) or len(labels) != len(points):
            row["reason"] = "unverified independence"
            return
    if len(points) < minimum:
        row["reason"] = "insufficient independent sources"
        return
    # Deterministic, two-sided permutation test. Sampled permutations use a plus-one correction.
    rng = np.random.default_rng(42)
    a = rankdata(x) - (len(x) + 1) / 2
    b = rankdata(y) - (len(y) + 1) / 2
    observed = abs(a @ b)
    count = sum(int(abs(a @ rng.permutation(b)) >= observed) for _ in range(9999))
    estimates = [
        _rho(np.delete(x, i), np.delete(y, i))
        for i in range(len(x))
        if np.ptp(np.delete(x, i)) and np.ptp(np.delete(y, i))
    ]
    row.update(
        status="exploratory",
        spearman_p=(1 + count) / 10000,
        sensitivity_range=[min(estimates), max(estimates)] if estimates else None,
        omissions_evaluable=len(estimates),
    )


def associations(
    shared: list[Record],
    observations: dict[str, Result],
    sources: dict[str, dict[str, Record]],
    units: Record,
    options: Namespace,
) -> list[Record]:
    """Compare each characteristic separately and adjust all tested designs together."""
    rows = []
    minimum = max(
        options.policy.minimum_sources, options.config["cross_dataset"]["associations"]["minimum_independent_sources"]
    )
    for item in shared:
        matches = {}
        for site, pairs in item["pairs"].items():
            records = [observations[p[key]].row for p in pairs for key in ("reference", "candidate")]
            names = {r.get("dataset") for r in records}
            if len(names) != 1:
                continue
            name = next(iter(names))
            if not isinstance(name, str):
                continue
            descriptor = sources[site].get(name)
            if not descriptor:
                continue
            hashes = {str(r.get("dataset_sha256") or "").lower() for r in records}
            sign = -1 if DIRECTIONS.get(item["metric"]) == "lower" else 1
            matches[site] = dict(
                dataset=site,
                name=name,
                unit=units.get(site),
                fingerprint=next(iter(hashes)) if len(hashes) == 1 else None,
                validation=all(r.get("evaluation_population") == "real_validation" for r in records),
                improvement=sign * item["means"][site],
                descriptor=descriptor,
            )
        for feature in FEATURES:
            points = [
                dict(p, value=p["descriptor"]["values"][feature])
                for p in matches.values()
                if p["descriptor"]["values"].get(feature) is not None
            ]
            row = dict(
                design=token(item["design"]),
                datasets=sorted(item["means"]),
                metric=item["metric"],
                grade=item["grade"],
                compatibility=item["compatibility"],
                characteristic=feature,
                points=points,
                missing=sorted(set(item["means"]) - {p["dataset"] for p in points}),
            )
            _analyze(row, minimum, options.inference_enabled)
            rows.append(row)
    tested = [row for row in rows if "spearman_p" in row]
    for row, p in zip(tested, holm([r["spearman_p"] for r in tested]), strict=True):
        row["spearman_holm"] = p
    return rows or [
        dict(
            datasets=sorted(sources),
            status="no compatible designs",
            descriptor_counts={k: len(v) for k, v in sources.items()},
        )
    ]
