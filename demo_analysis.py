"""Verify and replay a declared result subset without importing experiment entry points."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import shlex
import shutil
from statistics import fmean
import sys
import tempfile
from zipfile import BadZipFile
from zlib import error as CompressionError

import yaml

from utils import provenance_options, provenance_store as store
from utils.ablation.configuration import resolve
from utils.ablation.dependencies import Snapshot
from utils.ablation.effects import class_scores
from utils.ablation.observations import SCORES
from utils.ablation.incremental import _snapshot, refresh
from utils.ablation.reporting import destination
from utils.demo_profile import ProfileLoader
from utils.demo_results import extract, manifest, read

ROOT = Path(__file__).resolve().parent
FIXTURE = ROOT / "examples/demo-analysis/manifest.json"


def options(argv: list[str]) -> tuple[Path, Path | None, Path, provenance_options.Settings]:
    """Separate replay selectors from all training and general ablation settings."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--config", action="append", help="Select a YAML profile instead of config.yaml")
    parser.add_argument("--results-manifest", action="append", help="Expected inventory and counts (default synthetic)")
    parser.add_argument(
        "--results-archive", action="append", help="Read declared CSVs from a ZIP instead of adjacent files"
    )
    parser.add_argument("--analysis-output", action="append", help="Private parent for new replay directories")
    provenance_options.add_arguments(parser)
    args = parser.parse_args(argv)
    for values in (args.config, args.results_manifest, args.results_archive, args.analysis_output):
        if values and len(set(values)) != 1:
            parser.error("Conflicting repeated input or output paths")
    config = Path(args.config[0]) if args.config else Path("config.yaml")
    shared = {}
    if args.config or config.exists():
        shared = yaml.load(config.read_text(encoding="utf8"), Loader=ProfileLoader)
        if shared is None:
            shared = {}
    if not isinstance(shared, dict):
        raise ValueError("Expected a YAML profile")
    section = shared.get("demo_analysis", {})
    if not isinstance(section, dict) or section.keys() - {"manifest", "archive", "output"}:
        raise ValueError("Expected demo_analysis.manifest, archive and output")

    def selected(values, key, default):
        value = values[0] if values else section.get(key, default)
        if not isinstance(value, str) or not value.strip() or "\0" in value:
            raise ValueError(f"Expected a path for demo_analysis.{key}")
        return Path(value).expanduser().absolute()

    source = (
        selected(args.results_manifest, "manifest", str(FIXTURE))
        if args.results_manifest or section.get("manifest") is not None
        else FIXTURE
    )
    archive = (
        selected(args.results_archive, "archive", None)
        if args.results_archive or section.get("archive") is not None
        else None
    )
    parent = selected(args.analysis_output, "output", "~/.local/state/ddos-detector/analysis")
    settings = provenance_options.resolve(shared, args)
    if not settings.enabled and settings.policy == "strict":
        raise ValueError("Strict evidence requires provenance")
    if parent.resolve().is_relative_to(ROOT) or parent == Path("/") or ".." in parent.parts:
        raise ValueError("Use a dedicated replay output directory outside the checkout")
    if settings.enabled and (
        parent.resolve().is_relative_to(settings.directory.resolve())
        or settings.directory.resolve().is_relative_to(parent.resolve())
    ):
        raise ValueError("Separate replay and provenance directories")
    return source, archive, parent, settings


def check_effects(effects: list[dict], observations: dict[str, dict]) -> None:
    """Recompute signed means from distinct, observed same-run pairs."""
    seen = set()
    for effect in effects:
        pairs = effect["pairs"]
        label = effect["label"]
        metric = effect["metric"]
        if not pairs or effect["Sample Count"] != len(pairs) or not math.isfinite(effect["Mean"]):
            raise ValueError("Invalid effect sample")
        deltas = []
        for pair in pairs:
            left, right = pair["reference"], pair["candidate"]
            key = (left, right, effect["factor"], metric, label)
            if left == right or key in seen or left not in observations or right not in observations:
                raise ValueError("Invalid effect pair")
            seen.add(key)
            values = []
            for identity in (left, right):
                row = observations[identity]
                if row["experiment_run"] != pair["run"]:
                    raise ValueError("Effect crosses run boundaries")
                if label is not None and metric != "f1_score":
                    raise ValueError("Invalid per-class effect")
                value = class_scores(row).get(label) if label is not None else row.get(metric)
                if value is None or type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("Missing effect measurement")
                values.append(value)
            deltas.append(values[1] - values[0])
        if not math.isclose(fmean(deltas), effect["Mean"], rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("Effect mean differs from measured deltas")


def check_coverage(snapshot: Snapshot, observations: dict[str, dict]) -> dict[str, int]:
    """CSV-only inputs cannot establish planned completion. Validate the whole partition."""
    coverage = snapshot.table("Experiment_Coverage")
    if (
        snapshot.table("Run_Coverage")
        or any(
            row["category"] != "unknown"
            or row["plan"] is not None
            or row["status"] != "unknown_completion"
            or not row["observations"]
            for row in coverage
        )
        or sorted(key for row in coverage for key in row["observations"]) != sorted(observations)
    ):
        raise ValueError("Inconsistent experiment coverage")
    metrics = snapshot.table("Metric_Availability")
    audit = snapshot.table("Metric_Audit")
    if (
        sorted(row["identity"] for row in audit) != sorted(observations)
        or any(row["invalid_metrics"] for row in audit)
        or sorted(row["metric"] for row in metrics) != sorted(SCORES)
    ):
        raise ValueError("Invalid metric coverage")
    missing = {name: sum(row[name] is None for row in observations.values()) for name in SCORES}
    for row in metrics:
        if row["missing"] != missing[row["metric"]] or row["available"] + row["missing"] != len(observations):
            raise ValueError("Incorrect metric missingness")
    return missing


def verify(snapshot: Snapshot, spec: dict, synthetic: bool) -> dict:
    """Verify observed totals independently of the analysis process exit status."""
    sources = snapshot.table("Source_Files")
    if (
        len(sources) != len(spec["files"])
        or {row["source"]: row["digest"] for row in sources} != spec["files"]
        or any(row["errors"] for row in sources)
    ):
        raise ValueError("Report sources differ from verified inventory")
    observations = snapshot.table("Observations")
    identities = {row["identity"]: row for row in observations}
    audits = snapshot.table("Observation_Audit")
    if len(identities) != len(observations) or any(
        row["status"] not in {"duplicate", "run_verified", "run_unknown"} or row["identity"] not in identities
        for row in audits
    ):
        raise ValueError("Invalid, conflicting or repeated observations")
    duplicates = sum(len(row["origins"]) - 1 for row in audits if row["status"] == "duplicate")
    effects = snapshot.table("Effects")
    check_effects(effects, identities)
    missing = check_coverage(snapshot, identities)
    counts = dict(
        records=sum(row["records"] for row in sources),
        observations=len(observations),
        duplicates=duplicates,
        effects=len(effects),
        missing_weighted_f1=missing["weighted_f1_score"],
    )
    if counts != spec["expected"] or counts["observations"] + duplicates != counts["records"]:
        raise ValueError(f"Unexpected replay counts {counts}")
    if synthetic:
        (effect,) = effects
        if (
            (effect["metric"], effect["factor"], effect["grade"], effect["Mean"], effect["Sample Count"])
            != ("accuracy", "augmentation", "B", 0.125, 1)
            or missing["accuracy"]
            or snapshot.table("Run_Coverage")
        ):
            raise ValueError("Synthetic reference effect or coverage mismatch")
    return dict(**counts, files=len(sources), plan_coverage="unknown", snapshot=snapshot.manifest["snapshot"])


def replay(argv: list[str]) -> dict:
    """Keep verified exports in a fresh private directory and discard only failed staging."""
    source, archive, parent, settings = options(argv)
    raw = read(source)
    spec = manifest(raw)
    synthetic = source == FIXTURE
    with store._directory(parent, create=True) as fd:
        work = Path(tempfile.mkdtemp(prefix="replay-", dir=parent))
        owner = work.lstat()
        success = False
        try:
            if not os.path.samestat(os.fstat(fd), parent.lstat()):
                raise ValueError("Replay parent replaced")
            data = work / "inputs" / "subset"
            extract(spec, source.parent, archive, data)
            profile = work / "profile.yaml"
            profile.write_text("{}\n", encoding="utf8")
            analysis = resolve(
                [
                    "--config",
                    str(profile),
                    "--dataset-path",
                    str(data),
                    "--output-dir",
                    str(work / "reports"),
                    "--no-plots",
                ]
            )
            analysis.provenance = settings
            (summary,) = refresh(analysis)
            report = destination(str(data), analysis)
            with ThreadPoolExecutor(max_workers=1) as pool:
                snapshot = _snapshot(report, pool)
            result = verify(snapshot, spec, synthetic)
            if summary["observations"] != result["observations"] or not os.path.samestat(owner, work.lstat()):
                raise ValueError("Unstable replay result")
            result.update(fixture="synthetic" if synthetic else "user-supplied", report=str(report))
            (work / "inventory.json").write_bytes(raw)
            (work / "verified.json").write_text(json.dumps(result, sort_keys=True) + "\n", encoding="utf8")
            success = True
            return result
        finally:
            if not success and os.path.samestat(owner, work.lstat()):
                shutil.rmtree(work)


if __name__ == "__main__":
    try:
        print(json.dumps(replay([*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))]), sort_keys=True))
    except (BadZipFile, CompressionError, OSError, ValueError, KeyError, RuntimeError, yaml.YAMLError) as error:
        sys.exit(f"Replay failed: {error}")
