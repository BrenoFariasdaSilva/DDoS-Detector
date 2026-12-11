"""Bounded, read-only observation sources for methodology comparisons."""

import json
import hashlib
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

from Dashboards.readers import ArtifactError, parse_artifact_table, read_bytes, safe_path
from Dashboards.provenance import verified_member
from Dashboards.research.identity import canonical_observations
from utils.stacking.statistics_provenance import observation_variant
from Dashboards.research.observation_snapshot import complete_observation_frame
from utils.stacking.statistics_cache import parse_logical_run_filename

MAX_SOURCE_ROWS = 150_000
CACHE_SUFFIX = "-Stacking_Classifiers_Results.csv"


def _cache_member(path):
    """Accept only direct producer cache CSVs, including the legacy unsuffixed name."""
    if path.parent.name.casefold() != "cache_results":
        return None
    parsed = parse_logical_run_filename(path.name)
    if parsed is None or parsed[2] != path.name or not parsed[0].endswith(CACHE_SUFFIX):
        return None
    return parsed


def source_options(artifacts):
    """Offer one verified report or one primary cache family at a time."""
    options = []
    seen = set()
    for artifact in artifacts:
        if artifact.producer != "stacking" or artifact.kind != "csv":
            continue
        path = PurePosixPath(artifact.path)
        if path.name == "Observations.csv" and "statistics" in {part.lower() for part in path.parts}:
            options.append((f"Verified report: {artifact.path}", artifact.path, "export"))
        elif "cache_results" in {part.lower() for part in path.parts}:
            parsed = _cache_member(path)
            if parsed is None:
                continue
            family = (str(path.parent), parsed[0])
            if family not in seen:
                seen.add(family)
                options.append((f"Active cache: {path.parent / parsed[0]}", artifact.path, "cache"))
    return sorted(options, key=lambda option: (option[2] != "export", option[0]))


def _identity(row):
    """Use explicit producer identity where present; otherwise require its persisted fields."""
    if row.get("identity"):
        identity = json.loads(row["identity"])
        if isinstance(identity, list) and len(identity) == 8 and all(isinstance(item, str) for item in identity):
            return identity
        raise ArtifactError("Invalid persisted cache identity")
    required = ("execution_mode", "data_source", "experiment_mode", "feature_set", "model_name", "hyperparameter_mode")
    if any(not row.get(name) for name in required):
        raise ArtifactError("Cache row lacks canonical identity metadata")
    mode = row["hyperparameter_mode"]
    hp = {"Default Hyperparameters": "default", "Optimized Hyperparameters": "optimized"}.get(mode, mode)
    if hp not in {"default", "optimized"}:
        raise ArtifactError("Unknown hyperparameter mode")
    ratio = "0.0" if row["experiment_mode"] == "original_only" else row.get("augmentation_ratio", "")
    try:
        float(ratio)
    except ValueError as exc:
        raise ArtifactError("Invalid augmentation ratio") from exc
    attacks = row.get("attack_types_combined", "")
    if not attacks:
        raise ArtifactError("Cache row lacks attack scope metadata")
    decoded = json.loads(attacks)
    if not isinstance(decoded, list):
        raise ArtifactError("Invalid attack scope")
    attack_key = json.dumps(sorted(map(str, decoded))) if decoded else "None"
    return [
        row["execution_mode"],
        row["data_source"],
        row["experiment_mode"],
        ratio,
        attack_key,
        hp,
        row["feature_set"],
        row["model_name"],
    ]


def load_source(root, relative_path):
    """Load a complete verified export or one bounded active cache family."""
    result = load_source_with_audit(root, relative_path)
    errors = [item for item in result["audit"] if item.get("severity") != "warning"]
    if errors:
        raise ArtifactError(errors[0]["reason"])
    return result["rows"]


def load_source_with_audit(root, relative_path):
    """Retain valid cache observations and explain excluded rows and files."""
    selected_file = safe_path(root, relative_path)
    selected = PurePosixPath(relative_path)
    if selected.name == "Observations.csv" and "statistics" in {part.lower() for part in selected.parts}:
        statistics_index = next(index for index, part in enumerate(selected.parts) if part.casefold() == "statistics")
        manifest = Path(*selected.parts[: statistics_index + 1], "Manifest.csv").as_posix()
        verified = verified_member(root, manifest, relative_path)
        export_rows = complete_observation_frame(verified, relative_path).to_dict("records")
        export_audit = []
        statistics = next((parent for parent in selected_file.parents if parent.name.casefold() == "statistics"), None)
        cache = (
            statistics.parent / "Cache_Results" if statistics is not None else selected_file.parent / "Cache_Results"
        )
        if cache.is_dir() and not cache.is_symlink():
            newer = [
                path.name
                for path in cache.iterdir()
                if _cache_member(PurePosixPath(path)) is not None
                and path.lstat().st_mtime_ns > selected_file.stat().st_mtime_ns
            ]
            if newer:
                export_audit.append(
                    {
                        "source_artifact": relative_path,
                        "source_row": None,
                        "reason": f"Potentially stale export: {len(newer)} newer active cache files",
                        "severity": "warning",
                    }
                )
        return {
            "rows": export_rows,
            "audit": export_audit,
            "source_kind": "export",
            "source_digests": {relative_path: hashlib.sha256(verified).hexdigest()},
        }
    parsed = _cache_member(selected)
    if parsed is None:
        raise ArtifactError("Select a supported observation source")
    family = parsed[0]
    directory = selected_file.parent
    rows: list[dict[str, Any]] = []
    audit: list[dict] = []
    seen: dict[tuple, dict] = {}
    conflicts = set()

    def members():
        return [
            path
            for path in sorted(directory.iterdir())
            if (member := _cache_member(PurePosixPath(path))) is not None
            and member[0] == family
            and member[2] == path.name
        ]

    def fingerprint(paths):
        return [(path.name, info.st_ino, info.st_size, info.st_mtime_ns) for path in paths for info in (path.lstat(),)]

    files = members()
    before = fingerprint(files)
    digests = {}
    for path in files:
        member = _cache_member(PurePosixPath(path))
        assert member is not None
        relative = (selected.parent / path.name).as_posix()
        content = read_bytes(root, relative)
        digests[relative] = hashlib.sha256(content).digest()
        try:
            table = parse_artifact_table(content, relative, max_rows=MAX_SOURCE_ROWS)
        except (UnicodeError, ValueError) as exc:
            audit.append({"source_artifact": relative, "source_row": None, "reason": f"Invalid cache CSV: {exc}"})
            continue
        if table.truncated or len(rows) + len(table.rows) > MAX_SOURCE_ROWS:
            raise ArtifactError("Cache family exceeds complete analysis row budget")
        for source_row, values in enumerate(table.rows, start=2):
            row: dict[str, Any] = dict(zip(table.columns, values))
            try:
                if row.get("experiment_run") and int(row["experiment_run"]) != member[1]:
                    raise ArtifactError("Cache row contradicts filename run")
                identity = json.dumps(_identity(row))
            except (ValueError, TypeError) as exc:
                audit.append({"source_artifact": relative, "source_row": source_row, "reason": str(exc)})
                continue
            row.update(
                cache_family=family,
                experiment_run=member[1],
                cache_identity=identity,
                source_artifact=relative,
                source_row=source_row,
            )
            if len(canonical_observations(pd.DataFrame([row]))) != 1:
                audit.append(
                    {
                        "source_artifact": relative,
                        "source_row": source_row,
                        "reason": "Cache observation fails canonical validation",
                    }
                )
                continue
            key = (family, identity, member[1], observation_variant(row))
            if key in seen:
                audit.append(
                    {
                        "source_artifact": relative,
                        "source_row": source_row,
                        "reason": "Ambiguous duplicate cache observation",
                    }
                )
                if key not in conflicts:
                    prior = seen[key]
                    audit.append(
                        {
                            "source_artifact": prior["source_artifact"],
                            "source_row": prior["source_row"],
                            "reason": "Ambiguous duplicate cache observation",
                        }
                    )
                    conflicts.add(key)
                continue
            seen[key] = row
    if fingerprint(members()) != before:
        raise ArtifactError("Cache family changed during reading; refresh")
    for relative, digest in digests.items():
        if hashlib.sha256(read_bytes(root, relative)).digest() != digest:
            raise ArtifactError("Cache family changed during reading; refresh")
    rows = [row for key, row in seen.items() if key not in conflicts]
    return {
        "rows": rows,
        "audit": audit,
        "source_kind": "cache",
        "source_digests": {relative: digest.hex() for relative, digest in digests.items()},
    }
