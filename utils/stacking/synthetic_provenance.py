"""Content identities for synthetic populations consumed by Stacking."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from typing import Any
import json
import os

from utils.artifact_integrity import sha256_stream


def _revision(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=64)
def _content_digest(path: Path, revision: tuple[int, int, int, int, int]) -> str:
    with path.open("rb") as stream:
        if _revision(os.fstat(stream.fileno())) != revision:
            raise RuntimeError(f"Synthetic population changed before hashing: {path}")
        digest = sha256_stream(stream)
        if _revision(os.fstat(stream.fileno())) != revision:
            raise RuntimeError(f"Synthetic population changed during hashing: {path}")
    return digest


def describe_source_bytes(path: str | Path) -> tuple[Path, tuple[int, int, int, int, int], str]:
    """Identify the bytes of a stable real or synthetic source."""
    source = Path(path).resolve(strict=True)
    revision = _revision(source.stat())
    digest = _content_digest(source, revision)
    if _revision(source.stat()) != revision:
        raise RuntimeError(f"Input changed while reading content: {source}")
    return source, revision, digest


def describe_synthetic_source(path: str | Path) -> dict:
    """Bind the observed bytes to current verified metadata when present."""
    source, revision, digest = describe_source_bytes(path)
    manifest_path = source.with_suffix(".provenance.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        manifest = {}
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid synthetic population manifest: {manifest_path}")
    if _revision(source.stat()) != revision:
        raise RuntimeError(f"Synthetic population changed while reading provenance: {source}")
    result = {"path": str(source), "size": revision[2], "mtime_ns": revision[3], "sha256": digest}
    if "population" not in manifest:
        return result
    population = manifest["population"]
    if not isinstance(population, dict) or population.get("version") != 1 or population.get("sha256") != digest:
        raise ValueError(f"Synthetic population does not match its content manifest: {source}")
    for key in ("generator_sha256", "generator_identity_kind", "quality_report_sha256"):
        result[key] = population.get(key)
    for source_key, output_key in (
        ("sha256", "generator_provenance_sha256"),
        ("generation_selection", "generation_selection"),
    ):
        if source_key in manifest:
            result[output_key] = manifest[source_key]
    return result


def version_augmented_results(
    config, original_paths, synthetic_paths, *, feature_selection, hyperparameters, namespace=True
) -> dict:
    """Bind augmented inputs and optionally isolate non-result execution artifacts."""
    original = []
    original_snapshot = []
    for path in original_paths:
        source, revision, digest = describe_source_bytes(path)
        original_snapshot.append((str(source), revision, digest))
        original.append({"name": source.name, "sha256": digest})
    synthetic = []
    snapshot = []
    for path in synthetic_paths:
        record = describe_synthetic_source(path)
        snapshot.append(record)
        synthetic.append(
            {
                "name": Path(record["path"]).name,
                "sha256": record["sha256"],
                "generator_sha256": record.get("generator_sha256"),
                "training_sha256": record.get("generator_provenance_sha256"),
                "quality_report_sha256": record.get("quality_report_sha256"),
                "generation_selection": record.get("generation_selection"),
            }
        )
    stacking = config.get("stacking", {})
    execution_settings = {"device", "n_jobs", "torch_threads", "data_loader_workers", "prediction_batch_size"}
    configured_models = {
        name: {key: value for key, value in model.items() if key not in execution_settings}
        for name, model in config.get("models", {}).items()
        if isinstance(model, dict)
    }
    identity = {
        "version": 1,
        "original": original,
        "synthetic": synthetic,
        "features": feature_selection,
        "hyperparameters": hyperparameters,
        "configured_models": configured_models,
        "seed": config.get("evaluation", {}).get("random_state", 42),
        "allocation": {"policy": "proportional", **(stacking.get("augmentation_allocation") or {})},
        "selection": stacking.get("augmentation_selection", "legacy"),
    }
    fingerprint = sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
    versioned: dict[str, Any] = {
        **config,
        "stacking": {
            **stacking,
            "results_dir": (
                str(Path(stacking.get("results_dir", "Stacking")) / f"Synthetic-v1-{fingerprint}")
                if namespace
                else stacking.get("results_dir", "Stacking")
            ),
            "_synthetic_source_snapshot": snapshot,
            "_synthetic_identity": identity,
            "_original_source_snapshot": original_snapshot,
        },
    }
    return versioned


def assert_synthetic_namespace(config: dict, paths=None, *, observed=None) -> None:
    """Reject input changes before rows are stored under the planned population identity."""
    for path, revision, digest in config.get("stacking", {}).get("_original_source_snapshot", []):
        source, current_revision, current_digest = describe_source_bytes(path)
        if revision != current_revision or digest != current_digest:
            raise RuntimeError(
                f"Original population changed after assigning the augmentation results namespace: {source}"
            )
    expected = config.get("stacking", {}).get("_synthetic_source_snapshot")
    if expected is None:
        return
    if observed is None:
        observed = [
            describe_synthetic_source(path)
            for path in ([record["path"] for record in expected] if paths is None else paths)
        ]
    if expected != observed:
        raise RuntimeError("Synthetic population changed after assigning the augmentation results namespace")
