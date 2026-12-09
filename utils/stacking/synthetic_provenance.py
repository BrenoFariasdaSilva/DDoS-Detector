"""Content identities for synthetic populations consumed by Stacking."""

from functools import lru_cache
from pathlib import Path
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


def describe_synthetic_source(path: str | Path) -> dict:
    """Bind the observed bytes to current verified metadata when present."""
    source = Path(path).resolve(strict=True)
    before = source.stat()
    revision = _revision(before)
    digest = _content_digest(source, revision)
    manifest_path = source.with_suffix(".provenance.json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        manifest = {}
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid synthetic population manifest: {manifest_path}")
    if _revision(source.stat()) != revision:
        raise RuntimeError(f"Synthetic population changed while reading provenance: {source}")
    result = {"path": str(source), "size": before.st_size, "mtime_ns": before.st_mtime_ns, "sha256": digest}
    if "population" not in manifest:
        return result
    population = manifest["population"]
    if not isinstance(population, dict) or population.get("version") != 1 or population.get("sha256") != digest:
        raise ValueError(f"Synthetic population does not match its content manifest: {source}")
    for key in ("generator_sha256", "generator_identity_kind"):
        result[key] = population.get(key)
    for source_key, output_key in (
        ("sha256", "generator_provenance_sha256"),
        ("generation_selection", "generation_selection"),
    ):
        if source_key in manifest:
            result[output_key] = manifest[source_key]
    return result
