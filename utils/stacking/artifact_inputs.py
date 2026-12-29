"""Input descriptors for reusable model and feature-array artifacts."""

from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from stat import S_ISREG
import json
import os

from utils.artifact_integrity import sha256_stream


def _revision(stat: os.stat_result) -> tuple[int, int, int, int, int]:
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=64)
def _content_digest(path: Path, revision: tuple[int, int, int, int, int]) -> str:
    with path.open("rb") as stream:
        if _revision(os.fstat(stream.fileno())) != revision:
            raise RuntimeError(f"Input changed before hashing: {path}")
        digest = sha256_stream(stream)
        if stream.tell() != revision[2] or _revision(os.fstat(stream.fileno())) != revision:
            raise RuntimeError(f"Input changed or ended early during hashing: {path}")
    return digest


def describe_source_bytes(path: str | Path, *, digests=None) -> tuple[Path, tuple[int, int, int, int, int], str]:
    """Identify the bytes of a stable real or synthetic source."""
    requested = Path(path)
    source = requested.resolve(strict=True)
    stat = source.stat()
    if not S_ISREG(stat.st_mode):
        raise ValueError(f"Input is not a regular file: {source}")
    revision = _revision(stat)
    key = (source, revision)
    digest = digests.get(key) if digests is not None else None
    if digest is None:
        digest = _content_digest(source, revision)
    if _revision(source.stat()) != revision or requested.resolve(strict=True) != source:
        raise RuntimeError(f"Input changed while reading content: {source}")
    if digests is not None:
        digests[key] = digest
    return source, revision, digest


def describe_synthetic_source(path: str | Path, *, digests=None, manifest_out=None, transient=False) -> dict:
    """Bind the observed bytes to current verified metadata when present."""
    source, revision, digest = describe_source_bytes(path, digests=digests)
    from utils.synthetic_integrity import validate_population

    manifest_path = source.with_suffix(".provenance.json")
    if manifest_path.is_symlink() or (manifest_path.exists() and not manifest_path.is_file()):
        raise ValueError("Unsafe synthetic population manifest")
    try:
        before = _revision(manifest_path.stat())
    except FileNotFoundError:
        before = None
    raw = manifest_path.read_bytes() if before is not None else None
    manifest = json.loads(raw) if raw is not None else {}
    try:
        after = _revision(manifest_path.stat())
    except FileNotFoundError:
        after = None
    if before != after:
        raise RuntimeError(f"Synthetic manifest changed while reading provenance: {manifest_path}")
    if not isinstance(manifest, dict):
        raise ValueError(f"Invalid synthetic population manifest: {manifest_path}")
    if _revision(source.stat()) != revision:
        raise RuntimeError(f"Synthetic population changed while reading provenance: {source}")
    result = {"path": str(source), "size": revision[2], "mtime_ns": revision[3], "sha256": digest}
    population = manifest.get("population", {})
    if "population" in manifest and (
        not isinstance(population, dict) or population.get("version") != 1 or population.get("sha256") != digest
    ):
        raise ValueError(f"Synthetic population does not match its content manifest: {source}")
    if not isinstance(manifest.get("identity", {}), dict):
        raise ValueError("Invalid generator training identity")
    if ("population" in manifest and "identity" in manifest) or "sha256" in manifest:
        training = manifest.get("identity")
        if (
            not isinstance(training, dict)
            or manifest.get("sha256")
            != sha256(json.dumps(training, sort_keys=True, default=str).encode("utf-8")).hexdigest()
        ):
            raise ValueError(f"Synthetic generator training descriptor does not match its manifest digest: {source}")
    quality = source.with_suffix(".quality.json")
    quality_hash = (
        describe_source_bytes(quality)[2] if transient and not quality.is_symlink() and quality.is_file() else None
    )
    validate_population(source, manifest)
    if transient:
        result["_sidecars"] = (sha256(raw).hexdigest() if raw is not None else None, quality_hash)
    if _revision(source.stat()) != revision:
        raise RuntimeError("Synthetic population changed during quality validation")
    if manifest_out is not None:
        manifest_out.update(manifest)
    if "population" not in manifest:
        return result
    for key in ("generator_sha256", "generator_identity_kind", "quality_report_sha256"):
        result[key] = population.get(key)
    for source_key, output_key in (
        ("sha256", "generator_provenance_sha256"),
        ("generation_selection", "generation_selection"),
    ):
        if source_key in manifest:
            result[output_key] = manifest[source_key]
    return result
