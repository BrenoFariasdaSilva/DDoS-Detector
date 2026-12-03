"""Verify published statistics without recovering or modifying producer files."""

import csv
import hashlib
import io
from pathlib import Path, PurePosixPath

from Dashboards.readers import ArtifactError, read_bytes


def verify_snapshot(
    root: Path,
    manifest: str,
    *,
    byte_budget: int = 128 * 1024**2,
    manifest_content: bytes | None = None,
) -> list[dict]:
    """Verify each manifest member and ensure the manifest remained unchanged."""
    content = (
        read_bytes(root, manifest) if manifest_content is None else manifest_content
    )
    rows = list(csv.DictReader(io.StringIO(content.decode("utf-8-sig"))))
    if not rows or any(row.get("status") != "complete" for row in rows):
        raise ArtifactError("Statistics snapshot is incomplete")
    snapshots = {row.get("snapshot_started_utc") for row in rows}
    if len(snapshots) != 1 or not all(snapshots):
        raise ArtifactError("Inconsistent snapshot timestamps")
    parent = PurePosixPath(manifest).parent
    seen = set()
    report = []
    for row in rows:
        member = PurePosixPath(row.get("file") or "")
        if (
            not member.name
            or member.is_absolute()
            or ".." in member.parts
            or member in seen
        ):
            raise ArtifactError("Invalid or duplicate manifest member")
        seen.add(member)
        relative = (parent / member).as_posix()
        if byte_budget <= 0:
            raise ArtifactError("Snapshot verification exceeded byte budget")
        payload = read_bytes(root, relative, max_bytes=min(byte_budget, 32 * 1024**2))
        byte_budget -= len(payload)
        if hashlib.sha256(payload).hexdigest() != row.get("sha256"):
            raise ArtifactError(f"Snapshot digest mismatch: {relative}")
        if member.suffix.casefold() == ".csv":
            reader = csv.reader(io.StringIO(payload.decode("utf-8-sig")), strict=True)
            header = next(reader, None)
            count = 0
            if not header:
                raise ArtifactError(f"Empty snapshot CSV: {relative}")
            for record in reader:
                if len(record) != len(header):
                    raise ArtifactError(f"Invalid CSV row: {relative}")
                count += 1
            if str(count) != row.get("rows"):
                raise ArtifactError(f"Snapshot row-count mismatch: {relative}")
        report.append(
            {"file": relative, "rows": row.get("rows"), "sha256": row["sha256"]}
        )
    if read_bytes(root, manifest) != content:
        raise ArtifactError("Manifest changed during verification; refresh")
    return report


def verified_member(root: Path, manifest: str, relative: str) -> bytes:
    """Return the exact checked member bytes, not a second unchecked read."""
    manifest_content = read_bytes(root, manifest)
    report = verify_snapshot(root, manifest, manifest_content=manifest_content)
    if read_bytes(root, manifest) != manifest_content:
        raise ArtifactError("Manifest changed during member verification")
    if relative == manifest:
        return manifest_content
    match = next((row for row in report if row["file"] == relative), None)
    if match is None:
        raise ArtifactError("Artifact is not in the verified statistics snapshot")
    content = read_bytes(root, relative)
    if hashlib.sha256(content).hexdigest() != match["sha256"]:
        raise ArtifactError("Artifact changed after manifest verification")
    if read_bytes(root, manifest) != manifest_content:
        raise ArtifactError("Manifest changed during final member read")
    return content
