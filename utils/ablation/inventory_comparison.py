"""Compare two declared bundle inventories offline without following manifest paths."""

from argparse import Namespace
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import re
import unicodedata
from uuid import uuid4

from utils import provenance_store as storage

from .readers import Limits, _number, _object


def _digest(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Expected a lowercase SHA-256 digest")
    return value


def _time(value: object) -> datetime:
    if not isinstance(value, str):
        raise ValueError("Missing inventory timestamp")
    when = datetime.fromisoformat(value)
    if when.utcoffset() is None:
        raise ValueError("Expected an explicit UTC offset")
    return when.astimezone(timezone.utc)


def _key(name: str, *, excluded: bool = False) -> str:
    """Reject unsafe paths and detect collisions across filesystems."""
    if (
        not isinstance(name, str)
        or "\x00" in name
        or any(unicodedata.category(c) == "Cs" for c in name)
        or (not excluded and not name.isprintable())
        or "\\" in name
        or PureWindowsPath(name).anchor
        or ":" in name
        or any(part in ("", ".", "..") or part.endswith((" ", ".")) for part in name.split("/"))
    ):
        raise ValueError("Invalid inventory path")
    return unicodedata.normalize("NFC", name).casefold()


def _parts(data: dict) -> None:
    """Check declarations only. No archive file is opened."""
    archive = data.get("archive")
    parts = data.get("parts")
    if (
        data.get("format") != "tar.zst"
        or not isinstance(archive, str)
        or not _key(archive)
        or "/" in archive
        or not archive.endswith(".tar.zst")
        or not isinstance(parts, list)
        or not 1 <= len(parts) < 100
    ):
        raise ValueError("Incomplete archive description")
    for i, part in enumerate(parts, 1):
        expected = archive if len(parts) == 1 else f"{archive}.part{i:03}"
        if (
            not isinstance(part, dict)
            or part.get("name") != expected
            or type(part.get("size")) is not int
            or part["size"] <= 0
        ):
            raise ValueError("Invalid part declaration")
        if _digest(part.get("sha256")) != data["sha256"] and len(parts) == 1:
            raise ValueError("Single part hash disagrees with archive")


def _validate(data: dict, limits: Limits) -> None:
    if not isinstance(data, dict) or data.get("mode") != "results-only":
        raise ValueError("Expected a results-only bundle manifest")
    _digest(data.get("sha256"))
    if "revision" in data and (
        not isinstance(data["revision"], str) or not re.fullmatch("[0-9a-f]{40}", data["revision"])
    ):
        raise ValueError("Invalid source revision")
    if any(key in data for key in ("archive", "format", "parts")):
        _parts(data)
    prepared = _time(data.get("prepared_utc"))
    if "started_utc" in data and _time(data["started_utc"]) > prepared:
        raise ValueError("Inconsistent snapshot times")
    scopes = data.get("selected")
    if not isinstance(scopes, list) or not scopes or len(scopes) > limits.members:
        raise ValueError("Missing or oversized dataset selection")
    if len({_key(name) for name in scopes}) != len(scopes) or any("/" in name for name in scopes):
        raise ValueError("Ambiguous dataset selection")
    included = data.get("included")
    excluded = data.get("excluded")
    if not isinstance(included, dict) or not isinstance(excluded, dict):
        raise ValueError("Incomplete inventory")
    if len(included) + len(excluded) > min(limits.members, limits.rows):
        raise ValueError("Too many inventory entries")
    seen = set()
    selected = set(scopes)
    for items in (included, excluded):
        for path, entry in items.items():
            key = _key(path, excluded=items is excluded)
            if key in seen or "/" not in path or path.split("/", 1)[0] not in selected:
                raise ValueError("Repeated or out-of-scope inventory path")
            seen.add(key)
            if not isinstance(entry, dict) or type(entry.get("size")) is not int or entry["size"] < 0:
                raise ValueError("Invalid inventory entry size")
            if items is included:
                _digest(entry.get("sha256"))
            elif not isinstance(entry.get("reason"), str) or not entry["reason"].strip():
                raise ValueError("Unexplained inventory exclusion")


def _bytes(path: Path, limits: Limits) -> bytearray:
    if path.suffix.casefold() != ".json":
        raise ValueError("Supply a JSON manifest, not an archive or traffic file")
    raw = bytearray()
    with storage._directory(path.parent) as directory:
        for block in storage._stream(directory, path.name, bounded=False):
            if len(raw) + len(block) > limits.member_bytes:
                raise ValueError("Inventory exceeds member byte limit")
            raw.extend(block)
    return raw


def _checksum(path: Path, limits: Limits) -> str:
    return sha256(_bytes(path, limits)).hexdigest()


def _read(path: Path, limits: Limits) -> tuple[dict, str]:
    raw = _bytes(path, limits)
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_number, parse_float=_number)
        _validate(data, limits)
    except (ValueError, OverflowError, RecursionError) as error:
        raise ValueError("Invalid results-only inventory") from error
    return data, sha256(raw).hexdigest()


def _identity(data: dict, digest: str) -> dict:
    return dict(
        revision=data.get("revision"),
        declared_parts=len(data["parts"]) if "parts" in data else None,
        manifest_sha256=digest,
        archive_sha256=data["sha256"],
        prepared_utc=_time(data["prepared_utc"]).isoformat(),
        selected=sorted(data["selected"]),
        included=len(data["included"]),
        excluded=len(data["excluded"]),
        included_bytes=sum(entry["size"] for entry in data["included"].values()),
    )


def _consistent(left: dict, right: dict) -> None:
    """A digest identifies a single byte stream even when paths or volumes differ."""
    sizes: dict[str, int] = {}
    spans: dict[tuple[str, int, int], str] = {}
    for manifest in (left, right):
        archive = manifest["sha256"]
        offset = 0
        for part in manifest.get("parts", []):
            key = (archive, offset, part["size"])
            if spans.setdefault(key, part["sha256"]) != part["sha256"]:
                raise ValueError("Contradictory part digests")
            offset += part["size"]
        if offset and sizes.setdefault(archive, offset) != offset:
            raise ValueError("Contradictory archive sizes")
        for entry in (*manifest["included"].values(), *manifest.get("parts", [])):
            if sizes.setdefault(entry["sha256"], entry["size"]) != entry["size"]:
                raise ValueError("Identical digest with contradictory sizes")
    if left["sha256"] == right["sha256"] and left["included"] != right["included"]:
        raise ValueError("Contradictory inventories for the same archive")


def compare(local: Path, publication: Path, limits: Limits) -> dict:
    """Compare relative identities under exact dataset scopes, never infer a live release."""
    left, first = _read(local, limits)
    right, second = _read(publication, limits)
    _consistent(left, right)
    shared = set(left["selected"]) & set(right["selected"])
    counts: Counter[str] = Counter()
    differences = []
    for path in sorted(left["included"].keys() | right["included"].keys()):
        a = left["included"].get(path)
        b = right["included"].get(path)
        if path.partition("/")[0] not in shared:
            status = "outside_shared_scope"
        elif a is None:
            status = "excluded_locally" if path in left["excluded"] else "publication_only"
        elif b is None:
            status = "excluded_from_publication" if path in right["excluded"] else "local_only"
        elif a["sha256"] != b["sha256"]:
            status = "changed"
        else:
            status = "matched"
        counts[status] += 1
        if status != "matched":
            differences.append(
                dict(
                    path=path,
                    status=status,
                    local_sha256=a and a["sha256"],
                    publication_sha256=b and b["sha256"],
                    local_bytes=a and a["size"],
                    publication_bytes=b and b["size"],
                )
            )
    if _checksum(local, limits) != first or _checksum(publication, limits) != second:
        raise ValueError("Inventory changed during comparison")
    return dict(
        schema="bundle-comparison-v1",
        evidence="supplied manifests only",
        local=_identity(left, first),
        publication=_identity(right, second),
        shared_scopes=sorted(shared),
        counts=dict(counts),
        differences=differences,
    )


def _save(path: Path, payload: bytes) -> None:
    """Expose only a completed, new report. Never replace an existing file."""
    if path.suffix.lower() != ".json":
        raise ValueError("Use a new .json report path")
    with storage._directory(path.parent) as directory:
        name = ".comparison-" + uuid4().hex
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(name, path.name, src_dir_fd=directory, dst_dir_fd=directory, follow_symlinks=False)
            os.fsync(directory)
        finally:
            os.unlink(name, dir_fd=directory)


def execute(options: Namespace) -> int:
    """Emit a standalone JSON report without touching snapshots or dashboard pointers."""
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        raise ValueError("Inventory comparison requires no-follow descriptor access")
    report = compare(options.local_inventory, options.publication_inventory, options.bounds)
    payload = json.dumps(report, sort_keys=True, indent=2)
    if options.inventory_output is None:
        print(payload)
    else:
        _save(options.inventory_output, (payload + "\n").encode())
    return 0
