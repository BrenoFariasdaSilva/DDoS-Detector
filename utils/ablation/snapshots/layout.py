"""Map logical snapshot identities to verified, root-relative publications."""

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
import re
from typing import Any

_VERSION = re.compile("[0-9a-f]{32}")
_LEAF = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2}-[0-9]{2}h-[0-9]{2}m-[0-9]{2}s)-([0-9a-f]{32})")
_FORMAT = "%Y-%m-%d-%Hh-%Mm-%Ss"


def _parse(name: str) -> tuple[str, datetime]:
    match = _LEAF.fullmatch(name)
    if not match:
        raise ValueError("Invalid publication directory")
    return match[2], datetime.strptime(match[1], _FORMAT).replace(tzinfo=UTC)


def identity(folder: Path) -> str:
    """Read a canonical identity from a legacy or UTC leaf."""
    return folder.name if _VERSION.fullmatch(folder.name) else _parse(folder.name)[0]


def publication(root: Path, version: str, instant: datetime) -> tuple[Path, str]:
    """Use one real UTC second for both the leaf and checksummed manifest metadata."""
    if not _VERSION.fullmatch(version) or instant.utcoffset() is None:
        raise ValueError("Invalid publication identity or time")
    utc = instant.astimezone(UTC).replace(microsecond=0)
    folder = root / f"{utc:{_FORMAT}}-{version}"
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("Publication directory already exists")
    return folder, utc.isoformat()


def locator(pointer: dict[str, Any]) -> str | None:
    """Reject unversioned locators, traversal and mismatched identity suffixes."""
    version = pointer.get("snapshot")
    if not isinstance(version, str) or not _VERSION.fullmatch(version):
        raise ValueError("Invalid snapshot")
    if "locator" not in pointer:
        return None
    item = pointer["locator"]
    if (
        not isinstance(item, dict)
        or set(item) != {"version", "directory"}
        or type(item["version"]) is not int
        or item["version"] != 1
        or not isinstance(item["directory"], str)
        or _parse(item["directory"])[0] != version
    ):
        raise ValueError("Invalid publication locator")
    return item["directory"]


def validate(folder: Path, manifest: dict[str, Any]) -> None:
    """Bind the physical name to the identity and instant covered by the manifest digest."""
    if not isinstance(manifest, dict) or identity(folder) != manifest.get("snapshot"):
        raise ValueError("Snapshot identifier mismatch")
    if _VERSION.fullmatch(folder.name):
        if "published_at" in manifest:
            raise ValueError("Timestamped publication in legacy location")
    elif _parse(folder.name)[1].isoformat() != manifest.get("published_at"):
        raise ValueError("Publication time mismatch")


def resolve(root: Path, pointer: dict[str, Any]) -> Path:
    """Select only the exact locator or one unambiguous legacy manifest."""
    name = locator(pointer)
    if ".." in root.parts or any(p.is_symlink() for p in (*root.absolute().parents, root)):
        raise ValueError("Unsafe publication root")
    if name is None:
        if (root / "snapshots").is_symlink():
            raise ValueError("Unsafe legacy root")
        paths = [parent / pointer["snapshot"] for parent in (root, root / "snapshots")]
        matches = [p for p in paths if p.exists() or p.is_symlink()]
        if len(matches) != 1:
            raise ValueError("Missing or ambiguous legacy snapshot")
        folder = matches[0]
    else:
        folder = root / name
    manifest = folder / "manifest.json"
    if folder.is_symlink() or not folder.is_dir() or manifest.is_symlink() or not manifest.is_file():
        raise ValueError("Unsafe or missing publication")
    return folder


def candidates(root: Path) -> Iterator[Path]:
    """Enumerate possible generations without traversing unrelated infrastructure."""
    nested = root / "snapshots"
    if nested.is_symlink():
        raise ValueError("Unsafe legacy root")
    if nested.exists():
        yield from nested.iterdir()
    for path in root.iterdir():
        if _VERSION.fullmatch(path.name):
            if not path.is_symlink() and (path / "manifest.json").is_file():
                yield path
        elif _LEAF.fullmatch(path.name):
            try:
                _parse(path.name)
            except ValueError:
                continue
            yield path


def has_publication(root: Path) -> bool:
    """Include orphaned reports in diagnostics without selecting a replacement pointer."""
    for path in (root / "current.json", root / "snapshots"):
        if path.is_symlink() or path.exists():
            return True
    return any(not p.is_symlink() and (p / "manifest.json").is_file() for p in candidates(root))
