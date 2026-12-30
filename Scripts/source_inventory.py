"""Discover first-party source candidates without importing project code."""

from pathlib import Path
import subprocess
import unicodedata


def tracked_paths(root: Path) -> list[str]:
    """Return index paths in Git order, requiring a complete, portable checkout.

    The index defines membership even for ignored files. Consumers read working
    files, so reject links, submodules, missing entries and unresolved merges.
    """
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root, text=True).rstrip("\n")
    if root.resolve() != Path(top).resolve():
        raise ValueError("Inventory requires the repository root")
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root).decode("utf-8")
    if not entries:
        raise ValueError("Cannot inventory an empty Git index")

    paths: list[str] = []
    seen: dict[str, str] = {}
    for record in entries.removesuffix("\0").split("\0"):
        metadata, name = record.split("\t", 1)
        mode, _, stage = metadata.split()
        key = unicodedata.normalize("NFC", name.casefold())
        if stage != "0" or key in seen:
            raise ValueError(f"ambiguous index entry {name!r} (conflicts with {seen.get(key, name)!r})")
        if mode not in ("100644", "100755"):
            raise ValueError(f"Unsupported Git mode {mode} for {name!r}")
        seen[key] = name
        paths.append(name)

    for name in paths:
        path = root / name
        if not path.is_file() or path.resolve() != root.resolve() / name:
            raise ValueError(f"Missing or redirected file {name!r}")
    return paths
