"""Prepare or restore local results. See docs/zenodo.md."""

import csv
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from Dashboards.catalog import classify
from Scripts.zenodo_roots import RESERVED_NAMES

try:
    from colorama import Style
except ImportError:
    RESET = ""
else:
    RESET = Style.RESET_ALL

LIMIT = 50_000_000_000
BLOCK = 1024 * 1024
PRIVATE_MARKERS = (
    b"/users/",
    b"/home/",
    b":\\users\\",
    b"password",
    b"apikey",
    b"api_key",
    b"api-key",
    b"access_token",
    b"hostname",
    b"machine_id",
    b"private key",
)
ARCHIVE = "results.tar.zst"
RECORD_PREFIX = "DDoS-Detector-"
MODEL_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".pkl",
    ".plk",
    ".pickle",
    ".joblib",
    ".model",
    ".onnx",
    ".safetensors",
    ".keras",
    ".h5",
    ".hdf5",
    ".weights",
    ".bin",
    ".npy",
    ".npz",
}


class BackgroundColors:
    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    BOLD = "\033[1m"


def log(message, color=BackgroundColors.CYAN, *, error=False, end="\n"):
    stream = sys.stderr if error else sys.stdout
    if RESET and stream.isatty() and not os.getenv("NO_COLOR"):
        message = f"{color}{message}{RESET}"
    print(message, file=stream, flush=True, end=end)


def safe(name):
    path = Path(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name or str(path) != name:
        raise ValueError(f"Unsafe path {name!r}")
    return path


def format_size(size: int) -> str:
    if size < 1000:
        return f"{size} B"
    value = size / 1000
    for unit in ("kB", "MB", "GB", "TB", "PB", "EB"):
        if value < 999.995:
            break
        value /= 1000
    return f"{value:,.2f} {unit}"


def metadata_directory(name):
    name = name.casefold()
    return name in {
        "__macosx",
        ".spotlight-v100",
        ".trashes",
        ".fseventsd",
        ".temporaryitems",
        ".appledouble",
        ".documentrevisions-v100",
        "$recycle.bin",
        "system volume information",
        ".trash",
        ".thumbnails",
        ".gvfs",
        "lost+found",
    } or bool(re.fullmatch(r"\.trash-\d+", name))


def system_metadata(path, mode):
    if stat.S_ISLNK(mode):
        return False
    if any(metadata_directory(part) for part in path.parts[1:-1]):
        return True
    if stat.S_ISDIR(mode):
        return metadata_directory(path.name)
    name = path.name.casefold()
    return stat.S_ISREG(mode) and (
        name
        in {
            ".ds_store",
            "icon",
            "icon\r",
            "thumbs.db",
            "ehthumbs.db",
            "ehthumbs_vista.db",
            "desktop.ini",
            ".directory",
            ".hidden",
            ".localized",
            ".volumeicon.icns",
        }
        or name.startswith("._")
    )


def discover(root, dataset, *, report=True):
    """Return sorted dataset names or the single requested name in a list.

    Inspect only immediate directories under root. Ignore generated names
    case-insensitively, but require exact matches for explicit selections.
    With report enabled, log discovery and selection.
    Raise ValueError for an invalid root, empty discovery or an unknown name.
    """
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Datasets must be an ordinary directory")
    names = sorted(
        p.name
        for p in root.iterdir()
        if p.name.casefold() not in RESERVED_NAMES
        and not p.name.startswith(".")
        and not metadata_directory(p.name)
        and not p.is_symlink()
        and p.is_dir()
    )
    if report:
        log(f"\nDatasets ({len(names)} discovered)", BackgroundColors.BOLD + BackgroundColors.CYAN)
        for name in names:
            log(f"  - {name}")
    if not names:
        raise ValueError("No eligible datasets")
    if dataset is not None and dataset not in names:
        raise ValueError("Set DATASET to exactly one discovered directory name")
    selected = names if dataset is None else [dataset]
    if report:
        selection = f"All {len(names)} datasets" if dataset is None else dataset
        log(f"  Selected: {selection}", BackgroundColors.GREEN)
    return selected


def inventory(root, names):
    entries = {}
    for name in names:
        base = root / safe(name)
        if base.is_symlink() or not base.is_dir():
            raise ValueError(f"Dataset changed: {name}")
        writers = subprocess.run(["lsof", "-nP", "-FaiD0", "+D", str(base)], capture_output=True, text=True)
        if writers.returncode not in (0, 1) or writers.stderr:
            raise ValueError(f"Incomplete lsof scan in {name}: {writers.stderr}")
        metadata_ids = set()

        def visit(folder):
            for p in sorted(folder.iterdir()):
                s = p.lstat()
                relative = str(p.relative_to(root))
                entries[relative] = (s.st_mode, s.st_size, s.st_dev, s.st_ino, s.st_mtime_ns, s.st_ctime_ns)
                if s.st_nlink == 1 and system_metadata(Path(relative), s.st_mode):
                    metadata_ids.add((s.st_dev, s.st_ino))
                if stat.S_ISDIR(s.st_mode):
                    visit(p)

        visit(base)
        # Match each writable descriptor by device and inode, even for names containing control characters.
        for record in writers.stdout.split("\0\n"):
            fields = {field[0]: field[1:] for field in record.split("\0") if field}
            if fields.get("a") in {"w", "u"}:
                identity = (int(fields.get("D", "-1"), 16), int(fields.get("i", "-1")))
                if identity not in metadata_ids:
                    raise ValueError(f"Active writer in {name}")
    return entries


def verify_inventory(before, after):
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    # Metadata churn can also change the parent directory size and timestamps.
    for name in sorted(changed):
        if not all(system_metadata(Path(name), state[name][0]) for state in (before, after) if name in state):
            continue
        changed.remove(name)
        parent = str(Path(name).parent)
        if parent in changed and parent in before and parent in after:
            old, new = before[parent], after[parent]
            if stat.S_ISDIR(old[0]) and old[0] == new[0] and old[2:4] == new[2:4]:
                changed.remove(parent)
    if changed:
        # Prefer the affected file over its parent directory's timestamp.
        name = min(changed, key=lambda path: (stat.S_ISDIR((before.get(path) or after[path])[0]), path))
        action = "added" if name not in before else "removed" if name not in after else "modified"
        raise ValueError(f"Results changed during packaging ({action}): {name}")


def _configuration_plot(p):
    """Match only the case-sensitive graph path produced by the Stacking Statistics exporter."""
    return len(p.parts) >= 5 and p.parts[-4:] == ("Stacking", "Statistics", "Across_Runs", "Configuration_Means.png")


def exclusion(p, mode, content="results-only"):
    """Return a path-based exclusion reason or None for a candidate requiring content checks.

    Use the dataset-relative path p and its lstat mode. Both content modes
    screen private paths, including ancestors of the Statistics graph.
    Active SQLite journals raise ValueError before packaging.
    """
    dirs = {d.lower() for d in p.parts[1:-1]}
    name = p.name.lower()
    ext = p.suffix.lower()
    if not stat.S_ISREG(mode):
        return "link or special file"
    if system_metadata(p, mode):
        return "operating system metadata"
    if name.endswith(("-wal", "-shm", "-journal")):
        raise ValueError(f"Possible active SQLite journal: {p}")
    if any(d.startswith(".") for d in p.parts) or ext in {".lock", ".log", ".tmp"} or dirs & {"logs", "memory_watch"}:
        return "transient, backup or private"
    private_parts = p.parts[1:-1] if _configuration_plot(p) else p.parts[1:]
    if ext in {".key", ".pem", ".pfx", ".p12", ".env"} or re.search(
        r"credential|secret|token|password|private|config|id_(rsa|ed25519|ecdsa|dsa)", "/".join(private_parts).lower()
    ):
        return "private configuration candidate"
    if (
        "stacking" in dirs
        and ("cache_results" in dirs or "results" in name or name.startswith("cache-"))
        and re.search(r"(?:^|[-_])run[-_]?\d+\.csv(?:\.bak)?$", name)
    ):
        return None
    if ext == ".bak":
        return "unrelated backup"
    if content == "full":
        return None
    if MODEL_SUFFIXES.intersection(Path(name).suffixes):
        return "model or training artifact"
    if "feature_analysis" in dirs and name.endswith(("-features.json", "-params.json")):
        return None
    if dirs & {
        "model",
        "models",
        "saved_models",
        "weights",
        "scalers",
    }:
        return "model or training artifact"
    if dirs & {"checkpoint", "checkpoints"} and not name.endswith("_metrics_history.json"):
        return "training checkpoint"
    if "samples" in dirs and name.endswith((".quality.json", ".provenance.json", ".validation_utility.json")):
        return None
    if (
        dirs & {"samples", "raw", "traffic", "generated"}
        or (
            ext == ".csv"
            and (
                name.endswith("_data_augmented.csv")
                or name.startswith(("raw.", "raw_", "traffic.", "traffic_", "converted_", "dataset.csv"))
            )
        )
        or "_cache_test" in name
        or any(d.startswith("ga-worker-") for d in dirs)
    ):
        return "traffic or worker input; review redistribution rights"
    kind = classify(str(p))
    if kind and kind[-1] != "inventory":
        return None
    if ext in {".json", ".csv", ".png"} and (
        dirs
        & {
            "statistics",
            "results",
            "metrics",
            "feature_analysis",
            "stacking",
            "hyperparameter_optimization",
            "data_augmentation",
        }
        or re.search(r"(results?|metrics|summary|scores?)\b", p.stem.lower())
    ):
        return None
    return "unclassified or converted input; review provenance and rights"


def digest(path, screen=False):
    h = hashlib.sha256()
    tail = b""
    with path.open("rb") as f:
        while chunk := f.read(BLOCK):
            if screen:
                lower = (tail + chunk).lower()
                if any(marker in lower for marker in PRIVATE_MARKERS):
                    return None
            tail = chunk[-128:]
            h.update(chunk)
    return h.hexdigest()


def statistics(root, name, included):
    """Return the member paths of one complete Statistics manifest under root.

    Compare each SHA-256 with the included inventory and read CSVs to
    verify row counts. Reject inconsistent snapshots, invalid members
    and disguised configuration plots with ValueError.
    """
    members = set()
    timestamps = set()
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f, strict=True):
            path = str(Path(name).parent / safe(row.get("file") or ""))
            timestamps.add(row.get("snapshot_started_utc"))
            if (
                row.get("status") != "complete"
                or not all(timestamps)
                or len(timestamps) != 1
                or path in members
                or path not in included
                or included[path]["sha256"] != row.get("sha256")
            ):
                raise ValueError(f"Invalid Statistics member: {path}")
            if _configuration_plot(Path(path)):
                if Path(path).parent.parent != Path(name).parent:
                    raise ValueError(f"Wrong Statistics manifest: {path}")
                with (root / path).open("rb") as source:
                    if source.read(8) != b"\x89PNG\r\n\x1a\n":
                        raise ValueError(f"Invalid Statistics PNG: {path}")
            if path.lower().endswith(".csv"):
                with (root / path).open(encoding="utf-8-sig", newline="") as source:
                    rows = csv.reader(source, strict=True)
                    header = next(rows, None)
                    count = 0
                    for record in rows:
                        if not header or len(record) != len(header):
                            raise ValueError(f"Malformed Statistics CSV: {path}")
                        count += 1
                    if not header or str(count) != row.get("rows"):
                        raise ValueError(f"Statistics row mismatch: {path}")
            members.add(path)
    if not members:
        raise ValueError(f"Empty Statistics manifest: {name}")
    return members


def verify_configuration_plots(root, included):
    """Verify graph membership in an extracted results bundle before publication.

    Use the archive-verified included hashes and files beneath root.
    Raise ValueError if a graph lacks its owning Statistics manifest or
    that manifest does not verify the graph.
    """
    for name in included:
        path = Path(name)
        if _configuration_plot(path):
            manifest = str(path.parent.parent / "Manifest.csv")
            if manifest not in included or name not in statistics(root, manifest, included):
                raise ValueError(f"Unverified Statistics graph: {name}")


def plan(root, names, content, companion):
    """Inventory selected trees and validate complete Statistics reports before writing.

    Read the dataset names under root, screen candidates using the selected
    content mode and collect results-only dashboard paths when companion
    is enabled. Return the inventory, included and excluded file metadata,
    and sorted dashboard paths. Invalid reports raise ValueError.
    """
    state = inventory(root, names)
    included, excluded, dashboard = {}, {}, set()
    pending_plots = set()
    for name, (mode, size, *_) in state.items():
        if stat.S_ISDIR(mode):
            continue
        p = Path(name)
        reason = exclusion(p, mode, content)
        if not reason:
            safe(name)
            opaque = p.suffix.lower() in MODEL_SUFFIXES or p.suffix.lower() in {".png", ".jpg", ".jpeg", ".sqlite3"}
            plot = _configuration_plot(p)
            sha = digest(root / name, screen=plot or not opaque)
            if plot and sha:
                pending_plots.add(name)
            if not sha:
                reason = "possible credential or machine identifier; review privately"
        if reason:
            excluded[name] = dict(size=size, reason=reason)
        else:
            included[name] = dict(size=size, sha256=sha)
            if companion and classify(name) and (content == "results-only" or not exclusion(p, mode, "results-only")):
                dashboard.add(name)
    for name in state:
        if Path(name).parts[-2:] == ("Statistics", "Manifest.csv") and not system_metadata(Path(name), state[name][0]):
            if name not in included:
                raise ValueError(f"Excluded Statistics manifest: {name}")
            members = statistics(root, name, included)
            pending_plots.difference_update(members)
            if companion:
                for member in members:
                    if exclusion(Path(member), state[member][0], "results-only"):
                        raise ValueError(f"Full-only Statistics dependency cannot enter dashboard: {member}")
                dashboard.add(name)
                dashboard.update(members)
    for name in sorted(pending_plots):
        excluded[name] = dict(size=included.pop(name)["size"], reason="private configuration candidate")
        dashboard.discard(name)
    log("\nInventory", BackgroundColors.BOLD + BackgroundColors.CYAN)
    log("  No active result writers detected", BackgroundColors.GREEN)
    log(f"  Included files: {len(included):,}", BackgroundColors.GREEN)
    for ext, count in sorted(Counter(Path(k).suffix for k in included).items()):
        log(f"    {count:>7,}  {ext}")
    log(f"  Excluded files: {len(excluded):,}", BackgroundColors.YELLOW)
    for reason, count in Counter(v["reason"] for v in excluded.values()).most_common():
        log(f"    {count:>7,}  {reason}", BackgroundColors.YELLOW)
    return state, included, excluded, sorted(dashboard)


def split(stream, folder, limit):
    archive = hashlib.sha256()
    parts: list[dict] = []
    while first := stream.read(min(BLOCK, limit)):
        path = folder / f"{ARCHIVE}.part{len(parts)+1:03}"
        h = hashlib.sha256()
        with path.open("xb") as out:
            chunk = first
            while chunk:
                out.write(chunk)
                archive.update(chunk)
                h.update(chunk)
                chunk = stream.read(min(BLOCK, limit - out.tell()))
            parts.append(dict(name=path.name, size=out.tell(), sha256=h.hexdigest()))
    if not parts:
        raise ValueError("Empty compressor output")
    return parts, archive.hexdigest()


def snapshot_name(prepared, content, checksum):
    if content not in {"results-only", "full"} or not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise ValueError("Invalid archive metadata")
    return f"{prepared:%Y-%m-%dT%H%M%S.%fZ}-{content}-{checksum[:16]}"


def record_stem(snapshot, dataset=None):
    if dataset is None:
        return RECORD_PREFIX + snapshot
    if not isinstance(dataset, str) or not dataset.isprintable() or len(safe(dataset).parts) != 1:
        raise ValueError("Invalid dataset name")
    return f"{RECORD_PREFIX}{dataset}-{snapshot}"


def part_name(archive, count, number):
    return archive if count == 1 else f"{archive}.part{number:03}"


def pipeline(options, feed, consume):
    with subprocess.Popen(["zstd", "-q", "-c", *options], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert proc.stdin and proc.stdout

        def write():
            assert proc.stdin
            with proc.stdin as pipe:
                feed(pipe)

        with ThreadPoolExecutor(1) as pool:
            future = pool.submit(write)
            try:
                result = consume(proc.stdout)
                future.result()
                if proc.wait():
                    raise ValueError("zstd failed")
                return result
            finally:
                proc.kill()


def pack(root, output, dataset, level=3, companion=False, limit=LIMIT, content="results-only"):
    if content not in {"full", "results-only"}:
        raise ValueError("MODE must be full or results-only")
    if not 1 <= level <= 9:
        raise ValueError("ZSTD_LEVEL must be 1 through 9")
    if output.is_symlink() or output.resolve().is_relative_to(root.resolve()):
        raise ValueError("Bundle output must be an ordinary directory outside Datasets")
    started = datetime.now(timezone.utc).isoformat()
    names = discover(root, dataset)
    version = subprocess.check_output(["zstd", "--version"], text=True).strip()
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if not re.search(r"v1\.(?:[5-9]|[1-9][0-9]+)\.", version):
        raise ValueError("Require Zstandard CLI 1.5.x or newer 1.x")
    log(f"  Content: {content}", BackgroundColors.GREEN)
    if content == "full":
        log(
            "  Private snapshot. Review traffic, models and redistribution rights before sharing.",
            BackgroundColors.YELLOW,
        )
    log("Checking file hashes and screening for private data...")
    state, included, excluded, dashboard = plan(root, names, content, companion)
    output.mkdir(mode=0o700, parents=True, exist_ok=True)
    total = sum(v["size"] for v in included.values())
    bound = (
        total
        + total // 50
        + sum(included[k]["size"] for k in dashboard)
        + 32768 * (len(state) + len(names) + 1)
        + 16 * BLOCK
    )
    free = shutil.disk_usage(output).free
    log("\nDisk space", BackgroundColors.BOLD + BackgroundColors.CYAN)
    excluded_size = sum(v["size"] for v in excluded.values())
    log(f"  Inventory total     {format_size(total + excluded_size)}")
    log(f"  Excluded files      {format_size(excluded_size)}")
    log(f"  Selected files      {format_size(total)}")
    log(f"  Estimated maximum   {format_size(bound)}")
    log(f"  Available           {format_size(free)}")
    if free < bound:
        raise ValueError("Insufficient disk space")

    def write_tar(pipe):
        with tarfile.open(fileobj=pipe, mode="w|", bufsize=BLOCK) as tar:
            for name in names:
                info = tarfile.TarInfo(name)
                info.type = tarfile.DIRTYPE
                info.mode = 0o755
                tar.addfile(info)
            for name, meta in included.items():
                info = tarfile.TarInfo(name)
                info.size = meta["size"]
                with (root / name).open("rb") as source:
                    tar.addfile(info, source)

    with tempfile.TemporaryDirectory(dir=output, prefix=".preparing-") as tmp:
        folder = Path(tmp)
        log(f"\nCompressing with Zstandard level {level}...")
        parts, checksum = pipeline(
            ["--single-thread", f"-{level}"], write_tar, lambda stream: split(stream, folder, limit)
        )
        for name in dashboard:
            dest = folder / "dashboard" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, dest)
            if digest(dest) != included[name]["sha256"]:
                raise ValueError(f"Dashboard copy changed: {name}")
        verify_inventory(state, inventory(root, names))
        current = discover(root, dataset, report=False)
        if current != names:
            raise ValueError(f"Dataset selection changed during packaging: {sorted(set(current) ^ set(names))}")
        prepared = datetime.now(timezone.utc)
        final = output / snapshot_name(prepared, content, checksum)
        stem = record_stem(final.name, dataset)
        archive = f"{stem}.tar.zst"
        for i, part in enumerate(parts, 1):
            name = part_name(archive, len(parts), i)
            (folder / part["name"]).rename(folder / name)
            part["name"] = name
        index = dict(
            selected=names,
            mode=content,
            included=included,
            excluded=excluded,
            dashboard=dashboard,
            archive=archive,
            sha256=checksum,
            parts=parts,
            format="tar.zst",
            level=level,
            threads=1,
            zstd=version,
            revision=revision,
            started_utc=started,
            prepared_utc=prepared.isoformat(),
            scope="Selected dataset trees, pre/post inventory and file hashes; private review required",
        )
        manifest = folder / f"{stem}.json"
        manifest.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf8")
        compressed = sum(part["size"] for part in parts)
        size = manifest.stat().st_size + compressed
        if len(parts) >= 100 or manifest.stat().st_size > LIMIT:
            raise ValueError("Zenodo record file limits exceeded")
        log("Verifying archive and file checksums...")
        restore(folder, None)
        if os.path.lexists(final):
            raise FileExistsError(f"Snapshot already exists: {final}")
        folder.rename(final)
        log("\nVerified bundle", BackgroundColors.BOLD + BackgroundColors.GREEN)
        log(f"  Original files      {format_size(total)}")
        log(f"  Compressed archive  {format_size(compressed)}")
        saved = total - compressed
        if total:
            label = "Space saved" if saved >= 0 else "Size increase"
            log(
                f"  {label:<20}{format_size(abs(saved))} ({abs(saved) / total:.2%})",
                BackgroundColors.GREEN if saved >= 0 else BackgroundColors.YELLOW,
            )
        else:
            log("  Space saved         N/A (empty input)", BackgroundColors.YELLOW)
        log(f"  Record size         {format_size(size)} including manifest")
        log(
            f"  Extra quota needed  {format_size(max(0, size - LIMIT))}",
            BackgroundColors.YELLOW if size > LIMIT else BackgroundColors.GREEN,
        )
        log(f"  Record files        {len(parts) + 1} / 100")
        log(f"\nOutput: {final}\n", BackgroundColors.GREEN)
        return final


def restore(folder, destination):
    manifests = [p for p in folder.iterdir() if p.name == "manifest.json" or p.match(f"{RECORD_PREFIX}*.json")]
    if len(manifests) != 1 or not stat.S_ISREG(manifests[0].lstat().st_mode):
        raise ValueError("Expected exactly one regular bundle manifest")
    manifest = manifests[0]
    index = json.loads(manifest.read_text(encoding="utf8"))
    parts = index["parts"]
    if not parts or len(parts) >= 100:
        raise ValueError("Invalid number of parts")
    archive = index.get("archive", ARCHIVE)
    if archive != ARCHIVE or manifest.name != "manifest.json":
        prepared = datetime.fromisoformat(index["prepared_utc"])
        stem = snapshot_name(prepared, index["mode"], index["sha256"])
        if manifest.name != "manifest.json":
            # Combined bundles and older individual downloads omit the dataset.
            selected = index["selected"]
            dataset = None
            if manifest.name != f"{record_stem(stem)}.json" and isinstance(selected, list) and len(selected) == 1:
                dataset = selected[0]
            stem = record_stem(stem, dataset)
            if manifest.name != f"{stem}.json":
                raise ValueError("Invalid manifest name")
        if archive != f"{stem}.tar.zst":
            raise ValueError("Invalid archive name")
    paths = []
    for i, part in enumerate(parts, 1):
        expected = part_name(archive, len(parts), i)
        path = folder / expected
        if (
            part["name"] != expected
            or not stat.S_ISREG(path.lstat().st_mode)
            or path.stat().st_size != part["size"]
            or digest(path) != part["sha256"]
        ):
            raise ValueError(f"Invalid part: {expected}")
        paths.append(path)

    def join(pipe):
        h = hashlib.sha256()
        for path in paths:
            with path.open("rb") as source:
                while chunk := source.read(BLOCK):
                    h.update(chunk)
                    pipe.write(chunk)
        if h.hexdigest() != index["sha256"]:
            raise ValueError("Archive checksum mismatch")

    def unpack(stream):
        files = index["included"].copy()
        directories = set(index["selected"])
        with tarfile.open(fileobj=stream, mode="r|", bufsize=BLOCK) as tar:
            for member in tar:
                name = member.name
                p = safe(name)
                if member.isdir() and name in directories and len(p.parts) == 1:
                    directories.remove(name)
                    if destination:
                        (stage / p).mkdir()
                    continue
                meta = files.pop(name, None)
                if (
                    not member.isfile()
                    or not meta
                    or p.parts[0] not in index["selected"]
                    or member.size != meta["size"]
                ):
                    raise ValueError(f"Unexpected archive member: {name}")
                source = tar.extractfile(member)
                assert source
                h = hashlib.sha256()
                if destination:
                    (stage / p).parent.mkdir(parents=True, exist_ok=True)
                with source, (stage / p).open("xb") if destination else open(os.devnull, "wb") as target:
                    while chunk := source.read(BLOCK):
                        h.update(chunk)
                        target.write(chunk)
                if h.hexdigest() != meta["sha256"]:
                    raise ValueError(f"Member checksum mismatch: {name}")
        if files or directories:
            raise ValueError("Missing archive members")
        while chunk := stream.read(BLOCK):
            if chunk.strip(b"\0"):
                raise ValueError("Unexpected trailing archive data")

    if destination is None:
        pipeline(["-d"], join, unpack)
    else:
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            stage = Path(temp)
            pipeline(["-d"], join, unpack)
            stage.rename(destination)


def main():
    """Parse one local bundle command and dispatch generation or verified restoration."""
    from Scripts import help_bundle

    try:
        args = help_bundle.parser().parse_args()
    except SystemExit as stopped:
        if stopped.code == 0:
            print(help_bundle.section(help_bundle.options()))
        raise
    if args.command == "restore":
        if args.destination.resolve().is_relative_to(Path("Datasets").resolve()):
            raise ValueError("Restore outside Datasets")
        restore(args.folder, args.destination)
    else:
        pack(
            Path("Datasets"),
            Path("Bundle"),
            None if args.command == "all" else os.getenv("DATASET", ""),
            int(os.getenv("ZSTD_LEVEL", "3")),
            os.getenv("DASHBOARD") == "1",
            content=os.getenv("MODE", "results-only"),
        )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError, KeyError) as error:
        log(f"Bundle failed: {error}", BackgroundColors.RED, error=True)
        raise SystemExit(1) from error
