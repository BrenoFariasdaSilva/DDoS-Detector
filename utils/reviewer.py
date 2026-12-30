"""Rebuild the approved byte stream independently of any supplied archive."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import stat
from uuid import uuid4
from zipfile import ZipFile, ZipInfo

from utils import provenance_store as store

REVISION = "88a769685e9179330edb0240d353b7832a88e23b"
INVENTORY = "1fb21e39e4587f5a21d9184f5545b761165517eb3fb746c7ae1a934f82aa10d1"
GUIDE = "4cfc97c1c6133ee0bde1ac922404b821ae7d7b85407b5cc926b0b8f0a04b66ba"
CSV = "Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv"
BLOCKED = "Review required. Unexpected content or unsafe metadata. Do not distribute."
PROFILE = b"""provenance:
  enabled: true
  policy: compatibility
demo:
  profile: tiny
demo_analysis:
  archive: results.zip
"""
MAKE = b"""override ARGS := $(value ARGS)
export ARGS
PYTHON_CMD ?= python3
.PHONY: demo demo-analysis
demo:
\t@"$(PYTHON_CMD)" -B -W error demo.py
demo-analysis:
\t@"$(PYTHON_CMD)" -B -W error demo_analysis.py
"""


def read(path: Path) -> bytes:
    """Use link-free descriptors with a size ceiling even for untrusted ZIPs."""
    with store._directory(path.absolute().parent) as fd:
        info = os.stat(path.name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(BLOCKED)
        return b"".join(store._stream(fd, path.name, bounded=True))


def approved(path: Path, expected: str) -> bytes:
    """Only already reviewed, byte-identical inputs can enter the package."""
    data = read(path)
    if sha256(data).hexdigest() != expected:
        raise ValueError(BLOCKED)
    return data


def inspect_text(data: bytes) -> None:
    """Additional indicators for reviewers. Exact pins remain mandatory for every source."""
    if re.search(
        rb"(?i)\x00|/(?:users|home|root)/|[a-z]:\\users\\|https?://[^/\s]+@|"
        rb"-----BEGIN [A-Z ]*PRIVATE KEY|(?:api[_-]?key|password|secret|hostname)\s*[:=]\s*\S+|"
        rb"[\w.-]+@[\w.-]+\.[a-z]{2,}|\b[\w-]+\.(?:internal|local|lan)\b|\b(?:\d{1,3}\.){3}\d{1,3}\b",
        data,
    ):
        raise ValueError(BLOCKED)
    data.decode("utf8")


def zip_bytes(files: dict[str, bytes]) -> bytes:
    """Sort members and fix dates, permissions and platform. Store without compression."""
    output = BytesIO()
    with ZipFile(output, "w") as archive:
        for name, data in sorted(files.items()):
            if not re.fullmatch(r"[\w-][\w.-]*(?:/[\w-][\w.-]*)*", name, re.ASCII):
                raise ValueError(BLOCKED)
            info = ZipInfo(name)
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o600) << 16
            archive.writestr(info, data)
    return output.getvalue()


def payload(root: Path) -> dict[str, bytes]:
    """Build the only legal member set including the nested results archive."""
    pins = approved(root / "Scripts/reviewer.sha256", INVENTORY)
    files = {}
    for line in pins.decode("ascii").splitlines():
        checksum, name = line.split("  ")
        files[name] = approved(root / name, checksum)
    files["README.md"] = approved(root / "Scripts/reviewer.md", GUIDE)
    files["Makefile"] = MAKE
    files["config.yaml"] = PROFILE
    files["SOURCE.json"] = (
        json.dumps(dict(schema="reviewer-v1", commit=REVISION, inventory_sha256=INVENTORY), sort_keys=True) + "\n"
    ).encode()
    for data in files.values():
        inspect_text(data)
    result = files.pop("examples/demo-analysis/" + CSV)
    spec = json.loads(files["examples/demo-analysis/manifest.json"])
    if spec["files"] != {CSV: sha256(result).hexdigest()}:
        raise ValueError(BLOCKED)
    files["results.zip"] = zip_bytes({CSV: result})
    files["SHA256SUMS"] = "".join(
        f"{sha256(data).hexdigest()}  {name}\n" for name, data in sorted(files.items())
    ).encode("ascii")
    return files


def publish(path: Path, data: bytes) -> None:
    """Stage privately and link atomically without replacing any existing path."""
    with store._directory(path.parent, create=True) as parent:
        temp = uuid4().hex
        fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temp, path.name, src_dir_fd=parent, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.unlink(temp, dir_fd=parent)
        os.fsync(parent)


def audit(path: Path, files: dict[str, bytes]) -> None:
    """Require the exact directory tree and re-read every expected regular file."""
    children: dict[Path, set[str]] = {}
    for name in files:
        child = path / name
        while child != path:
            children.setdefault(child.parent, set()).add(child.name)
            child = child.parent
    for directory, names in children.items():
        with store._directory(directory) as fd, os.scandir(fd) as entries:
            for entry in entries:
                if entry.name not in names:
                    raise ValueError(BLOCKED)
                names.remove(entry.name)
            if names:
                raise ValueError(BLOCKED)
    for name, data in files.items():
        if read(path / name) != data:
            raise ValueError(BLOCKED)


def extract(path: Path, files: dict[str, bytes]) -> None:
    """Write trusted bytes only and check the tree before and after adding checksums."""
    with store._directory(path.parent, create=True) as parent:
        os.mkdir(path.name, 0o700, dir_fd=parent)
        owner = os.stat(path.name, dir_fd=parent, follow_symlinks=False)
        pending = files.copy()
        checksums = pending.pop("SHA256SUMS")
        for name, data in pending.items():
            if not os.path.samestat(owner, path.lstat()):
                raise ValueError(BLOCKED)
            publish(path / name, data)
        audit(path, pending)
        publish(path / "SHA256SUMS", checksums)
        audit(path, files)
        if not os.path.samestat(owner, path.lstat()):
            raise ValueError(BLOCKED)
