"""Prepare and consume a platform-specific, hash-checked CPU wheelhouse and browser."""

from __future__ import annotations

import hashlib
import io
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
from urllib.request import urlopen
from zipfile import ZipFile

SHELL = "chromium_headless_shell-1208"
BROWSERS = {
    "linux": ("linux64", "2536e97d8f410df0394b3e7c4252e88ce9f239f04f3af4e247a26caf45baf49e"),
    "darwin": ("mac-arm64", "8510b9b1575538aa6a092ed16d981738b2ebf52c5e41ea4c54a7ce16756cdcf5"),
}


def validate_lock(snapshot: bytes) -> None:
    """Allow only generated version pins, local markers and SHA-256 continuations. No pip directives."""
    names: set[str] = set()
    need_hash = False
    for line in snapshot.decode("ascii").splitlines():
        if not need_hash and line.startswith("#") and not line.endswith(chr(92)):
            continue
        continuation = line.endswith(" " + chr(92))
        value = line[:-2] if continuation else line
        if need_hash:
            if not re.fullmatch(r"    --hash=sha256:[a-f0-9]{64}", value):
                raise ValueError("Invalid demo wheel hash or continuation")
        else:
            pin = re.fullmatch(
                r'([a-z0-9][a-z0-9.-]*)==[0-9A-Za-z.+_-]+(?: ; sys_platform == "(?:linux|darwin)")?', value
            )
            if not continuation or not pin or pin[1] in names:
                raise ValueError("Expected unique, exact demo wheel versions")
            names.add(pin[1])
        need_hash = continuation
    if need_hash or "pyyaml" not in names:
        raise ValueError("Incomplete demo dependency lock")


def directory(value: str | None, root: Path) -> Path:
    """Keep local assets separate from the checkout and refuse ambiguous paths."""
    if value is None:
        value = f"~/.local/share/ddos-detector/assets-{sys.platform}-{platform.machine()}"
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("Expected a nonempty --demo-assets directory")
    path = Path(value).expanduser().absolute()
    if sys.platform == "darwin" and path.parts[1:2] in (("tmp",), ("var",)):
        path = Path("/private") / path.relative_to("/")
    if path != path.resolve() or path == Path("/") or path.is_relative_to(root):
        raise ValueError("Select an asset directory outside the checkout without traversal or symlinks")
    return path


def offline_args(folder: Path, snapshot: bytes) -> list[str]:
    """Only expose a flat directory of local wheels to the hash-requiring pip install."""
    validate_lock(snapshot)
    lock = folder / "requirements-demo.lock"
    wheels = folder / "wheels"
    if folder.is_symlink() or wheels.is_symlink() or not wheels.is_dir():
        raise ValueError("Missing offline wheels. Prepare with make demo-assets on the same platform.")
    for item in [lock, *wheels.iterdir()]:
        if not stat.S_ISREG(item.lstat().st_mode) or (item != lock and item.suffix != ".whl"):
            raise ValueError("Expected only regular local wheels and a lock file")
    if lock.stat().st_size != len(snapshot) or lock.read_bytes() != snapshot:
        raise ValueError("Offline asset lock mismatch")
    return ["--no-index", "--find-links", wheels.as_uri()]


def browser(folder: Path, destination: Path | None = None) -> None:
    """Verify the entire archive against the repository pin before extracting private bytes."""
    name, digest = BROWSERS[sys.platform]
    path = folder / "chromium.zip"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 150 * 1024**2:
        raise ValueError("Missing or invalid offline Chromium archive")
    with path.open("rb") as stream:
        raw = stream.read(150 * 1024**2 + 1)
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Offline Chromium checksum mismatch")
    if destination is None:
        return

    with ZipFile(io.BytesIO(raw)) as archive:
        for item in archive.infolist():
            if not item.filename.startswith(f"chrome-headless-shell-{name}/") or ".." in Path(item.filename).parts:
                raise ValueError("Unexpected browser path")
            target = Path(archive.extract(item, destination / SHELL))
            if item.external_attr >> 16 & stat.S_IXUSR:
                target.chmod(0o755)


def prepare(folder: Path, snapshot: bytes, env: dict[str, str], python: Path) -> None:
    """Publish only complete new assets. The caller owns the isolated boot interpreter."""
    validate_lock(snapshot)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    owner = folder.stat()
    success = False
    try:
        lock = folder / "requirements-demo.lock"
        lock.write_bytes(snapshot)
        subprocess.run(
            [
                python,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "download",
                "--disable-pip-version-check",
                "--require-hashes",
                "--only-binary=:all:",
                "--no-deps",
                "--no-cache-dir",
                "--dest",
                folder / "wheels",
                "-r",
                lock,
            ],
            check=True,
            env=env,
            cwd=folder,
        )
        name, _ = BROWSERS[sys.platform]
        url = (
            f"https://cdn.playwright.dev/chrome-for-testing-public/145.0.7632.6/{name}/chrome-headless-shell-{name}.zip"
        )
        with urlopen(url, timeout=120) as response, (folder / "chromium.zip").open("xb") as output:
            while block := response.read(1024**2):
                if output.tell() + len(block) > 150 * 1024**2:
                    raise ValueError("Oversized browser download")
                output.write(block)
        offline_args(folder, snapshot)
        browser(folder)
        success = True
    finally:
        if not success and os.path.samestat(owner, folder.lstat()):
            shutil.rmtree(folder)
