"""Build a clean CPU demo without touching a pre-existing environment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "requirements-demo.lock"
PIP = [
    "-I",
    "-m",
    "pip",
    "--isolated",
    "install",
    "--disable-pip-version-check",
    "--require-hashes",
    "--only-binary=:all:",
    "--no-deps",
    "--force-reinstall",
    "--no-cache-dir",
]


def environment(folder: Path) -> dict[str, str]:
    """Keep temporary state, browser downloads and logs away from existing profiles."""
    return dict(
        PATH=os.defpath,
        HOME=str(folder),
        TMPDIR=str(folder),
        PIP_CONFIG_FILE=os.devnull,
        PLAYWRIGHT_BROWSERS_PATH=str(folder / "browsers"),
        XDG_CACHE_HOME=str(folder / "cache"),
        MPLCONFIGDIR=str(folder / "mpl"),
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        CUDA_VISIBLE_DEVICES="",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
    )


def require_platform() -> None:
    """Reject unvalidated interpreter and wheel targets before any download."""
    if (
        sys.implementation.name != "cpython"
        or sys.version_info[:2] != (3, 12)
        or (sys.platform, platform.machine()) not in {("darwin", "arm64"), ("linux", "x86_64")}
    ):
        raise ValueError("Use CPython 3.12 on macOS arm64 or Linux x86-64")


def parent_setting(text: str, cli: list[str], default: Path) -> Path:
    """Resolve the parent of a new private directory. Never adopt an existing environment."""
    import yaml

    try:
        root = yaml.compose(text, Loader=yaml.SafeLoader)
        if root is not None and not isinstance(root, yaml.MappingNode):
            raise ValueError("Expected a YAML mapping")
        sections = [v for k, v in root.value if k.value == "demo_setup"] if root else []
        if len(sections) > 1:
            raise ValueError("Duplicate demo_setup")
        if sections:
            section = sections[0]
            if (
                not isinstance(section, yaml.MappingNode)
                or len(section.value) > 1
                or any(key.value != "parent" for key, _ in section.value)
            ):
                raise ValueError("Expected only demo_setup.parent")
        if root and any(
            isinstance(k, yaml.ScalarNode)
            and k.value.startswith(("demo_setup", "demo-setup"))
            and k.value != "demo_setup"
            for k, _ in root.value
        ):
            raise ValueError("Unknown demo setup section")
        shared = yaml.safe_load(text)
    except yaml.YAMLError:
        raise ValueError("Invalid demo configuration YAML") from None
    section_config = (shared or {}).get("demo_setup", {})
    if not isinstance(section_config, dict) or set(section_config) - {"parent"} or (section_config and not sections):
        raise ValueError("Expected explicit demo_setup settings")
    if len(set(cli)) > 1:
        raise ValueError("Conflicting --demo-parent paths")
    value = cli[0] if cli else section_config.get("parent", str(default))
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError("Expected a nonempty demo parent directory")
    parent = Path(value)
    if ".." in parent.parts or parent.is_symlink() or not parent.is_dir():
        raise ValueError("Choose an existing directory without traversal or symlinks")
    resolved = parent.resolve(strict=True)
    canonical = parent.absolute()
    if sys.platform == "darwin" and canonical.parts[1:2] in (("tmp",), ("var",)):
        canonical = Path("/private") / canonical.relative_to("/")
    if canonical != resolved:
        raise ValueError("Choose a parent without symlink components")
    if resolved == Path("/") or resolved.is_relative_to(ROOT):
        raise ValueError("Select a private demo parent outside the checkout")
    return resolved


def load_parent(config: Path | None, cli: list[str], default: Path, scratch: Path, snapshot: bytes) -> Path:
    """Use the locked parser even on an interpreter without PyYAML."""
    path = config if config is not None else ROOT / "config.yaml"
    text = path.read_text(encoding="utf8") if config is not None or path.exists() else "{}"
    (pin,) = [block for block in re.split(r"\n(?=\S)", snapshot.decode("utf8")) if block.startswith("pyyaml==")]
    spec = scratch / "yaml.lock"
    spec.write_text(pin + "\n", encoding="utf8")
    bootstrap = scratch / "bootstrap"
    subprocess.run(
        [sys.executable, "-I", "-B", "-m", "venv", bootstrap], check=True, cwd=scratch, env=environment(scratch)
    )
    target = scratch / "parser"
    subprocess.run(
        [bootstrap / "bin/python", *PIP, "--target", target, "-r", spec],
        check=True,
        cwd=scratch,
        env=environment(scratch),
    )
    sys.path.insert(0, str(target))
    try:
        return parent_setting(text, cli, default)
    finally:
        sys.path.pop(0)


def install(folder: Path) -> dict[str, float]:
    """Provision and test a new environment, with no system package installation."""
    python = folder / "bin/python"
    env = environment(folder)
    durations = {}

    def run(name: str, *command: str | Path) -> None:
        start = time.monotonic()
        subprocess.run(command, check=True, cwd=folder, env=env)
        durations[name] = round(time.monotonic() - start, 3)

    run("venv", sys.executable, "-I", "-B", "-m", "venv", folder)
    run("packages", python, *PIP, "-r", folder / LOCK.name)
    run("dependencies", python, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check", "check")
    run("browser_install", python, "-I", "-m", "playwright", "install", "--only-shell", "chromium")
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1")
    run("imports_and_browser", python, "-P", "-W", "error", "-m", "Scripts.demo_verify")
    run("cli", python, "-P", "-W", "error", "-m", "ablation", "--help")
    run("dashboard", python, "-P", "-W", "error", "-m", "Dashboards.smoke_check")
    return durations


def execute(args: argparse.Namespace) -> dict:
    """Keep only a successfully verified bootstrap. Smoke runs are always disposable."""
    require_platform()
    started = time.monotonic()
    snapshot = LOCK.read_bytes()
    keep = args.action == "demo-bootstrap"
    default = Path.home() if keep else Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory() as scratch:
        parent = load_parent(args.config, args.demo_parent, default, Path(scratch), snapshot)
    folder = Path(tempfile.mkdtemp(prefix="ddos-demo-", dir=parent))
    owner = folder.stat()
    complete = False
    try:
        private_lock = folder / LOCK.name
        with private_lock.open("xb") as stream:
            stream.write(snapshot)
        timings = install(folder)
        if private_lock.read_bytes() != snapshot or LOCK.read_bytes() != snapshot:
            raise ValueError("Dependency lock changed during setup")
        report = dict(
            platform=sys.platform,
            architecture=platform.machine(),
            python=platform.python_version(),
            lock_sha256=hashlib.sha256(snapshot).hexdigest(),
            seconds=timings,
            total_seconds=round(time.monotonic() - started, 3),
            environment=str(folder) if keep else None,
        )
        if not os.path.samestat(owner, folder.lstat()):
            raise ValueError("Demo directory changed during installation")
        complete = True
        return report
    finally:
        if not (keep and complete):
            if os.path.samestat(owner, folder.lstat()):
                shutil.rmtree(folder)


def main() -> None:
    """Parse literal Make arguments and return nonzero on incomplete verification."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("demo-bootstrap", "demo-smoke"))
    parser.add_argument("--config", action="append", type=Path, help="Select YAML instead of config.yaml")
    parser.add_argument(
        "--demo-parent", action="append", default=[], help="Existing private parent outside the checkout"
    )
    try:
        args = parser.parse_args([*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))])
        if args.config:
            if len(set(args.config)) > 1:
                parser.error("Conflicting --config paths")
            args.config = args.config[0]
        print(json.dumps(execute(args), sort_keys=True))
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
