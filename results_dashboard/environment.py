"""Prepare the dashboard environment without redundant installations."""

import argparse
import subprocess
import sys
from pathlib import Path


REQUIREMENT_PROBE = """
import sys
from importlib.metadata import version
from pathlib import Path

from packaging.requirements import Requirement

manifest = Path(sys.argv[1])

for line in manifest.read_text(encoding="utf-8").splitlines():
    line = line.strip()

    if not line or line.startswith("#"):
        continue

    requirement = Requirement(line)

    if requirement.marker and not requirement.marker.evaluate():
        continue

    if not requirement.specifier.contains(version(requirement.name)):
        raise SystemExit(1)
"""


def environment_python(environment: Path) -> Path:
    """Resolve the Python executable of a platform-specific environment."""
    if sys.platform == "win32":
        return environment / "Scripts" / "python.exe"

    return environment / "bin" / "python"


def dependencies_ready(python: Path, requirements: Path) -> bool:
    """Verify direct requirements and dependency consistency."""
    probe = subprocess.run(
        [str(python), "-c", REQUIREMENT_PROBE, str(requirements)],
        capture_output=True,
        text=True,
        check=False,
    )

    if probe.returncode != 0:
        return False

    check = subprocess.run(
        [str(python), "-m", "pip", "check"],
        capture_output=True,
        text=True,
        check=False,
    )

    return check.returncode == 0


def ensure_environment(
    environment: Path,
    requirements: Path,
) -> None:
    """Create or repair the environment only when necessary."""
    environment = environment.expanduser().resolve()
    requirements = requirements.resolve(strict=True)
    python = environment_python(environment)

    if not python.is_file():
        print("Creating independent dashboard environment...", flush=True)

        subprocess.run(
            [sys.executable, "-m", "venv", str(environment)],
            check=True,
        )

    if dependencies_ready(python, requirements):
        print("Dashboard dependencies are ready.", flush=True)
        return

    print("Installing missing or incompatible dashboard dependencies...", flush=True)

    subprocess.run(
        [
            str(python),
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            "--no-input",
            "--no-user",
            "-r",
            str(requirements),
        ],
        check=True,
    )

    subprocess.run(
        [str(python), "-m", "pip", "check"],
        check=True,
    )

    if not dependencies_ready(python, requirements):
        raise RuntimeError("Dashboard requirements remain unsatisfied.")

    print("Dashboard dependencies are ready.", flush=True)


def main() -> None:
    """Prepare the independent dashboard Python environment."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--venv", type=Path, required=True)
    parser.add_argument(
        "--requirements",
        type=Path,
        required=True,
    )

    arguments = parser.parse_args()

    ensure_environment(
        arguments.venv,
        arguments.requirements,
    )


if __name__ == "__main__":
    main()
