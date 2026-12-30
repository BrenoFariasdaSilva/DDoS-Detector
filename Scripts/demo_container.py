"""Build a small local CPU image from a fixed set of public files, never the working directory."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shlex
import stat
import subprocess
import sys
import tarfile
import tempfile

from utils.wine_source import verified_bytes

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = "containers/demo.Dockerfile"
POLICY = DOCKERFILE + ".dockerignore"
LABEL = "org.ddos-detector.demo"
PLATFORM = "linux/amd64"


def context(root: Path) -> bytes:
    """Send only explicit regular files. No generic archive, config, secrets or host metadata."""
    policy_file = root / POLICY
    if policy_file.resolve() != policy_file or not policy_file.is_file():
        raise ValueError("Missing regular container allowlist")
    policy = policy_file.read_text(encoding="utf8").splitlines()
    if policy[:1] != ["**"] or len(set(policy)) != len(policy):
        raise ValueError("Invalid container allowlist")
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w") as stream:
        for line in policy[1:]:
            name = line.removeprefix("!")
            path = root / name
            allowed = name in {
                "Makefile",
                "requirements-demo.lock",
                DOCKERFILE,
                "demo.py",
                "examples/wine/wine.data",
                "examples/wine/README.md",
                "demo_analysis.py",
                "demo_recovery.py",
                "ablation.py",
                "examples/demo-analysis/manifest.json",
                "examples/demo-analysis/Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv",
            } or (
                name.startswith(("utils/", "Scripts/demo_", "Dashboards/", "classifiers/"))
                and path.suffix in {".py", ".js", ".css", ".html"}
            )
            if (
                not allowed
                or not line.startswith("!")
                or not re.fullmatch(r"[a-zA-Z0-9_-][a-zA-Z0-9_./-]*", name)
                or any(part.startswith(".") for part in Path(name).parts)
                or path.resolve() != path
                or not path.is_relative_to(root)
                or not stat.S_ISREG(path.lstat().st_mode)
            ):
                raise ValueError("Unsafe container context path")
            raw = verified_bytes(path) if name == "examples/wine/wine.data" else path.read_bytes()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            stream.addfile(info, io.BytesIO(raw))
    if not {"!" + DOCKERFILE, "!requirements-demo.lock", "!Makefile"}.issubset(policy):
        raise ValueError("Missing required public inputs")
    return data.getvalue()


def image(data: bytes) -> str:
    """Bind the local image name to the exact deterministic build context."""
    return "ddos-detector-demo:" + hashlib.sha256(data).hexdigest()


def build(data: bytes, client: list[str]) -> None:
    """Prepare online without pushing to a registry or exposing the host checkout."""
    subprocess.run(
        [
            *client,
            "build",
            "--platform",
            PLATFORM,
            "--file",
            DOCKERFILE,
            "--tag",
            image(data),
            "--label",
            f"{LABEL}={image(data)}",
            "--load",
            "-",
        ],
        input=data,
        check=True,
    )


TASKS = ("demo", "demo-analysis", "demo-recovery", "demo-verify")


def docker(client: list[str], *args: str) -> str:
    """Read Docker metadata, never pulling an image."""
    return subprocess.check_output([*client, *args], text=True).strip()


def local_engine(folder: Path, building: bool) -> list[str]:
    """Refuse remote contexts and remote builders before contacting an engine."""
    if os.environ.get("BUILDX_BUILDER") or os.environ.get("BUILDKIT_HOST"):
        raise ValueError("Use the local Docker builder")
    address = os.environ.get("DOCKER_HOST")
    if not address or os.environ.get("DOCKER_CONTEXT"):
        address = docker(["docker"], "context", "inspect", "--format", '{{(index .Endpoints "docker").Host}}')
    if not address.startswith("unix:///"):
        raise ValueError("Select a local Docker socket for the demo")
    # Do not inherit proxies, registries, credentials, or builder selections from Docker config.
    if building:
        path = docker(
            ["docker", "--host", address],
            "info",
            "--format",
            '{{range .ClientInfo.Plugins}}{{if eq .Name "buildx"}}{{.Path}}{{end}}{{end}}',
        )
        if not path or not Path(path).is_file():
            raise ValueError("Install the Docker Buildx plugin")
        (folder / "config.json").write_text(
            json.dumps({"cliPluginsExtraDirs": [str(Path(path).resolve().parent)]}), encoding="utf8"
        )
    return ["docker", "--host", address, "--config", str(folder)]


def volume(client: list[str], name: str) -> None:
    """Initialize a local named output volume or verify an earlier demo volume."""
    if not re.fullmatch("ddos-demo-[a-z0-9][a-z0-9-]{0,47}", name):
        raise ValueError("Choose ddos-demo- plus 1 to 48 lowercase letters, digits or hyphens")
    if name not in docker(client, "volume", "ls", "-q").splitlines():
        docker(client, "volume", "create", "--driver", "local", "--label", f"{LABEL}=outputs-v1", name)
    (info,) = json.loads(docker(client, "volume", "inspect", name))
    if (
        info["Name"] != name
        or info["Driver"] != "local"
        or info["Scope"] != "local"
        or info["Options"]
        or (info.get("Labels") or {}).get(LABEL) != "outputs-v1"
    ):
        raise ValueError("Refusing an unrelated Docker volume or host mount")


def inspect_image(client: list[str], tag: str) -> str:
    """Require the local image produced for this context. Run by immutable ID."""
    (info,) = json.loads(docker(client, "image", "inspect", tag))
    config = info["Config"]
    if (
        info["Architecture"] != "amd64"
        or info["Os"] != "linux"
        or config["User"] != "10001:10001"
        or (config.get("Labels") or {}).get(LABEL) != tag
        or not re.fullmatch("sha256:[0-9a-f]{64}", info["Id"])
    ):
        raise ValueError("Unexpected demo image. Rebuild from this checkout.")
    return info["Id"]


def launch(client: list[str], tag: str, name: str, task: str, flags: list[str]) -> None:
    """Run one fixed Make target on a read-only filesystem, without host or network access."""
    identifier = inspect_image(client, tag)
    volume(client, name)
    subprocess.run(
        [
            *client,
            "run",
            "--rm",
            "--platform",
            PLATFORM,
            "--pull=never",
            "--network=none",
            "--user=10001:10001",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--tmpfs",
            "/tmp:rw,nosuid,nodev,size=512m",
            "--mount",
            f"type=volume,src={name},dst=/results",
            "--label",
            f"{LABEL}={tag}",
            identifier,
            task,
            "ARGS=" + shlex.join(flags),
        ],
        check=True,
    )


def select(values, fallback):
    """Accept repeated identical settings only."""
    if values and len(set(values)) != 1:
        raise ValueError("Conflicting repeated container options")
    return values[0] if values else fallback


def options(argv: list[str]) -> tuple[bool, str, str, list[str]]:
    """Translate only supported public fixture controls. Never mount or copy host configuration."""
    import yaml
    from utils.demo_profile import ProfileLoader
    from Scripts.demo_setup import settings

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("demo-container-build", "demo-container-run"))
    parser.add_argument("--config", action="append", type=Path, help="Select YAML instead of config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", dest="offline", action="store_true", default=None, help="Never prepare online")
    mode.add_argument("--online", dest="offline", action="store_false", help="Permit the online image build")
    parser.add_argument("--container-volume", action="append", help="Named output volume, default ddos-demo-results")
    parser.add_argument("--container-task", action="append", choices=TASKS, help="Public demo to run (default demo)")
    parser.add_argument("--demo-profile", action="append", choices=("tiny", "small", "wine"), help="CPU demo profile")
    capture = parser.add_mutually_exclusive_group()
    capture.add_argument("--enable-provenance", dest="capture", action="store_true", default=None)
    capture.add_argument("--disable-provenance", dest="capture", action="store_false")
    args = parser.parse_args(argv)
    path = select(args.config, ROOT / "config.yaml")
    raw = path.read_text(encoding="utf8") if args.config or path.exists() else "{}"
    setup = settings(raw)
    data = yaml.load(raw, Loader=ProfileLoader)
    if data is None:
        data = {}
    if not isinstance(data, dict) or any(
        not isinstance(data.get(k, {}), dict) for k in ("demo_container", "demo_setup", "demo", "provenance")
    ):
        raise ValueError("Expected YAML demo mappings")
    container = data.get("demo_container", {})
    if container.keys() - {"task", "volume"}:
        raise ValueError("Unknown demo_container setting")
    building = args.action == "demo-container-build"
    offline = args.offline if args.offline is not None else setup.get("offline", False)
    if type(offline) is not bool or (building and offline):
        raise ValueError("Image preparation needs --online. Run an existing local image offline.")
    if building and any([args.container_volume, args.container_task, args.demo_profile, args.capture is not None]):
        raise ValueError("Run options are unavailable during image preparation")
    if not building and args.offline is False:
        raise ValueError("The demo container always runs offline")
    task = select(args.container_task, container.get("task", "demo"))
    name = select(args.container_volume, container.get("volume", "ddos-demo-results"))
    enabled = args.capture if args.capture is not None else data.get("provenance", {}).get("enabled", True)
    if task not in TASKS or not isinstance(name, str) or type(enabled) is not bool:
        raise ValueError("Invalid demo task, volume or provenance setting")
    flags = []
    if task == "demo":
        profile = select(args.demo_profile, data.get("demo", {}).get("profile", "tiny"))
        if profile not in ("tiny", "small", "wine"):
            raise ValueError("Choose tiny, small or wine")
        flags.extend(["--demo-profile", profile])
    elif args.demo_profile:
        raise ValueError("Use --demo-profile with the demo task")
    if task != "demo-verify":
        flags.append("--enable-provenance" if enabled else "--disable-provenance")
    elif args.capture is not None:
        raise ValueError("The environment check does not record experiments")
    return building, name, task, flags


def main() -> None:
    """Keep online building strictly separate from disconnected execution."""
    try:
        import yaml
    except ModuleNotFoundError:
        sys.exit("Choose PYTHON_CMD with PyYAML installed for demo container controls")

    try:
        building, name, task, flags = options([*sys.argv[1:], *shlex.split(os.environ.get("ARGS", ""))])
        data = context(ROOT)
        tag = image(data)
        with tempfile.TemporaryDirectory() as temp:
            client = local_engine(Path(temp), building)
            if building:
                build(data, client)
                print(json.dumps({"image": tag, "id": inspect_image(client, tag), "bytes": len(data)}))
            else:
                launch(client, tag, name, task, flags)
    except (OSError, ValueError, yaml.YAMLError, subprocess.CalledProcessError) as error:
        sys.exit(f"Demo container failed: {error}")


if __name__ == "__main__":
    main()
