"""Offline setup, local image construction and restricted execution contracts."""

import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest
import yaml

from Scripts import demo_assets as assets, demo_container as container, demo_setup as setup
from utils.configuration import parse_yaml


@pytest.mark.parametrize(
    "extra",
    [
        b"--find-links https://example.invalid",
        b"name @ https://example.invalid/other.whl",
        b"--index-url https://example.invalid",
        b"-r other",
        b"name @ file:///other",
        b"x==1",
    ],
)
def test_lock_rejects_pip_directives(extra):
    lock = setup.LOCK.read_bytes()
    assets.validate_lock(lock)
    with pytest.raises(ValueError):
        assets.validate_lock(lock.rstrip(b"\n") + b"\n" + extra)


def test_local_sources_only(tmp_path):
    folder = assets.directory(str(tmp_path.resolve() / "local assets"), setup.ROOT)
    wheels = folder / "wheels"
    wheels.mkdir(parents=True)
    lock = setup.LOCK.read_bytes()
    target = folder / setup.LOCK.name
    target.write_bytes(lock)
    assert assets.offline_args(folder, lock) == ["--no-index", "--find-links", wheels.as_uri()]
    target.write_bytes(lock[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        assets.offline_args(folder, lock)
    (wheels / "bad.whl").symlink_to(target)
    with pytest.raises(ValueError, match="regular"):
        assets.offline_args(folder, lock)
    (folder / "chromium.zip").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        assets.browser(folder, folder / "browser")
    assert not (folder / "browser").exists()
    with pytest.raises(FileExistsError):
        assets.prepare(folder, lock, {}, target)
    assert target.read_bytes() == lock[:-1]


@pytest.mark.parametrize("setting", ["offline: maybe", "offline: true, offline: false", "ofline: true", "assets: 1"])
def test_invalid_offline_settings(setting):
    with pytest.raises(ValueError):
        setup.settings("demo_setup: {" + setting + "}")


def test_offline_missing_before_subprocess(tmp_path, monkeypatch):
    config = tmp_path / "profile.yaml"
    config.write_text(f"demo_setup: {{offline: true, assets: '{tmp_path}/missing'}}")
    monkeypatch.setattr(setup.sys, "argv", ["demo_setup.py", "demo-bootstrap", "--config", str(config)])
    monkeypatch.delenv("ARGS", raising=False)
    monkeypatch.setattr(setup, "require_platform", lambda: None)
    monkeypatch.setattr(setup.subprocess, "run", lambda *a, **kw: pytest.fail("Unexpected subprocess"))
    with pytest.raises(SystemExit) as error:
        setup.main()
    assert error.value.code == 2


def test_container_precedence(tmp_path):
    path = tmp_path / "profile.yaml"
    config = "demo_container: {task: demo-analysis, volume: ddos-demo-test}\ndemo_setup: {offline: true}"
    path.write_text(config)
    args = ["--config", str(path)]
    run = ["demo-container-run", *args]
    assert container.options(run) == (False, "ddos-demo-test", "demo-analysis", ["--enable-provenance"])
    assert container.options(
        [
            *run,
            "--container-task",
            "demo",
            "--container-volume",
            "ddos-demo-other",
            "--demo-profile",
            "small",
            "--disable-provenance",
        ]
    ) == (False, "ddos-demo-other", "demo", ["--demo-profile", "small", "--disable-provenance"])
    with pytest.raises(ValueError, match="online"):
        container.options(["demo-container-build", *args])
    assert container.options(["demo-container-build", *args, "--online"])[0]
    with pytest.raises(ValueError, match="offline"):
        container.options([*run, "--online"])
    assert parse_yaml(config, yaml.safe_load) == parse_yaml("{}", yaml.safe_load)


def test_deterministic_context():
    data = container.context(container.ROOT)
    assert data == container.context(container.ROOT)
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        assert all(member.isfile() and not member.mtime for member in archive)
        assert "config.yaml" not in archive.getnames()
        assert container.DOCKERFILE in archive.getnames()
        assert not any(name.startswith((".", "Datasets/", "Logs/", "Bundle/")) for name in archive.getnames())


def test_dashboard_help_in_context(tmp_path: Path) -> None:
    """Require the allowlisted dashboard launcher to display offline help with only its packaged helper."""
    scripts = tmp_path / "Scripts"
    scripts.mkdir()
    with tarfile.open(fileobj=io.BytesIO(container.context(container.ROOT))) as archive:
        for name in ("demo_dashboard_check.py", "demo_dashboard_help.py"):
            member = archive.getmember("Scripts/" + name)
            assert member.isfile()
            stream = archive.extractfile(member)
            assert stream is not None
            with stream, (scripts / name).open("xb") as target:
                target.write(stream.read())
    result = subprocess.run(
        [sys.executable, "-B", "-S", "-W", "error", "-m", "Scripts.demo_dashboard_check", "--help"],
        cwd=tmp_path,
        env={"PATH": "", "HOME": str(tmp_path), "PYTHONUTF8": "1"},
        text=True,
        capture_output=True,
        timeout=10,
    )
    assert result.returncode == 0 and not result.stderr, result.stderr
    assert "usage: demo_dashboard_check.py" in result.stdout
    assert "No operational flags" in result.stdout


@pytest.mark.parametrize("path", [".env", "config.yaml", "utils/../private.py", "Scripts/demo_link.py", "utils/*.py"])
def test_refuse_unsafe_context(tmp_path, path):
    root = tmp_path.resolve()
    policy = root / container.POLICY
    policy.parent.mkdir()
    policy.write_text("**\n!" + path + "\n")
    (root / "Scripts").mkdir()
    (root / "Scripts/demo_link.py").symlink_to(policy)
    with pytest.raises(ValueError, match="Unsafe"):
        container.context(root)


def test_local_socket_only(tmp_path, monkeypatch):
    for key in ("DOCKER_CONTEXT", "BUILDKIT_HOST", "BUILDX_BUILDER"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DOCKER_HOST", "tcp://example.invalid")
    with pytest.raises(ValueError, match="local"):
        container.local_engine(tmp_path, False)
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    monkeypatch.setattr(container, "docker", lambda *args: str(setup.LOCK))
    assert container.local_engine(tmp_path, True)[-2:] == ["--config", str(tmp_path)]
    assert json.loads((tmp_path / "config.json").read_text()) == {"cliPluginsExtraDirs": [str(setup.ROOT)]}


def test_volume_guard_and_disconnected_flags(monkeypatch):
    name = "ddos-demo-unit"
    metadata: dict[str, object] = dict(
        Name=name, Driver="local", Scope="local", Options={"device": "/"}, Labels={container.LABEL: "outputs-v1"}
    )
    monkeypatch.setattr(
        container, "docker", lambda client, cmd, action, *args: name if action == "ls" else json.dumps([metadata])
    )
    for bad in (name, "/tmp", "ddos-demo-x,dst=/host"):
        with pytest.raises(ValueError):
            container.volume([], bad)
    metadata["Options"] = None
    calls = []
    monkeypatch.setattr(container, "inspect_image", lambda *args: "fixed")
    monkeypatch.setattr(container.subprocess, "run", lambda command, check: calls.append(command))
    container.launch(["docker"], "tag", name, "demo", [])
    assert {"--network=none", "--pull=never", "--read-only", "--cap-drop=ALL", "--user=10001:10001", "fixed"} <= set(
        calls[0]
    )
    assert calls[0][calls[0].index("--mount") + 1] == f"type=volume,src={name},dst=/results"
