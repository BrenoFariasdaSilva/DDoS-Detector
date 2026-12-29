"""Check the demo contract without downloading wheels in ordinary unit tests."""

import argparse
from hashlib import sha256
import os
import re
import subprocess
import sys

from packaging.requirements import Requirement
import pytest
import yaml

from Scripts import demo_lock, demo_setup
from utils.configuration import parse_yaml


def test_lock_matches_inputs():
    """Validate direct constraints, complete hash lists and platform scope."""
    root = demo_setup.ROOT
    entries = demo_setup.LOCK.read_text().splitlines()
    pins = {}
    for line in entries:
        if line.startswith("#"):
            continue
        if line.startswith(" "):
            assert re.fullmatch(r"    --hash=sha256:[0-9a-f]{64}( \\)?", line)
            continue
        item = Requirement(line.rstrip(" " + chr(92)))
        assert str(item.specifier).startswith("==") and item.name not in pins
        assert entries[entries.index(line) + 1].startswith("    --hash=sha256:")
        pins[item.name] = item
    for name in ("requirements-dashboard.txt", "requirements-demo.in"):
        for raw in (root / name).read_text().splitlines():
            if not raw or raw.startswith(("#", "-r ")):
                continue
            req = Requirement(raw)
            assert str(pins[req.name.lower()].specifier)[2:] in req.specifier
    marker = pins["watchdog"].marker
    assert marker is not None
    assert marker.evaluate({"sys_platform": "linux"})
    assert not marker.evaluate({"sys_platform": "darwin"})
    assert {"torch", "xgboost", "nvidia-cuda-runtime-cu12"}.isdisjoint(pins)


def test_marker_merging_and_hash_validation():
    def entry(name):
        return f"{name}==1.0 " + chr(92) + "\n    --hash=sha256:" + sha256(name.encode()).hexdigest()

    mac = entry("shared")
    linux = entry("extra") + "\n" + mac
    result = demo_lock.merge({"darwin": mac, "linux": linux})
    assert result.count("shared==") == 1
    assert 'extra==1.0 ; sys_platform == "linux"' in result
    for wrong in ["", mac + "\n" + mac, mac[:-1], mac + " " + chr(92), mac.replace("==", ">=")]:
        with pytest.raises(ValueError):
            demo_lock.merge({"darwin": wrong, "linux": linux})
    with pytest.raises(ValueError):
        demo_lock.merge({"linux": linux})


def test_parent_precedence_and_scientific_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_setup, "ROOT", tmp_path / "repo")
    user = tmp_path / "selected parent"
    user.mkdir()
    settings = yaml.safe_dump({"demo_setup": {"parent": str(user)}, "dataset": {"target_column": "Label"}})
    assert demo_setup.parent_setting(settings, [], tmp_path) == user.resolve()
    assert demo_setup.parent_setting(settings, [str(tmp_path)] * 2, tmp_path) == tmp_path.resolve()
    assert demo_setup.parent_setting("{}", [], tmp_path) == tmp_path.resolve()
    assert parse_yaml(settings, yaml.safe_load) == {"dataset": {"target_column": "Label"}}
    with pytest.raises(ValueError):
        demo_setup.parent_setting(settings, [str(tmp_path), str(user)], tmp_path)


@pytest.mark.parametrize(
    "source",
    [
        "[]",
        "demo_setup: []",
        "demo_setup: {directory: foo}",
        "demo_setup: {parent: false}",
        "demo_setup: {parent: ''}",
        "demo_setup: {parent: /}",
        "demo_setup: {parent: ../}",
        "demo_setup: {parent: nope, parent: nope}",
        "demo_setup: {}\ndemo_setup: {}",
        "demo_setup: {parent: [}",
        "demo-setup: {}",
        "demo_setup: {parent: null}",
    ],
)
def test_invalid_settings(source, tmp_path):
    with pytest.raises(ValueError):
        demo_setup.parent_setting(source, [], tmp_path)


def test_reject_checkout_and_links(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(demo_setup, "ROOT", root)
    other = tmp_path / "other"
    other.mkdir()
    (other / "sub").mkdir()
    link = tmp_path / "link"
    link.symlink_to(other, target_is_directory=True)
    for path in [root, link, link / "sub", tmp_path / "absent"]:
        with pytest.raises(ValueError):
            demo_setup.parent_setting("{}", [str(path)], tmp_path)


@pytest.mark.parametrize("keep,success", [(True, True), (True, False), (False, True), (False, False)])
def test_ownership_and_cleanup(tmp_path, monkeypatch, keep, success):
    sentinel = tmp_path / "existing"
    sentinel.write_text("unchanged")
    monkeypatch.setattr(demo_setup, "require_platform", lambda: None)
    monkeypatch.setattr(demo_setup, "load_parent", lambda *args: tmp_path)

    def simulate(folder):
        assert list(folder.iterdir()) == [folder / demo_setup.LOCK.name]
        assert (folder / demo_setup.LOCK.name).read_bytes() == demo_setup.LOCK.read_bytes()
        (folder / "marker").touch()
        if not success:
            raise subprocess.CalledProcessError(1, "demo")
        return {"cli": 1.0}

    monkeypatch.setattr(demo_setup, "install", simulate)
    args = argparse.Namespace(action="demo-bootstrap" if keep else "demo-smoke", config=None, demo_parent=[])
    if success:
        report = demo_setup.execute(args)
        assert report["seconds"]["cli"] == 1
        assert bool(report["environment"]) is keep
    else:
        with pytest.raises(subprocess.CalledProcessError):
            demo_setup.execute(args)
    assert len(list(tmp_path.glob("ddos-demo-*"))) == int(keep and success)
    assert sentinel.read_text() == "unchanged"


def test_environment_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("PIP_INDEX_URL", "https://invalid.invalid")
    monkeypatch.setenv("PYTHONPATH", "foreign")
    monkeypatch.setenv("PLAYWRIGHT_BROWSERS_PATH", "foreign")
    env = demo_setup.environment(tmp_path)
    assert "PIP_INDEX_URL" not in env and "PYTHONPATH" not in env
    assert env["PLAYWRIGHT_BROWSERS_PATH"] == str(tmp_path / "browsers")
    assert env["HOME"] == str(tmp_path)
    assert env["PIP_CONFIG_FILE"] == os.devnull
    monkeypatch.setattr(demo_setup.platform, "machine", lambda: "unsupported")
    with pytest.raises(ValueError):
        demo_setup.require_platform()


def test_make_help_and_literal_args(tmp_path):
    root = demo_setup.ROOT
    for action in ("demo-smoke", "demo-bootstrap"):
        proc = subprocess.run(
            ["make", action, f"PYTHON_CMD={sys.executable}", "ARGS=--help"], cwd=root, text=True, capture_output=True
        )
        assert proc.returncode == 0 and "--demo-parent" in proc.stdout and "--config" in proc.stdout
        marker = tmp_path / "marker"
        proc = subprocess.run(
            [
                "make",
                action,
                f"PYTHON_CMD={sys.executable}",
                f'ARGS=--config a --config b --demo-parent "$(shell touch {marker})"',
            ],
            cwd=root,
            text=True,
            capture_output=True,
        )
        assert proc.returncode and "Conflicting --config" in proc.stderr
        assert not marker.exists()


@pytest.mark.parametrize("replace_source", [True, False])
def test_changing_lock_refuses_success(tmp_path, monkeypatch, replace_source):
    source = tmp_path / "requirements-demo.lock"
    source.write_bytes(demo_setup.LOCK.read_bytes())
    monkeypatch.setattr(demo_setup, "LOCK", source)
    monkeypatch.setattr(demo_setup, "require_platform", lambda: None)
    monkeypatch.setattr(demo_setup, "load_parent", lambda *args: tmp_path)

    def change(folder):
        victim = source if replace_source else folder / source.name
        victim.write_bytes(b"replacement")
        return {"cli": 1.0}

    monkeypatch.setattr(demo_setup, "install", change)
    args = argparse.Namespace(action="demo-bootstrap", config=None, demo_parent=[])
    with pytest.raises(ValueError, match="lock changed"):
        demo_setup.execute(args)
    assert list(tmp_path.iterdir()) == [source]


def test_replaced_directory_is_never_deleted(tmp_path, monkeypatch):
    monkeypatch.setattr(demo_setup, "require_platform", lambda: None)
    monkeypatch.setattr(demo_setup, "load_parent", lambda *args: tmp_path)

    def replace(folder):
        folder.rename(tmp_path / "moved")
        folder.mkdir()
        (folder / "unrelated").touch()
        raise OSError("interrupted")

    monkeypatch.setattr(demo_setup, "install", replace)
    args = argparse.Namespace(action="demo-smoke", config=None, demo_parent=[])
    with pytest.raises(OSError, match="interrupted"):
        demo_setup.execute(args)
    assert len(list(tmp_path.glob("ddos-demo-*/unrelated"))) == 1
