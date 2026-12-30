"""Protect the frozen reviewer scope, nested results, settings and fresh extraction."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from zipfile import ZipFile

import pytest
import yaml

from Scripts import reproduction as app
from utils import provenance_store, reviewer
from utils.ablation.incremental import _analysis
from utils.configuration import parse_yaml


@pytest.fixture
def args(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "selected profile.yaml"
    path.write_text(yaml.safe_dump(dict(reproduction=dict(archive=str(tmp_path / "saved.zip")))))
    return ["--config", str(path)]


def test_precedence(tmp_path, args):
    path = Path(args[1])
    assert app.options([app.CREATE, *args])[3].enabled
    profile = dict(
        reproduction=dict(archive=str(tmp_path / "yaml.zip"), extract=str(tmp_path / "unpack")),
        provenance=dict(enabled=False),
    )
    path.write_text(yaml.safe_dump(profile))
    assert parse_yaml(path.read_text(), yaml.safe_load) == {}
    _, archive, folder, settings = app.options([app.VERIFY, *args])
    assert (archive, folder, settings.enabled) == (tmp_path / "yaml.zip", tmp_path / "unpack", False)
    _, archive, folder, settings = app.options(
        [
            app.VERIFY,
            *args,
            "--reproduction-archive",
            str(tmp_path / "cli.zip"),
            "--reproduction-extract",
            str(tmp_path / "override"),
            "--enable-provenance",
        ]
    )
    assert (archive, folder, settings.enabled) == (tmp_path / "cli.zip", tmp_path / "override", True)
    for file in ("config.yaml", "config.yaml.example"):
        assert app.options([app.CREATE, "--config", str(app.ROOT / file)])[3].enabled


@pytest.mark.parametrize(
    "text",
    [
        "[]",
        "reproduction: []",
        "reproduction: {archiv: 1}",
        "reproduction: {archive: null}",
        "reproduction: {archive: x.txt}",
        "reproduction: {extract: false}",
        "reproduction_bad: {}",
        "reproduction: {archive: /a/../b.zip}",
        "reproduction: {archive: a.zip, archive: b.zip}",
    ],
)
def test_invalid_yaml(args, text):
    Path(args[1]).write_text(text)
    with pytest.raises(ValueError):
        app.options([app.VERIFY, *args])


def test_invalid_cli(args, tmp_path):
    with pytest.raises(SystemExit):
        app.options([app.CREATE, *args, "--enable-provenance", "--disable-provenance"])
    with pytest.raises(SystemExit):
        app.options([app.CREATE, *args, "--reproduction-extract", "wrong"])
    with pytest.raises(SystemExit):
        app.options([app.CREATE, *args, "--config", "other"])
    with pytest.raises(ValueError):
        app.options([app.CREATE, *args, "--reproduction-archive", str(app.ROOT / "inside.zip")])
    with pytest.raises(ValueError):
        app.options([app.VERIFY, *args, "--reproduction-extract", str(tmp_path)])
    with pytest.raises(ValueError):
        app.options([app.CREATE, *args, "--provenance-dir", str(tmp_path)])


def test_repeatability_and_provenance(tmp_path, args):
    first = app.run([app.CREATE, *args])
    blob = (tmp_path / "saved.zip").read_bytes()
    with pytest.raises(FileExistsError):
        app.run([app.CREATE, *args, "--disable-provenance"])
    assert app.run([app.VERIFY, *args]) == first
    root = app.options([app.CREATE, *args])[3].directory
    assert provenance_store.verify(root, "strict")["completed"] == 2
    private = tmp_path / "sensitive-name.zip"
    assert app.run([app.CREATE, *args, "--reproduction-archive", str(private), "--disable-provenance"]) == first
    assert private.read_bytes() == blob and str(tmp_path).encode() not in blob
    assert provenance_store.verify(root, "strict")["attempts"] == 2
    with ZipFile(private) as package:
        assert len(package.infolist()) == first["members"]
        assert json.loads(package.read("SOURCE.json"))["commit"] == reviewer.REVISION
        assert yaml.safe_load(package.read("config.yaml"))["provenance"]["enabled"]
        with ZipFile(BytesIO(package.read("results.zip"))) as child:
            assert child.namelist() == [reviewer.CSV]
            digest = sha256(child.read(reviewer.CSV)).hexdigest()
            assert json.loads(package.read("examples/demo-analysis/manifest.json"))["files"] == {reviewer.CSV: digest}
        for row in package.read("SHA256SUMS").decode().splitlines():
            checksum, name = row.split("  ")
            assert sha256(package.read(name)).hexdigest() == checksum


@pytest.mark.parametrize("change", ["log", "screenshot", "hidden", "metadata", "nested", "rehashed", "link", "tail"])
def test_altered_package_never_extracts(change, tmp_path, args):
    files = reviewer.payload(app.ROOT)
    data = b"hostname=private.internal"
    if change == "nested":
        files["results.zip"] = reviewer.zip_bytes({reviewer.CSV: data})
    elif change == "rehashed":
        files["demo.py"] = data
        files["SHA256SUMS"] = (sha256(data).hexdigest() + "  demo.py\n").encode()
    raw = BytesIO(reviewer.zip_bytes(files))
    with ZipFile(raw, "a") as z:
        if change == "metadata":
            z.comment = data
        elif change == "link":
            z.infolist()[0].external_attr = 0o120777 << 16
            z.comment = b"a"
        elif change in {"log", "screenshot", "hidden"}:
            z.writestr(dict(log="trial.log", screenshot="screen.png", hidden=".env")[change], data)
    (tmp_path / "saved.zip").write_bytes(raw.getvalue() + (data if change == "tail" else b""))
    with pytest.raises(ValueError, match="Review required") as exc:
        app.run([app.VERIFY, *args, "--reproduction-extract", str(tmp_path / "new")])
    assert "private.internal" not in str(exc.value) and not (tmp_path / "new").exists()


@pytest.mark.parametrize(
    "data",
    [
        b"/Users/private",
        b"host.internal",
        b"password=example",
        b"10.0.0.1",
        b"a@b.net",
        b"-----BEGIN PRIVATE KEY-----",
        b"\x00",
        b"C:\\Users\\name",
    ],
)
def test_indicators(data):
    with pytest.raises(ValueError, match="Review required"):
        reviewer.inspect_text(data)


def test_source_and_destination_links(tmp_path, args):
    path = tmp_path / "saved.zip"
    target = tmp_path / "untouched"
    target.write_bytes(b"clean")
    path.symlink_to(target)
    with pytest.raises((ValueError, OSError)):
        reviewer.read(path)
    with pytest.raises(FileExistsError):
        app.run([app.CREATE, *args])
    assert target.read_bytes() == b"clean"
    with pytest.raises(ValueError):
        reviewer.approved(target, "0" * 64)
    with pytest.raises(ValueError):
        reviewer.zip_bytes({"../bad": b""})


@pytest.mark.parametrize("mode", ["replace", "add", "link"])
def test_mutation_before_completion(tmp_path, monkeypatch, mode):
    real = reviewer.publish
    folder = tmp_path / "new"

    def change(path, data):
        real(path, data)
        if path.name == "second":
            if mode == "add":
                (folder / "extra").touch()
            elif mode == "link":
                (folder / "first").unlink()
                (folder / "first").symlink_to(path)
            else:
                (folder / "first").write_bytes(b"changed")

    monkeypatch.setattr(reviewer, "publish", change)
    with pytest.raises(ValueError):
        reviewer.extract(folder, dict(first=b"x", second=b"x", SHA256SUMS=b""))
    assert not (folder / "SHA256SUMS").exists()


def test_make_and_standalone_replay(args, tmp_path):
    env = dict(os.environ, HOME=str(tmp_path), PYTHONPATH="", ARGS="")
    folder = tmp_path / "new tree"
    archive = tmp_path / "review $(error nope).zip"

    def make(root, action, flags):
        out = subprocess.check_output(
            ["make", "--no-print-directory", action, f"PYTHON_CMD={sys.executable}", "ARGS=" + shlex.join(flags)],
            cwd=root,
            env=env,
            text=True,
        )
        return json.loads(out)

    common = [*args, "--reproduction-archive", str(archive)]
    make(app.ROOT, app.CREATE, common)
    make(app.ROOT, app.VERIFY, [*common, "--reproduction-extract", str(folder)])
    code = "from utils.ablation.incremental import _analysis; print(_analysis())"
    assert (
        subprocess.check_output(
            [sys.executable, "-B", "-W", "error", "-c", code], cwd=folder, env=env, text=True
        ).strip()
        == _analysis()
    )
    assert make(folder, "demo-analysis", [])["effects"] == 1
    assert make(folder, "demo", [])["fits"] == 1
    assert make(folder, "demo", [])["fits"] == 0
