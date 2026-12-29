"""Exercise real fitting, immutable recovery, provenance and Make dispatch on synthetic rows."""

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier
import yaml

import demo
from utils import demo_control
from utils.ablation.metric_recovery import metric_audit
from utils.ablation.observations import Result
from utils import provenance_store as store
from utils.configuration import parse_yaml
from utils.stacking.cache_identity import validated_rows


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Separate demo state from both the developer and repository."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    "profile,count,expected,f1",
    [("tiny", 16, "1101100101100000", 0.75), ("small", 32, "11111100111110010110111110001010", 0.7757757757757757)],
)
def test_experiment(home, monkeypatch, profile, count, expected, f1):
    """Independently observe all tree fits and compare with the fixed baseline."""
    fits = []
    fit = DecisionTreeClassifier.fit

    def observe_fit(self, x, y, *args, **kwargs):
        fits.append(x.tolist())
        return fit(self, x, y, *args, **kwargs)

    monkeypatch.setattr(DecisionTreeClassifier, "fit", observe_fit)
    args = ["--demo-profile", profile]
    first = demo.run(args)
    folder = Path(first["directory"])
    source = json.loads((folder / "fixture.json").read_bytes())
    assert first["fits"] == 1 and first["pending"] == 0
    assert first["train"] == 3 * count and first["test"] == count
    assert fits == [[source["rows"][i][:2] for i in source["train"]]]
    assert sorted(source["train"] + source["test"]) == list(range(4 * count))
    assert json.loads((folder / "predictions.json").read_bytes()) == list(map(int, expected))
    assert first["weighted_f1"] == pytest.approx(f1, rel=0, abs=1e-12)
    assert (folder / "cache.bak.csv").read_bytes() == (folder / "cache.csv").read_bytes()
    frame = pd.read_csv(folder / "cache.csv")
    runtime = SimpleNamespace(parse_persisted_experiment_run_value=lambda value, _: int(value))
    validated_rows(frame, 1, runtime, "demo")
    row = {str(k): v for k, v in frame.iloc[0].items()}
    row["per_class_f1_scores"] = json.loads(row["per_class_f1_scores"])
    audit = metric_audit([Result("demo", row, ())])[0]
    assert not audit["invalid_metrics"] and not audit["missing_per_class_f1_scores"]
    assert frame.iloc[0]["weighted_f1_score"] == pytest.approx(f1, rel=0, abs=1e-12)
    assert json.loads((folder / "report.json").read_bytes())["weighted_f1_score"] == first["weighted_f1"]
    times = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    second = demo.run(args)
    assert len(fits) == 1 and second["fits"] == second["pending"] == 0
    assert times == {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    assert store.read(Path(first["manifest"]))["state"] == "completed"
    record = store.read(Path(second["manifest"]))
    assert record["state"] == "cached" and record["original_training_revision"] is None
    assert store.verify(Path(first["manifest"]).parents[2], "strict")["attempts"] == 2


def test_profile_and_modes(home, monkeypatch):
    """Exercise off to off, off to on, on to off and resumption under CLI overrides."""
    path = home / "profile settings.yaml"
    path.write_text("demo: {profile: small, output: other, fresh: true}\nprovenance: {enabled: false}")
    args = ["--config", str(path), "--demo-profile", "tiny", "--demo-output", "run root", "--resume"]
    assert demo.options(["--config", str(path)])[:3] == ("small", home / "other", True)
    first = demo.run(args)
    assert first["manifest"] is None and first["fits"] == 1
    assert Path(first["directory"]) == home / "run root" / "v1-tiny"
    assert demo.run(args)["fits"] == 0
    assert not (home / ".local").exists()
    record = Path(demo.run(args + ["--enable-provenance"])["manifest"])
    assert store.read(record)["state"] == "cached"
    path.write_text("provenance: {enabled: true}")
    monkeypatch.setattr(store, "file_digest", lambda *_: pytest.fail("disabled hashing"))
    monkeypatch.setattr(store, "publish", lambda *_: pytest.fail("disabled manifest"))
    reused = demo.run(args + ["--disable-provenance", "--provenance-dir", "/"])
    assert reused["manifest"] is None and reused["fits"] == 0
    assert record.exists()


@pytest.mark.parametrize("contents", ["", "dataset: {random_state: 12}", "demo: {fresh: false}"])
def test_old_yaml(home, contents):
    """No demo controls change historical producer dictionaries."""
    (home / "config.yaml").write_text(contents)
    assert demo.options([])[3].enabled
    assert "demo" not in parse_yaml(contents, yaml.safe_load)


@pytest.mark.parametrize("name", ["cache.csv", "cache.bak.csv", "report.json", "fixture.json", "predictions.json"])
def test_damage(home, name):
    """Never overwrite even a single contradictory byte or refit on damaged evidence."""
    folder = Path(demo.run([])["directory"])
    path = folder / name
    path.write_bytes(b"bad")
    with pytest.raises(ValueError):
        demo.run([])
    assert path.read_bytes() == b"bad"
    fresh = demo.run(["--fresh"])
    assert fresh["fits"] == 1 and fresh["directory"] != str(folder)
    assert path.read_bytes() == b"bad"


def test_interruption(home, monkeypatch):
    """Restore missing deliveries after prediction commit, with no repeated training."""
    ensure = demo.ensure

    def interrupt(fd, name, data):
        if name == "cache.csv":
            raise OSError("interrupted")
        ensure(fd, name, data)

    with monkeypatch.context() as patch:
        patch.setattr(demo, "ensure", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            demo.run([])
    manifests = list(home.rglob("final.json"))
    assert len(manifests) == 1 and store.read(manifests[0])["state"] == "interrupted"
    monkeypatch.setattr(demo.Control, "fit_predict", lambda *_: pytest.fail("unexpected refit"))
    result = demo.run([])
    folder = Path(result["directory"])
    assert result["pending"] == result["fits"] == 0
    (folder / "cache.csv").unlink()
    assert demo.run([])["fits"] == 0
    (folder / "predictions.json").unlink()
    with pytest.raises(ValueError, match="lack predictions"):
        demo.run([])


def test_exclusive(home):
    """Refuse concurrent writers and redirection through directory or file links."""
    folder = Path(demo.run([])["directory"])
    with store._directory(folder) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            demo.run([])
    (home / "alias").symlink_to(folder.parent, target_is_directory=True)
    with pytest.raises(OSError):
        demo.run(["--demo-output", "alias"])
    path = folder / "cache.csv"
    path.unlink()
    path.symlink_to(folder / "cache.bak.csv")
    with pytest.raises(OSError):
        demo.run([])


@pytest.mark.parametrize(
    "contents",
    [
        "[]",
        "demo: false",
        "demo: {typo: 0}",
        "demo: {fresh: 0}",
        "demo: {profile: []}",
        "demo: {output: ''}",
        "provenance: {enabled: 1}",
    ],
)
def test_invalid_config(home, contents):
    """Reject invalid settings before allocating any state."""
    (home / "config.yaml").write_text(contents)
    with pytest.raises(ValueError):
        demo.run([])
    assert not (home / ".local").exists()


@pytest.mark.parametrize(
    "flags",
    [
        "--fresh --resume",
        "--enable-provenance --disable-provenance",
        "--demo-profile tiny --demo-profile small",
        "--demo-profile huge",
    ],
)
def test_invalid_cli(home, flags):
    """Conflicts and unknown profiles cannot start experiments."""
    with pytest.raises(SystemExit) as error:
        demo.run(flags.split())
    assert error.value.code == 2


def test_make(home):
    """Use real Make with spaces and shell metacharacters, then check failure propagation."""
    path = home / "demo profile.yaml"
    path.write_text("demo: {profile: small}")
    command = ["make", "demo", f"PYTHON_CMD={sys.executable}"]
    output = home / "literal ; true"
    args = f'ARGS=--config "{path}" --demo-output "{output}"'

    def invoke(arg):
        return subprocess.run(
            [*command, arg],
            cwd=Path(demo.__file__).parent,
            capture_output=True,
            text=True,
            env={**os.environ, "MAKEFLAGS": "", "MFLAGS": ""},
            timeout=60,
        )

    success = invoke(args)
    assert success.returncode == 0, success.stderr
    result = json.loads(success.stdout.splitlines()[-1])
    assert result["profile"] == "small" and Path(result["directory"]).parent == output
    assert invoke(args + " --demo-profile invalid").returncode != 0


@pytest.mark.parametrize("contents", ["demo: {}\ndemo: {fresh: true}", "demo: {fresh: true, fresh: false}"])
def test_ambiguous(home, contents):
    """Duplicated keys cannot silently change recovery behavior."""
    (home / "config.yaml").write_text(contents)
    with pytest.raises(ValueError, match="Duplicate"):
        demo.run([])


@pytest.mark.parametrize("flag", ["--enable-provenance", "--disable-provenance"])
def test_replaced(home, monkeypatch, flag):
    """A renamed directory cannot be presented as the successful output."""
    fit = demo.Control.fit_predict

    def replace(self):
        folder = home / "run/v1-tiny"
        folder.rename(home / "moved")
        folder.mkdir()
        return fit(self)

    monkeypatch.setattr(demo.Control, "fit_predict", replace)
    with pytest.raises(ValueError, match="changed|replaced"):
        demo.run([flag, "--demo-output", "run"])
    assert not list((home / "run/v1-tiny").iterdir())


@pytest.mark.parametrize("index", range(8))
def test_metric_drift(home, monkeypatch, index):
    """An incorrect measurement must fail independently of the serialized row."""
    compute = demo_control.compute_classification_metrics

    def drift(*args, **kwargs):
        scores = list(compute(*args, **kwargs))
        scores[index] = "[]" if index == 7 else 0.9
        return scores

    monkeypatch.setattr(demo_control, "compute_classification_metrics", drift)
    with pytest.raises(ValueError, match="Conflicting"):
        demo.run([])
    assert not list(home.rglob("cache.csv"))
