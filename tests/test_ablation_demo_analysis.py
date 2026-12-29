"""Test manifest-bound replay through real CSV, ZIP, ablation and dashboard boundaries."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import pytest
import yaml

import demo_analysis as demo
from utils.configuration import parse_yaml
from utils.demo_results import extract, manifest, read
from utils.ablation.incremental import _snapshot

SPEC = demo.FIXTURE
NAME = "Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Keep the reports and all local overrides private to one test."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_controls(home):
    """Reconcile synthetic and ZIP inputs and independently revalidate snapshot integrity."""
    result = demo.replay([])
    assert result["observations"] == 2 and result["duplicates"] == 1 and result["records"] == 3
    assert result["effects"] == result["missing_weighted_f1"] == 1
    assert result["fixture"] == "synthetic" and result["plan_coverage"] == "unknown"
    path = home / "archive 1.zip"
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.write(SPEC.parent / NAME, NAME)
    custom = home / "results manifest.json"
    custom.write_bytes(SPEC.read_bytes())
    again = demo.replay(["--results-archive", str(path), "--results-manifest", str(custom), "--disable-provenance"])
    assert again["report"] != result["report"] and again["fixture"] == "user-supplied"
    assert all(again[k] == result[k] for k in manifest(SPEC.read_bytes())["expected"])
    with ThreadPoolExecutor(max_workers=1) as pool:
        report = Path(again["report"])
        snapshot = _snapshot(report, pool)
        (effect,) = snapshot.table("Effects")
        assert effect["Mean"] == 0.125 and effect["grade"] == "B" and effect["Sample Count"] == 1
        (snapshot.folder / "Effects.csv").write_bytes(b"corruption")
        with pytest.raises(ValueError, match="checksum"):
            _snapshot(report, pool)
        assert _snapshot(Path(result["report"]), pool).table("Effects")[0]["Mean"] == 0.125


def test_precedence(home):
    """Preserve legacy training parameters and explicit CLI overrides in both directions."""
    section = {"manifest": "custom.json", "archive": "subset.zip", "output": "reports"}
    path = home / "dataset overrides.yaml"
    text = yaml.safe_dump({"demo_analysis": section, "provenance": {"enabled": False}, "dataset": {"seed": 0}})
    path.write_text(text)
    assert parse_yaml(text, yaml.safe_load) == {"dataset": {"seed": 0}}
    flags = ["--config", str(path)]
    source, archive, parent, settings = demo.options(flags)
    assert (source, archive, parent) == (home / "custom.json", home / "subset.zip", home / "reports")
    assert not settings.enabled
    values = demo.options(
        [
            *flags,
            "--results-manifest",
            "m",
            "--results-archive",
            "z",
            "--analysis-output",
            "o",
            "--enable-provenance",
            "--provenance-dir",
            "e",
        ]
    )
    assert values[:3] == (home / "m", home / "z", home / "o") and values[3].enabled
    assert demo.options([])[3].enabled
    (home / "config.yaml").write_text("dataset: {}")
    assert demo.options([])[3].enabled
    path.write_text("provenance: {enabled: true}")
    assert not demo.options([*flags, "--disable-provenance"])[3].enabled


@pytest.mark.parametrize(
    "entry",
    [
        "../outside",
        "/absolute",
        "C:/drive",
        "Stacking/raw.csv",
        "Models/m.pkl",
        "Stacking/./x_Results.csv",
        "Stacking/a\\b_Results.csv",
    ],
)
def test_allowlist(home, entry):
    """Reject both undeclared archive entries and malicious manifests."""
    spec = manifest(SPEC.read_bytes())
    archive = home / "input.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr(entry, b"invalid")
    with pytest.raises(ValueError, match="exactly"):
        extract(spec, home, archive, home / "stage")
    spec["files"] = {entry: "0" * 64}
    with pytest.raises(ValueError):
        manifest(json.dumps(spec).encode())
    assert not (home / "stage").exists()


@pytest.mark.parametrize("kind", ["link", "duplicate", "large", "digest", "fifo"])
def test_failed_zip(home, kind):
    """Forbid duplicate names, unsafe types, damaged bytes and oversized decoded inputs."""
    archive = home / "input.zip"
    with ZipFile(archive, "w") as handle:
        entry = ZipInfo(NAME)
        entry.compress_type = ZIP_DEFLATED
        if kind in ("link", "fifo"):
            entry.external_attr = (stat.S_IFLNK if kind == "link" else stat.S_IFIFO) << 16
        handle.writestr(entry, b"x" * (4194305 if kind == "large" else 1))
        if kind == "duplicate":
            with pytest.warns(UserWarning, match="Duplicate"):
                handle.writestr(NAME, b"x")
    with pytest.raises(ValueError):
        demo.replay(["--results-archive", str(archive), "--analysis-output", "work"])
    assert not list((home / "work").iterdir())


@pytest.mark.parametrize("contents", ["[]", "{}", '{"schema":1,"schema":2}'])
def test_schema(contents):
    """The input contract has a version and rejects ambiguous duplicate fields."""
    with pytest.raises(ValueError):
        manifest(contents.encode())


@pytest.mark.parametrize("key", ["records", "observations", "effects", "duplicates", "missing_weighted_f1"])
def test_mismatch(home, key):
    """Fail closed on every expected count. Never present a failed generation as current."""
    path = home / "manifest.json"
    spec = manifest(SPEC.read_bytes())
    spec["expected"][key] += 1
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        demo.replay(
            ["--results-manifest", str(path), "--analysis-output", "out", "--results-archive", str(bundle(home))]
        )
    assert not list((home / "out").iterdir())


def bundle(home):
    """Package only the redistributable synthetic CSV."""
    path = home / "fixture.zip"
    with ZipFile(path, "w") as handle:
        handle.write(SPEC.parent / NAME, NAME)
    return path


@pytest.mark.parametrize(
    "text", ["x,y\n1,2\n", "model_name,model_name\na,b\n", "model_name,feature_set,execution_mode\nm,n,o\n"]
)
def test_invalid_table(home, text):
    """A matching hash cannot legitimize an unknown or incomplete result schema."""
    spec = manifest(SPEC.read_bytes())
    source = home / NAME
    source.parent.mkdir(parents=True)
    source.write_text(text)
    spec["files"][NAME] = sha256(source.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        extract(spec, home, None, home / "stage")
    source.unlink()
    source.symlink_to(SPEC.parent / NAME)
    with pytest.raises(OSError):
        read(source)


@pytest.mark.parametrize(
    "text",
    [
        "demo_analysis: []",
        "demo_analysis: {outputs: x}",
        "demo_analysis: {manifest: false}",
        "demo_analysis: {archive: 0}",
        "demo_analysis: {output: ''}",
        "demo_analysis: {output: /}",
        "provenance: {enabled: false, policy: strict}",
    ],
)
def test_bad_yaml(home, text):
    """Reject invalid configuration before allocating any replay directory."""
    (home / "config.yaml").write_text(text)
    with pytest.raises(ValueError):
        demo.options([])


def test_make(home):
    """Use real Make with quoted paths and reject invalid manifests and conflicting flags."""
    config = home / "my profile.yaml"
    config.write_text("demo_analysis: {output: invalid}")
    command = ["make", "--no-print-directory", "demo-analysis", f"PYTHON_CMD={sys.executable}"]
    args = f'ARGS=--config "{config}" --analysis-output "{home}/out here"'

    def launch(extra):
        return subprocess.run(
            [*command, args + extra],
            cwd=demo.ROOT,
            text=True,
            capture_output=True,
            env={**os.environ, "MFLAGS": "", "MAKEFLAGS": ""},
            timeout=90,
        )

    run = launch("")
    assert run.returncode == 0, run.stderr
    assert Path(json.loads(run.stdout.splitlines()[-1])["report"]).is_relative_to(home / "out here")
    for extra in (
        " --results-manifest missing",
        " --enable-provenance --disable-provenance",
        " --analysis-output other",
    ):
        assert launch(extra).returncode != 0


def test_read_only_boundary(home):
    """Forbid estimator imports, model deserialization, network and training during replay."""
    script = """
import sys
from pathlib import Path
sys.path.insert(0,sys.argv[1])
class Block:
    def find_spec(self,fullname,path=None,target=None):
        if fullname.split('.')[0] in {'main','stacking','demo','sklearn','torch','joblib',
            'tensorflow','optuna','wgangp'}:
            raise AssertionError(fullname)
def audit(event,args):
    if event in ('pickle.find_class','socket.connect','os.system','subprocess.Popen'):
        raise AssertionError(event)
sys.meta_path.insert(0,Block())
sys.addaudithook(audit)
from demo_analysis import replay
assert replay([])['effects']==1
"""
    run = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", script, str(demo.ROOT)], capture_output=True, text=True, timeout=90
    )
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("identity", ["Datasets/CICDDoS2019/", "Datasets/site/separate.csv"])
def test_source_paths(home, identity):
    """Accept opaque dataset paths without turning those labels into output paths."""
    spec = manifest(SPEC.read_bytes())
    spec["dataset"] = identity
    data = (SPEC.parent / NAME).read_text().replace("Synthetic,", identity + ",")
    if identity.endswith("/"):
        data = data.replace("separate_files", "combined_files")
        data = data.replace(",Original,", ",Original Combined Files,").replace("@37%,", "@37%_CombinedFiles,")
    file = home / NAME
    file.parent.mkdir(parents=True)
    file.write_text(data)
    spec["files"][NAME] = sha256(file.read_bytes()).hexdigest()
    (home / "manifest.json").write_text(json.dumps(spec))
    result = demo.replay(["--results-manifest", "manifest.json"])
    assert result["observations"] == 2 and not (home / "Datasets").exists()


@pytest.mark.parametrize(
    "before,after",
    [
        ("Synthetic,", ","),
        ("separate_files", "other"),
        ("default", "bogus"),
        ("0.625", "nan"),
        ("original_only", "bad"),
    ],
)
def test_identity_errors(home, before, after):
    """Reject invalid fields even when the manifest digest matches."""
    spec = manifest(SPEC.read_bytes())
    file = home / NAME
    file.parent.mkdir(parents=True)
    file.write_text((SPEC.parent / NAME).read_text().replace(before.strip(), after.strip()))
    spec["files"][NAME] = sha256(file.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        extract(spec, home, None, home / "stage")


def test_recompute(home, monkeypatch):
    """Do not trust matching totals when an otherwise well-formed table is wrong."""
    result = demo.replay([])
    with ThreadPoolExecutor(max_workers=1) as pool:
        snapshot = _snapshot(Path(result["report"]), pool)
    for key in ("Experiment_Coverage", "Metric_Audit", "Metric_Availability", "Effects", "self"):
        table = snapshot.table

        def changed(name):
            rows = table(name)
            if name == "Effects" and key == "self":
                pair = rows[0]["pairs"][0]
                pair["reference"] = pair["candidate"]
            elif name == key:
                if key == "Effects":
                    rows[0]["Mean"] = 0.2
                else:
                    rows.pop()
            return rows

        with monkeypatch.context() as patch:
            patch.setattr(type(snapshot), "table", lambda self, name: changed(name))
            with pytest.raises(ValueError):
                demo.verify(snapshot, manifest(SPEC.read_bytes()), True)


def test_per_class():
    """Recompute class-specific comparisons using the original class mapping."""
    rows = {
        key: dict(experiment_run=1, per_class_f1_scores=[dict(class_label="a", f1_score=value)])
        for key, value in [("x", 0.2), ("y", 0.45)]
    }
    effect = {
        "metric": "f1_score",
        "Mean": 0.25,
        "Sample Count": 1,
        "label": "a",
        "factor": "feature",
        "pairs": [dict(reference="x", candidate="y", run=1)],
    }
    demo.check_effects([effect], rows)
    with pytest.raises(ValueError):
        demo.check_effects([dict(effect, label="missing")], rows)
