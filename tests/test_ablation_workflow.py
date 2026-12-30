"""Exercise the public analysis boundary with portable, serialized evidence."""

import csv
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import pytest
import yaml

import ablation
from Dashboards.research.ablation_source import discover_reports, load_report
from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION
from utils.stacking.statistics_analysis import AUGMENTED, ORIGINAL


def _cache(
    site: Path, run: int, *, verified: bool = True, population: str = "real_validation", accuracy: float = 0.625
) -> Path:
    """Write two recorded outcomes using a nonstandard run and dose."""
    folder = site / "Stacking" / "Cache_Results"
    folder.mkdir(exist_ok=True, parents=True)
    file = folder / f"Cache-Probe_Results_Run_{run}.csv"
    base = dict(
        dataset=site.name,
        model_name="Probe",
        model="UnregisteredEstimator",
        classifier_type="Individual",
        execution_mode="separate_files",
        experiment_mode=ORIGINAL,
        augmentation_ratio=0,
        data_source="Original",
        hyperparameter_mode="default",
        feature_set="Custom subset",
        features_list='["x","y"]',
        hyperparameters='{"depth":3}',
        n_samples_test=40,
        n_samples_train=100,
        seed=5,
        experiment_run=run,
        cv_method="split",
        attack_types_combined='["a","b"]',
        accuracy=0.5,
        task="binary",
        evaluation_population=population,
    )
    if verified:
        for key in ("dataset_sha256", "train_indices_sha256", "test_indices_sha256"):
            base[key] = sha256(f"{site.name}-{key}".encode()).hexdigest()
        base["cache_schema_version"] = CACHE_SCHEMA_VERSION
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(base))
        writer.writeheader()
        writer.writerow(base)
        writer.writerow(
            dict(
                base,
                experiment_mode=AUGMENTED,
                augmentation_ratio=0.37,
                data_source="TrainingAugmented@37%",
                n_samples_train=137,
                accuracy=accuracy,
            )
        )
    return file


def test_independent_units_through_publication(tmp_path: Path, monkeypatch) -> None:
    """Only independent validation units support inference across repeated runs."""
    monkeypatch.chdir(tmp_path)
    sites = [Path("Datasets") / f"unit-{i}" for i in range(7)]
    for site in sites:
        for run in (9, 73):
            _cache(site, run, population="real_test" if site == sites[-1] else "real_validation")
    units = {str(site): f"group-{min(index, 4)}" for index, site in enumerate(sites)}
    units[str(sites[-1])] = "held-out"
    Path("config.yaml").write_text(yaml.safe_dump({"ablation": {"source_units": units}}))
    args = ["--no-plots", "--strict-matching", "--studies", "augmentation,cross-dataset", "--metrics", "accuracy"]
    assert ablation.main(args) == 0
    root = tmp_path / "Datasets"
    assert len(discover_reports(root, "All datasets")) == 8
    joint = load_report(root, "ablation")
    effects = joint.table("Effects")
    assert sum(r.get("metric_inference") == {"accuracy": ["tested"]} for r in joint.table("CD18_Compatibility")) == 6
    assert len(effects) == 7
    for effect in effects:
        assert effect["grade"] == "A" and effect["Sample Count"] == 2
        assert {pair["run"] for pair in effect["pairs"]} == {9, 73}
        assert effect["Mean"] == 0.125
        evidence = effect["inference"]
        if effect["source_unit"] == "held-out":
            assert "sign_p" not in evidence
        else:
            assert evidence["source_count"] == 5
            assert evidence["sign_p"] == 0.0625
            assert evidence["sign_holm"] == 0.0625
    assert ablation.main(args) == 0
    assert load_report(root, "ablation").version == joint.version


@pytest.mark.parametrize("archive", [False, True])
def test_legacy_export_and_strict_refresh(tmp_path: Path, monkeypatch, archive: bool) -> None:
    """Trace a partial historical experiment through CSV-only dashboard reads."""
    monkeypatch.chdir(tmp_path)
    site = Path("Datasets/legacy")
    cache = _cache(site, 81, verified=False)
    damaged = cache.parent / "incomplete.json"
    damaged.write_text('{"records":')
    args = ["--no-plots", "--output-dir", "reports", "--studies", "augmentation"]
    if archive:
        with ZipFile("input.zip", "w") as handle:
            for file in (cache, damaged):
                handle.write(file, file.relative_to(site.parent))
        args.extend(["--archive", "input.zip"])
    Path("config.yaml").write_text("ablation: {reporting: {export_json: false}}")
    assert ablation.main(args) == 0
    root = tmp_path / "reports"
    (folder,) = discover_reports(root, "All datasets")
    snapshot = load_report(root, folder)
    rows = snapshot.table("Source_Files")
    assert len(rows) == 2 and any(row["kind"] == "invalid" for row in rows)
    (edge,) = snapshot.table("augmentation")
    assert edge["grade"] == "B" and edge["deltas"]["accuracy"] == 0.125
    for flag in ("--strict-matching", "--exclude-partial-runs"):
        assert ablation.main([*args, flag]) == 0
        assert not load_report(root, folder).table("Effects")
    assert snapshot.table("augmentation") == [edge]


def test_results_only_boundary(tmp_path: Path) -> None:
    """Fail closed on source mutation, raw reads, deserialization and external actions."""
    inputs = tmp_path / "inputs"
    cache = _cache(inputs, 57)
    for name in ("Models/pipeline.pkl", "checkpoints/state.pt", "Samples/generated.csv", "data.csv"):
        file = inputs / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"forbidden")

    def inventory():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in inputs.rglob("*") if p.is_file()}

    before = inventory()
    # Audit hooks cannot be removed. Keep this one confined to a fresh interpreter.
    script = """
from importlib.util import find_spec
from pathlib import Path
import sys
import os

inputs = Path('inputs').resolve()
allowed = Path(sys.argv[1]).resolve()
violations = []

class RejectExperimentalImports:
    blocked = {
        'stacking', 'main', 'wgangp', 'hyperparameters_optimization', 'torch', 'tensorflow',
        'sklearn', 'optuna', 'joblib', 'xgboost', 'catboost', 'lightgbm',
    }

    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in self.blocked:
            violations.append(fullname)
            raise AssertionError(fullname)
        return None

sys.meta_path.insert(0, RejectExperimentalImports())
# Resolution stops at the finder. Probes never execute the named modules.
for module in ('sklearn', 'joblib', 'hyperparameters_optimization'):
    assert module not in sys.modules
    try:
        find_spec(module)
    except AssertionError:
        assert violations.pop() == module
    else:
        raise AssertionError(f"Missing import guard for {module}")
    assert module not in sys.modules

def audit(event, args):
    forbidden = event in {'socket.connect', 'socket.getaddrinfo', 'subprocess.Popen', 'os.system',
                          'pickle.find_class', 'os.posix_spawn'}
    if event == 'open' and isinstance(args[0], (str, bytes)):
        path = Path(os.fsdecode(args[0])).absolute()
        if path.is_relative_to(inputs):
            forbidden = path != allowed or bool(args[2] & (os.O_CREAT | os.O_WRONLY | os.O_RDWR | os.O_TRUNC))
    if forbidden:
        violations.append(event)
        raise AssertionError(event)

sys.addaudithook(audit)
import ablation
args = ['--dataset-path', 'inputs', '--output-dir', 'reports', '--no-plots']
for mode in [[], ['--force'], ['--list-metrics'], ['--coverage-only'], ['--missing-only']]:
    assert ablation.main(args + mode) == 0
from contextlib import redirect_stderr
from io import StringIO
with redirect_stderr(StringIO()) as details:
    assert ablation.main(args + ['--verbose']) == 0
assert "Reusing verified reports" in details.getvalue()
assert not violations, violations
"""
    result = subprocess.run(
        [sys.executable, "-B", "-W", "error", "-c", script, str(cache)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(Path(ablation.__file__).parent)},
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert result.returncode == 0 and not result.stderr, result.stderr
    assert '"observations": 2' in result.stdout
    assert inventory() == before


def test_producer_schema_and_missing_context(tmp_path: Path, monkeypatch) -> None:
    """Read exact producer columns and keep incomplete contexts out of comparisons."""
    monkeypatch.chdir(tmp_path)
    site = Path("Datasets/current")
    file = _cache(site, 117)
    with file.open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    with file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CACHE_COLUMNS)
        writer.writeheader()
        for index, row in enumerate(records):
            writer.writerow({**{key: row.get(key, "") for key in CACHE_COLUMNS}, "experiment_id": index + 1})
    Path("config.yaml").write_text("ablation: {discovery: {include_legacy_results: false}}")
    args = ["--no-plots", "--studies", "augmentation"]
    assert ablation.main(args) == 0
    root = tmp_path / "Datasets"
    initial = load_report(root, "current/ablation")
    (edge,) = initial.table("augmentation")
    assert edge["grade"] == "B"
    file.write_text(file.read_text().replace(",current,", ",,"))
    assert ablation.main(args) == 0
    changed = load_report(root, "current/ablation")
    assert len(changed.table("Observations")) == 2
    assert not changed.table("Effects")
    assert {item["grade"] for item in changed.table("Excluded_Comparisons")} == {"C"}


def test_archive_failure_boundaries(tmp_path: Path, monkeypatch) -> None:
    """Reject unsafe archives before publication and isolate a single CRC failure."""
    monkeypatch.chdir(tmp_path)
    file = _cache(Path("private/site"), 95)
    args = ["--archive", "archive.zip", "--output-dir", "results", "--no-plots"]
    archive = Path("archive.zip")
    with ZipFile(archive, "w") as handle:
        handle.write(file, file.relative_to("private"))
        handle.writestr("../escape.csv", "unsafe")
    assert ablation.main(args) == 2
    assert not Path("results").exists() and not (tmp_path.parent / "escape.csv").exists()
    with ZipFile(archive, "w") as handle:
        handle.write(file, file.relative_to("private"))
        handle.writestr("site/Stacking/trace.json", '{"order":14569}')
    payload = archive.read_bytes()
    assert payload.count(b"14569") == 1
    archive.write_bytes(payload.replace(b"14569", b"24569"))
    assert ablation.main(args) == 0
    root = tmp_path / "results"
    (folder,) = discover_reports(root, "All datasets")
    report = load_report(root, folder)
    assert len(report.table("Observations")) == 2
    (invalid,) = [row for row in report.table("Source_Files") if row["kind"] == "invalid"]
    assert "CRC" in str(invalid["errors"])
    archive.write_bytes(b"unfinished")
    assert ablation.main(args) == 2
    assert load_report(root, folder).version == report.version


def test_empty_and_large_inventory(tmp_path: Path, monkeypatch, capsys) -> None:
    """Keep previews and report-only discovery distinct from experiment observations."""
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "Datasets"
    root.mkdir()
    assert ablation.main([]) == 0
    assert "No result artifacts" in capsys.readouterr().out
    assert not list(root.iterdir())
    directory = root / "site" / "Stacking"
    directory.mkdir(parents=True)
    for index in range(1001):
        (directory / f"info-{index}.json").write_text('{"generated_num_samples":5}')
    assert ablation.main(["--dry-run"]) == 0
    assert "1001 candidate files" in capsys.readouterr().out
    assert ablation.main(["--no-plots", "--quiet"]) == 0
    assert not capsys.readouterr().out
    snapshot = load_report(root, "site/ablation")
    assert not snapshot.table("Observations")
    assert len(snapshot.table("Source_Files")) == 1001
    assert "Partial freshness" in snapshot.freshness()


def test_rebuild_preserves_paired_evidence(tmp_path: Path, monkeypatch) -> None:
    """Compare serialized scientific tables across an incremental hit and a forced rebuild."""
    monkeypatch.chdir(tmp_path)
    site = Path("Datasets/paired")
    paths = {}
    for run, accuracy in ((11, 0.25), (23, 0.5), (81, 0.75)):
        path = _cache(site, run, accuracy=accuracy)
        paths[run] = sha256(path.read_bytes()).hexdigest()
    args = ["--no-plots", "--strict-matching", "--studies", "augmentation", "--metrics", "accuracy"]
    assert ablation.main(args) == 0
    root = site / "ablation"
    pointer = root / "current.json"
    first = pointer.read_bytes()
    snapshot = root / json.loads(first)["locator"]["directory"]
    tables = {
        file.name: file.read_bytes()
        for file in snapshot.iterdir()
        if file.suffix in {".csv", ".json"} and file.name != "manifest.json"
    }
    rows = json.loads(tables["Observations.json"])
    origins = {row["identity"]: row for row in rows}
    assert len(origins) == len(rows) == 6
    for row in rows:
        assert row["origins"][0]["digest"] == paths[row["experiment_run"]]
    (effect,) = json.loads(tables["Effects.json"])
    assert effect["grade"] == "A" and effect["Sample Count"] == 3
    assert effect["Mean"] == 0.0 and effect["variance"] == 0.0625
    assert (effect["wins"], effect["ties"], effect["losses"]) == (1, 1, 1)
    assert sorted(pair["run"] for pair in effect["pairs"]) == sorted(paths)
    for pair in effect["pairs"]:
        left, right = origins[pair["reference"]], origins[pair["candidate"]]
        assert pair["reference"] != pair["candidate"]
        assert (left["augmentation_ratio"], right["augmentation_ratio"]) == (0, 0.37)
        assert left["experiment_run"] == right["experiment_run"] == pair["run"]
        assert left["accuracy"] == 0.5
        assert right["accuracy"] - left["accuracy"] == {11: -0.25, 23: 0, 81: 0.25}[pair["run"]]
    assert ablation.main(args) == 0
    assert pointer.read_bytes() == first
    assert ablation.main([*args, "--force"]) == 0
    rebuilt = root / json.loads(pointer.read_bytes())["locator"]["directory"]
    assert rebuilt != snapshot
    for name, expected in tables.items():
        assert (rebuilt / name).read_bytes() == expected, name


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("combined", [False, True])
def test_publication_matrix(tmp_path: Path, monkeypatch, shared: bool, combined: bool) -> None:
    """Shared science and publication are independent even with declared source units."""
    from utils.ablation import incremental, statistics

    monkeypatch.chdir(tmp_path)
    sites = [Path("Datasets") / f"site-{i}" for i in range(5)]
    for site in sites:
        _cache(site, 11)
    units = {str(site): site.name for site in sites}
    Path("config.yaml").write_text(yaml.safe_dump({"ablation": {"source_units": units}}))
    if not shared:
        monkeypatch.setattr(incremental, "combine", lambda *_: pytest.fail("unexpected shared analysis"))
        monkeypatch.setattr(statistics, "infer", lambda *_: pytest.fail("unexpected pooling"))
    args = [
        "--no-plots",
        "--metrics",
        "accuracy",
        "--studies",
        "augmentation",
        "--cross-dataset" if shared else "--no-cross-dataset",
        "--combined-report" if combined else "--no-combined-report",
    ]
    assert ablation.main(args) == 0
    assert (Path("Datasets") / "ablation").exists() is combined
    for site in sites:
        report = load_report(Path("Datasets"), f"{site.name}/ablation")
        (effect,) = report.table("Effects")
        assert effect["Mean"] == 0.125
        if shared:
            assert effect["inference"]["source_count"] == 5
            assert report.table("cross_dataset")
        else:
            assert effect["inference"] == {"status": "cross-dataset inference disabled"}
    if combined:
        joint = load_report(Path("Datasets"), "ablation")
        assert len(joint.table("Datasets")) == 5
        assert bool(joint.table("cross_dataset")) is shared


def test_standalone_combined_reuse(tmp_path: Path, monkeypatch) -> None:
    """Combined-only publications verify and reuse without individual pointers."""
    from utils.ablation import incremental

    monkeypatch.chdir(tmp_path)
    for site in ("first", "second"):
        _cache(Path("Datasets") / site, 1)
    args = ["--no-plots", "--combined-report", "--no-individual-reports"]
    assert ablation.main(args) == 0
    assert not list(Path("Datasets").glob("*/ablation/current.json"))
    assert ablation.main(["--verify"]) == 0
    monkeypatch.setattr(incremental, "process", lambda *_: pytest.fail("unexpected recomputation"))
    assert ablation.main(args) == 0


def test_publication_validation(tmp_path: Path, monkeypatch) -> None:
    """Reject missing destinations before creating output or locks."""
    monkeypatch.chdir(tmp_path)
    for site in ("first", "second"):
        _cache(Path("Datasets") / site, 1)
    assert ablation.main(["--no-combined-report", "--no-individual-reports"]) == 2
    assert ablation.main(["--no-combined-report", "--no-publish-individual-subsets"]) == 2
    assert not list(Path("Datasets").rglob("ablation"))
    Path("config.yaml").write_text("ablation: {reporting: {combined_report: always}}")
    assert ablation.main([]) == 2


def test_individual_subset_and_inference_controls(tmp_path: Path, monkeypatch) -> None:
    """Disable pooling independently and withhold shared tables from local readers."""
    from utils.ablation import statistics

    monkeypatch.chdir(tmp_path)
    for site in ("first", "second"):
        _cache(Path("Datasets") / site, 1)
    Path("config.yaml").write_text(
        "ablation:\n  cross_dataset: {inference_enabled: false, publish_individual_subsets: false}\n"
        "  reporting: {combined_report: false}\n"
    )
    monkeypatch.setattr(statistics, "infer", lambda *_: pytest.fail("unexpected inference"))
    assert ablation.main(["--no-plots", "--combined-report"]) == 0
    assert load_report(Path("Datasets"), "ablation").table("cross_dataset")
    assert not list(Path("Datasets/first/ablation").rglob("cross_dataset.json"))


def test_empty_without_destination(tmp_path: Path, monkeypatch) -> None:
    """Reject impossible output even if discovery cannot produce evidence."""
    monkeypatch.chdir(tmp_path)
    Path("Datasets").mkdir()
    assert ablation.main(["--no-individual-reports", "--no-combined-report"]) == 2


@pytest.mark.parametrize("individual", [True, False])
def test_single_site_joint(tmp_path: Path, monkeypatch, individual: bool) -> None:
    """Explicit combined publication accepts one dataset with or without local output."""
    monkeypatch.chdir(tmp_path)
    _cache(Path("Datasets/site"), 3)
    args = ["--no-plots", "--combined-report"]
    if not individual:
        args.append("--no-individual-reports")
    assert ablation.main(args) == 0
    assert Path("Datasets/ablation/current.json").is_file()
    assert Path("Datasets/site/ablation/current.json").exists() is individual
    assert ablation.main(["--verify"]) == 0


def test_standalone_transition(tmp_path: Path, monkeypatch, capsys) -> None:
    """Defer historical dependency cleanup until all participating roots are leased."""
    monkeypatch.chdir(tmp_path)
    for site in ("first", "second"):
        _cache(Path("Datasets") / site, 3)
    assert ablation.main(["--no-plots"]) == 0
    joint = Path("Datasets/ablation")
    before = (joint / "current.json").read_bytes()
    assert ablation.main(["--no-plots", "--no-individual-reports", "--combined-report"]) == 0
    assert not capsys.readouterr().err
    assert before != (joint / "current.json").read_bytes()
    assert len(list(joint.glob("*s-*/manifest.json"))) == 2
    assert ablation.main(["--verify", "--report-root", str(joint)]) == 2
    assert ablation.main(["--verify"]) == 0


@pytest.mark.parametrize("broken", [None, {"summaries": None}, {"summaries": [{"dataset": "wrong"}]}])
def test_malformed_standalone(tmp_path: Path, monkeypatch, capsys, broken) -> None:
    """Corrupt standalone history blocks maintenance without breaking fresh publication."""
    monkeypatch.chdir(tmp_path)
    _cache(Path("Datasets/site"), 3)
    args = ["--no-plots", "--no-individual-reports", "--combined-report"]
    assert ablation.main(args) == 0
    root = Path("Datasets/ablation")
    path = next(root.glob("*s-*/manifest.json"))
    manifest = json.loads(path.read_bytes())
    manifest["refresh"] = broken
    path.write_text(json.dumps(manifest))
    assert ablation.main(["--verify"]) == 2
    assert ablation.main([*args, "--force"]) == 0
    assert "maintenance failed" in capsys.readouterr().err
    assert json.loads((root / "current.json").read_bytes())["snapshot"] != manifest["snapshot"]


@pytest.mark.parametrize("mode", ["standard", "compact", "index", "full"])
def test_combined_contents(tmp_path: Path, monkeypatch, mode: str) -> None:
    """Exercise explicit modes with a shared design and unequal recorded run counts."""
    monkeypatch.chdir(tmp_path)
    for name, values in (("first", [0.875, 0.625]), ("second", [0.5])):
        for run, value in enumerate(values, 1):
            _cache(Path("Datasets") / name, run, accuracy=value)
    args = [
        "--combined-report-mode",
        mode,
        "--studies",
        "augmentation,cross-dataset",
        "--metrics",
        "accuracy",
        "--no-plots",
    ]
    assert ablation.main(args) == 0
    assert ablation.main(["--verify", "--quiet"]) == 0
    report = load_report(Path("Datasets"), "ablation")
    tables = report.manifest["tables"]
    assert len(report.table("Datasets")) == 2
    assert all(row.get("publication") for row in report.table("Datasets"))
    if mode == "index":
        assert set(tables) == {"Datasets", "Study_Availability"}
    elif mode == "compact":
        assert not {"Effects", "Observations", "Source_Files"} & set(tables)
        (summary,) = report.table("Cross_Dataset_Summary")
        assert summary["dataset_count"] == 2 and summary["paired_count"] == 3
        assert summary["mean_delta"] == 0.125
        assert len(report.table("Cross_Dataset_Effects")) == 1
        assert len(report.table("Cross_Dataset_Coverage")) == 2
    else:
        assert len(report.table("Effects")) == 2
        assert "Source_Files" in tables
        if mode == "full":
            assert len(report.table("Observations")) == 6
            assert len(report.table("augmentation")) == 3
        else:
            assert "Observations" not in tables
    assert ablation.main(args) == 0
    assert load_report(Path("Datasets"), "ablation").version == report.version


def test_reference_modes_require_destinations(tmp_path: Path, monkeypatch) -> None:
    """Require a real destination for all shared and local evidence."""
    monkeypatch.chdir(tmp_path)
    for name in ("first", "second"):
        _cache(Path("Datasets") / name, 5)
    args = ["--combined-report", "--no-plots", "--combined-report-mode"]
    for mode in ("index", "compact"):
        assert ablation.main([*args, mode, "--no-individual-reports"]) == 2
    assert ablation.main([*args, "index", "--no-publish-individual-subsets"]) == 2
    assert not list(Path("Datasets").rglob("ablation"))
    assert ablation.main([*args, "full", "--no-individual-reports"]) == 0
    report = load_report(Path("Datasets"), "ablation")
    assert len(report.table("Observations")) == 4
    assert all("publication" not in row for row in report.table("Datasets"))
    assert ablation.main(["--verify"]) == 0


def test_compact_inference_support(tmp_path: Path, monkeypatch) -> None:
    """Trace independent units to observed pairs when only the combined report retains shared results."""
    monkeypatch.chdir(tmp_path)
    sites = [Path("Datasets") / f"site-{i}" for i in range(6)]
    for site in sites:
        for run in (1, 2):
            _cache(site, run, population="real_validation")
    units = {str(site): f"group-{min(index, 4)}" for index, site in enumerate(sites)}
    Path("config.yaml").write_text(yaml.safe_dump({"ablation": {"source_units": units}}))
    args = [
        "--no-plots",
        "--studies",
        "cross-dataset",
        "--metrics",
        "accuracy",
        "--combined-report-mode",
        "compact",
        "--no-publish-individual-subsets",
    ]
    assert ablation.main(args) == 0
    joint = load_report(Path("Datasets"), "ablation")
    (result,) = joint.table("Cross_Dataset_Inference")
    (summary,) = joint.table("Cross_Dataset_Summary")
    assert result["inference"]["source_count"] == 5
    assert result["inference"]["sign_p"] == 0.0625
    assert result["model_name"] and result["inference_design"]
    assert {entry["dataset"] for entry in result["support"]} == {str(site.resolve()) for site in sites}
    for entry in result["support"]:
        site = Path(entry["dataset"])
        report = load_report(site, "ablation")
        assert not report.table("Effects")
        identities = {row["identity"] for row in report.table("Observations")}
        assert entry["source_unit"] == units[str(site.relative_to(tmp_path))]
        assert entry["shared_designs"] == [summary["design"]]
        assert {pair["run"] for pair in entry["pairs"]} == {1, 2}
        assert {pair[key] for pair in entry["pairs"] for key in ("reference", "candidate")} == identities


@pytest.mark.parametrize("mode", ["compact", "index", "full"])
def test_combined_evidence_requires_tables(tmp_path: Path, monkeypatch, mode: str) -> None:
    """Avoid silently losing evidence when both tabular formats are disabled."""
    monkeypatch.chdir(tmp_path)
    _cache(Path("Datasets/site"), 1)
    Path("config.yaml").write_text("ablation: {reporting: {export_json: false, export_csv: false}}")
    assert ablation.main(["--combined-report", "--combined-report-mode", mode]) == 2
    assert not list(Path("Datasets").rglob("current.json"))


def _evidence(root: Path) -> dict[str, object]:
    """Verify content and exclude only nondeterministic publication references."""
    result: dict[str, object] = {}
    for pointer in sorted(root.rglob("current.json")):
        if pointer.parent.name == "resources":
            continue
        parent = pointer.parent
        folder = parent / json.loads(pointer.read_bytes())["locator"]["directory"]
        manifest = json.loads((folder / "manifest.json").read_bytes())
        stable = {}
        for name, digest in manifest["files"].items():
            path = folder / name
            with path.open("rb") as stream:
                assert file_digest(stream, "sha256").hexdigest() == digest
            if name in {"Datasets.csv", "Datasets.json"}:
                with path.open(encoding="utf-8", newline="") as stream:
                    rows = json.load(stream) if path.suffix == ".json" else list(csv.DictReader(stream))
                stable[name] = [{k: v for k, v in row.items() if k != "publication"} for row in rows]
            elif path.suffix in {".json", ".csv"}:
                stable[name] = digest
        result[parent.relative_to(root).as_posix()] = (manifest["refresh"]["sources"], manifest["tables"], stable)
    return result


@pytest.mark.parametrize("archive", [False, True], ids=["directory", "zip"])
def test_frozen_evidence(tmp_path: Path, monkeypatch, archive: bool) -> None:
    """Require matching complete scientific tables, partial-run diagnostics and unchanged sources."""
    monkeypatch.chdir(tmp_path)
    saved = Path("saved")
    originals = [_cache(saved / "North", 17), _cache(saved / "South", 17, verified=False, accuracy=0.3)]
    partial = saved / "South/Stacking/events.jsonl"
    partial.write_text('{"event_kind":"partial"}\n{')
    originals.append(partial)
    if archive:
        with ZipFile("saved.zip", "w", ZIP_DEFLATED) as handle:
            for source in originals:
                handle.write(source, source.relative_to(saved))
        inputs = ["--archive", "saved.zip"]
        originals = [Path("saved.zip")]
    else:
        inputs = ["--dataset-root", "saved"]
    initial = {p: p.read_bytes() for p in originals}
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    baseline = None
    for mode in ("memory", "disk", "streaming", "auto"):
        root = tmp_path / mode
        flags = [
            *inputs,
            "--output-dir",
            str(root),
            "--execution-strategy",
            mode,
            "--temporary-directory",
            str(scratch),
            "--no-plots",
            "--quiet",
            "--chunk-size",
            "1",
            "--fetch-size",
            "1",
            "--combined-report-mode",
            "full",
        ]
        assert ablation.main(flags) == 0
        evidence = _evidence(root)
        assert len(evidence) == 3
        combined = root / "ablation"
        folder = combined / json.loads((combined / "current.json").read_bytes())["locator"]["directory"]
        assert len(json.loads((folder / "Observations.json").read_bytes())) == 4
        assert json.loads((folder / "Effects.json").read_bytes())
        if baseline is None:
            baseline = evidence
        assert evidence == baseline
        assert not list(scratch.iterdir())
        assert initial == {p: p.read_bytes() for p in originals}
