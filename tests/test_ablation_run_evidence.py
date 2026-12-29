"""Exercise local and archived result joins through the public analysis boundary."""

import csv
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml

import ablation
from utils import provenance_store as store
from utils.ablation import incremental, runner
from utils.ablation.configuration import resolve
from utils.ablation.matching import match
from utils.stacking.statistics_analysis import ORIGINAL

STORE = Path("local records")
FILE = Path("Datasets/site/Stacking/Cache_Results/Cache-Probe_Results_Run_7.csv")
ARGS = ["--no-plots", "--studies", "feature_selection", "--provenance-dir", str(STORE)]
ATTEMPT = "1" * 32


@pytest.fixture
def site(tmp_path, monkeypatch):
    """Write only measured rows, with no raw inputs or models present."""
    monkeypatch.chdir(tmp_path)
    FILE.parent.mkdir(parents=True)
    _results()


def _results(**changes):
    base = dict(
        dataset="site",
        model_name="Probe",
        model="Tree",
        classifier_type="Individual",
        execution_mode="separate_files",
        experiment_mode=ORIGINAL,
        augmentation_ratio=0,
        data_source="Original",
        hyperparameter_mode="default",
        hyperparameters='{"depth":3}',
        n_samples_test=40,
        n_samples_train=100,
        experiment_run=7,
        cv_method="split",
        attack_types_combined='["a","b"]',
        task="binary",
        evaluation_population="real_test",
        provenance_attempt_id=ATTEMPT,
        _run_status="verified",
        _run_reason="fake",
    )
    base.update(changes)
    with FILE.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[*base, "feature_set", "features_list", "accuracy"])
        writer.writeheader()
        writer.writerow(dict(base, feature_set="Full Features", features_list='["x","y"]', accuracy=0.5))
        writer.writerow(dict(base, feature_set="Subset", features_list='["x"]', accuracy=0.75))


def _publish(attempt=ATTEMPT, *, extra=(), cached=False, seed=6, settings=None):
    identity = dict(
        schema_version=1,
        logical_id="e" * 64,
        attempt_id=attempt,
        producer="stacking",
        observed_at="2026-01-02T03:04:05+00:00",
    )
    effective = {"evaluation": {"random_state": 0}} if settings is None else settings
    start = dict(identity, state="started", effective=effective, source={"entry_sha256": "f" * 64})
    store.publish(STORE, start)
    events = [
        dict(role="input", sha256="a" * 64, size=1234),
        dict(role="holdout", seed=seed, train=dict(count=100, sha256="b" * 64), test=dict(count=40, sha256="c" * 64)),
        dict(role="output", sha256=store.file_digest(FILE), size=FILE.stat().st_size),
        *extra,
    ]
    if cached:
        events.append(dict(role="cache", state="cached", count=1))
    return store.publish(
        STORE,
        dict(
            identity,
            state="cached" if cached else "completed",
            cache_hits=int(cached),
            omitted=0,
            evidence=events,
            start_sha256=store.stable_digest(start),
        ),
    )


def _pair(*args):
    opts = resolve([*ARGS, *args])
    (group,) = runner.sources(opts)
    items = runner.process(*group, opts).results
    assert all(item.row.get("_run_reason") != "fake" for item in items)
    return match(items, "feature")


@pytest.mark.parametrize("enabled", [True, False, None])
def test_precedence(site, enabled):
    """Unspecified capture stays on and both CLI directions override YAML."""
    section = {} if enabled is None else {"enabled": enabled}
    Path("config.yaml").write_text(yaml.safe_dump({"provenance": dict(section, directory="other")}))
    _publish()
    assert resolve([]).provenance.enabled is (enabled is not False)
    assert _pair()[0].grade == ("B" if enabled is False else "A")
    assert _pair("--disable-provenance")[0].grade == "B"
    (pair,) = _pair("--enable-provenance", "--provenance-policy", "strict")
    assert pair.grade == "A" and pair.deltas["accuracy"] == 0.25


@pytest.mark.parametrize(
    "change",
    [
        {"seed": 5},
        {"n_samples_test": 41},
        {"n_samples_train": 110},
        {"evaluation_population": "validation"},
        {"train_indices_sha256": "d" * 64},
        {"test_indices_sha256": "d" * 64},
        {"dataset_sha256": "d" * 64},
        {"provenance_attempt_id": "9" * 32},
        {"run_settings_sha256": "a" * 64},
    ],
)
def test_contradictions(site, change):
    _results(**change)
    _publish()
    assert all(p.grade in {"C", "D"} and not p.deltas for p in _pair())
    with pytest.raises(ValueError, match="Strict provenance"):
        _pair("--provenance-policy", "strict")


@pytest.mark.parametrize("case", ["missing", "duplicate", "cache", "unbound", "ambiguous", "settings", "seed"])
def test_uncertain_runs(site, case):
    if case == "unbound":
        _results(provenance_attempt_id="")
    if case != "missing":
        _publish(
            cached=case == "cache",
            seed=None if case == "seed" else 6,
            settings={} if case == "settings" else None,
            extra=[dict(role="input", sha256="d" * 64, size=23)] if case == "ambiguous" else [],
        )
    if case == "duplicate":
        _publish("2" * 32)
    (pair,) = _pair()
    assert pair.grade == "B" and pair.deltas["accuracy"] == 0.25
    with pytest.raises(ValueError):
        _pair("--provenance-policy", "strict")


def test_archived_output(site):
    _publish()
    with ZipFile("portable.zip", "w") as archive:
        archive.write(FILE)
    FILE.unlink()
    assert _pair("--archive", "portable.zip")[0].grade == "A"


def _current():
    root = Path("Datasets/site/ablation")
    return root / json.loads((root / "current.json").read_text())["locator"]["directory"]


@pytest.mark.parametrize("mode", ["memory", "streaming", "disk", "auto"])
def test_reuse(site, mode):
    args = [*ARGS, "--execution-strategy", mode]
    assert ablation.main(args) == 0
    old = _current()
    _publish()
    assert ablation.main(args) == 0
    verified = _current()
    assert old != verified and old.is_dir()
    assert "run_verified" in (verified / "Observation_Audit.json").read_text()
    assert ablation.main(args) == 0 and _current() == verified
    _publish("2" * 32)
    assert ablation.main(args) == 0 and _current() != verified
    assert "Multiple attempts" in (_current() / "Observation_Audit.json").read_text()


def test_concurrent_record(site, monkeypatch):
    """A new record between analysis and publication invalidates the first inventory."""
    process = incremental.process
    calls = []

    def change(*args):
        report = process(*args)
        calls.append(1)
        if len(calls) == 1:
            _publish()
        return report

    monkeypatch.setattr(incremental, "process", change)
    assert ablation.main(ARGS) == 0 and len(calls) == 2
    assert "run_verified" in (_current() / "Observation_Audit.json").read_text()


def test_disabled_strict_reading_is_explicit(site):
    with pytest.raises(ValueError, match="Strict provenance"):
        resolve(["--disable-provenance", "--provenance-policy", "strict"])


def test_missing_link_does_not_inherit_inline_grade(site):
    _results(dataset_sha256="a" * 64, train_indices_sha256="b" * 64, test_indices_sha256="c" * 64, seed=6)
    assert _pair()[0].grade == "B"
    _publish()
    assert _pair()[0].grade == "A"
    FILE.write_bytes(FILE.read_bytes() + b"\n")
    assert _pair()[0].grade == "B"
    with pytest.raises(ValueError, match="Strict provenance"):
        _pair("--provenance-policy", "strict")


@pytest.mark.parametrize("settings", [{"wgangp": {"epochs": 1}}, {"evaluation": {"random_state": 7}}])
def test_irrelevant_or_inconsistent_settings(site, settings):
    _publish(settings=settings)
    assert not any(p.grade == "A" for p in _pair())
    with pytest.raises(ValueError, match="Strict provenance"):
        _pair("--provenance-policy", "strict")


def test_legacy_header_cannot_bypass_strict_policy(site):
    _publish()
    FILE.write_text(FILE.read_text().replace("model_name,", "classifier,"))
    with pytest.raises(ValueError, match="Strict provenance"):
        _pair("--provenance-policy", "strict")


def test_explicit_replay_attempt(site, tmp_path):
    """Require a real output binding in strict replay and tolerate unavailable historical proof."""
    from demo_analysis import replay

    spec = FILE.parents[2] / "manifest.json"
    _results(dataset="Datasets/site/part.csv")
    spec.write_text(
        json.dumps(
            dict(
                schema="demo-results-v1",
                dataset="Datasets/site/part.csv",
                files={FILE.relative_to(spec.parent).as_posix(): store.file_digest(FILE)},
                expected=dict(records=2, observations=2, duplicates=0, effects=1, missing_weighted_f1=2),
            )
        )
    )
    args = ["--results-manifest", str(spec), "--analysis-output", str(tmp_path / "out"), "--provenance-dir", str(STORE)]
    assert replay(args)["observations"] == 2
    strict = [*args, "--provenance-policy", "strict"]
    with pytest.raises(ValueError):
        replay(strict)
    _publish()
    assert replay(strict)["effects"] == 1
