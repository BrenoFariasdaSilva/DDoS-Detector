"""Require identical logical evidence under memory and private SQLite execution."""

from dataclasses import replace
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

import ablation
from utils.ablation.archives import read_archive
from utils.ablation.configuration import resolve
from utils.ablation.matching import match
from utils.ablation.observations import reconcile
from utils.ablation.readers import Artifact, Limits, decode, read_directory
from utils.ablation.storage import CURRENT, workspace
from utils.ablation.streaming import decode_stream

ARGS = ["--execution-strategy", "streaming", "--chunk-size", "1", "--fetch-size", "2", "--no-plots", "--quiet"]
PATH = Path("Stacking/Cache_Results/Cache-X_Results_Run_37.csv")
HEADER = b"model_name,feature_set,execution_mode,accuracy\r\n"
CSV = HEADER + b'A,Full Features,separate_files,0.75\r\nB,"x\r\ny",separate_files,0.5\r\n'


class SmallReads(io.BytesIO):
    """Simulate a pipe splitting Unicode characters, quotes and record separators."""

    def read(self, size: int | None = -1) -> bytes:
        assert size is not None and 0 < size <= 65536
        return super().read(min(7, size))


@pytest.mark.parametrize(
    "name,data",
    [
        (PATH, CSV),
        (PATH, b"\xef"),
        (PATH, b"\xef\xbb"),
        (PATH, b"\xef\xbb\xbf" + CSV + b"\xff"),
        (Path("Stacking/events.jsonl"), b'{"event_kind":"a"}\n{"plan_kind":"p","records":[]}\n{'),
        (PATH, CSV + b'bad,record\n"partial'),
        (PATH, CSV + b"\x00"),
        (PATH, HEADER),
        (PATH, CSV + b"\xff"),
        (PATH, CSV * 180 + b"\xe2\x82"),
        (PATH, CSV + b"\x00\xff"),
        (PATH, b"\xef\xbb\xbf" + CSV.replace(b"Full", "Açúcar".encode())),
        (Path("Stacking/plan.json"), b'{"plan_kind":"test","records":[]}'),
        (Path("Stacking/events.jsonl"), b'{"event_kind":"a"}\n{"event_kind":"b"}\n{'),
        (Path("Stacking/events.jsonl"), b'{"event_kind":"a"}\n{"event_kind":"b","event_kind":"c"}'),
        (Path("Stacking/events.jsonl"), b'{"event_kind":"a"}\n{"plan_kind":"x","records":[]}'),
        (Path("Stacking/a.csv.bak"), b"field\nx\n"),
    ],
)
def test_member_parity(name, data):
    """Replay valid prefixes, logical numbers, fingerprints and diagnostics."""
    expected = decode("site", name, data, Limits())
    with workspace(resolve(ARGS)) as store:
        assert store
        actual = decode_stream(store, "site", name, SmallReads(data), Limits())
        assert replace(actual, records=tuple(actual.records)) == expected
        assert tuple(actual.records) == expected.records
        if actual.records:
            assert actual.records[-1] == expected.records[-1]
            assert actual.records[:1] == expected.records[:1]
        if expected.kind == "invalid":
            assert not store.db.execute("SELECT count(*) FROM records").fetchone()[0]


def test_bounded_zip_and_directory(tmp_path):
    """Reject unsafe archives before reading results and retain normal directory equivalence."""
    source = tmp_path / PATH
    source.parent.mkdir(parents=True)
    source.write_bytes(CSV)
    archive = tmp_path / "safe.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED) as handle:
        handle.writestr("site/" + PATH.as_posix(), CSV)
    with workspace(resolve(ARGS)) as store:
        assert store
        (disk,) = read_directory(tmp_path, [PATH])
        (zipped,) = read_archive(archive)
        assert disk.digest == zipped.digest and tuple(disk.records) == tuple(zipped.records)
        with pytest.raises(ValueError, match="decoded"):
            list(read_archive(archive, Limits(member_bytes=5)))
        with ZipFile(archive, "a") as handle:
            handle.writestr("../unsafe.csv", CSV)
        with pytest.raises(ValueError, match="Unsafe"):
            list(read_archive(archive))


def test_normalization_and_indexed_groups():
    """One candidate group at a time must preserve duplicates and predictive conflicts."""
    rows = [
        dict(
            model_name=m,
            dataset="sample",
            cv_method="split",
            n_samples_test=10,
            model="Custom",
            classifier_type="Individual",
            experiment_run=1,
            feature_set=f,
            execution_mode="separate_files",
            experiment_mode="original_only",
            augmentation_ratio=0,
            data_source="Original",
            hyperparameter_mode="default",
            accuracy=score,
        )
        for m in ("X", "Y")
        for f, score in (("Full Features", 0.5), ("PCA", 0.75))
    ]
    artifact = Artifact("d", "results.csv", "consolidated", "a", tuple(enumerate(rows, 2)))
    entries = [artifact, replace(artifact, records=((1, dict(rows[0], accuracy=0.4)), (2, rows[1])))]
    expected = reconcile(entries)
    pairs = match(expected[0], "feature")
    assert any(p.deltas for p in pairs)
    with workspace(resolve(ARGS)) as store:
        assert store
        results = reconcile(entries)
        assert results == expected
        assert match(results[0], "feature") == pairs
        assert store.db.execute("SELECT count(*) FROM conflicts").fetchone()[0] == 2
        assert store.db.execute("SELECT count(*) FROM observations").fetchone()[0] == 3


def _exhaust_scratch(patch, folder: Path) -> None:
    """Simulate a full scratch volume independently of the host disk size."""
    import shutil

    usage = shutil.disk_usage(folder)
    patch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=0))


def test_interrupted_storage(tmp_path, monkeypatch):
    """Roll back a failed refresh and preserve its last valid pointer and unrelated files."""
    monkeypatch.chdir(tmp_path)
    source = Path("Datasets/A") / PATH
    source.parent.mkdir(parents=True)
    source.write_bytes(CSV)
    temp = tmp_path / "scratch"
    temp.mkdir()
    args = [*ARGS, "--temporary-directory", str(temp)]
    assert ablation.main(args) == 0
    pointer = Path("Datasets/A/ablation/current.json")
    before = pointer.read_bytes()
    with monkeypatch.context() as patch:
        _exhaust_scratch(patch, temp)
        assert ablation.main([*args, "--force"]) == 2
    assert pointer.read_bytes() == before and not list(temp.iterdir())
    with pytest.raises(KeyboardInterrupt), workspace(resolve(args)) as store:
        assert store and store.root.stat().st_mode & 0o077 == 0
        raise KeyboardInterrupt
    assert not list(temp.iterdir()) and CURRENT.get() is None
    assert ablation.main([*args, "--execution-strategy", "disk"]) == 0
    assert not list(temp.iterdir())


def test_streaming_configuration(tmp_path, monkeypatch):
    """Keep historical execution filters independent of storage selection."""
    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text("ablation: {execution: {mode: streaming, streaming: {chunk_size: 7}}}")
    options = resolve(["--execution-mode", "combined_files", "--fetch-size", "4"])
    assert options.execution_strategy == "streaming" and options.execution_modes == ["combined_files"]
    assert options.mode == "analyze"
    with workspace(options) as store:
        assert store and (store.chunk, store.fetch) == (7, 4)
    for flag in ("--fetch-size", "--chunk-size", "--temporary-storage-budget-mb", "--memory-budget-mb"):
        with pytest.raises(ValueError):
            resolve([flag, "0"])
    assert resolve(["--execution-strategy", "memory"]).execution_strategy == "memory"


def test_disk_bound_and_retention(tmp_path, monkeypatch, capsys):
    """Never report exhausted scratch space as a corrupt scientific member."""
    monkeypatch.chdir(tmp_path)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    options = resolve([*ARGS, "--temporary-directory", str(scratch), "--temporary-storage-budget-mb", "1"])
    with pytest.raises(ValueError, match="Intermediate storage"), workspace(options) as store:
        assert store
        decode_stream(store, "site", PATH, io.BytesIO(CSV * 20000), Limits())
    assert not list(scratch.iterdir())
    retained = resolve([*ARGS, "--temporary-directory", str(scratch), "--no-cleanup-temporary-files"])
    with workspace(retained) as store:
        assert store
        db = store.root / "work.sqlite3"
        decode_stream(store, "site", PATH, io.BytesIO(CSV), Limits())
    assert db.exists() and str(db.parent) in capsys.readouterr().err
    with (
        pytest.raises(ValueError, match="selected dataset"),
        workspace(resolve([*ARGS, "--dataset-path", str(tmp_path), "--temporary-directory", str(scratch)])),
    ):
        pytest.fail("A production input path was used for scratch storage")


def test_pending_write_reserve(monkeypatch):
    """Withhold enough free space for the next member chunk before it is written."""
    import shutil

    with pytest.raises(ValueError, match="free disk reserve"), workspace(resolve(ARGS)) as store:
        assert store
        store.scan_only = True
        usage = shutil.disk_usage(store.root)
        free = store.reserve + (store.root / "work.sqlite3").stat().st_size + 32768
        monkeypatch.setattr(shutil, "disk_usage", lambda _: usage._replace(free=free))
        store.check()
        decode_stream(store, "site", PATH, io.BytesIO(CSV * 1000), Limits())


def test_optional_nonfinite_scores():
    """Keep usable accuracy available before optional per-class filtering."""
    import math

    data = HEADER.rstrip() + b",per_class_f1_scores\nA,Full Features,separate_files,0.75,[NaN]\n"
    artifact = decode("site", PATH, data, Limits())
    expected = reconcile([artifact])[0]
    with workspace(resolve(ARGS)):
        actual = reconcile([artifact])[0]
    assert len(actual) == len(expected) == 1
    assert actual[0].row["accuracy"] == expected[0].row["accuracy"] == 0.75
    assert math.isnan(actual[0].row["per_class_f1_scores"][0])


def test_automatic_capacity_and_overrides(tmp_path, monkeypatch):
    """Prefer streaming at the effective budget boundary without changing explicit choices."""
    from types import SimpleNamespace
    from utils.ablation.storage import MIB, sampling, strategy

    monkeypatch.chdir(tmp_path)
    options = resolve(["--memory-budget-mb", "100"])
    assert options.execution_strategy == "auto"
    monkeypatch.setattr(sampling, "psutil", None)
    assert strategy(options, 0) == "memory"
    assert strategy(options, 10 * MIB - 1) == "memory"
    assert strategy(options, 10 * MIB) == "streaming"
    monkeypatch.setattr(sampling, "psutil", SimpleNamespace(virtual_memory=lambda: SimpleNamespace(available=50 * MIB)))
    assert strategy(options, 5 * MIB) == "streaming"
    assert strategy(options, 5 * MIB - 1) == "memory"
    assert strategy(resolve(["--archive", "saved.zip"]), 1) == "streaming"
    for flag in ("--no-streaming-enabled", "--no-spill-to-disk"):
        assert strategy(resolve([flag]), 1000 * MIB) == "memory"
    for mode in ("memory", "streaming", "disk"):
        assert strategy(resolve(["--execution-strategy", mode]), 1000 * MIB) == mode


def test_automatic_workspace_reuse(tmp_path, monkeypatch):
    """Record actual selection, verify reuse and preserve the pointer on capacity failure."""
    monkeypatch.chdir(tmp_path)
    site = tmp_path / "Datasets/Site"
    file = site / PATH
    file.parent.mkdir(parents=True)
    file.write_bytes(CSV)
    scratch = tmp_path / "private"
    scratch.mkdir()
    flags = ["--quiet", "--no-plots", "--temporary-directory", str(scratch), "--resource-monitoring"]
    original = resolve([*flags, "--execution-strategy", "memory"])
    assert ablation.execute(original) == 0
    pointer = site / "ablation/current.json"
    before = pointer.read_bytes()
    from utils.ablation import storage

    choose = storage.strategy
    with monkeypatch.context() as context:

        def low_capacity(options, input_bytes):
            assert input_bytes == len(CSV)
            return choose(options, 1024 * storage.MIB)

        context.setattr(storage, "strategy", low_capacity)
        automatic = resolve(flags)
        assert ablation.execute(automatic) == 0
        assert automatic.resource_report["disk"]["storage_strategy"] == "streaming"
        assert not list(scratch.iterdir()) and pointer.read_bytes() == before
        _exhaust_scratch(context, scratch)
        assert ablation.main([*flags, "--force"]) == 2
        assert not list(scratch.iterdir()) and pointer.read_bytes() == before
