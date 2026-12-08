"""Characterize completed WGAN-GP result publication and CSV compatibility."""

import csv
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import wgangp as wg


def test_completed_generation_publishes_exact_results_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(wg, "build_hardware_csv_value", lambda _device: "fixture hardware")
    args = SimpleNamespace(
        csv_path=str(tmp_path / "input.csv"),
        out_file=str(tmp_path / "synthetic,fixture.csv"),
        _last_original_num_samples=8,
        _last_generated_num_samples=2,
        _last_sample_generation_time=1.1,
        _last_testing_time=2.1,
    )
    columns = [
        "original_file",
        "generated_file",
        "original_num_samples",
        "generated_num_samples",
        "total_num_samples_after_augmentation",
        "generated_ratio",
        "epoch",
        "epoch_time_s",
        "generated_time_s",
        "testing_time_s",
    ]
    config = {"wgangp": {"results_csv_columns": columns}}
    source = Path(args.out_file)
    source.write_bytes(b'x,label\r\n"first\r\ncontinued",A\r\nsecond,B\r\n')
    wg.validate_augmentation_sample_totals(args, wg.count_persisted_output_rows(source))
    assert args._last_total_num_samples_after_augmentation == 10

    results = tmp_path / "Data_Augmentation" / "data_augmentation_results.csv"
    results.parent.mkdir()
    header = ",".join(reversed(columns))
    results.write_bytes(
        (
            f"\ufeff{header}\r\n"
            "4,3,,9,0.25,10,2,8,older.csv,C:\\history\\input.csv\r\n"
            f"{header}\r\n"
            "7,6,,5,0.25,10,2,8,retained.csv,other.csv\r\n"
            ",,,,,,,,,\r\n"
        ).encode("utf-8")
    )
    if os.name != "nt":
        results.chmod(0o640)

    wg.prepare_and_write_results_csv_row(args, config, {}, {"epoch": 10}, 2, torch.device("cpu"))

    assert results.read_bytes() == (
        ",".join(columns) + "\r\n"
        "other.csv,retained.csv,8,2,10,0.25,5,,6,7\r\n"
        f'input.csv,"{source}",8,2,10,0.25,10,,2,3\r\n'
    ).encode("utf-8")
    if os.name != "nt":
        assert stat.S_IMODE(results.stat().st_mode) == 0o640
    assert results.with_name(results.name + ".lock").is_file()


@pytest.mark.parametrize(
    ("contents", "error"),
    [
        (b"", "valid header"),
        (b"x,label\r\n", "does not contain persisted data rows"),
        (b"x,label\r\n1\r\n", "physical line 2"),
    ],
)
def test_count_restores_csv_field_limit_after_rejecting_bad_rows(tmp_path: Path, contents: bytes, error: str):
    path = tmp_path / "samples.csv"
    path.write_bytes(contents)
    limit = csv.field_size_limit()
    with pytest.raises(ValueError, match=error):
        wg.count_persisted_output_rows(path)
    assert csv.field_size_limit() == limit


def test_mismatched_generated_count_does_not_publish_sample_total():
    args = SimpleNamespace(_last_original_num_samples=8, _last_generated_num_samples=3)
    with pytest.raises(ValueError, match="does not equal generated 3"):
        wg.validate_augmentation_sample_totals(args, 2)
    assert not hasattr(args, "_last_total_num_samples_after_augmentation")


@pytest.mark.parametrize(
    ("old", "error"),
    [
        (b"unexpected,generated_file\r\nold.csv,old-generated.csv\r\n", "different schema"),
        (
            b"original_file,generated_file\r\nold.csv,old-generated.csv,extra\r\n",
            "unexpected extra fields",
        ),
    ],
)
def test_upsert_rejects_malformed_history_and_preserves_bytes(tmp_path: Path, old: bytes, error: str):
    results = tmp_path / "results.csv"
    results.write_bytes(old)
    with pytest.raises(ValueError, match=error):
        wg.update_results_csv_row(results, ["new.csv", "samples.csv"], ["original_file", "generated_file"], "new.csv")
    assert results.read_bytes() == old
    assert not list(tmp_path.glob("*.tmp"))


def test_failed_replace_keeps_old_bytes_and_releases_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    results = tmp_path / "results.csv"
    previous = b"original_file,generated_file\r\nold.csv,old-generated.csv\r\n"
    results.write_bytes(previous)
    row = ["new.csv", "samples.csv"]
    columns = ["original_file", "generated_file"]

    def fail(staged: str, target: Path) -> None:
        assert Path(staged).read_bytes() == previous + b"new.csv,samples.csv\r\n"
        assert target == results
        raise OSError("fixture replace failure")

    with monkeypatch.context() as context:
        context.setattr(wg.os, "replace", fail)
        with pytest.raises(OSError, match="fixture replace failure"):
            wg.update_results_csv_row(results, row, columns, "new.csv")
    assert results.read_bytes() == previous
    assert not list(tmp_path.glob("*.tmp"))

    if wg.fcntl is not None:
        with results.with_name(results.name + ".lock").open("a+b") as lock:
            wg.fcntl.flock(lock.fileno(), wg.fcntl.LOCK_EX | wg.fcntl.LOCK_NB)
    wg.update_results_csv_row(results, row, columns, "new.csv")
    assert results.read_bytes() == previous + b"new.csv,samples.csv\r\n"
