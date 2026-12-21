"""Exercise file contracts on disposable tables and an offline Ethernet frame."""

from argparse import Namespace
from contextlib import ExitStack
from importlib import import_module

import pandas as pd
import pytest

import dataset_converter as converter
import stacking


@pytest.fixture(autouse=True)
def isolate(monkeypatch):
    monkeypatch.setattr(converter, "DEFAULTS", converter.get_default_config())
    monkeypatch.setattr(converter, "send_exception_via_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "send_exception_via_telegram", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "write_memory_phase_event", lambda *a, **kw: None)
    monkeypatch.setattr(stacking, "verbose_output", lambda *a, **kw: None)


def test_readers_and_writers(tmp_path, monkeypatch):
    # The pinned fastparquet reader leaves its simple-file data stream open.
    # Keep its real path resolution and decoder, owning only fixture stream cleanup.
    factory = converter.ParquetFile
    with ExitStack() as streams:

        def tracked_reader(path):
            reader = factory(path)
            opener = reader.open
            reader.open = lambda *args, **kwargs: streams.enter_context(opener(*args, **kwargs))
            return reader

        monkeypatch.setattr(converter, "ParquetFile", tracked_reader)
        check_round_trip(tmp_path)


def check_round_trip(tmp_path):
    formats = "arff,csv,parquet,txt,pcap,stats,json"
    converter.configure_input_output_formats(Namespace(input_file_formats=formats, output_file_formats=formats))
    assert converter.resolve_input_file_formats(None) == formats.split(",")[:-1]
    outputs = converter.resolve_output_file_formats(None)
    assert outputs == ["arff", "csv", "parquet", "txt"]
    frame = pd.DataFrame({"temperature": [1.0, 2.0, 3.0], "Label": ["green", "blue", "green"]})
    converter.perform_conversions(frame.copy(), formats.split(","), str(tmp_path), "fixture")
    for suffix in outputs:
        path = str(tmp_path / f"fixture.{suffix}")
        data = converter.load_dataset(path)
        expected = frame.astype(str) if suffix == "arff" else frame
        pd.testing.assert_frame_equal(data, expected)
        loaded = stacking.load_dataset(path, config={"stacking": {"dataset_file_format": suffix}})
        assert loaded is not None
        pd.testing.assert_frame_equal(loaded, expected)
    for suffix in ("pcap", "stats", "json"):
        assert not (tmp_path / f"fixture.{suffix}").exists()
    invalid = tmp_path / "input.json"
    invalid.write_text('[{"temperature": 1, "Label": "green"}]')
    with pytest.raises(ValueError, match="Unsupported file format"):
        converter.load_dataset(str(invalid))


def test_capture_and_statistics_are_not_labeled_tables(tmp_path):
    ether = import_module("scapy.layers.l2").Ether
    path = str(tmp_path / "offline.pcap")
    import_module("scapy.utils").wrpcap(path, [ether(src="02:00:00:00:00:01", dst="02:00:00:00:00:02")])
    capture = converter.load_dataset(path)
    assert len(capture) == 1 and "Ether.src" in capture and "Label" not in capture
    stats = tmp_path / "offline.stats"
    stats.write_text("count: 3\nsize: 7\n")
    assert converter.load_dataset(str(stats)).to_dict("list") == {"count:": ["size:"], "3": [7]}


def test_numeric_predictors_missing_rows_and_positional_target(tmp_path):
    path = tmp_path / "values.csv"
    path.write_text("temperature,site,outcome\n1,a,low\n,b,high\ninf,a,low\n2,b,\n3,a,high\n")
    raw = converter.load_dataset(str(path))
    assert raw.isna().sum().tolist() == [1, 0, 1]
    clean = stacking.preprocess_dataframe(raw, config={})
    assert clean.index.tolist() == [0, 4]
    x, _, _, _, _, encoder = stacking.prepare_evaluation_data_splits(
        pd.concat([clean] * 10, ignore_index=True), config={}
    )
    assert x.shape == (16, 1)
    assert encoder.classes_.tolist() == ["high", "low"]
    path.write_text("outcome\nlow\n")
    assert stacking.load_dataset(str(path), config={}) is None
