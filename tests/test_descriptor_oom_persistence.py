"""A killed descriptor must leave the last complete report available."""

import pandas as pd
import numpy as np
import pytest
from matplotlib.figure import Figure

import dataset_descriptor as descriptor


def test_descriptor_keeps_previous_csv_when_export_fails(tmp_path, monkeypatch):
    report = tmp_path / "report.csv"
    report.write_text("previous,complete\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(descriptor.run_metadata, "annotate_hardware", lambda frame: frame)

    def interrupted_export(_frame, path, **_kwargs):
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("partial,")
        raise MemoryError("simulated OOM during CSV export")

    monkeypatch.setattr(pd.DataFrame, "to_csv", interrupted_export)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.generate_csv_and_image(pd.DataFrame({"new": [1]}), str(report))

    assert report.read_text(encoding="utf-8") == "previous,complete\n1,2\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["report.csv"]


def test_descriptor_keeps_previous_plot_when_render_fails(tmp_path, monkeypatch):
    plot = tmp_path / "plot.png"
    plot.write_bytes(b"previous image")

    def interrupted_plot(_figure, path, **_kwargs):
        with open(path, "wb") as stream:
            stream.write(b"partial image")
        raise MemoryError("simulated OOM during plot export")

    monkeypatch.setattr(Figure, "savefig", interrupted_plot)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.save_tsne_plot(np.array([[1.0, 2.0]]), None, str(plot), "test")

    assert plot.read_bytes() == b"previous image"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plot.png"]


def test_descriptor_propagates_allocation_failure_from_optional_plot(tmp_path, monkeypatch):
    def fail_prepare(*_args, **_kwargs):
        raise MemoryError("simulated OOM during t-SNE input")

    monkeypatch.setattr(descriptor, "prepare_numeric_dataset", fail_prepare)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.generate_tsne_plot(str(tmp_path / "input.csv"))


def test_descriptor_propagates_allocation_failure_from_table_image(tmp_path, monkeypatch):
    monkeypatch.setattr(descriptor.run_metadata, "annotate_hardware", lambda frame: frame)

    def fail_image(*_args, **_kwargs):
        raise MemoryError("simulated OOM during table image")

    monkeypatch.setattr(descriptor, "generate_table_image_from_dataframe", fail_image)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.generate_csv_and_image(pd.DataFrame({"new": [1]}), str(tmp_path / "report.csv"))
