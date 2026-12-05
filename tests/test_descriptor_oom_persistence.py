"""A killed descriptor must leave the last complete report available."""

import pandas as pd
import pytest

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
