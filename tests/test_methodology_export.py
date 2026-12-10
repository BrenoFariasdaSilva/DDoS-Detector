"""Complete, safe methodology table exports."""

import hashlib
import io
import json
import zipfile

import pandas as pd
import pytest

from Dashboards.research.methodology_export import TABLES, four_table_zip


def test_four_table_zip_contains_complete_rows_and_manifest():
    tables = {
        name: pd.DataFrame([{"label": "=SUM(1,2)", "score": 0.8123456789012345}, {"label": "LSTM + GA", "score": 0.9}])
        for name in TABLES
    }
    payload = four_table_zip(
        tables,
        source="Dataset/Stacking/Statistics/Within_Runs/Observations.csv",
        source_kind="export",
        scope={"runs": [1], "evidence": "historical", "baseline": "0%", "candidate": "25%"},
        weight=0.5,
        verification="verified_manifest",
        source_digests={"Observations.csv": "abc"},
    )
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.namelist() == [*(f"{name}.csv" for name in TABLES), "manifest.json"]
        assert all(archive.getinfo(name).date_time == (1980, 1, 1, 0, 0, 0) for name in archive.namelist())
        csv_bytes = archive.read("matched_comparison.csv")
        assert b"'=SUM(1,2)" in csv_bytes
        assert b"0.8123456789012345" in csv_bytes
        manifest = json.loads(archive.read("manifest.json"))
        assert manifest["row_counts"] == dict.fromkeys(TABLES, 2)
        assert manifest["source"]["verification"] == "verified_manifest"
        assert manifest["scope"]["runs"] == [1]
        assert manifest["files"]["matched_comparison.csv"] == hashlib.sha256(csv_bytes).hexdigest()
        assert manifest["metric_units"]["weighted_f1_score"] == "fraction"
        assert manifest["metric_units"]["elapsed_time_s"] == "seconds"


@pytest.mark.parametrize("source", ["/private/results.csv", "../results.csv"])
def test_absolute_or_traversal_source_is_rejected(source):
    with pytest.raises(ValueError, match="relative"):
        four_table_zip(
            {name: pd.DataFrame() for name in TABLES},
            source=source,
            source_kind="cache",
            scope={},
            weight=0.5,
            verification="stable_cache_snapshot",
        )
