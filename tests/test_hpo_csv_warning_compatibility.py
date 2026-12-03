"""Require exact compatibility with historical HPO result serialization."""

import warnings

import pandas as pd
import pytest

from utils.hpo_search import upsert_results


def legacy_upsert(path, row):
    """Execute the historical implementation as the compatibility reference."""
    old = (
        pd.read_csv(path, dtype=str, keep_default_na=False)
        if path.exists()
        else pd.DataFrame()
    )

    if "experiment_id" in old:
        old = old[old.experiment_id != row["experiment_id"]]

    # Only the unchanged historical reference captures its known warnings.
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", FutureWarning)

        merged = pd.concat(
            [old, pd.DataFrame([row])],
            ignore_index=True,
            sort=False,
        )

        ids = merged.experiment_id.fillna("")

        merged = pd.concat(
            [
                merged[ids == ""],
                merged[ids != ""].sort_values(
                    "experiment_id",
                    kind="stable",
                ),
            ]
        )

    merged.to_csv(path, index=False)


@pytest.mark.parametrize(
    "original",
    [
        None,
        b"experiment_id,accuracy,n_features\n",
        b"accuracy,n_features,experiment_id\n",
        b"experiment_id,accuracy,n_features,legacy\n",
        b"experiment_id,accuracy,n_features\nsame,0.1,20\n",
        b"experiment_id,accuracy,n_features\nother,0.1,20\n",
        b"experiment_id,accuracy,n_features\n,0.1,20\n",
        b"experiment_id,accuracy\nsame,\n",
        b"dataset,accuracy\nlegacy.csv,0.91\n",
        b"experiment_id,accuracy\nz,0.2\na,0.3\n",
        b"experiment_id,accuracy\nsame,0.1\n",
        b"experiment_id,accuracy\n",
        b"experiment_id,accuracy,n_features\nsame,,\n",
        b"experiment_id,n_features\nsame,20\n",
        b"experiment_id,legacy\nsame,old\n",
    ],
)
@pytest.mark.parametrize(
    "accuracy",
    [0.987654321, None, float("nan")],
)
def test_exact_historical_serialization(tmp_path, original, accuracy):
    reference = tmp_path / "reference.csv"
    candidate = tmp_path / "candidate.csv"

    if original is not None:
        reference.write_bytes(original)
        candidate.write_bytes(original)

    row = {
        "experiment_id": "same",
        "accuracy": accuracy,
        "n_features": 68,
        "description": "Text, with commas",
        "enabled": True,
        "optional_metric": None,
    }

    updates = [
        row,
        dict(row, accuracy=0.123456789),
        dict(row, experiment_id="another", accuracy=0.75),
        dict(row, accuracy=None, n_features=20),
        dict(row, accuracy=0.5, additional_metric=0.125),
    ]

    for update in updates:
        legacy_upsert(reference, update)

        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            upsert_results(candidate, update)

        assert candidate.read_bytes() == reference.read_bytes()
