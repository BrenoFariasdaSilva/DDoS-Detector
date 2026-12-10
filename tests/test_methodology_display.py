"""Publication projection preserves scores while omitting private metadata."""

import json

from Dashboards.research.methodology_display import _csv, _frame


def test_private_paths_and_credential_keys_are_omitted_from_tables():
    source = [
        {
            "model_name": "=SUM(1,2)",
            "weighted_f1_score": 0.8123456789012345,
            "hyperparameters": json.dumps(
                {
                    "n_estimators": 100,
                    "password": "private-value",
                    "auth_token": "hidden-token",
                    "tokenizer": "wordpiece",
                    "artifact_path": "/Users/research/secret.csv",
                }
            ),
            "source_artifact": "D/Stacking/Cache_Results/results.csv",
        }
    ]
    frame = _frame(source)
    assert frame.loc[0, "weighted_f1_score"] == 0.8123456789012345
    parameters = json.loads(frame.loc[0, "hyperparameters"])
    assert parameters == {
        "n_estimators": 100,
        "password": "[redacted]",
        "auth_token": "[redacted]",
        "tokenizer": "wordpiece",
        "artifact_path": "[absolute path omitted]",
    }
    payload = _csv(frame)
    assert b"private-value" not in payload and b"hidden-token" not in payload and b"/Users/research" not in payload
    assert b"'=SUM(1,2)" in payload
    assert b"0.8123456789012345" in payload
