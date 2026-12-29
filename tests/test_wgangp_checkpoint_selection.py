"""Verify eligibility and deterministic ranking without mutating recovery state."""

from dataclasses import replace
from hashlib import sha256
import json

import numpy as np
import pandas as pd
import pytest

from utils.wgangp_checkpoint_selection import CheckpointEvidence, main, rank_checkpoints


def test_latest_and_best_are_distinct_and_high_aggregate_cannot_hide_minority_degradation():
    earlier = CheckpointEvidence(1, "generator1", "real-validation", True, 0.8, 0.9, 0.8, 0.05)
    later = CheckpointEvidence(2, "generator2", "real-validation", True, 0.95, 0.99, 0.99, -0.2)
    final = CheckpointEvidence(3, "generator3", "real-validation", False, 0.9, 0.95, 0.85, 0.05)
    report = rank_checkpoints([later, final, earlier], configured_final_epoch=3, baseline_utility=0.7)
    assert report["best_overall_epoch"] == report["best_utility_epoch"] == 1
    assert report["latest_evaluated_epoch"] == report["configured_final_epoch"] == 3
    assert report["decisions"][1]["rejected"] == ["per_class_utility"]
    assert report["decisions"][2]["rejected"] == ["domain"]


def test_inconsistent_populations_and_no_eligible_checkpoints():
    record = CheckpointEvidence(1, "generator", "validation01", True, 0.8, 0.9, 0.8, 0.05)
    with pytest.raises(ValueError, match="same identified real validation"):
        rank_checkpoints(
            [record, replace(record, epoch=2, real_validation_sha256="validation02")],
            configured_final_epoch=2,
            baseline_utility=0.7,
        )
    report = rank_checkpoints([record], configured_final_epoch=2, baseline_utility=0.8, min_utility_delta=0.01)
    assert report["best_overall_epoch"] is None
    assert report["decisions"][0]["rejected"] == ["utility"]


def test_checkpoint_cli_reads_bounded_validation_and_requires_content_bound_candidates(tmp_path):
    def population(name, seed):
        path = tmp_path / f"{name}.csv"
        rng = np.random.default_rng(seed)
        x = np.concatenate((rng.normal(-3, 0.1, 24), rng.normal(3, 0.1, 24)))
        pd.DataFrame({"signal": x, "Label": np.repeat(["a", "b"], 24)}).to_csv(path, index=False)
        return path

    training = population("training", 1)
    validation = population("validation", 2)
    candidate = population("candidate", 3)
    checkpoint = tmp_path / "generator_epoch1.pt"
    checkpoint.write_bytes(b"immutable checkpoint")
    quality = candidate.with_suffix(".quality.json")
    quality.write_text(
        json.dumps({"accepted": True, "invalid_feature_values": 0, "quality_policy_sha256": "configured"}),
        encoding="utf-8",
    )
    manifest = {
        "population": {
            "version": 1,
            "generator_identity_kind": "checkpoint_bytes",
            "generator_epoch": 1,
            "generator_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
            "sha256": sha256(candidate.read_bytes()).hexdigest(),
            "quality_report_sha256": sha256(quality.read_bytes()).hexdigest(),
        }
    }
    candidate.with_suffix(".provenance.json").write_text(json.dumps(manifest), encoding="utf-8")
    output = tmp_path / "report.json"
    arguments = [
        "--real-training",
        str(training),
        "--real-validation",
        str(validation),
        "--candidate",
        "1",
        str(checkpoint),
        str(candidate),
        "--final-epoch",
        "2",
        "--feature",
        "signal",
        "--output",
        str(output),
    ]
    assert main(arguments) == 0
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["configured_final_epoch"] == 2
    assert result["best_overall_epoch"] == 1
    assert result["candidate_evidence"]["1"]["utility"]["TRTR"]["weighted_f1"] == 1
    manifest["population"]["generation_source_sha256"] = sha256(validation.read_bytes()).hexdigest()
    candidate.with_suffix(".provenance.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit) as failure:
        main(arguments[:-1] + [str(tmp_path / "leaked.json")])
    assert failure.value.code == 2
    assert not (tmp_path / "leaked.json").exists()
    del manifest["population"]["generation_source_sha256"]
    candidate.with_suffix(".provenance.json").write_text(json.dumps(manifest))
    candidate.write_bytes(population("replacement", 4).read_bytes())
    with pytest.raises(SystemExit) as failure:
        main(arguments[:-1] + [str(tmp_path / "other.json")])
    assert failure.value.code == 2
