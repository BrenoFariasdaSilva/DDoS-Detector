"""Exercise full exported populations independently of optional run evidence."""

from hashlib import sha256
import json
from unittest.mock import Mock

import pytest

from utils import provenance, provenance_store, synthetic_integrity
from utils.synthetic_integrity import validate_population
from utils.wgangp_candidate_validation import resolve_validation_policy
from utils.wgangp_checkpoint_selection import main


@pytest.fixture
def export(tmp_path):
    path = tmp_path / "sample.csv"
    path.write_text("Source Port,x,Label\n123,1,a\n124,2,b\n")
    quality = path.with_suffix(".quality.json")
    quality.write_text(json.dumps({"accepted": True, "invalid_feature_values": 0}))
    manifest = {
        "generation_output_label_col": "Label",
        "population": {
            "version": 1,
            "predictors": ["Source Port", "x"],
            "sha256": sha256(path.read_bytes()).hexdigest(),
            "quality_report_sha256": sha256(quality.read_bytes()).hexdigest(),
            "class_counts": {"a": 1, "b": 1},
            "rows": 2,
        },
    }
    return path, manifest


@pytest.mark.parametrize("enabled", [True, False])
def test_quality_cannot_be_bypassed_or_mistaken_for_run_metadata(export, monkeypatch, enabled):
    path, manifest = export
    monkeypatch.setattr(provenance, "enabled", lambda: enabled)
    validate_population(path, manifest)
    quality = path.with_suffix(".quality.json")
    quality.write_text('{"accepted":false}')
    with pytest.raises(ValueError, match="does not match"):
        validate_population(path, manifest)
    with pytest.raises(ValueError, match="rejected"):
        validate_population(path, {})
    quality.unlink()
    with pytest.raises(ValueError, match="Missing"):
        validate_population(path, manifest)
    validate_population(path, {})
    assert not list(path.parent.glob("*.json"))


@pytest.mark.parametrize(
    "field,value",
    [
        ("rows", 1),
        ("rows", True),
        ("class_counts", {"a": 2}),
        ("class_counts", {"a": True, "b": 1}),
        ("predictors", ["x", "Source Port"]),
        ("predictors", "x"),
        ("sha256", "0" * 64),
    ],
)
def test_population_identity_and_allocation(export, field, value):
    path, manifest = export
    manifest["population"][field] = value
    with pytest.raises(ValueError):
        validate_population(path, manifest)


@pytest.mark.parametrize("value", ["-1", "65536", "3.25", "inf", "NaN"])
def test_domain_checked_after_content_rebinding(export, value):
    path, manifest = export
    path.write_text(path.read_text().replace("123", value))
    manifest["population"]["sha256"] = sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="Invalid synthetic feature"):
        validate_population(path, manifest)


def test_class_report_is_not_interchangeable_with_output_counts(export):
    path, manifest = export
    quality = path.with_suffix(".quality.json")
    quality.write_text('{"accepted":true,"classes":[{"class":"b","generated_rows":2}]}')
    manifest["population"]["quality_report_sha256"] = sha256(quality.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="counts disagree"):
        validate_population(path, manifest)


def test_exact_duplicates_across_blocks_and_signed_zero(tmp_path):
    path = tmp_path / "many.csv"
    body = "x,Label\n" + "".join(f"{i},a\n" for i in range(8192))
    manifest = {"generation_output_label_col": "Label"}
    path.write_text(body + "-0,b\n")
    validate_population(path, manifest)
    path.write_text(body + "-0,a\n")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_population(path, manifest)


def test_changing_export_cannot_enter_scan_cache(export, monkeypatch):
    path, manifest = export
    check = synthetic_integrity.flow_feature_invalid_mask

    def mutate(name, values):
        with path.open("a") as stream:
            stream.write("125,2,c\n")
        return check(name, values)

    monkeypatch.setattr(synthetic_integrity, "flow_feature_invalid_mask", mutate)
    with pytest.raises(ValueError, match="changing"):
        validate_population(path, manifest)


def test_distinct_paths_cannot_validate_on_copied_training_data(export):
    path, _ = export
    copy = path.with_name("copy.csv")
    copy.write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="separate"):
        resolve_validation_policy({"policy": "utility_v1", "real_training": path, "real_validation": copy})
    candidate = path.with_name("other.csv")
    candidate.write_text("Source Port,x,Label\n20,4,a\n")
    report = path.with_suffix(".json")
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--real-training",
                str(path),
                "--real-validation",
                str(copy),
                "--candidate",
                "1",
                "model",
                str(candidate),
                "--final-epoch",
                "1",
                "--output",
                str(report),
            ]
        )
    assert error.value.code == 2
    assert not report.exists()


def test_private_generation_evidence_and_incomplete_history(export, monkeypatch):
    _, manifest = export
    active = Mock()
    monkeypatch.setattr(provenance, "_active", active)
    manifest.update(
        identity={"settings": {"seed": 0, "private": "forbidden"}},
        training_input_population={k: "a" * 64 for k in ("source_sha256", "train_rows_sha256", "encoded_sha256")},
        training_population_has_legacy_history=False,
    )
    manifest["population"].update(generator_sha256="b" * 64, class_counts={"private-class": 2})
    monkeypatch.setattr(provenance, "enabled", lambda: False)
    provenance.record_generation(manifest)
    active.add.assert_not_called()
    monkeypatch.setattr(provenance, "enabled", lambda: True)
    provenance.record_generation(manifest)
    event = active.add.call_args.kwargs
    assert provenance_store._event_complete(event)
    assert event["seed"] == 0
    assert "forbidden" not in str(event) and "private-class" not in str(event)
    manifest.pop("training_population_has_legacy_history")
    provenance.record_generation(manifest)
    assert not provenance_store._event_complete(active.add.call_args.kwargs)


def test_ordered_selection_is_optional_and_uses_actual_positions(monkeypatch):
    active = Mock()
    monkeypatch.setattr(provenance, "_active", active)
    monkeypatch.setattr(provenance, "enabled", lambda: False)
    positions = iter([5, 2])
    provenance.record_augmentation(positions, 0.25, 0, quotas={0: 2}, selection="nested")
    active.add.assert_not_called()
    monkeypatch.setattr(provenance, "enabled", lambda: True)
    provenance.record_augmentation(positions, 0.25, 0, quotas={0: 2}, selection="nested")
    event = active.add.call_args.kwargs
    assert provenance_store._event_complete(event)
    assert event["selected"]["count"] == 2 and event["seed"] == 0
    provenance.record_augmentation([2, 5], 0.25, 0)
    assert event["selected"] != active.add.call_args.kwargs["selected"]
    with pytest.raises(ValueError, match="ratio"):
        provenance_store._event_complete(dict(event, ratio=float("nan")))


@pytest.mark.parametrize(
    "claim",
    [
        {"verified": False},
        {"verified": True, "accepted_unique_rows": 1},
        {"verified": True, "classes": {"b": 2}},
    ],
)
def test_contradictory_uniqueness_claims(export, claim):
    path, manifest = export
    manifest["generation_uniqueness"] = claim
    with pytest.raises(ValueError, match="uniqueness"):
        validate_population(path, manifest)


def test_validation_overlap_includes_unsampled_training_rows(export):
    import numpy as np
    from utils.synthetic_validation_inputs import validation_overlap

    path, manifest = export
    digest = manifest["population"]["sha256"]
    features = ["x", "Source Port"]
    observed = validation_overlap(path, features, digest, np.array([[2, 124], [2, 124], [3, 125]]))
    assert observed == {"distinct_validation_vectors": 2, "shared_with_training": 1}
    with pytest.raises(ValueError, match="independent validation"):
        validation_overlap(path, features, digest, np.array([[2, 124], [1, 123]]))
    path.write_text("x,Label\n1,a\n")
    with pytest.raises(ValueError, match="changed"):
        validation_overlap(path, features, digest, np.array([[2, 124]]))


@pytest.mark.parametrize("rows", ["0,70000\n1,1", "1,80\n1,80", "1,NaN\n0,80"])
def test_legacy_csv_uses_explicit_target_before_screening(tmp_path, rows):
    import pandas as pd

    path = tmp_path / "legacy.csv"
    path.write_text("Label,Destination Port\n" + rows + "\n")
    with pytest.raises(ValueError, match="Invalid synthetic feature|Duplicate generated"):
        synthetic_integrity.validate_frame(
            pd.read_csv(path), path, {"dataset": {"target_column": "Label"}, "provenance": {"policy": "strict"}}
        )


@pytest.mark.parametrize("evidence", [{"accepted": False}, {"quality_flags": ["failure"]}, {"violations": {"x": 1}}])
def test_class_rejection_overrides_top_level_acceptance(export, evidence):
    source, _ = export
    source.with_suffix(".quality.json").write_text(json.dumps({"accepted": True, "classes": [evidence]}))
    with pytest.raises(ValueError, match="Rejected synthetic class"):
        validate_population(source, {})


def _select():
    from stacking import select_synthetic_training_indices

    return select_synthetic_training_indices([0, 1] * 10, [0, 1] * 4, 0.5, config={})


def _run_worker(queue):
    with provenance.relay_augmentation(queue.put):
        _select()


def test_spawned_selection_matches_local_evidence(monkeypatch):
    import multiprocessing as mp

    active = Mock()
    monkeypatch.setattr(provenance, "_active", active)
    monkeypatch.setattr(provenance, "enabled", lambda: True)
    _select()
    local = active.add.call_args.kwargs
    context = mp.get_context("spawn")
    channel = context.Queue()
    process = context.Process(target=_run_worker, args=(channel,))
    try:
        process.start()
        process.join(timeout=60)
        assert process.exitcode == 0
        message = channel.get(timeout=10)
        assert message["status"] == "augmentation_evidence"
        provenance.accept_augmentation(message["event"])
        assert active.add.call_count == 2 and active.add.call_args.kwargs == local
        with pytest.raises(ValueError, match="Invalid worker"):
            provenance.accept_augmentation(dict(local, path="forbidden"))
    finally:
        channel.close()
        channel.join_thread()
        if process.exitcode is not None:
            process.close()


def _evaluate_repetition(task):
    provenance.record_generation({"population": {"rows": 12}})
    provenance.record_augmentation([3, 1], 0.5, 42, quotas={0: 2}, selection="legacy")


def test_spawned_run_records_generation_and_selection(tmp_path, monkeypatch):
    from utils.stacking.run_scheduler import RunTask, RunBudget, execute_runs
    import os

    active = Mock(pid=os.getpid())
    monkeypatch.setattr(provenance, "_active", active)
    _evaluate_repetition(None)
    events = active.add.call_args_list[:]
    active.reset_mock()
    execute_runs(
        [RunTask(i, None, 40, 10, resident_bytes=20) for i in (1, 2)],
        _evaluate_repetition,
        config={},
        refresh=lambda t: t,
        scratch_dir=tmp_path,
        execution_id="tiny",
        shared_bytes=20,
        budget=RunBudget(100, 20, 2),
    )
    assert len(events) == 2
    for event in events:
        assert active.add.call_args_list.count(event) == 2
