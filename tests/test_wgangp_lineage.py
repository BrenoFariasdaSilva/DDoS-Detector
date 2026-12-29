"""CPU-only WGAN training-source, recovery and publication checks on generated fixtures."""

from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

import wgangp as wg
from utils import provenance
from utils import wgangp_training_identity as lineage


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    for name in ("send_exception_via_telegram", "send_telegram_message", "safe_log"):
        monkeypatch.setattr(wg, name, lambda *a, **kw: None)
    source = tmp_path / "training.csv"
    raw = pd.DataFrame({"x": np.arange(100, dtype=float), "Destination Port": np.arange(100), "Label": ["a", "b"] * 50})
    raw.loc[5, "Destination Port"] = 90000
    raw.to_csv(source, index=False)
    config = wg.get_default_config()
    config["wgangp"].update(csv_path=str(source), force_cpu=True)
    config["training"].update(
        batch_size=8, moment_fidelity_weight=0.0, correlation_fidelity_weight=0.0, quantile_fidelity_weight=0.0
    )
    config["dataloader"].update(num_workers=0, num_workers_cli_override=True)
    config["hardware_tracking"] = False
    monkeypatch.setattr(wg, "CONFIG", config)
    args = wg.ConfigNamespace(config)
    args.out_file = str(tmp_path / "generated.csv")
    args.n_samples = 4.0
    return args, config, source


def test_fitting_membership_and_legacy_checkpoint(fixture):
    args, config, source = fixture
    dataset, loader = wg.create_dataset_and_dataloader(args, config, torch.device("cpu"))
    assert loader.dataset is dataset and len(dataset) == 99
    current = args._training_input_population
    coordinates = np.delete(np.arange(100, dtype="<i8"), 5)
    assert current["train_rows_sha256"] == sha256(coordinates.tobytes()).hexdigest()
    assert current["source_rows"] == 100 and current["rows"] == 99
    assert current["protocol"] == "isolated-training-csv-v1"
    assert current["target"] == "Label" and current["predictors"] == ["x", "Destination Port"]
    assert current["class_counts"] == {"a": 50, "b": 49}
    old = lineage.describe_training_population(
        source, lineage.source_revision(source), dataset.X.numpy(), dataset.labels, dataset.feature_cols, ["a", "b"]
    )
    lineage.check_resume(old, current)
    lineage.check_resume(None, current)
    lineage.check_resume(current, current, current)
    with pytest.raises(ValueError, match="critic"):
        lineage.check_resume(current, current, old)
    with pytest.raises(ValueError, match="training input"):
        lineage.check_resume(dict(old, source_sha256="0" * 64), current)
    with pytest.raises(ValueError, match="training input"):
        lineage.check_resume(dict(current, train_rows_sha256="0" * 64), current, current)
    checkpoint = {
        "training_input_population": current,
        "class_distribution": {0: 50, 1: 49},
        "label_encoder": dataset.label_encoder,
        "source_label_col": "Label",
        "feature_cols": dataset.feature_cols,
    }
    lineage.check_generation_checkpoint(checkpoint)
    with pytest.raises(ValueError, match="class allocation"):
        lineage.check_generation_checkpoint(dict(checkpoint, class_distribution={0: 49, 1: 50}))
    with pytest.raises(ValueError, match="schema"):
        lineage.check_generation_checkpoint(dict(checkpoint, feature_cols=["Destination Port", "x"]))


@pytest.mark.parametrize("features", [["x", "missing"], ["x", "Label"], ["x", "x"]])
def test_bad_requested_predictors_are_not_silently_removed(fixture, features):
    _, _, source = fixture
    with pytest.raises(ValueError, match="unique numeric"):
        wg.CSVFlowDataset(str(source), label_col="Label", feature_cols=features)


def policy_for(source, config):
    validation = source.with_name("validation.csv")
    validation.write_text("x,Destination Port,Label\n200,80,a\n201,81,b\n")
    settings = {"policy": "utility_v1", "real_training": str(source), "real_validation": str(validation)}
    config["generation"]["selection_validation"] = settings
    return wg.resolve_validation_policy(settings)


def test_adaptive_selection_refuses_unrelated_training_or_stale_validation(fixture):
    args, config, source = fixture
    policy = policy_for(source, config)
    wg.require_compatible_validation_output(args, config)
    other = source.with_name("other.csv")
    other.write_text("x,Destination Port,Label\n11,80,a\n12,81,b\n")
    args.csv_path = str(other)
    with pytest.raises(ValueError, match="real_training"):
        wg.require_compatible_validation_output(args, config)
    recovery = {"validation_selection": {"policy_identity": policy.identity()}}
    policy.validation.write_text("changed")
    with pytest.raises(ValueError, match="validation sources"):
        lineage.validation_source(policy, recovery)


@pytest.mark.parametrize("enabled", [False, True])
def test_generation_proof_reuse_and_allocation(fixture, monkeypatch, enabled):
    args, config, source = fixture
    policy = policy_for(source, config)
    output = Path(args.out_file)
    args._generation_checkpoint_digest = "a" * 64
    args._requested_class_counts = {"a": 2, "b": 2}
    args._last_generation_quality_recovery = {"validation_selection": {"policy_identity": policy.identity()}}
    args._last_generation_uniqueness = {"policy": "exact_decoded_numeric_rows_v1", "verified": True}
    args._last_generation_selection = {"settings_sha256": wg.build_generation_selection_fingerprint(config)}
    rows = pd.DataFrame(
        {"x": [11.0, 12.0, 13.0, 14.0], "Destination Port": [100, 101, 102, 103], "Label": ["a", "a", "b", "b"]}
    )

    def publish(frame):
        wg.postprocess_generated_arrays_to_dataframe(
            args, config, frame, [], None, None, ["x", "Destination Port"], torch.device("cpu"), 4, ""
        )

    def audit(*a, **kw):
        report = {
            "accepted": True,
            "schema_version": wg.QUALITY_REPORT_SCHEMA_VERSION,
            "quality_policy_sha256": wg.build_quality_policy_fingerprint(config),
        }
        return report

    def save(frame, path, *, before_publish, **kwargs):
        stage = path.with_suffix(".stage")
        frame.to_csv(stage, index=False)
        before_publish(stage)
        stage.replace(path)

    observed: list[dict] = []
    monkeypatch.setattr(wg, "assess_generated_flow_quality", audit)
    monkeypatch.setattr(wg, "generate_csv_and_image", save)
    monkeypatch.setattr(wg.run_metadata, "current_hardware", lambda f: "fixture")
    monkeypatch.setattr(provenance, "enabled", lambda: enabled)
    monkeypatch.setattr(provenance, "record_generation", observed.append)
    with pytest.raises(ValueError, match="class allocation"):
        publish(rows.assign(Label="a"))
    assert not output.exists()
    publish(rows)
    manifest = json.loads(output.with_suffix(".provenance.json").read_text())
    assert manifest["validation_source_sha256"] == policy.identity()["validation_sha256"]
    assert manifest["population"]["predictors"] == ["x", "Destination Port"]
    assert manifest["population"]["generation_source_sha256"] == sha256(source.read_bytes()).hexdigest()
    assert manifest["population"]["class_counts"] == args._requested_class_counts
    assert "training_input_population" not in manifest
    assert not wg.verify_data_augmentation_file(args, config)
    assert len(observed) == (2 if enabled else 0)
    args.label = 1
    assert wg.verify_data_augmentation_file(args, config)
    args.label = None
    policy.validation.write_text("different")
    assert wg.verify_data_augmentation_file(args, config)
    with pytest.raises(ValueError, match="validation sources"):
        publish(rows)


@pytest.mark.parametrize("compression", [False, True])
@pytest.mark.parametrize("header", ["x,x,Label", " x ,x,Label", "x,Label,Label"])
def test_raw_duplicate_headers_rejected_before_training_and_generation(fixture, compression, header):
    args, _, source = fixture
    data = ("\n" + header + "\n1,2,a\n").encode("utf-8-sig")
    if compression:
        source = source.with_suffix(".csv.gz")
        args.csv_path = str(source)
        data = gzip.compress(data)
    source.write_bytes(data)
    with pytest.raises(ValueError, match="unique column names"):
        wg.CSVFlowDataset(str(source), label_col="Label")
    with pytest.raises(ValueError, match="unique column names"):
        wg.resolve_generation_source_label(args, [])


def _verified_triplet(output):
    output.write_bytes(b"x,Destination Port,Label\n1,80,a\n2,81,b\n")
    quality = output.with_suffix(".quality.json")
    quality.write_text(json.dumps({"accepted": True, "sample_rows_per_class": 1}))
    manifest = {
        "generation_output_label_col": "Label",
        "population": {
            "version": 1,
            "predictors": ["x", "Destination Port"],
            "sha256": sha256(output.read_bytes()).hexdigest(),
            "quality_report_sha256": sha256(quality.read_bytes()).hexdigest(),
            "rows": 2,
            "class_counts": {"a": 1, "b": 1},
        },
    }
    receipt = output.with_suffix(".provenance.json")
    receipt.write_text(json.dumps(manifest))
    assert wg.verify_population_binding(output, manifest)
    return {p: p.read_bytes() for p in (output, quality, receipt)}


@pytest.mark.parametrize(
    "suffix",
    [".quality.json", ".provenance.json", ".rejected.csv", ".recovery.json", ".publication.pending", ".png", ".csv"],
)
@pytest.mark.parametrize("method", ["symlink_to", "hardlink_to"])
def test_companions_never_alias_real_inputs(fixture, suffix, method):
    args, config, source = fixture
    before = source.read_bytes()
    getattr(Path(args.out_file).with_suffix(suffix), method)(source)
    with pytest.raises(ValueError, match="Unsafe|distinct"):
        wg.assess_generated_flow_quality(args, config, pd.read_csv(source))
    assert source.read_bytes() == before


def test_quality_rejection_keeps_previous_accepted_triplet(fixture):
    args, config, source = fixture
    output = Path(args.out_file)
    before = _verified_triplet(output)
    generated = pd.read_csv(source)
    generated.loc[0, "Destination Port"] = -1
    with pytest.raises(ValueError, match="Rejected"):
        wg.assess_generated_flow_quality(args, config, generated)
    assert json.loads(output.with_suffix(".rejected.quality.json").read_text())["accepted"] is False
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize("suffix", [".quality.json", ".provenance.json", ".csv"])
def test_failed_regeneration_restores_both_receipts(fixture, monkeypatch, suffix):
    args, config, source = fixture
    output = Path(args.out_file)
    before = _verified_triplet(output)
    old_replace = wg.os.replace

    def replace(staged, path):
        if Path(path) == output.with_suffix(suffix):
            raise OSError("simulated full disk")
        old_replace(staged, path)

    monkeypatch.setattr(wg.os, "replace", replace)
    monkeypatch.setattr(wg, "assess_generated_flow_quality", lambda *a, **kw: {"accepted": True, "classes": []})
    monkeypatch.setattr(wg.run_metadata, "current_hardware", lambda f: "fixture")
    generated = pd.read_csv(source).iloc[:4]
    args.force_regenerate_samples = True
    with pytest.raises(OSError, match="full disk"):
        wg.postprocess_generated_arrays_to_dataframe(
            args, config, generated, [], None, None, ["x", "Destination Port"], torch.device("cpu"), 4, ""
        )
    assert before == {p: p.read_bytes() for p in before}
    assert not output.with_suffix(".publication.pending").exists()


@pytest.mark.parametrize("committed", [False, True])
def test_restart_checks_commit_point_after_interruption(fixture, monkeypatch, committed):
    args, config, source = fixture
    output = Path(args.out_file)
    before = _verified_triplet(output)
    staged = output.with_suffix(".candidate")
    staged.write_bytes(b"x,Destination Port,Label\n3,82,a\n")
    manifest = {"population": {"version": 1, "sha256": sha256(staged.read_bytes()).hexdigest()}}
    marker = output.with_suffix(".publication.pending")

    def interrupt(path, **kwargs):
        if marker.exists():
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(wg.publication, "_restore", interrupt)
        with pytest.raises(KeyboardInterrupt), wg.publication.publication(output, [source]) as prepare:
            prepare(staged, {"accepted": True}, manifest)
            if committed:
                staged.replace(output)
    assert marker.exists()
    wg.publication.recover(output, [source])
    assert not marker.exists()
    if committed:
        assert wg.verify_population_binding(output, manifest)
    else:
        assert before == {p: p.read_bytes() for p in before}


def test_source_change_after_audit_never_replaces_committed_receipts(fixture, monkeypatch):
    args, config, source = fixture
    output = Path(args.out_file)
    before = _verified_triplet(output)
    generated = pd.read_csv(source).iloc[:4]

    def audit(*a, **kw):
        assert kw["defer_publication"]
        source.write_bytes(source.read_bytes().replace(b"0.0,0,a", b"1.0,0,a"))
        return {"accepted": True}

    monkeypatch.setattr(wg, "assess_generated_flow_quality", audit)
    monkeypatch.setattr(wg.run_metadata, "current_hardware", lambda f: "fixture")
    with pytest.raises(ValueError, match="source changed"):
        wg.postprocess_generated_arrays_to_dataframe(
            args, config, generated, [], None, None, ["x", "Destination Port"], torch.device("cpu"), 4, ""
        )
    assert before == {p: p.read_bytes() for p in before}


@pytest.mark.parametrize(
    "swap, history, expected",
    [
        ("generator", False, None),
        ("discriminator", False, None),
        (None, "missing", None),
        (None, None, None),
        (None, 0, None),
        (None, False, False),
        (None, True, True),
    ],
)
def test_resume_uses_only_checked_objects_and_preserves_unknown_history(fixture, monkeypatch, swap, history, expected):
    args, config, source = fixture
    args.from_scratch = False
    args._training_input_population = {"protocol": lineage.PROTOCOL}
    monkeypatch.setattr(wg, "resolve_flow_checkpoint_directory", lambda *a, **kw: source.parent)
    monkeypatch.setattr(wg, "verify_wgangp_provenance", lambda *a: None)
    monkeypatch.setattr(wg, "checkpoint_training_duration", lambda *a: 1)
    monkeypatch.setattr(wg, "regenerate_missing_training_plot", lambda *a: None)
    notices = []
    monkeypatch.setattr(wg.wgangp_checkpoints, "record_validated_recovery", lambda *a: notices.append(a))
    models = [torch.nn.Linear(1, 1, bias=False) for _ in range(2)]
    for model in models:
        model.weight.detach().zero_()
    paths = {}
    for i, role in enumerate(("generator", "discriminator"), start=1):
        paths[role] = source.parent / f"{source.stem}_{role}_epoch3.pt"
        payload = {
            "epoch": 3,
            "training_input_population": args._training_input_population,
            "state_dict": {"weight": torch.tensor([[float(i)]])},
            "metrics_history": {"steps": [3]},
            "rng_state": {
                "python": wg.random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": [],
            },
        }
        if history != "missing":
            payload["training_population_has_legacy_history"] = history
        torch.save(payload, paths[role])

    select = wg.select_finite_saved_pair

    def checked(*a):
        pair = select(*a)
        if swap:
            staged = source.parent / "new.pt"
            torch.save({"epoch": 3, "state_dict": {"weight": torch.tensor([[77.0]])}}, staged)
            staged.replace(paths[swap])
        monkeypatch.setattr(torch, "load", lambda *a, **kw: pytest.fail("Re-opened a validated checkpoint"))
        return pair

    monkeypatch.setattr(wg, "select_finite_saved_pair", checked)

    def resume():
        return wg.resume_from_checkpoint(
            args, config, torch.device("cpu"), models[0], models[1], None, None, None, {}, 0, 0
        )

    if swap:
        with pytest.raises(RuntimeError, match="Checkpoint resume failed") as error:
            resume()
        assert "changed after selection" in str(error.value.__cause__)
        assert not notices and all(model.weight.item() == 0 for model in models)
    else:
        assert resume()[1:] == (3, 3)
        assert len(notices) == 1
        assert [model.weight.item() for model in models] == [1, 2]
        assert args._training_population_has_legacy_history is expected
