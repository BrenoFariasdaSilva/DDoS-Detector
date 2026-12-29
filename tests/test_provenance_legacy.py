"""Check recovery across both historical spellings of the unset target."""

import hashlib
import json
from unittest.mock import patch

import pandas as pd
import pytest
from PIL import Image

import dataset_descriptor as descriptor
import extratrees
from utils import provenance
from utils.oom_artifact import recovery_configs


@pytest.mark.parametrize("old,new", [({}, {"target_column": None}), ({"target_column": None}, {})])
def test_extra_trees_exact_identity_and_legacy_lookup(tmp_path, monkeypatch, old, new):
    source = tmp_path / "data.csv"
    source.write_text("a,Label\n1,0\n2,1\n")
    config = {
        "dataset": old,
        "execution": {"combined_files": False},
        "extra_trees": {"export": {"results_dir": "results", "results_filename": "ranked.csv"}},
    }
    path = str(source.resolve()).encode()
    sha = hashlib.sha256(source.read_bytes())
    identity = hashlib.sha256(
        json.dumps(config, sort_keys=True, default=str).encode() + len(path).to_bytes(8, "big") + path + sha.digest()
    ).hexdigest()
    assert extratrees.recovery_identity(config, str(source)) == identity
    _, output = extratrees.resolve_output_paths(config, str(source))
    extratrees.save_results(pd.DataFrame({"feature_name": ["a"], "selected": [True]}), output, identity)
    current = dict(config, dataset=new)
    assert extratrees.recovery_identity(current, str(source)) != identity
    monkeypatch.setenv(extratrees.SUPERVISED_ENV, "1")
    monkeypatch.setenv(extratrees.AUTO_RESTART_ATTEMPT_ENV, "1")
    with (
        patch.object(extratrees, "load_dataset", side_effect=AssertionError("recomputed")),
        patch.object(extratrees, "record_validated_recovery"),
        patch.object(extratrees, "file_sha256", wraps=extratrees.file_sha256) as read,
        patch.object(provenance, "record_cache_hit") as reuse,
        patch.object(provenance, "enabled", return_value=True),
        patch.object(provenance, "record_digest") as observe,
    ):
        assert extratrees.run_extra_trees_feature_selection(current, str(source)) == output
    read.assert_called_once_with(source.resolve())
    reuse.assert_called_once()
    observe.assert_any_call("input", sha.hexdigest(), size=source.stat().st_size)
    for changed in (dict(current, seed=3), dict(current, dataset={"target_column": "a"})):
        lookup: list[str] = []
        extratrees.recovery_identity(changed, str(source), lookup=lookup)
        assert identity not in lookup
    source.write_text("a,Label\n2,0\n1,1\n")
    lookup = []
    extratrees.recovery_identity(current, str(source), lookup=lookup)
    assert identity not in lookup


def test_descriptor_checkpoint_and_completed_bundle_reuse(tmp_path, monkeypatch):
    config = descriptor.get_default_config()
    config["dataset"] = {"target_column": None}
    config["dataset_descriptor"].update(descriptor_memory_mb=512, batch_threshold_gb=0.000004, tsne_max_samples=40)
    current = dict(config, dataset={})
    monkeypatch.setenv(descriptor.SUPERVISED_ENV, "1")
    monkeypatch.setattr(descriptor, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(
        descriptor,
        "generate_table_image_from_dataframe",
        lambda frame, path, **kwargs: Image.new("RGB", (2, 2)).save(path),
    )
    for name in ("a", "b"):
        (tmp_path / f"{name}.csv").write_text("x,Label\n" + "1,normal\n" * 99 + "2,rare\n")
    statistics = descriptor._DescriptorCSV.statistics
    seen = []

    def interrupt(self, *args):
        seen.append(self.path.name)
        if len(seen) == 2:
            raise MemoryError("interrupt")
        return statistics(self, *args)

    monkeypatch.setattr(descriptor._DescriptorCSV, "statistics", interrupt)
    with pytest.raises(MemoryError, match="interrupt"):
        descriptor.generate_dataset_report(str(tmp_path), config=config)
    with patch.object(provenance, "record_cache_hit") as reused:
        assert descriptor.generate_dataset_report(str(tmp_path), config=current)
        reused.assert_called_once()
    assert seen == ["a.csv", "b.csv", "b.csv"]
    with (
        patch.object(descriptor, "_generate_dataset_report_unlocked", side_effect=AssertionError("recomputed")),
        patch.object(descriptor, "file_sha256", wraps=descriptor.file_sha256) as read,
        patch.object(provenance, "record_cache_hit") as reused,
    ):
        assert descriptor.generate_dataset_report(str(tmp_path), config=config)
        reused.assert_called_once()
    assert len([call for call in read.call_args_list if call.args[0].suffix == ".csv"]) == 2


@pytest.mark.parametrize(
    "config", [{}, {"dataset": None}, {"dataset": {"target_column": ""}}, {"dataset": {"target_column": "a"}}]
)
def test_only_unset_target_is_eligible(config):
    assert recovery_configs(config) == (config,)


def test_projection_lookup_preserves_raw_source_and_other_evidence():
    from pathlib import Path

    raw = descriptor.file_sha256(Path(descriptor.__file__).resolve())
    previous = "60bf64a70e81c3b700a40db7200f3b0296259cd9ba86ab328d92c222e83b10dc"
    record = {"descriptor_sha256": raw, "seed": 42}
    with patch.object(descriptor, "restore_projection", side_effect=[None, ("2d", "3d")]) as verify:
        assert descriptor._restore_verified_projection(None, record) == ("2d", "3d")
        assert verify.call_args.args[1] == {"descriptor_sha256": previous, "seed": 42}
        assert record["descriptor_sha256"] == raw
    with patch.object(descriptor, "restore_projection", return_value=None) as verify:
        assert descriptor._restore_verified_projection(None, dict(record, descriptor_sha256="f" * 64)) is None
        verify.assert_called_once()
