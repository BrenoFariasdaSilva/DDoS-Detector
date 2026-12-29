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


# Pre-change split names for the tiny CSV below and fixed software identities.
_GA_SPLITS = {
    "current": (
        "a295dfb916fe2afba7d35c4ea4921b3796c19ddaf03347b4dbe848680e202fcc",
        "ebeea107a1629f935c445b88fb1f049cde690de05f143a53626f8b1f37788f48",
    ),
    "historical": (
        "61e39abf99d9691e9253259824925803eb83118e085f0aeba5642fbaf5e1712a",
        "f3da0f3c51d65536a5b092a849c64beb0bf4b5fef0816043e94a707e3d99210a",
    ),
}


@pytest.fixture
def ga_split(tmp_path, monkeypatch):
    import numpy as np

    import genetic_algorithm as ga

    config = ga.get_default_config()
    config["dataset"] = {"min_test_fraction": 0.05, "max_test_fraction": 0.5}
    config["telegram"]["enabled"] = False
    monkeypatch.setattr(ga, "CONFIG", config)
    monkeypatch.setattr(ga, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(ga, "ga_software_identity", lambda: "current")
    source = tmp_path / "data.csv"
    source.write_bytes(b"a,Label\n1,0\n2,1\n")
    result = (np.array([[1]]), np.array([[2]]), np.array([0]), np.array([1]), pd.Index(["a"]), 0.125)
    return ga, source, result


@pytest.mark.parametrize("explicit_null", [False, True])
@pytest.mark.parametrize("kind", [None, "v2", "raw-v3", "hybrid"])
def test_ga_legacy_split_lookup(ga_split, tmp_path, explicit_null, kind):
    import pickle
    import random

    import numpy as np

    ga, source, result = ga_split
    if explicit_null:
        ga.CONFIG["dataset"]["target_column"] = None
    software = "historical" if kind else "current"
    folder = tmp_path / "preprocessed" if kind else tmp_path
    folder.mkdir(exist_ok=True)
    split = folder / f"data_cache_test0.2_{_GA_SPLITS[software][not explicit_null]}.pkl"
    split.write_bytes(pickle.dumps(result))
    prepared = ga.ga_sweep_identity(result[:5], source, software)
    manifest = {
        "schema": "ga-hybrid-snapshot-v1",
        "source_sha256": ga.file_digest(source),
        "software": software,
        "fitness_id": prepared[0],
        "run_base": prepared[1],
        "files": {f"preprocessed/{split.name}": ga.file_digest(split)},
    }
    receipt = tmp_path / "recovery.json"
    receipt.write_text(json.dumps(manifest))
    destination = tmp_path / f"data_cache_test0.2_{_GA_SPLITS['current'][explicit_null]}.pkl"
    rng = random.getstate(), pickle.dumps(np.random.get_state())
    with (
        patch.object(ga, "ga_recovery_source", return_value=(tmp_path, software, kind)) as migration,
        patch.object(ga, "cache_preprocessed_data") as publish,
        patch.object(provenance, "enabled", return_value=True),
        patch.object(provenance, "record_digest") as observe,
        patch.object(provenance, "record_cache_hit") as hit,
        patch.object(ga, "train_test_split", side_effect=AssertionError("recomputed")),
    ):
        restored = ga.split_dataset(None, str(source))
        hit.assert_called_once()
        observe.assert_called_once_with("input", ga.file_digest(source), size=source.stat().st_size)
        assert ga.ga_sweep_identity(restored[:5], source, software) == prepared
        assert rng == (random.getstate(), pickle.dumps(np.random.get_state()))
        assert ga.file_digest(split) == manifest["files"][f"preprocessed/{split.name}"]
        if kind:
            publish.assert_called_once()
            assert publish.call_args.args[1] == str(destination)
        else:
            migration.assert_not_called()
            publish.assert_not_called()
            destination.write_bytes(pickle.dumps((*result[:5], 123.0)))
            assert ga.split_dataset(None, str(source))[-1] == 123.0
        if kind == "hybrid":
            publish.reset_mock()
            hit.reset_mock()
            receipt.write_text(json.dumps(dict(manifest, fitness_id="wrong")))
            with pytest.raises(RuntimeError, match="prepared arrays"):
                ga.split_dataset(None, str(source))
            receipt.write_text(json.dumps(manifest))
            ga.CONFIG["dataset"]["target_column"] = "real_target"
            with pytest.raises(RuntimeError, match="lacks the requested"):
                ga.split_dataset(None, str(source))
            if explicit_null:
                ga.CONFIG["dataset"]["target_column"] = None
            else:
                del ga.CONFIG["dataset"]["target_column"]
            split.write_bytes(b"corrupted")
            with pytest.raises(RuntimeError, match="checksum"):
                ga.split_dataset(None, str(source))
            publish.assert_not_called()
            hit.assert_not_called()
