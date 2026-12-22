"""Exercise CLI switches and the descriptor's projection and shutdown boundaries."""

import numpy as np
import pytest

import dataset_descriptor as d


def test_dataset_overrides_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "set_runtime_process_name", lambda *a, **k: None)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text("dataset_descriptor:\n  dataset_labels: {demo: AttackType}\n")
    cfg = d.get_config(str(cfg_file), d.parse_cli_args(["--retry-skipped", "--no-dataset-tsne"]))
    d.validate_config_structure(cfg)
    section = d._dataset_config(cfg, "demo")["dataset_descriptor"]
    assert section["class_column_name"] == "AttackType"
    assert section["retry_skipped"] and not section["dataset_tsne"]
    assert d._dataset_config(cfg, "other")["dataset_descriptor"]["class_column_name"] == "Label"
    assert d.parse_cli_args(["--dataset-tsne"])["dataset_tsne"]


@pytest.mark.parametrize(
    ("key", "invalid"),
    [("dataset_labels", {"demo": " "}), ("benign_labels", {"demo": "0"}), ("retry_skipped", "false")],
)
def test_invalid_settings(key, invalid):
    cfg = d.get_default_config()
    cfg["dataset_descriptor"][key] = invalid
    with pytest.raises(ValueError, match=key):
        d.validate_config_structure(cfg)


def test_one_sparse_graph_shared_by_both_embeddings(monkeypatch, tmp_path):
    calls = []
    graph = object()

    def build(x, perplexity, jobs, seed):
        calls.append((len(x), perplexity, jobs, seed))
        return graph

    def fit(x, n_components, precomputed, **kwargs):
        assert x is graph and precomputed
        calls.append(n_components)

    monkeypatch.setattr(d, "build_graph", build)
    monkeypatch.setattr(d, "initialize_and_fit_tsne", fit)
    monkeypatch.setattr(d, "save_tsne_plot", lambda *args: None)
    monkeypatch.setattr(d, "save_tsne_3d_plot", lambda *args: None)
    d.generate_and_save_tsne_embeddings(np.zeros((50000, 1)), None, "sample", tmp_path, 30, 1000, 42, 2, 60)
    assert calls == [(50000, 30, 2, 42), 2, 3]


def test_missing_sound_player_is_nonfatal_without_module_path(monkeypatch, tmp_path, capsys):
    sound = tmp_path / "end of run.wav"
    sound.touch()
    monkeypatch.delattr(d, "__file__")
    monkeypatch.setattr(d.platform, "system", lambda: "Linux")

    def missing(command, **kwargs):
        assert command == ["aplay", str(sound)]
        raise FileNotFoundError("aplay")

    monkeypatch.setattr(d.subprocess, "run", missing)
    d.play_sound({"sound": {"file": str(sound)}})
    assert "Could not play completion sound" in capsys.readouterr().out


def test_secondary_target_excluded_and_raw_feature_names_preserved(tmp_path):
    csv = tmp_path / "example.csv"
    csv.write_text("x[0],Label,Category\n2,0,Normal\n3,1,A\n")
    scan = d._DescriptorCSV(csv, {"dataset_descriptor": {"class_column_name": "Category"}}, "example")
    scan.statistics(True)
    [(features, labels)] = list(scan.batches())
    assert features.columns.tolist() == ["x[0]"]
    assert labels.tolist() == ["Normal", "A"]


def test_csv_boundaries_do_not_depend_on_free_memory(tmp_path, monkeypatch):
    from types import SimpleNamespace

    csv = tmp_path / "example.csv"
    csv.write_text("x,mixed,Label\n1,inf,A\n2,text,B\n")
    config = {"dataset_descriptor": {"descriptor_memory_mb": 512}}
    sizes = []
    for mib in (512, 4096):
        monkeypatch.setattr(d.psutil, "virtual_memory", lambda: SimpleNamespace(available=mib * 2**20))
        stream = d._DescriptorCSV(csv, config, "example")
        sizes.append(stream.rows)
    assert sizes[0] == sizes[1]
