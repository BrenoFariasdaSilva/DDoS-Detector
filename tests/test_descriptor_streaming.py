"""Exercise the real descriptor CSV path with forced small chunks and restarts."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from PIL import Image

import dataset_descriptor as d


@pytest.fixture
def settings(monkeypatch):
    cfg = d.get_default_config()
    cfg["dataset_descriptor"].update(descriptor_memory_mb=512, batch_threshold_gb=0.000004, tsne_max_samples=40)
    monkeypatch.setenv(d.SUPERVISED_ENV, "1")
    monkeypatch.setattr(d, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(
        d, "generate_table_image_from_dataframe", lambda frame, path, **kwargs: Image.new("RGB", (2, 2)).save(path)
    )
    monkeypatch.setattr(d, "load_dataset", lambda *a, **k: pytest.fail("unbounded CSV read"))
    return cfg


def test_directory_resume_after_interrupt_and_changed_file(tmp_path, settings, monkeypatch, capsys):
    for name in ("a", "b"):
        (tmp_path / f"{name}.csv").write_text("x,Label\n" + "1,normal\n" * 99 + "2,rare\n")
    original = d._DescriptorCSV.statistics
    seen = []

    def interrupt(self, *args):
        seen.append(self.path.name)
        if len(seen) == 2:
            raise MemoryError("interruption")
        return original(self, *args)

    monkeypatch.setattr(d._DescriptorCSV, "statistics", interrupt)
    with pytest.raises(MemoryError, match="interruption"):
        d.generate_dataset_report(str(tmp_path), config=settings)
    assert len(list(tmp_path.glob("Dataset_Description/.descriptor-checkpoints/*.json"))) == 1
    assert d.generate_dataset_report(str(tmp_path), config=settings)
    assert seen == ["a.csv", "b.csv", "b.csv"]
    report = tmp_path / "Dataset_Description/_description.csv"
    assert pd.read_csv(report)["Dataset Name"].tolist() == ["a.csv", "b.csv"]
    assert d.generate_dataset_report(str(tmp_path), config=settings)
    assert len(seen) == 3
    (tmp_path / "b.csv").write_text("x,Label\n1,normal\n")
    assert d.generate_dataset_report(str(tmp_path), config=settings)
    assert seen[3:] == ["b.csv"]
    assert pd.read_csv(report)["original_num_rows"].tolist() == [100, 1]
    assert "Reusing verified file a.csv" in capsys.readouterr().out


def test_streaming_uses_three_bounded_scans_and_preserves_labels(tmp_path, settings, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_bytes(("x, Outcome ,mixed\n" + "1,01,1\n" * 30 + "2,1,é\n" * 10).encode("latin1"))
    settings["dataset_descriptor"]["class_column_name"] = "Outcome"
    read = pd.read_csv
    scans = []

    def bounded(*args, **kwargs):
        if kwargs.get("nrows") != 0:
            assert 0 < kwargs["chunksize"] < 40
            scans.append(kwargs["encoding"])
        return read(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", bounded)
    names = d.generate_tsne_plot(source, config=settings, n_iter=300, raise_on_failure=True)
    assert scans in (["latin1"] * 3, ["utf-8"] + ["latin1"] * 3)
    assert all((tmp_path / "Data_Separability" / name).is_file() for name in names)
    record = json.loads((tmp_path / "Data_Separability/TSNE_sampling_input.json").read_text())
    assert record["features"] == ["x"]
    assert [(c["label"], c["selected"]) for c in record["attempts"][-1]["classes"]] == [("01", 30), ("1", 10)]


def test_memory_budget_and_pressure(tmp_path, monkeypatch):
    source = tmp_path / "data.csv"
    source.write_text("x,Label\n1,a\n")
    monkeypatch.setattr(d, "set_runtime_process_name", lambda *a, **k: None)
    cli = d.parse_cli_args(["--descriptor-memory-mb", "512"])
    config = d.get_default_config()
    config["dataset_descriptor"]["descriptor_memory_mb"] = cli["descriptor_memory_mb"]
    stream = d._DescriptorCSV(source, config, "test")
    assert stream.budget <= 512 * 2**20
    monkeypatch.setattr(d.psutil, "virtual_memory", lambda: SimpleNamespace(available=100 * 2**20))
    with pytest.raises(MemoryError, match="memory pressure"):
        stream.statistics(True)
    config["dataset_descriptor"]["descriptor_memory_mb"] = -1
    with pytest.raises(ValueError, match="descriptor_memory_mb"):
        d.validate_config_structure(config)


def test_unrecognized_categorical_target_requires_explicit_label(tmp_path, settings):
    source = tmp_path / "ambiguous.csv"
    source.write_text("x,AttackType\n" + "1,B\n2,A\n" * 30)
    assert d.generate_tsne_plot(source, config=settings, raise_on_failure=True) == (None, None)
    meta = json.loads((tmp_path / "Data_Separability/TSNE_sampling_ambiguous.json").read_text())
    assert "class_column_name" in meta["reason"]


def test_reduced_cap_skip_is_retried_and_stale_plot_blocks_reuse(tmp_path, settings, monkeypatch):
    source = tmp_path / "rare.csv"
    # A unique outlier cannot be represented within the cap, even with adaptive quotas.
    source.write_text("x,Label\n" + "1,B\n" * 98 + "2,B\n2,A\n")
    original = d._DescriptorCSV.sample

    def reduced(self, initial, seed, record):
        self.budget = 30 * 8384
        return original(self, initial, seed, record)

    with monkeypatch.context() as limited:
        limited.setattr(d._DescriptorCSV, "sample", reduced)
        assert d.generate_dataset_report(str(source), config=settings)
    report = tmp_path / "Dataset_Description/_description.csv"
    identity = d._descriptor_report_identity(settings, [str(source)], report, None)
    assert not d.bundle_completed_matches(report, identity)
    assert not list(tmp_path.glob("Dataset_Description/.descriptor-checkpoints/*.json"))
    assert d.generate_dataset_report(str(source), config=settings)
    assert d.bundle_completed_matches(report, identity)
    plot = tmp_path / "Data_Separability/TSNE_3D_rare.png"
    plot.write_bytes(b"stale")
    assert not d._skipped_plots_clean([source], settings)
    monkeypatch.setattr(d._DescriptorCSV, "statistics", lambda *args: pytest.fail("stale plot triggered recompute"))
    with pytest.raises(pytest.fail.Exception, match="stale plot triggered recompute"):
        d.generate_dataset_report(str(source), config=settings)


def test_staged_render_failure_preserves_pair_and_retries_adaptive_sample(tmp_path, settings, monkeypatch):
    from utils.descriptor_retry import _verified_sample

    source = tmp_path / "skew.csv"
    source.write_text("x,Label\n" + "1,Normal\n" * 99 + "2,Rare\n")
    plots = tmp_path / "Data_Separability"
    plots.mkdir()
    pair = [plots / f"TSNE_{dim}D_skew.png" for dim in (2, 3)]
    for old in pair:
        old.write_bytes(b"prior")
    titles = []

    def render(embedding, labels, path, title):
        titles.append(title)
        Image.new("RGB", (3, 3)).save(path)

    def fail(*args):
        raise RuntimeError("interrupted 3D")

    monkeypatch.setattr(d, "initialize_and_fit_tsne", lambda x, **kwargs: x)
    monkeypatch.setattr(d, "save_tsne_plot", render)
    monkeypatch.setattr(d, "save_tsne_3d_plot", fail)
    with pytest.raises(RuntimeError, match="interrupted 3D"):
        d.generate_tsne_plot(source, config=settings, raise_on_failure=True)
    assert all(p.read_bytes() == b"prior" for p in pair)
    metadata = plots / "TSNE_sampling_skew.json"
    failed = json.loads(metadata.read_bytes())
    assert failed["outcome"] == "failed" and "plots" not in failed

    monkeypatch.setattr(d, "save_tsne_3d_plot", render)
    d.generate_tsne_plot(source, config=settings, raise_on_failure=True)
    audit = json.loads(metadata.read_bytes())
    assert audit["positions_sha256"] == failed["positions_sha256"]
    assert audit["plot_sha256"] == {p.name: d.file_sha256(p) for p in pair}
    assert audit["allocation"] == "constrained"
    assert len(titles) == 3 and all("prevalence" in title for title in titles)
    assert _verified_sample(audit, 40)
    assert not _verified_sample(dict(audit, positions_sha256="a" * 64), 40)
    assert not _verified_sample(dict(audit, allocation="proportional"), 40)
    audit["best_candidate"]["classes"][0]["relative_error"] = 0.05
    audit["attempts"][-1] = audit["best_candidate"]
    assert _verified_sample(audit, 40)
    audit["best_candidate"]["classes"][0]["relative_error"] = 0.050001
    assert not _verified_sample(audit, 40)
    assert not _verified_sample(audit, 40, 90)
    assert _verified_sample(dict(audit, tsne_variability_percent=90), 40, 90)
    assert not _verified_sample(dict(audit, tsne_variability_percent=99), 40, 99)


def test_second_file_failure_keeps_first_projection_and_ignores_stale_metadata(tmp_path, settings, monkeypatch):
    from utils.descriptor_summary import SamplingSummary

    source = tmp_path / "raw"
    source.mkdir()
    for name in ("a", "b"):
        (source / f"{name}.csv").write_text("x,Label\n" + "1,normal\n" * 99 + "2,rare\n")
    summary = SamplingSummary(tmp_path / "summary.csv")
    original = d._DescriptorCSV.statistics

    def interrupt(self, *args):
        if self.path.name == "b.csv":
            assert pd.read_csv(summary.path)["outcome"].tolist() == ["generated"]
            stale = source / "Data_Separability" / "TSNE_sampling_b.json"
            stale.write_text(json.dumps(dict(source="b.csv", status="completed", selected=1)))
            raise ValueError("second file")
        return original(self, *args)

    monkeypatch.setattr(d._DescriptorCSV, "statistics", interrupt)
    with pytest.raises(ValueError, match="second file"):
        with summary.track_failure("demo", source) as decision:
            d.generate_dataset_report(str(source), config=settings, decision=decision)
    inventory = pd.read_csv(summary.path)
    assert inventory["mode"].tolist() == ["file", "file"]
    assert dict(zip(inventory["input"], inventory["outcome"])) == {
        str(source / "a.csv"): "generated",
        str(source / "b.csv"): "failed",
    }


@pytest.mark.parametrize("prior_worker", ["pre-filter", "pre-extraction"])
def test_migrate_verified_pair_without_stale_cohort_rows(tmp_path, settings, monkeypatch, capsys, prior_worker):
    """Reuse verified projections across reviewed revisions while rejecting damaged plots and changed settings."""
    from utils.descriptor_retry import _PRE_FILTER

    source = tmp_path / "input.csv"
    source.write_text("x,Label\n" + "1,normal\n" * 20 + "2,rare\n" * 20)
    generated = tmp_path / "Stacking/Cache_Results/cache.csv"
    generated.parent.mkdir(parents=True)
    generated.write_text("result\n1\n")
    fits = []

    def fit(x, **kwargs):
        fits.append(len(x))
        return x

    def render(embedding, labels, path, title):
        Image.new("RGB", (3, 3)).save(path)

    monkeypatch.setattr(d, "initialize_and_fit_tsne", fit)
    monkeypatch.setattr(d, "save_tsne_plot", render)
    monkeypatch.setattr(d, "save_tsne_3d_plot", render)
    root = str(tmp_path)
    original = d.file_sha256
    with monkeypatch.context() as old:
        if prior_worker == "pre-filter":
            old.setattr(d, "_descriptor_code_digest", lambda: _PRE_FILTER[1])
            raw = _PRE_FILTER[0]
        else:
            raw = "5d15d7ce4a934ddf391f2e7a5f6124732427fa05d0dbc784218f95dce7cc0203"
        old.setattr(d, "file_sha256", lambda p: raw if p.name == "dataset_descriptor.py" else original(p))
        old.setattr(d, "collect_report_input_files", lambda *a, **k: ([str(source), str(generated)], root))
        stats = d._DescriptorCSV.statistics

        def interrupt(self, *args):
            if self.path == generated:
                raise MemoryError("interrupt after first checkpoint")
            return stats(self, *args)

        old.setattr(d._DescriptorCSV, "statistics", interrupt)
        with pytest.raises(MemoryError, match="interrupt after first checkpoint"):
            d.generate_dataset_report(root, config=settings)

    metadata = tmp_path / "Data_Separability/TSNE_sampling_input.json"
    prior = metadata.read_bytes()
    generated.write_text("new,result\n1,2\n")
    assert len(fits) == 2

    def defer(stream, initial, seed, record):
        record.update(source_sha256=stream.sha, deferred_limit=40, memory_limited=True)
        return None, None

    with monkeypatch.context() as pressure:
        pressure.setattr(d._DescriptorCSV, "sample", defer)
        decisions = []
        assert d.generate_dataset_report(root, config=settings, decision=lambda *a, **kw: decisions.append(kw))
        deferred = decisions[-1]
        assert not deferred["reused"]
        assert json.loads(deferred["metadata"].read_bytes())["outcome"] == "insufficient_memory"
    assert metadata.read_bytes() == prior
    assert d.generate_dataset_report(root, config=settings)
    assert "Reusing verified projection" in capsys.readouterr().out
    assert len(fits) == 2 and prior == metadata.read_bytes()
    report = tmp_path / "Dataset_Description/_description.csv"
    assert pd.read_csv(report)["Headers Match All Files"].tolist() == ["Yes"]
    report.unlink()
    assert d.generate_dataset_report(root, config=settings)
    assert "Reusing verified file input.csv" in capsys.readouterr().out
    assert len(fits) == 2
    (metadata.parent / "TSNE_3D_input.png").write_bytes(b"corrupt")
    assert d.generate_dataset_report(root, config=settings)
    assert len(fits) == 4
    settings["dataset_descriptor"]["tsne_variability_percent"] = 98
    assert d.generate_dataset_report(root, config=settings)
    assert len(fits) == 6
    source.write_text(source.read_text().replace("2,rare", "3,rare"))
    assert d.generate_dataset_report(root, config=settings)
    assert len(fits) == 8
