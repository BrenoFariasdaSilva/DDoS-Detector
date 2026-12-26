"""A killed descriptor must leave the last complete report available."""

import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import numpy as np
import pytest
from matplotlib.figure import Figure
from PIL import Image

import dataset_descriptor as descriptor


def test_descriptor_keeps_previous_csv_when_export_fails(tmp_path, monkeypatch):
    report = tmp_path / "report.csv"
    report.write_text("previous,complete\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(descriptor.run_metadata, "annotate_hardware", lambda frame: frame)

    def interrupted_export(_frame, path, **_kwargs):
        with open(path, "w", encoding="utf-8") as stream:
            stream.write("partial,")
        raise MemoryError("simulated OOM during CSV export")

    monkeypatch.setattr(pd.DataFrame, "to_csv", interrupted_export)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.generate_csv_and_image(pd.DataFrame({"new": [1]}), str(report))

    assert report.read_text(encoding="utf-8") == "previous,complete\n1,2\n"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["report.csv"]


def test_descriptor_keeps_previous_plot_when_render_fails(tmp_path, monkeypatch):
    plot = tmp_path / "plot.png"
    plot.write_bytes(b"previous image")

    def interrupted_plot(_figure, path, **_kwargs):
        with open(path, "wb") as stream:
            stream.write(b"partial image")
        raise MemoryError("simulated OOM during plot export")

    monkeypatch.setattr(Figure, "savefig", interrupted_plot)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.save_tsne_plot(np.array([[1.0, 2.0]]), None, str(plot), "test")

    assert plot.read_bytes() == b"previous image"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["plot.png"]


def test_descriptor_propagates_allocation_failure_from_optional_plot(tmp_path, monkeypatch):
    def fail_prepare(*_args, **_kwargs):
        raise MemoryError("simulated OOM during t-SNE input")

    monkeypatch.setattr(descriptor, "prepare_numeric_dataset", fail_prepare)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.generate_tsne_plot(str(tmp_path / "input.csv"))


def test_descriptor_propagates_allocation_failure_from_table_image(tmp_path, monkeypatch):
    monkeypatch.setattr(descriptor.run_metadata, "annotate_hardware", lambda frame: frame)

    def fail_image(*_args, **_kwargs):
        raise MemoryError("simulated OOM during table image")

    monkeypatch.setattr(descriptor, "generate_table_image_from_dataframe", fail_image)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.generate_csv_and_image(pd.DataFrame({"new": [1]}), str(tmp_path / "report.csv"))


def test_descriptor_reuses_only_matching_complete_report_bundle(tmp_path, monkeypatch):
    notices = []
    monkeypatch.setattr(descriptor, "record_validated_recovery", lambda *args: notices.append(args))
    source = tmp_path / "input.csv"
    source.write_text("value\n1\n", encoding="utf-8")
    report = tmp_path / "Dataset_Description" / "_description.csv"
    plot = tmp_path / "plot.png"
    calls = []

    def make_report(_input, _extension, _low_memory, _output_name, _config, artifacts, _manifest, decision):
        assert decision is None
        calls.append(1)
        report.parent.mkdir(exist_ok=True)
        report.write_text("value\n1\n", encoding="utf-8")
        plot.write_bytes(b"complete plot")
        artifacts.append(plot)
        return True

    monkeypatch.setattr(descriptor, "_generate_dataset_report_unlocked", make_report)
    monkeypatch.setenv(descriptor.SUPERVISED_ENV, "1")
    monkeypatch.setenv(descriptor.AUTO_RESTART_ATTEMPT_ENV, "0")
    assert descriptor.generate_dataset_report(str(source))
    monkeypatch.setenv(descriptor.AUTO_RESTART_ATTEMPT_ENV, "1")
    assert descriptor.generate_dataset_report(str(source))
    assert len(calls) == 1
    assert len(notices) == 1
    assert notices[0][0] == str(report)
    plot.write_bytes(b"corrupt")
    assert descriptor.generate_dataset_report(str(source))
    assert len(calls) == 2
    source.write_text("value\n2\n", encoding="utf-8")
    assert descriptor.generate_dataset_report(str(source))
    assert len(calls) == 3
    assert len(notices) == 1


def test_descriptor_reuses_real_report_and_summary_after_retry(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("feature,Label\n1,Normal\n2,Attack\n3,Normal\n4,Attack\n", encoding="utf-8")
    config = descriptor.get_default_config()
    config["execution"]["verbose"] = False
    monkeypatch.setattr(descriptor, "generate_tsne_plot", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(
        descriptor,
        "generate_table_image_from_dataframe",
        lambda _frame, path, **_kwargs: Image.new("RGB", (2, 2)).save(path),
    )
    monkeypatch.setenv(descriptor.SUPERVISED_ENV, "1")
    monkeypatch.setenv(descriptor.AUTO_RESTART_ATTEMPT_ENV, "0")
    assert descriptor.generate_dataset_report(str(source), config=config)
    report = tmp_path / "Dataset_Description" / "_description.csv"
    summary = tmp_path / "Dataset_Description" / "preprocessing_summary.csv"
    before = (report.read_bytes(), summary.read_bytes())

    def repeated_load(*_args, **_kwargs):
        raise AssertionError("completed report was recomputed")

    monkeypatch.setattr(descriptor, "resolve_dataset_loader", repeated_load)
    monkeypatch.setenv(descriptor.AUTO_RESTART_ATTEMPT_ENV, "1")
    assert descriptor.generate_dataset_report(str(source), config=config)
    assert (report.read_bytes(), summary.read_bytes()) == before


def test_descriptor_does_not_certify_stale_optional_image(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    source.write_text("feature,Label\n1,Normal\n2,Attack\n3,Normal\n4,Attack\n", encoding="utf-8")
    report_dir = tmp_path / "Dataset_Description"
    report_dir.mkdir()
    stale = report_dir / "_description.png"
    stale.write_bytes(b"old image")
    config = descriptor.get_default_config()
    config["execution"]["verbose"] = False
    monkeypatch.setattr(descriptor, "generate_tsne_plot", lambda *_args, **_kwargs: (None, None))
    monkeypatch.setattr(descriptor, "generate_table_image_from_dataframe", lambda *_args, **_kwargs: None)
    monkeypatch.setenv(descriptor.SUPERVISED_ENV, "1")
    assert descriptor.generate_dataset_report(str(source), config=config)
    report = report_dir / "_description.csv"
    assert report.exists()
    assert stale.read_bytes() == b"old image"
    assert not descriptor.bundle_completed_matches(
        report,
        descriptor._descriptor_report_identity(config, [str(source)], report, None),
    )


def test_descriptor_propagates_allocation_failure_from_upscale(tmp_path, monkeypatch):
    image = tmp_path / "small.png"
    Image.new("RGB", (2, 2)).save(image)

    def fail_resize(*_args, **_kwargs):
        raise MemoryError("simulated OOM during upscale")

    monkeypatch.setattr(Image.Image, "resize", fail_resize)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.upscale_image_if_needed(str(image))


def test_descriptor_does_not_complete_failed_optional_analysis(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"

    def fail_prepare(*_args, **_kwargs):
        raise ValueError("invalid numeric data")

    monkeypatch.setattr(descriptor, "prepare_numeric_dataset", fail_prepare)
    with pytest.raises(ValueError, match="invalid numeric data"):
        descriptor.generate_tsne_plot(str(source), raise_on_failure=True)


def test_descriptor_preserves_old_plots_when_tsne_is_infeasible(tmp_path, monkeypatch):
    source = tmp_path / "input.csv"
    plots = tmp_path / "plots"
    plots.mkdir()
    old = [plots / f"TSNE_{dimension}D_input.png" for dimension in (2, 3)]
    for path in old:
        path.write_bytes(b"obsolete")
    monkeypatch.setattr(
        descriptor,
        "prepare_numeric_dataset",
        lambda *_args, **_kwargs: (pd.DataFrame({"feature": [1.0, 2.0]}), None),
    )
    assert descriptor.generate_tsne_plot(str(source), output_dir=str(plots), raise_on_failure=True) == (None, None)
    assert all(path.read_bytes() == b"obsolete" for path in old)


def test_descriptor_skips_plot_without_numeric_data_in_supervised_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(descriptor, "prepare_numeric_dataset", lambda *_args, **_kwargs: (None, None))
    assert descriptor.generate_tsne_plot(str(tmp_path / "input.csv"), raise_on_failure=True) == (None, None)


@pytest.mark.parametrize("symlink", [False, True])
def test_descriptor_preserves_old_plots_without_certifying_them(tmp_path, monkeypatch, symlink):
    source = tmp_path / "input.csv"
    if symlink:
        actual = tmp_path / "actual"
        actual.mkdir()
        actual_source = actual / "input.csv"
        actual_source.write_text("feature,Label\n1,Normal\n2,Attack\n3,Normal\n4,Attack\n", encoding="utf-8")
        source.symlink_to(actual_source)
    else:
        source.write_text("feature,Label\n1,Normal\n2,Attack\n3,Normal\n4,Attack\n", encoding="utf-8")
    plot_dir = tmp_path / "Data_Separability"
    plot_dir.mkdir()
    old = [plot_dir / f"TSNE_{dimension}D_input.png" for dimension in (2, 3)]
    for path in old:
        path.write_bytes(b"prior plot")
    config = descriptor.get_default_config()
    config["execution"]["verbose"] = False
    monkeypatch.setattr(
        descriptor,
        "generate_table_image_from_dataframe",
        lambda _frame, path, **_kwargs: Image.new("RGB", (2, 2)).save(path),
    )
    monkeypatch.setenv(descriptor.SUPERVISED_ENV, "1")
    assert descriptor.generate_dataset_report(str(source), config=config)
    report = tmp_path / "Dataset_Description" / "_description.csv"
    assert all(path.read_bytes() == b"prior plot" for path in old)
    assert not descriptor.bundle_completed_matches(
        report, descriptor._descriptor_report_identity(config, [str(source)], report, None)
    )


def test_descriptor_does_not_swallow_metric_allocation_failure(monkeypatch):
    def fail_metrics(*_args, **_kwargs):
        raise MemoryError("simulated OOM during metrics")

    monkeypatch.setattr(descriptor, "collect_preprocessing_metrics", fail_metrics)
    with pytest.raises(MemoryError, match="simulated OOM"):
        descriptor.append_preprocessing_metrics_safe("input.csv", {}, [], "input.csv")


@pytest.mark.skipif(os.name == "nt", reason="POSIX primary-process supervision only")
def test_descriptor_retries_confirmed_python_allocation_failure(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    source = (repository / "dataset_descriptor.py").read_text(encoding="utf-8")
    bootstrap = "        preflight_table_images()  # Verify image output before expensive computation.\n"
    entry = "        cli_args_dict = parse_cli_args()  # Parse CLI arguments and load configuration as dict\n"
    assert source.count(bootstrap) == source.count(entry) == 1
    source = source.replace(bootstrap, "        pass\n")
    source = source.replace(
        entry,
        '        with open(os.environ["DESCRIPTOR_TEST_ATTEMPTS"], "a") as output:\n'
        '            output.write(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] + "\\n")\n'
        '        if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '            raise MemoryError("synthetic descriptor allocation failure")\n'
        '        return\n',
    )
    source = source.replace(
        "setup_global_exception_hook()  # Install global exception handler to catch unhandled exceptions\n",
        "send_exception_via_telegram = lambda *args, **kwargs: None\n",
    )
    script = tmp_path / "dataset_descriptor.py"
    script.write_text(source, encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text("execution:\n  oom_recovery:\n    restart_delay_seconds: 0\n    max_restart_attempts: 1\n")
    attempts = tmp_path / "attempts.txt"
    environment = os.environ.copy()
    environment["DESCRIPTOR_TEST_ATTEMPTS"] = str(attempts)
    environment["PYTHONPATH"] = str(repository)
    result = subprocess.run(
        [sys.executable, str(script), "--config", str(config)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert attempts.read_text() == "0\n1\n"


@pytest.mark.parametrize("index", [range(3), [13, 7, 5], ["alpha", "beta", "gamma"], ["a", "a", "b"]])
def test_descriptor_table_stripes_follow_display_order(index):
    frame = pd.DataFrame({"count": [4, 2, 6]}, index=index)
    original = frame.copy()
    styled = descriptor.apply_zebra_style(frame)
    html = styled.to_html()
    css = " ".join(html.split())
    assert "tbody tr:nth-child(odd) td { background-color: #ffffff; }" in css
    assert "tbody tr:nth-child(even) td { background-color: #f2f2f2; }" in css
    assert styled.data.index.tolist() == list(map(str, index))
    pd.testing.assert_frame_equal(frame, original)


@pytest.mark.parametrize("name", ["_description", "preprocessing_summary"])
def test_descriptor_publishes_table_png_and_tracks_both_artifacts(name, tmp_path, monkeypatch):
    from utils import table_images

    monkeypatch.setattr(table_images, "ensure_table_images", lambda: "native")
    monkeypatch.setattr(descriptor, "send_exception_via_telegram", lambda *args: None)
    monkeypatch.setattr(descriptor.run_metadata, "annotate_hardware", lambda frame: frame)
    frame = pd.DataFrame({"File": ["a.csv", "b.csv"], "Rows": [4, 2]})
    csv = tmp_path / f"{name}.csv"
    png = csv.with_suffix(".png")
    artifacts: list[Path] = []
    descriptor.generate_csv_and_image(frame, str(csv), artifacts=artifacts)
    assert artifacts == [csv, png]
    pd.testing.assert_frame_equal(pd.read_csv(csv), frame)
    with Image.open(png) as image:
        assert image.format == "PNG"
        image.verify()


@pytest.mark.parametrize("size", [(16585, 432), (432, 16585), (14555, 432)])
def test_descriptor_caps_extreme_table_sizes_before_resizing(size):
    width, height = descriptor._table_image_size(*size)
    assert Image.MAX_IMAGE_PIXELS is not None
    assert width * height <= min(7680 * 4320, Image.MAX_IMAGE_PIXELS)
    assert width >= size[0] and height >= size[1]
    assert abs(width * size[1] - height * size[0]) <= max(size)


def test_descriptor_ordinary_and_large_table_dimensions():
    assert descriptor._table_image_size(640, 360) == (3840, 2160)
    assert descriptor._table_image_size(4800, 2700) == (4800, 2700)
    assert descriptor._table_image_size(40000, 1000) == (40000, 1000)


@pytest.mark.parametrize("fallback", [False, True])
def test_descriptor_respects_lower_pillow_limit_and_preserves_dpi(tmp_path, monkeypatch, fallback):
    path = tmp_path / "report.png"
    Image.new("RGB", (400, 20)).save(path, dpi=(96, 96))
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 32000)
    descriptor.upscale_image_if_needed(path, fallback=fallback)
    with Image.open(path) as image:
        assert image.size == (800, 40)
        assert image.info["dpi"] == pytest.approx((96, 96), abs=0.1)
        image.verify()
    assert Image.MAX_IMAGE_PIXELS == 32000


@pytest.mark.parametrize("dtype, expected", [("category", "outcome"), ("bool", "outcome"), ("int64", "")])
def test_descriptor_fallback_label_dtype_without_deprecation(dtype, expected):
    frame = pd.DataFrame({"feature": [3, 4], "outcome": pd.Series([0, 1], dtype=dtype)})
    assert descriptor.extract_classes_and_distribution(frame)[0] == expected


def test_wide_summary_png_reopens_under_default_pillow_safeguards(tmp_path):
    path = tmp_path / "preprocessing_summary.png"
    # Scaling this aspect ratio to 2160 high would request 179,118,000 pixels.
    Image.new("L", (16585, 432)).save(path)
    descriptor.upscale_image_if_needed(path)
    with Image.open(path) as image:
        assert image.width > 16585
        assert image.width * image.height <= 7680 * 4320
        image.verify()
