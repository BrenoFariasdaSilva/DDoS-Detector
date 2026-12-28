"""Regression coverage for generated CSVs mixed into dataset trees."""

from pathlib import Path

import dataset_descriptor as descriptor
from utils.descriptor_groups import _sources


def _write(root, relative):
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("Label,x\nA,1\n")
    return target


def test_mutable_exports_do_not_enter_any_descriptor_scan(tmp_path):
    root = tmp_path / "Results" / "raw"
    source = _write(root, "Converted/UDPLag.csv")
    other = _write(root, "StackingTraffic/results_summary.csv")
    outputs = [
        _write(root, name)
        for name in (
            "Stacking/Cache_Results/Cache-Datasets_CICDDoS2019_01_12-Stacking_Classifiers_Results_Run_1.csv",
            "Stacking/deeper/model/run.csv",
            "Cache_Results/run.csv",
            "Data_Separability/a.csv",
            "Dataset_Description/_description.csv",
            "Classifiers/a.csv",
            "Feature_Analysis/PCA/a.csv",
            "Results/run.csv",
            "Data_Augmentation/Samples/a.csv",
            "UDPLag_data_augmented.csv",
            "UDPLag_data_augmented.rejected.csv",
            "UDPLag_data_augmented_fidelity-v1-256.rejected.csv",
            "UDPLag_data_augmented_fidelity-v1-16_faaabbbbccccdddd_precision-v1-f64.csv",
            "TSNE_sampling_summary.csv",
            "Stacking_Classifiers_Results_Run_2.csv",
        )
    ]
    (root / "alias.csv").symlink_to(outputs[1])
    config = {"execution": {"ignore_dirs": [], "ignore_files": ["_data_augmented"]}}
    for _ in range(2):
        files, _ = descriptor.collect_report_input_files(str(root), ".csv", config)
        assert set(map(Path, files)) == {source, other}
        assert set(map(Path, descriptor.collect_group_files([root, *outputs], config=config))) == {source, other}
        assert _sources([*outputs, root], config, descriptor) == sorted([source.resolve(), other.resolve()])
        assert _sources([root, root / "missing.csv"], config, descriptor) == []
        outputs[0].write_text("cache changed during run")
        _write(root, "Stacking/Cache_Results/new.csv")
    assert descriptor.collect_report_input_files(outputs[1], ".csv", config)[0] == []


def test_custom_filters_are_additive_and_component_scoped(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = Path("input")
    config = {
        "paths": {"data_augmentation_dir": "generated", "dataset_description_subdir": str(tmp_path / root / "table")},
        "execution": {"ignore_dirs": ["private"], "ignore_files": ["_skip_"]},
        "dataset_descriptor": {"ignore_files": ["ignore.csv"]},
        "stacking": {"results_dir": "artifacts/runs", "cache_results_subdir": "stored"},
        "wgangp": {"results_suffix": "_generated"},
    }
    for name in (
        "Stacking/run.csv",
        "artifacts/runs/a.csv",
        "stored/a.csv",
        "private/data.csv",
        "generated/samples.csv",
        "table/report.csv",
        "x_generated.csv",
        "x_skip_these.csv",
        "ignore.csv",
    ):
        _write(root, name)
    nested = _write(root, "artifacts/runs/fold/cache.csv")
    (root / "alias").symlink_to("artifacts/runs", target_is_directory=True)
    kept = {_write(root, "runs/data.csv"), _write(root, "x_generated_raw.csv"), _write(root, "artifacts/original.csv")}
    assert set(map(Path, descriptor.collect_matching_files(root, config=config))) == kept
    assert _sources([root, nested, root / "alias/fold/cache.csv"], config, descriptor) == sorted(
        path.resolve() for path in kept
    )
