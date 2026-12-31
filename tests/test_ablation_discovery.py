"""Exercise discovery without opening experiment inputs."""

from pathlib import Path

from utils.ablation.discovery import discover


def test_nested_results_and_overlapping_selections(tmp_path: Path, monkeypatch) -> None:
    """Keep partial and legacy results together while pruning generated artifacts."""
    dataset = tmp_path / "Métricas α" / "fold 91"
    paths = [
        "Stacking/Cache_Results/Cache-z_Results_Run_107.csv",
        "Feature_Analysis/Stacking/Stacking_Classifiers_Results.csv",
        "Feature_Analysis/Feature_Analysis/Data_Augmentation_Comparison_Results_Run_5.csv",
        "Old Stage/run.json",
    ]
    for name in paths + ["raw.csv", "ablation/x_Results.csv", "Stacking/Models/model.json"]:
        path = dataset / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    (dataset / "link").symlink_to(tmp_path, target_is_directory=True)
    (dataset / "redirect_Results.csv").symlink_to(dataset / "raw.csv")

    def forbidden(*args, **kwargs):
        raise AssertionError("Discovery must not open input files")

    monkeypatch.setattr(Path, "open", forbidden)
    inventory = discover([dataset, tmp_path], stage_names=["Old Stage"])
    assert inventory.datasets == {dataset: tuple(sorted(map(Path, paths)))}
    assert not inventory.errors
    assert not discover([tmp_path], recursive=False).datasets
    assert not discover([tmp_path, dataset], exclude=[dataset.parent]).datasets


def test_partial_and_missing_sources(tmp_path: Path) -> None:
    """Keep observed roots separate and distinguish absent inputs from empty ones."""
    assert not discover([tmp_path]).datasets
    for name in ("A", "B"):
        path = tmp_path / name / "Classifiers_Hyperparameters"
        path.mkdir(parents=True)
        (path / "Hyperparameter_Optimization_Results.csv").touch()
    inventory = discover([tmp_path, tmp_path / "missing"])
    assert list(inventory.datasets) == [tmp_path / "A", tmp_path / "B"]
    assert len(inventory.errors) == 1
    assert list(discover([tmp_path / "B"], recursive=False).datasets) == [tmp_path / "B"]


def test_overlapping_stage_roots_do_not_duplicate_files(tmp_path: Path) -> None:
    """Keep one source owner even when a caller also selects a result subdirectory."""
    stage = tmp_path / "site" / "Stacking"
    stage.mkdir(parents=True)
    (stage / "archive_Results.csv").touch()
    assert discover([stage, tmp_path]) == discover([tmp_path])
    output = tmp_path / "ablation"
    output.mkdir()
    (output / "Statistical_Results.csv").touch()
    assert not discover([output]).datasets


def test_stage_names_above_partitions_and_custom_paths(tmp_path: Path) -> None:
    """Separate populations even when their common ancestor resembles a stage."""
    site = tmp_path / "site"
    partitions = [site / "Stacking" / fold for fold in ("first", "second")]
    for partition in partitions:
        cache = partition / "Stacking" / "Cache_Results"
        cache.mkdir(parents=True)
        (cache / "Cache-source_Results_Run_2.csv").touch()
    custom = site / "custom" / "out"
    custom.mkdir(parents=True)
    (custom / "summary.json").touch()
    inventory = discover([tmp_path], stage_names=["custom/out"])
    assert set(inventory.datasets) == {site, *partitions}
    assert inventory.datasets[site] == (Path("custom/out/summary.json"),)
    selected = discover([site], recursive=False, stage_names=["custom/out"])
    assert set(selected.datasets) == {site}
    explicit = discover([site, partitions[0]], recursive=False, stage_names=["custom/out"])
    assert set(explicit.datasets) == {site, partitions[0]}


def test_exploratory_holdout_is_excluded_from_disk_and_archive_discovery(tmp_path: Path) -> None:
    """Keep exploratory cache and comparison results out of ordinary ablation datasets."""
    from utils.ablation.discovery import artifact_root

    for name in (
        "Stacking/GeneratorHoldout/Cache_Results/Cache-z_Results_Run_1.csv",
        "Feature_Analysis/GeneratorHoldout-Data_Augmentation_Comparison_Results_Run_1.csv",
    ):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        assert artifact_root(Path("Example") / name) is None
    assert not discover([tmp_path]).datasets
