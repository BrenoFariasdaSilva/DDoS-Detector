"""Characterize the separate-files grid and its publication boundary."""

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pandas as pd
import pytest

import stacking


def test_publication_failure_preserves_cache_and_allows_next_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Visit original and augmented work in order and clean up only complete files."""
    files = [str(tmp_path / "first.csv"), str(tmp_path / "second.csv")]
    config = {
        "execution": {"test_data_augmentation": True},
        "stacking": {
            "experiment_run": 1,
            "augmentation_ratios": [0.25],
            "methods": {"feature_selection": False, "hyperparameter_optimization": False, "stacking": False},
            "feature_sets_config": {"use_full": True},
        },
    }
    frame = pd.DataFrame({"feature": [1.0, 2.0], "attack_type": ["a", "b"]})
    augmented_file = tmp_path / "synthetic.csv"
    for path in [*(Path(name) for name in files), augmented_file]:
        frame.to_csv(path, index=False)
    events: list[tuple[Any, ...]] = []
    bars = iter(files)

    def create_progress(total: int, _description: str) -> dict:
        assert total == 2
        file = next(bars)
        return {"progress_bar": Mock(close=lambda: events.append(("close", file)))}

    def load_augmentation(file: str, _frame: pd.DataFrame, **_kwargs: Any) -> pd.DataFrame:
        events.append(("load", file))
        return frame

    def evaluate(file: str, *_args: Any, **kwargs: Any) -> dict:
        ratio = kwargs["augmentation_ratio"]
        events.append(("evaluate", file, ratio))
        return {"Nearest Centroid": {"ratio": ratio}}

    def publish(file: str, rows: list[dict], **_kwargs: Any) -> None:
        events.append(("publish", file, [row["ratio"] for row in rows]))

    def publish_comparison(file: str, rows: list[dict], **_kwargs: Any) -> None:
        events.append(("comparison", file, [row["hyperparameter_mode"] for row in rows]))
        if file == files[0]:
            raise OSError("comparison output unavailable")

    collaborators = {
        "determine_files_to_process": Mock(return_value=files),
        "locate_and_verify_artifacts": Mock(return_value={"augmented_file": str(augmented_file)}),
        "find_data_augmentation_file": Mock(return_value=str(augmented_file)),
        "load_and_preprocess_dataset": Mock(return_value=(frame, ["feature"])),
        "get_models": Mock(return_value={"Nearest Centroid": object()}),
        "get_cache_file_path": Mock(return_value=str(tmp_path / "fixture-cache.csv")),
        "load_cache_results": Mock(return_value={}),
        "annotate_previous_run_durations": Mock(),
        "print_dataset_evaluation_header": Mock(),
        "send_telegram_message": Mock(),
        "send_exception_via_telegram": Mock(),
        "create_grid_progress": create_progress,
        "load_and_validate_augmented_data": load_augmentation,
        "evaluate_on_dataset": evaluate,
        "generate_ratio_comparison_report": Mock(return_value=[{}]),
        "save_stacking_results": publish,
        "save_augmentation_comparison_results": publish_comparison,
        "remove_cache_file": lambda file, **_kwargs: events.append(("remove_cache", file)),
    }
    for name, value in collaborators.items():
        monkeypatch.setattr(stacking, name, value)

    stacking.orchestrate_all_combinations(str(tmp_path), config=config)

    expected = []
    for file in files:
        expected.extend(
            [
                ("evaluate", file, None),
                ("load", file),
                ("evaluate", file, 0.25),
                ("publish", file, [None, 0.25]),
                ("comparison", file, ["Default Hyperparameters"]),
            ]
        )
        if file == files[1]:
            expected.append(("remove_cache", file))
        expected.append(("close", file))
    assert events == expected
    failure_reporter = collaborators["send_exception_via_telegram"]
    assert isinstance(failure_reporter, Mock)
    failure_reporter.assert_called_once()
    assert failure_reporter.call_args.args[0] is OSError
