"""Bounded, read-only discovery of persisted experiment artifacts."""

import os
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from Dashboards.artifact_schema import screened_kind

MAX_FILES = 150_000

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}

CONVERSION_SUFFIXES = {
    ".csv",
    ".arff",
    ".parquet",
    ".txt",
    ".stats",
}

OUTPUT_ROOTS = {
    "dataset_description",
    "data_separability",
    "feature_analysis",
    "hyperparameter_optimization",
    "classifiers_hyperparameters",
    "stacking",
    "data_augmentation",
    "converted",
    "explainability",
}

PRODUCER_MARKERS = (
    ("stacking", "stacking"),
    ("automl", "stacking"),
    ("explainability", "stacking"),
    ("memory_watch", "stacking"),
    ("hyperparameter_optimization", "hpo"),
    ("classifiers_hyperparameters", "hpo"),
    ("genetic_algorithm", "ga"),
    ("extra_trees", "extra_trees"),
    ("pca", "pca"),
    ("rfe", "rfe"),
    ("dataset_description", "descriptor"),
    ("data_separability", "descriptor"),
    ("data_augmentation", "wgangp"),
    ("converted", "converter"),
)

JSON_MARKERS = (
    "features",
    "params",
    "quality",
    "provenance",
    "timing",
    "metrics_history",
    "classification_report",
    "ranking",
    "variance",
    "history",
    "recovery",
    "distribution",
    "class_label_mapping",
    "experiment_metrics_metadata",
    "summary",
    "best_config",
    "_meta",
)


@dataclass(frozen=True)
class Artifact:
    """One discovered artifact, identified relative to the data root."""

    path: str
    producer: str
    dataset: str
    kind: str
    size_bytes: int
    modified_ns: int


@dataclass(frozen=True)
class Inventory:
    """Discovered files and explicit scan limitations."""

    artifacts: tuple[Artifact, ...]
    examined: int
    truncated: bool
    errors: tuple[str, ...]


def classify(relative_path: str) -> tuple[str, str, str] | None:
    """Classify a result path without opening its contents."""
    path = PurePosixPath(relative_path)
    if path.is_absolute() or ".." in path.parts:
        return None

    if any(part.startswith(".") or part == "__MACOSX" for part in path.parts):
        return None

    parts = path.parts
    directories = tuple(part.casefold() for part in parts[:-1])
    if "ablation" in directories:
        return None
    name = path.name.casefold()
    suffix = path.suffix.casefold()

    producer = next(
        (key for marker, key in PRODUCER_MARKERS if marker in directories),
        None,
    )

    if producer in {None, "converter"} and (
        name.endswith("_description.csv")
        or name
        in {
            "preprocessing_summary.csv",
            "cross_description.csv",
            "cross_dataset_descriptor.csv",
        }
    ):
        producer = "descriptor"

    if producer in {None, "converter"} and (
        name == "data_augmentation_results.csv" or name.endswith(".validation_utility.json")
    ):
        producer = "wgangp"

    if name.endswith(".conversion_meta.json"):
        producer = "converter"
    if producer is None:
        return None

    scope_end = next(
        (index for index, part in enumerate(directories) if part in OUTPUT_ROOTS),
        len(parts) - 1,
    )
    dataset = "/".join(parts[:scope_end]) or "Root dataset"

    if "memory_watch" in directories:
        if name in {"phase_events.jsonl", "memory_samples.jsonl", "gpu_samples.jsonl"}:
            return "stacking", "Memory watcher diagnostics", "jsonl"
        return None

    if "explainability" in directories:
        index = directories.index("explainability")
        if len(parts) > index + 3:
            dataset = parts[index + 2]
        if suffix == ".csv" and not name.endswith(("_importance.csv", "_combined_importance.csv")):
            return None

    if producer == "converter":
        if suffix == ".json" and name.endswith(".conversion_meta.json"):
            return producer, dataset, "json"
        if suffix not in CONVERSION_SUFFIXES:
            return None
        return producer, dataset, "inventory"

    if suffix in IMAGE_SUFFIXES:
        return producer, dataset, "image"

    if suffix == ".json" and (
        any(marker in name for marker in JSON_MARKERS)
        or (producer == "wgangp" and name.endswith(".validation_utility.json"))
    ):
        return producer, dataset, "json"

    if producer == "ga" and suffix == ".sqlite3" and name.startswith("fitness-") and "ga_progress" in directories:
        return producer, dataset, "sqlite"

    if suffix != ".csv":
        return None

    # Never treat generated samples or checkpoints as result tables.
    if producer == "wgangp":
        if name != "data_augmentation_results.csv":
            return None

    if any(marker in directories for marker in ("samples", "checkpoints")):
        return None

    return producer, dataset, "csv"


def discover(root: Path, max_files: int = MAX_FILES) -> Inventory:
    """Scan regular files without following symbolic links."""
    if max_files < 1:
        raise ValueError("max_files must be positive")

    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Results root is not a directory")

    found: list[Artifact] = []
    errors: list[str] = []
    examined = 0

    def on_error(error: OSError) -> None:
        if len(errors) < 100:
            errors.append(str(error))

    for directory, subdirs, filenames in os.walk(root, followlinks=False, onerror=on_error):
        current = Path(directory)

        subdirs[:] = sorted(
            name
            for name in subdirs
            if not name.startswith(".")
            and name not in {"__pycache__", "venv", "ablation"}
            and not (current / name).is_symlink()
        )

        for filename in sorted(filenames):
            if examined >= max_files:
                return Inventory(tuple(found), examined, True, tuple(errors))
            examined += 1

            file = current / filename

            try:
                info = file.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue

                relative = file.relative_to(root).as_posix()
                classified = classify(relative)

                if classified is None:
                    continue

                producer, dataset, kind = classified
                kind = screened_kind(file, producer, kind)

                found.append(
                    Artifact(
                        relative,
                        producer,
                        dataset,
                        kind,
                        info.st_size,
                        info.st_mtime_ns,
                    )
                )

            except OSError as error:
                on_error(error)

    return Inventory(tuple(found), examined, False, tuple(errors))
