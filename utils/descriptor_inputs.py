"""Shared dataset membership for descriptor scans, pooled fits and boot recovery."""

import os
import re
from pathlib import Path

# Converted CSVs are legitimate inputs. Never inherit the converter's own exclusions.
_OUTPUT_DIRS = {
    ".git",
    "__pycache__",
    ".ddos-oom-work",
    ".oom_recovery",
    ".descriptor-checkpoints",
    "Cache",
    "Cache_Results",
    "Classifiers",
    "Classifiers_Hyperparameters",
    "Data_Augmentation",
    "Data_Separability",
    "Dataset_Description",
    "Feature_Analysis",
    "Hyperparameter_Optimization",
    "Logs",
    "Preprocessing_Summary",
    "Results",
    "Stacking",
    "ga_progress",
}
# Optional WGAN-GP fidelity and precision settings append these tags after the sample suffix.
_VARIANT = re.compile(r"(?:_fidelity-v1-\d+)?(?:_[0-9a-f]{16})?(?:_precision-v1-f64)?$")
_STACKING = re.compile(r"(?:^|[-_])stacking_classifiers_(?:combinedfiles_)?results(?:_run_\d+)?\.csv$")


def input_rules(config, ignore_files=None, ignore_dirs=None):
    """Capture sorted JSON-safe rules. User filters supplement mandatory output exclusions."""
    paths = config.get("paths", {})
    execution = config.get("execution", {})
    descriptor = config.get("dataset_descriptor", {})
    stacking = config.get("stacking", {})
    dirs = set((execution.get("ignore_dirs") if ignore_dirs is None else ignore_dirs) or [])
    dirs.update(descriptor.get("ignore_dirs") or [])
    dirs.update(paths.get("ignore_dirs") or [])
    outputs = set(_OUTPUT_DIRS)
    outputs.update(
        paths.get(key)
        for key in (
            "dataset_description_subdir",
            "data_separability_subdir",
            "preprocessing_summary_subdir",
            "output_dir",
            "data_augmentation_dir",
            "logs_dir",
        )
    )
    outputs.update([stacking.get("results_dir"), stacking.get("cache_results_subdir")])
    for section in ("hyperparameters_optimization", "genetic_algorithm", "extra_trees", "rfe", "pca"):
        outputs.add(config.get(section, {}).get("export", {}).get("results_dir"))

    files = {"TSNE_sampling_summary.csv", "preprocessing_summary.csv", "Hyperparameter_Optimization_Results.csv"}
    files.update((paths.get("ignore_files") if ignore_files is None else ignore_files) or [])
    files.update(descriptor.get("ignore_files") or [])
    files.update([stacking.get("results_filename"), stacking.get("combined_files_results_filename")])
    suffixes = {
        "_data_augmented",
        stacking.get("data_augmentation_suffix"),
        config.get("wgangp", {}).get("results_suffix"),
    }
    substrings = set(execution.get("ignore_files") or []) - suffixes

    def normalized(values):
        return sorted({str(Path(value)).casefold() for value in values if value and str(Path(value)) != "."})

    return {
        "dirs": normalized(dirs | outputs),
        "outputs": normalized(outputs),
        "files": normalized(files),
        "suffixes": normalized(suffixes),
        "substrings": normalized(substrings),
    }


def _matches(path, patterns):
    value = os.path.abspath(path).casefold()
    return any(value == item or value.endswith(os.sep + item) for item in patterns)


def _output_file(path, rules):
    name = path.name.casefold()
    stem = _VARIANT.sub("", path.stem.casefold().removesuffix(".rejected"))
    return (
        _matches(path, rules["files"])
        or any(token in name for token in rules["substrings"])
        or stem.endswith(tuple(rules["suffixes"]))
        or stem == "data_augmentation_results"
        or _STACKING.search(name) is not None
    )


def _generated_root(path, rules):
    file = path.suffix.lower() == ".csv" and not path.is_dir()
    folder = path.parent if file else path
    if _matches(folder, rules["dirs"]) or (file and _output_file(path, rules)):
        return True
    # A configured file can sit several levels below Stacking or Data_Augmentation.
    # Do not reject a dataset because its external storage is named e.g. Results.
    reserved = set(rules["outputs"]) - {"results", "cache", "logs"}
    return any(_matches(parent, reserved) for parent in folder.absolute().parents)


def _generated_alias(path, rules):
    return path.is_symlink() and _generated_root(Path(os.path.realpath(path)), rules)


def configured_paths(paths, rules):
    """Ignore explicitly configured outputs but retain missing inputs for completeness checks."""
    result = []
    for raw in paths:
        path = Path(str(raw).strip())
        canonical = Path(os.path.realpath(path))
        if not _generated_root(path, rules) and not _generated_root(canonical, rules):
            result.append(str(raw).strip())
    return result


def iter_csv_files(root, rules, file_format=".csv"):
    """Prune generated trees before enumerating mutable files or inspecting their contents."""
    if not configured_paths([root], rules):
        return
    if os.path.isfile(root):
        if os.fspath(root).endswith(file_format) and not _output_file(Path(root), rules):
            yield os.fspath(root)
        return
    for parent, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if not _matches(Path(parent) / d, rules["dirs"])]
        for name in files:
            if name.endswith(file_format):
                path = Path(parent) / name
                if not _output_file(path, rules) and not _generated_alias(path, rules):
                    yield os.path.join(parent, name)
