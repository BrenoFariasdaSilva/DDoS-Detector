"""Discover dataset roots by inspecting result paths without opening input files."""

import os
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

STAGES = frozenset(
    {
        "stacking",
        "feature_analysis",
        "hyperparameter_optimization",
        "classifiers_hyperparameters",
        "data_augmentation",
        "data_separability",
        "dataset_description",
        "explainability",
    }
)
PRUNED = frozenset(
    {
        ".git",
        "venv",
        ".venv",
        "__pycache__",
        "ablation",
        "models",
        "array_cache",
        "samples",
        "plots",
        "generatorholdout",
    }
)
RESULT = re.compile(
    r"(?:.*_results(?:_run_\d+)?\.csv(?:\.bak)?|.*_feature_summary\.csv|.*_metrics_history\.json"
    r"|experiment_metrics_metadata\.json|class_label_mapping\.json|.*confusion[-_ ]matrix.*\.csv)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Inventory:
    """Map absolute roots to deterministic relative paths and retain traversal failures."""

    datasets: dict[Path, tuple[Path, ...]]
    errors: tuple[str, ...]


def artifact_root(relative: Path, stages: frozenset[str] = STAGES) -> Path | None:
    """Locate the outer result directory, including legacy nested stage layouts."""
    parts = relative.parts
    folders = [name.casefold() for name in parts[:-1]]
    # Exploratory comparison files live alongside ordinary feature analysis outputs.
    if relative.name.casefold().startswith("generatorholdout-") or any(name in PRUNED for name in folders):
        return None
    # Prefer the deepest matching suffix. A stage name may also occur above a dataset.
    patterns = sorted((Path(name).parts for name in stages if Path(name).parts), key=len, reverse=True)
    stage = None
    for end in range(len(folders), 0, -1):
        if stage is not None and end != stage:
            continue
        for pattern in patterns:
            start = end - len(pattern)
            if start >= 0 and tuple(folders[start:end]) == pattern:
                stage = start
                break
        else:
            if stage is not None:
                break
    if not RESULT.fullmatch(relative.name):
        if stage is None or relative.suffix.lower() not in {".json", ".jsonl", ".csv"}:
            return None
    if stage is not None:
        return Path(*parts[:stage])
    if folders and folders[-1] == "cache_results":
        return relative.parent.parent
    return relative.parent


def discover(
    roots: Iterable[Path],
    *,
    exclude: Iterable[Path] = (),
    recursive: bool = True,
    stage_names: Iterable[str] = (),
) -> Inventory:
    """Find distinct datasets below selected roots, pruning outputs and directory links."""
    stages = STAGES.union(name.casefold() for name in stage_names)
    first = {Path(name).parts[0] for name in stages if Path(name).parts}
    blocked = {path.resolve() for path in exclude}
    files: dict[Path, set[Path]] = defaultdict(set)
    errors: list[str] = []

    def record(error: OSError) -> None:
        errors.append(str(error))

    visited: set[Path] = set()
    for root in sorted({path.absolute() for path in roots}):
        if root.is_symlink() or not root.is_dir() or root.name.casefold() in PRUNED:
            errors.append(f"Unavailable dataset directory: {root}")
            continue
        root = root.resolve()
        if blocked.intersection((root, *root.parents)):
            continue
        for directory, children, names in os.walk(root, onerror=record):
            current = Path(directory)
            children[:] = sorted(
                name
                for name in children
                if name.casefold() not in PRUNED
                and (current / name) not in blocked
                and not (current / name).is_symlink()
                and (recursive or current != root or name.casefold() in first or name.casefold() == "cache_results")
            )
            for name in names:
                path = current / name
                parent = artifact_root(path.relative_to(root), stages)
                if parent is None or path.is_symlink() or not path.is_file():
                    continue
                dataset = root / parent
                if (not recursive and dataset != root) or path in visited:
                    continue
                visited.add(path)
                files[dataset].add(path.relative_to(dataset))
    return Inventory({key: tuple(sorted(files[key])) for key in sorted(files)}, tuple(sorted(errors)))
