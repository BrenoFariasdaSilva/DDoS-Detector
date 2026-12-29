"""Resolve ranked exports for stacking without changing HPO ownership rules."""

from contextlib import contextmanager
from contextvars import ContextVar
import os
import re
from pathlib import Path

from utils.selection_evidence import training_directory, receipt, SelectionConflict
from utils.stacking.selection_validation import Imports, inspect_import
from utils.extra_trees_artifact import _single, selected_rows
from utils.stacking.run_artifacts import read_artifact

_scope: ContextVar[tuple | None] = ContextVar("ranking_scope", default=None)


@contextmanager
def ranking_scope(mode, inputs=None, *, forecast=False):
    """Bind the actual evaluation, including each half of --both, only while reading selectors."""
    provenance = Imports(forecast)
    token = _scope.set((mode == "combined_files", inputs, provenance))
    try:
        yield provenance
    finally:
        _scope.reset(token)


def _locations(root, export, requested, inputs, settings):
    """Only producer locations and canonical ancestors up to the dataset, never recursive archives."""
    filename = export.get("results_filename", "Extra_Trees_Results.csv")
    if not filename or Path(filename).name != filename or filename == "..":
        raise ValueError("Invalid Extra Trees results filename")
    canonical = Path("Feature_Analysis/Extra_Trees")
    configured = Path(export.get("results_dir", canonical)).expanduser()
    if not configured.is_absolute() and ".." in configured.parts:
        raise ValueError("Unsafe relative Extra Trees export directory")
    locations = {root / canonical, root / configured}
    for parent in root.parents:
        if parent.name == "Datasets" or parent == parent.parent:
            break
        if "Datasets" not in root.parts and parent != root.parent:
            break
        locations.add(parent / canonical)
    for directory in sorted(locations):
        path = training_directory(directory, requested) / filename
        if not path.exists() and not receipt(path).exists() and not path.is_symlink():
            path = directory / filename
            if not path.exists() and not path.is_symlink() and (directory / "Training-v1").is_dir():
                for member in sorted(root.glob("*.csv")):
                    if member != requested and _member(member, root, inputs, settings):
                        alternative = training_directory(directory, member) / filename
                        if alternative.is_file() or receipt(alternative).exists():
                            path = alternative
                            break
        if path.resolve() != Path(os.path.abspath(path)):
            raise ValueError(f"Unsafe Extra Trees artifact path: {path}")
        try:
            path.stat()
        except FileNotFoundError:
            if receipt(path).exists():
                raise SelectionConflict("Missing Extra Trees ranking for existing evidence")
            continue
        if not path.is_file():
            raise ValueError(f"Expected a regular Extra Trees export at {path}")
        yield path


def _input_path(value):
    """Allow checkout aliases above Datasets but reject links inside the dataset boundary."""
    path = Path(value).expanduser()
    normalized = Path(os.path.abspath(path))
    anchor = next((p for p in normalized.parents if p.name == "Datasets"), normalized.parent.parent)
    resolved = path.resolve()
    if path.is_symlink() or resolved != anchor.resolve() / normalized.relative_to(anchor):
        raise ValueError(f"Unsafe Extra Trees input path: {value}")
    return resolved


def _owner(value, root):
    """Rebase repository-relative producer paths against this checkout, even from another cwd."""
    stored = Path(value).expanduser()
    if not stored.is_absolute() and stored.parts[:1] == ("Datasets",) and "Datasets" in root.parts[:-1]:
        stored = next(p for p in root.parents if p.name == "Datasets").parent / stored
    return _input_path(stored)


def _member(source, root, inputs, settings):
    """Require a real top-level original input. A combined manifest is authoritative."""
    if source.parent != root or source.suffix.lower() != ".csv" or not source.is_file():
        return False
    name = source.name.casefold()
    if name.startswith((".", "~")) or name == "metadata.csv" or "_data_augmented" in name:
        return False
    if name.endswith((".bak.csv", ".backup.csv", ".tmp.csv", ".temp.csv")):
        return False
    if inputs is not None:
        return source in inputs
    matches = settings.get("match_filenames_to_process", [])
    ignored = settings.get("ignore_files", [])
    return (matches in ([], [""], [" "]) or source.name in matches) and not any(
        item == source.name or Path(item).expanduser().resolve() == source for item in ignored
    )


def resolve_ranking(reference, config, reader):
    """Classify before validating the preferred tier. Never retry a failed exact selection."""
    settings = config.get("stacking", {})
    export = config.get("extra_trees", {}).get("export", {})
    active = _input_path(reference)
    directory = active.is_dir() or (active.name == "metadata.csv" and not active.exists())
    root = active if active.is_dir() else active.parent
    mode = config.get("execution", {}).get("execution_mode")
    combined, paths, provenance = _scope.get() or (
        directory or (mode == "combined_files" if mode else settings.get("combined_files_evaluation", False)),
        None,
        {},
    )
    requested = root if combined else active
    if root.name == "Datasets":
        raise ValueError("Extra Trees requires a dataset partition below Datasets")
    inputs = None
    if combined and paths is not None:
        inputs = set()
        for path in paths:
            member = _input_path(path)
            if member.parent != root:
                raise ValueError("Extra Trees combined inputs must share one partition")
            if member in inputs:
                raise SelectionConflict("Duplicate combined input")
            inputs.add(member)

    candidates: dict = {}
    found = False
    for path in _locations(root, export, requested, inputs, settings):
        found = True
        frame = read_artifact(reader, path, low_memory=config.get("execution", {}).get("low_memory", False), dtype=str)
        frame.columns = frame.columns.str.strip()
        # Pandas disambiguates duplicate headers before the ownership check.
        duplicate = any(re.search(r"\.\d+$", name) and name.rsplit(".", 1)[0].strip() in frame for name in frame)
        if not frame.columns.is_unique or duplicate:
            raise ValueError(f"Duplicate Extra Trees headers at {path}")
        stored = _single(frame, "dataset_path")
        dataset = _single(frame, "dataset")
        if not stored:
            # Legacy exports without path evidence are only usable at the local canonical location.
            if path.parent != root / "Feature_Analysis/Extra_Trees":
                raise ValueError(f"Unverifiable Extra Trees ownership at {path}")
            if dataset and dataset not in {requested.name, requested.stem}:
                raise ValueError(f"Extra Trees dataset {dataset} does not match {requested}")
            key = (1, "legacy")
        else:
            owner = _owner(stored, root)
            if dataset and dataset not in {owner.name, owner.stem}:
                raise ValueError(f"Inconsistent Extra Trees dataset and dataset_path at {path}")
            if "Training-v1" in path.parts and path.parent != training_directory(path.parents[2], owner):
                raise SelectionConflict("Extra Trees ranking owner differs from scoped location")
            if owner == requested:
                key = (0, owner.name)
            elif (directory or active.is_file()) and _member(owner, root, inputs, settings):
                key = (2, owner.name)
            else:
                continue
        candidates.setdefault(key, []).append((path, frame))

    if not candidates:
        if not found:
            raise FileNotFoundError(f"Extra Trees results file not found for dataset containing {reference}")
        raise ValueError(f"Extra Trees results do not belong to {requested} or a verified input in {root}")
    tier, source = min(candidates)
    matches = candidates[tier, source]
    path, frame = matches[0]
    if any(not frame.equals(other) for _, other in matches[1:]):
        raise ValueError(f"Conflicting Extra Trees rankings for {source} in {root}")
    for candidate, _ in matches:
        inspect_import(
            candidate, "extra_trees", reference, config, _scope.get(), sibling=root / source if tier == 2 else None
        )
    selected = selected_rows(frame, legacy_flags=True)
    resolution = ("exact", "legacy", "individual-to-combined" if combined else "sibling")[tier]
    provenance.update(
        partition=str(root.relative_to(next((p for p in root.parents if p.name == "Datasets"), root.parent))),
        mode="combined" if combined else "separate",
        requested=requested.name,
        source=source,
        resolution=resolution,
        selected=len(selected),
    )
    print("[INFO] Extra Trees " + " | ".join(f"{key}={value}" for key, value in provenance.items()))
    return path, frame, selected
