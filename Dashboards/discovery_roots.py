"""Combine explicitly scoped roots without walking unrelated directories."""

import os
import stat
from dataclasses import replace
from pathlib import Path

from Dashboards.artifact_schema import screened_kind
from Dashboards.catalog import Artifact, Inventory, MAX_FILES, classify


def combined_inventory(results, explainability, scanner, memory_watch=None):
    """Scan primary results plus explicitly allowed diagnostic roots."""
    results = Path(results).resolve(strict=True)
    extra = []
    for label, supplied in (
        ("Explainability", explainability),
        ("Memory_Watch", memory_watch),
    ):
        if supplied is None or not Path(supplied).expanduser().is_dir():
            continue
        path = Path(supplied).expanduser().resolve(strict=True)
        if results == path or results.is_relative_to(path):
            raise ValueError(f"{label} root must not contain the results root")
        if any(
            path.is_relative_to(previous) or previous.is_relative_to(path)
            for _, previous in extra
        ):
            raise ValueError("Supplementary roots must not overlap")
        extra.append((label, path))
    root = Path(os.path.commonpath((results, *(path for _, path in extra))))
    primary = scanner(str(results))
    artifacts = {
        item.path: item
        for item in (
            replace(item, path=(results.relative_to(root) / item.path).as_posix())
            for item in primary.artifacts
        )
    }
    examined = primary.examined
    errors = list(primary.errors)
    for label, extra_root in extra:
        for directory, dirs, files in os.walk(extra_root, followlinks=False):
            dirs[:] = sorted(
                name
                for name in dirs
                if not name.startswith(".")
                and not (Path(directory) / name).is_symlink()
            )
            for name in sorted(files):
                if examined >= MAX_FILES:
                    return root, Inventory(
                        tuple(artifacts.values()), examined, True, tuple(errors)
                    )
                examined += 1
                path = Path(directory) / name
                try:
                    info = path.lstat()
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    kind = classify(
                        label + "/" + path.relative_to(extra_root).as_posix()
                    )
                    if kind:
                        producer, dataset, artifact_kind = kind
                        relative = path.relative_to(root).as_posix()
                        artifacts[relative] = Artifact(
                            relative,
                            producer,
                            dataset,
                            screened_kind(path, producer, artifact_kind),
                            info.st_size,
                            info.st_mtime_ns,
                        )
                except OSError as error:
                    if len(errors) < 100:
                        errors.append(str(error))
    return root, Inventory(
        tuple(artifacts.values()), examined, primary.truncated, tuple(errors)
    )
