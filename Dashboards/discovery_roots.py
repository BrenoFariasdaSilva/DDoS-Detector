"""Combine explicitly scoped roots without walking unrelated directories."""
import os
import stat
from dataclasses import replace
from pathlib import Path
from Dashboards.catalog import Inventory, Artifact, MAX_FILES, classify
from Dashboards.artifact_schema import screened_kind


def combined_inventory(results, explainability, scanner):
    """Return common read root and source-labelled inventory."""
    results = Path(results).resolve(strict=True)
    if explainability is None or not Path(explainability).is_dir():
        return results, scanner(str(results))
    explainability = Path(explainability).resolve(strict=True)
    if explainability.is_relative_to(results):
        return results, scanner(str(results))
    if results.is_relative_to(explainability):
        raise ValueError("Explainability root must not contain the results root")
    root = Path(os.path.commonpath((results, explainability)))
    primary = scanner(str(results))
    artifacts = [replace(item, path=(results.relative_to(root) / item.path).as_posix()) for item in primary.artifacts]
    examined = primary.examined
    errors = list(primary.errors)
    for directory, dirs, files in os.walk(explainability, followlinks=False):
        dirs[:] = sorted(name for name in dirs if not name.startswith(".") and not (Path(directory) / name).is_symlink())
        for name in sorted(files):
            if examined >= MAX_FILES:
                return root, Inventory(tuple(artifacts), examined, True, tuple(errors))
            examined += 1
            path = Path(directory) / name
            try:
                info = path.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                relative = path.relative_to(explainability).as_posix()
                kind = classify("Explainability/" + relative)
                if kind:
                    producer, dataset, artifact_kind = kind
                    artifacts.append(Artifact(path.relative_to(root).as_posix(), producer, dataset, screened_kind(path, producer, artifact_kind), info.st_size, info.st_mtime_ns))
            except OSError as error:
                if len(errors) < 100:
                    errors.append(str(error))
    return root, Inventory(tuple(artifacts), examined, primary.truncated, tuple(errors))
