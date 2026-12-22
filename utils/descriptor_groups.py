"""Dataset-level projections. Only pool jointly observed numeric predictors."""

import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from utils.descriptor_checkpoint import FileCheckpoint
from utils.descriptor_retry import _verified_sample
from utils.descriptor_statistics import MAX_CLASSES, MAX_LABEL_CHARACTERS
from utils.oom_artifact import file_sha256, output_lock


def _sources(paths, config, descriptor):
    files: set[Path] = set()
    for path in paths:
        matches, _ = descriptor.collect_report_input_files(str(path), ".csv", config)
        if not matches:
            return []
        files.update(Path(p).resolve(strict=True) for p in matches)
    return sorted(files)


def _mapping(classes, mode, benign):
    """Never assume the meaning of numeric IDs or arbitrarily pick a negative class."""
    if mode == "multiclass":
        if len(classes) < 3:
            return {}, "Multiclass requires at least three observed classes"
        return {c: c for c in classes}, None
    if len(classes) < 2:
        return {}, "Binary requires at least two observed classes"
    if len(classes) == 2 and benign is None:
        return {c: c for c in classes}, None
    normal = {str(x).strip().casefold() for x in (["normal", "benign"] if benign is None else benign)}
    mapping = {c: "Benign" if c.strip().casefold() in normal else "Attack" for c in classes}
    if len(set(mapping.values())) != 2:
        return {}, "Set benign_labels for this dataset to distinguish benign and attack classes"
    return mapping, None


class _Group:
    """One schema scan shared by both modes. Every sampling pass replays the same files."""

    def __init__(self, name, manifest, config, descriptor):
        self.name = name
        self.manifest = manifest
        self.config = config
        self.descriptor = descriptor
        self.streams = []
        self.classes: set[str] = set()
        self.mode: str
        self.features: list[str] = []
        self.reason = None
        for path, sha in manifest.items():
            stream = descriptor._DescriptorCSV(path, config, sha)
            self.streams.append(stream)
            if stream.label is None:
                self.reason = f"Missing target in {path}. Configure dataset_labels"
                break
            if not stream.statistics(True) or not stream.schema.get("classes"):
                self.reason = f"Empty cleaned data or excessive class cardinality in {path}"
                break
            self.classes.update(map(str, stream.schema.pop("classes")))
            if len(self.classes) > MAX_CLASSES or sum(len(c) for c in self.classes) > MAX_LABEL_CHARACTERS:
                self.reason = "Combined class cardinality exceeds the descriptor limit"
                break
            names = stream.predictors
            self.features = names if len(self.streams) == 1 else [c for c in self.features if c in names]
            if not self.features:
                self.reason = "No common numeric predictors across all input files"
                break
        self.budget = min(stream.budget for stream in self.streams)

    def sample(self, initial, seed, record):
        benign = self.config["dataset_descriptor"].get("benign_labels", {}).get(self.name)
        mapping, reason = _mapping(sorted(self.classes), self.mode, benign)
        record.update(
            dataset=self.name,
            mode=self.mode,
            inputs=self.manifest,
            class_mapping=mapping,
            workspace_bytes=self.budget,
            targets=[s.label for s in self.streams],
        )
        if self.reason or reason:
            record["reason"] = self.reason or reason
            return None, None

        def batches():
            for stream in self.streams:
                for frame, labels in stream.batches():
                    mapped = labels.astype(str).map(mapping).rename("Label")
                    if mapped.isna().any():
                        raise ValueError("Class membership changed during dataset sampling")
                    yield frame.loc[:, self.features], mapped

        width = len(self.features)
        limit = self.descriptor._sample_limit(self.config, width, record)
        if limit <= int(record["perplexity"]) + 1:
            record["reason"] = "Insufficient workspace for dataset projection"
            return None, None
        population = sum(s.population for s in self.streams)
        try:
            self.descriptor._check_sample_budget(self.budget, min(limit, population), width)
        except MemoryError as error:
            record.update(memory_limited=True, reason=str(error))
            return None, None
        return self.descriptor.sample_stream(batches, initial, seed, record, limit)


def _reusable(cache, ceiling, retry):
    result = cache.load()
    if result is None:
        return False
    info, _ = result
    record = json.loads(cache.metadata.read_bytes())
    if info["t-SNE Status"] == "completed":
        return info["t-SNE Samples"] == record["selected"] and _verified_sample(record, ceiling)
    return not retry and not record.get("memory_limited") and record["tsne_max_samples"] == ceiling


def run_group(name, paths, config, descriptor, *, complete=True):
    """Produce one independently sampled pair per supported class scheme."""
    files = _sources(paths, config, descriptor) if complete else []
    first = Path(paths[0]).resolve()
    root = first.parent if first.is_file() or (not first.exists() and first.suffix == ".csv") else first
    slug = re.sub(r"[^a-zA-Z0-9_-]", "_", name)[:60] or "dataset"
    suffix = hashlib.sha256(name.encode()).hexdigest()[:12]
    subdir = config.get("paths", {}).get("data_separability_subdir", "Data_Separability")
    directory = (root / subdir / "groups" / f"{slug}-{suffix}").resolve()
    if root not in directory.parents:
        raise ValueError("Dataset projection output escapes its dataset root")

    modes = ("binary", "multiclass")
    if not files:
        print(f"[t-SNE] SKIPPED dataset={name} incomplete, missing or empty inputs", flush=True)
        if directory.is_dir():
            with output_lock(directory / "group"):
                for mode in modes:
                    cache = FileCheckpoint(directory / f"{slug}_{mode}.csv", directory / "group", "", directory)
                    for artifact in (*cache.plots, cache.metadata):
                        if artifact.is_file():
                            artifact.replace(artifact.with_name(artifact.name + ".previous"))
        return

    def verify_inputs():
        if files != _sources(paths, config, descriptor) or any(
            descriptor._input_stamp(path) != stamp for path, stamp in stamps.items()
        ):
            raise RuntimeError("Dataset changed during projection")

    options = descriptor._tsne_options(config)
    group = None
    section = config["dataset_descriptor"].copy()
    retry = section.pop("retry_skipped", False)
    section.pop("tsne_max_samples", None)
    with (
        output_lock(directory / "group"),
        descriptor._descriptor_stage(name, "dataset-projections", options["tsne_heartbeat_seconds"]),
    ):
        stamps = {path: descriptor._input_stamp(path) for path in files}
        manifest = {str(path): file_sha256(path) for path in files}
        settings = [
            name,
            manifest,
            section,
            descriptor._descriptor_code_digest(),
            np.__version__,
            pd.__version__,
            sklearn.__version__,
        ]
        identity = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
        for mode in modes:
            logical = directory / f"{slug}_{mode}.csv"
            cache = FileCheckpoint(logical, directory / "group", identity, directory)
            if _reusable(cache, options["tsne_max_samples"], retry):
                verify_inputs()
                print(f"[DESCRIPTOR] Reusing verified {mode} dataset projection for {name}", flush=True)
                continue
            if group is None:
                group = _Group(name, manifest, config, descriptor)
            group.mode = mode
            info: dict[str, Any] = {}
            with TemporaryDirectory(dir=directory) as staging:
                info["t-SNE Plot"] = descriptor.generate_tsne_plot(
                    logical,
                    stream=group,
                    config=config,
                    sample_size=2000,
                    output_dir=staging,
                    raise_on_failure=True,
                    report_info=info,
                )
                verify_inputs()
                for plot in cache.plots:
                    if info["t-SNE Status"] == "completed":
                        (Path(staging) / plot.name).replace(plot)
                    elif plot.is_file():
                        # Keep old bytes recoverable without exposing prior plots as current.
                        plot.replace(plot.with_suffix(".png.previous"))
                (Path(staging) / cache.metadata.name).replace(cache.metadata)
                if not cache.save(info, []):
                    raise RuntimeError("Dataset projection artifacts incomplete")
