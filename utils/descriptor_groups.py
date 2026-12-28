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
from utils.descriptor_inputs import configured_paths, input_rules
from utils.descriptor_retry import _verified_sample
from utils.descriptor_statistics import MAX_CLASSES, MAX_LABEL_CHARACTERS
from utils.oom_artifact import file_sha256, output_lock


def _sources(paths, config, descriptor):
    files: set[Path] = set()
    for path in configured_paths(paths, input_rules(config)):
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
        self.streams: list[Any] = []
        self.classes: set[str] = set()
        self.features: list[str] = []
        self.reason = None
        self.excluded: dict[str, dict[str, Any]] = {}
        self.excluded_predictors: dict[str, list[str]] = {}
        budgets = []
        for path, sha in manifest.items():
            stream = descriptor._DescriptorCSV(path, config, sha)
            budgets.append(stream.budget)
            if stream.label is None:
                self.reason = f"Missing target in {path}. Configure dataset_labels"
                break
            stats = stream.statistics(True)
            if stream.schema.get("excluded_empty_predictors"):
                self.excluded_predictors[path] = stream.schema["excluded_empty_predictors"]
            if stream.schema.get("target_issue"):
                self.reason = f"{path}: {stream.schema['target_issue']}"
                break
            if not stats or stream.schema.get("ambiguous_label") or stream.schema.get("label") != stream.label:
                self.reason = f"Unverified target or missing statistics in {path}"
                break
            if stream.schema.get("too_many_classes"):
                self.reason = f"Excessive class cardinality in {path}"
                break
            labels = stream.schema.pop("classes", None)
            if stats.get("rows_after_preprocessing") == 0 and labels == []:
                # Keep the input in the fingerprint. A later change can restore
                # usable observations and must invalidate this group's cache.
                self.excluded[path] = stream.schema["cleaning"]
                print(f"[t-SNE] No cleaned rows in {path}: {self.excluded[path]}", flush=True)
                continue
            if not labels or not stream.population:
                self.reason = f"Unverified class membership in {path}"
                break
            if self.streams and stream.label.casefold() != self.streams[0].label.casefold():
                self.reason = f"Inconsistent target columns in {path}. Configure dataset_labels"
                break
            self.streams.append(stream)
            self.classes.update(map(str, labels))
            if len(self.classes) > MAX_CLASSES or sum(len(c) for c in self.classes) > MAX_LABEL_CHARACTERS:
                self.reason = "Combined class cardinality exceeds the descriptor limit"
                break
            names = stream.predictors
            self.features = names if len(self.streams) == 1 else [c for c in self.features if c in names]
            if not self.features:
                self.reason = "No common numeric predictors across all nonempty input files"
                break
        self.budget = min(budgets)
        self.population = sum(stream.population for stream in self.streams)
        if not self.reason and not self.population:
            self.reason = "No cleaned rows across all inputs"

    def prepare(self, mode):
        benign = self.config["dataset_descriptor"].get("benign_labels", {}).get(self.name)
        if mode == "binary" and re.sub("[^a-z0-9]", "", self.name.casefold()) == "ugr16":
            # The background and blacklist categories alone cannot establish ground
            # truth. A benign allowlist would classify every unknown row as attack.
            self.mapping = {}
            reason = "UGR-16 requires verified binary ground truth for every category. benign_labels alone is unsafe"
        else:
            self.mapping, reason = _mapping(sorted(self.classes), mode, benign)
        self.details = dict(
            dataset=self.name,
            mode=mode,
            inputs=self.manifest,
            excluded_empty_inputs=self.excluded,
            excluded_empty_predictors=self.excluded_predictors,
            class_mapping=self.mapping,
            observed_classes=sorted(self.classes),
            workspace_bytes=self.budget,
            targets=[s.label for s in self.streams],
            features=self.features,
        )
        if not self.reason or len(self.excluded) == len(self.manifest):
            self.details["population"] = self.population
        return self.reason or reason

    def sample(self, initial, seed, record):
        record.update(self.details)

        def batches():
            for stream in self.streams:
                for frame, labels in stream.batches():
                    mapped = labels.astype(str).map(self.mapping).rename("Label")
                    if mapped.isna().any():
                        raise ValueError("Class membership changed during dataset sampling")
                    yield frame.loc[:, self.features], mapped

        return self.descriptor._sample_with_budget(
            batches, initial, seed, record, self.config, self.budget, len(self.features), self.population
        )


def _reusable(cache, ceiling, retry, percent=95):
    result = cache.load()
    if result is None:
        return False
    info, _ = result
    try:
        record = json.loads(cache.metadata.read_bytes())
        if record.get("tsne_variability_percent") != percent:
            return False
        if info["t-SNE Status"] == "completed":
            return info["t-SNE Samples"] == record["selected"] and _verified_sample(record, ceiling, percent)
        return (
            not retry
            and record["status"] == "skipped"
            and bool(record["reason"])
            and not record.get("memory_limited")
            and record["tsne_max_samples"] == ceiling
        )
    except (IndexError, KeyError, OSError, TypeError, ValueError, RecursionError):
        return False


def run_group(name, paths, config, descriptor, *, complete=True, decision=None):
    """Produce one independently sampled pair per supported class scheme."""
    files = _sources(paths, config, descriptor) if complete else []
    roots = configured_paths(paths, input_rules(config))
    if not roots:
        return []
    first = Path(roots[0]).resolve()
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
        return []

    def verify_inputs():
        if files != _sources(paths, config, descriptor) or any(
            descriptor._input_stamp(path) != stamp for path, stamp in stamps.items()
        ):
            raise RuntimeError("Dataset changed during projection")

    options = descriptor._tsne_options(config)
    group = None
    records = []
    code_digest = descriptor._descriptor_code_digest()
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
            code_digest,
            np.__version__,
            pd.__version__,
            sklearn.__version__,
        ]
        identity = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()
        for mode in modes:
            logical = directory / f"{slug}_{mode}.csv"
            if decision is not None:
                decision(logical, mode)
            cache = FileCheckpoint(logical, directory / "group", identity, directory)
            records.append(cache.metadata)
            if _reusable(cache, options["tsne_max_samples"], retry, options["tsne_variability_percent"]):
                verify_inputs()
                if decision is not None:
                    decision(logical, mode, metadata=cache.metadata, reused=True)
                print(f"[DESCRIPTOR] Reusing verified {mode} dataset projection for {name}", flush=True)
                continue
            if group is None:
                group = _Group(name, manifest, config, descriptor)
            reason = group.prepare(mode)
            info: dict[str, Any] = {}
            with TemporaryDirectory(dir=directory) as staging:
                if reason:
                    # Record unsupported modes without launching the plot pipeline.
                    print(f"[t-SNE] SKIPPED file={logical.stem} reason={reason}", flush=True)
                    record = dict(
                        options,
                        **group.details,
                        source=str(logical),
                        implementation_sha256=code_digest,
                        status="skipped",
                        outcome=(
                            "not_applicable"
                            if not group.reason and len(group.classes) < (3 if mode == "multiclass" else 2)
                            else "unavailable"
                        ),
                        reason=reason,
                        selected=0,
                        attempts=[],
                    )
                    (Path(staging) / cache.metadata.name).write_text(
                        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                    )
                    info = {
                        "t-SNE Status": "skipped",
                        "t-SNE Samples": 0,
                        "t-SNE Reason": reason,
                        "t-SNE Metadata": cache.metadata.name,
                        "t-SNE Plot": (None, None),
                    }
                else:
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
                # Publish metadata last. Retire the prior completion marker before
                # either view changes, including during a transition to skipped.
                if cache.metadata.is_file():
                    cache.metadata.replace(cache.metadata.with_suffix(".json.previous"))
                for plot in cache.plots:
                    if info["t-SNE Status"] == "completed":
                        (Path(staging) / plot.name).replace(plot)
                    elif plot.is_file():
                        # Keep old bytes recoverable without exposing prior plots as current.
                        plot.replace(plot.with_suffix(".png.previous"))
                (Path(staging) / cache.metadata.name).replace(cache.metadata)
                if not cache.save(info, []):
                    raise RuntimeError("Dataset projection artifacts incomplete")
                if decision is not None:
                    decision(logical, mode, metadata=cache.metadata)
    return records
