"""Conservative reuse of verified per-file t-SNE successes during a retry."""

import base64
import hashlib
import json
import re
import zlib
from copy import copy

import numpy as np
import pandas as pd
import sklearn

from utils.descriptor_sampling import _quotas, variance_tolerance
from utils.descriptor_statistics import resolve_label
from utils.label_detection import detect_label

# e312d3e6: SHA-256 of the concatenated binary SHA-256 digests of dataset_descriptor.py,
# utils/descriptor_{checkpoint,statistics,sampling}.py (in that order).
_LEGACY = "650c4ba13e9a5a4954ccf120c861020751ec01fe16b56557723b2ac9507fe8e9"
# 08ce031a additionally covered descriptor_{groups,neighbors,retry}.
_DETERMINISTIC = "6cf1667190e992822eeee38ea8285507f292fa06a3ebce3c1deb7f0603a414ea"
_NEW_SETTINGS = ("retry_skipped", "dataset_labels", "benign_labels", "dataset_tsne", "tsne_drop_empty_columns")


def _verified_sample(record, ceiling, percent=95):
    """Check the accepted allocation and every class's recorded standardized variance error."""
    if record.get("tsne_variability_percent", 95) != percent:
        return False
    tolerance = variance_tolerance(percent)
    selected = record["selected"]
    cap = record["tsne_max_samples"]
    if type(selected) is not int or type(cap) is not int or not 32 <= selected <= min(cap, ceiling):
        return False
    if not re.fullmatch("[0-9a-f]{64}", record["positions_sha256"]):
        return False
    attempt = record["attempts"][-1]
    classes = attempt["classes"]
    if attempt["size"] != selected or not isinstance(classes, list) or not classes:
        return False
    adaptive = record.get("algorithm") == "adaptive-v2"
    if adaptive:
        if record["best_candidate"] != attempt or selected > record["effective_limit"]:
            return False
        # Bound decompression to one int64 per claimed row, even on corrupted input.
        inflater = zlib.decompressobj()
        try:
            payload = inflater.decompress(
                base64.b64decode(record["positions_zlib_base64"], validate=True), 8 * selected + 1
            )
        except zlib.error:
            return False
        if not inflater.eof or inflater.unused_data or len(payload) != 8 * selected:
            return False
        positions = np.frombuffer(payload, dtype="<i8")
        if (
            hashlib.sha256(payload).hexdigest() != record["positions_sha256"]
            or positions[0] < 0
            or positions[-1] >= record["population"]
            or np.any(positions[1:] <= positions[:-1])
        ):
            return False
    counts = {}
    allocation = {}
    for item in classes:
        label = item["label"]
        population = item["population"]
        size = item["selected"]
        error = item["relative_error"]
        if (
            label in counts
            or not (isinstance(label, str) or (label is None and len(classes) == 1 and record["label_column"] is None))
            or type(population) is not int
            or type(size) is not int
            or not 0 < size <= population
            or item["passed"] is not True
            or type(error) not in (float, int)
            or not 0 <= error <= (tolerance if adaptive else min(tolerance, 0.01))
            or (adaptive and item["quota"] != size)
        ):
            return False
        counts[label] = population
        allocation[label] = size
    if sum(counts.values()) != record["population"] or sum(allocation.values()) != selected:
        return False
    proportional = allocation == _quotas(counts, selected)
    if adaptive:
        return record["allocation"] == attempt["allocation"] == ("proportional" if proportional else "constrained")
    return proportional


def _previous_settings(section, record, code_digest):
    """Reconstruct only the allowed config differences. Never trust a key from disk."""
    previous = dict(section, tsne_max_samples=record["tsne_max_samples"])
    implementation = record["implementation_sha256"]
    if implementation in (_LEGACY, _DETERMINISTIC):
        # Earlier scans could include a secondary target among numeric predictors.
        features = record["features"]
        if not isinstance(features, list) or not features or not all(isinstance(c, str) for c in features):
            return
        if detect_label(features) or any(resolve_label([name]) for name in features):
            return
    if implementation == _LEGACY:
        yield {k: v for k, v in previous.items() if k not in _NEW_SETTINGS}
    elif implementation == _DETERMINISTIC:
        # A successful projection necessarily had usable rows, so the new
        # zero-row fallback cannot change it. Larger budgets preserve the
        # original 4096 MiB scan boundaries. Verify the old key in full.
        previous.pop("tsne_drop_empty_columns", None)
        for retry in (True, False):
            yield dict(previous, retry_skipped=retry)
            if previous.get("descriptor_memory_mb", 0) > 4096:
                yield dict(previous, retry_skipped=retry, descriptor_memory_mb=4096)
    elif implementation == code_digest:
        yield previous
        yield dict(previous, retry_skipped=False)
        yield {k: v for k, v in previous.items() if k != "retry_skipped"}


def restore_file(checkpoint, cfg, low_memory, headers_map, code_digest, sha, augmented, *, header=None):
    """Reuse exact checkpoints normally. On explicit retry, keep compatible completed plots only."""
    result = checkpoint.load()
    section = cfg.get("dataset_descriptor", {})
    if not section.get("retry_skipped"):
        return result
    if result is not None and result[0]["t-SNE Status"] == "skipped":
        return None
    try:
        record = json.loads(checkpoint.metadata.read_bytes())
        if record["implementation_sha256"] in (_LEGACY, _DETERMINISTIC):
            if header is None and len(headers_map) == 1:
                header = next(iter(headers_map.values()))
            label = resolve_label(header or [], section.get("class_column_name", "Label"))
            if not label or label != record["label_column"]:
                return None
        versions = [np.__version__, pd.__version__, sklearn.__version__]
        if (
            record["status"] != "completed"
            or record["source_sha256"] != sha
            or [record["numpy"], record["pandas"], record["sklearn"]] != versions
            or record["seed"] != 42
            or record["perplexity"] != 30
            or record["initial_target"] != 2000
            or record["requested_label"] != section.get("class_column_name", "Label")
            or record["tsne_max_iter"] != section.get("tsne_max_iter", 1000)
            or record["tsne_jobs"] != section.get("tsne_jobs", 1)
            or ("tsne_variability_percent" in section and "tsne_variability_percent" not in record)
            or not _verified_sample(
                record, section.get("tsne_max_samples", 2000000), section.get("tsne_variability_percent", 95)
            )
        ):
            return None
        candidate = copy(checkpoint)
        for previous in _previous_settings(section, record, code_digest):
            if result is None:
                config = dict(cfg, dataset_descriptor=previous)
                context = json.dumps(
                    [config, low_memory, list(headers_map.items()), record["implementation_sha256"], *versions],
                    default=str,
                    sort_keys=True,
                )
                key = hashlib.sha256(f"{context}|{sha}|{augmented}".encode()).hexdigest()
                candidate.identity = [*checkpoint.identity[:2], key]
                result = candidate.load()
            if result is not None:
                info, _ = result
                if info["t-SNE Status"] == "completed" and info["t-SNE Samples"] == record["selected"]:
                    return result
                return None
    except (IndexError, KeyError, OSError, TypeError, ValueError, RecursionError):
        return None
    return None


# Reviewed pre-filter descriptor and implementation at b567768f. The sampling,
# feature transformation, fitting and rendering code is unchanged.
_PRE_FILTER = (
    "2031207b4d488d4e46d6db0b030228b6c0b9ab8258dadc4860057fa1a7d449fd",
    "3389cedadcdaeaa8b2930e689cb81572a2814b1b4a664eed4b03432ac2dcbf44",
)


def restore_projection(checkpoint, current):
    """Compare a fresh deterministic sample with the completed plot pair, never reuse old rows."""
    try:
        prior = checkpoint.projection()
        if prior is None or prior["algorithm"] != "adaptive-v2" or prior["outcome"] != "generated":
            return None
        if not current["source_sha256"] or not _verified_sample(
            prior, current["tsne_max_samples"], current["tsne_variability_percent"]
        ):
            return None
        version = ("descriptor_sha256", "implementation_sha256")
        if tuple(prior[k] for k in version) not in (_PRE_FILTER, tuple(current[k] for k in version)):
            return None

        def evidence(record):
            # Available workspace fluctuates. The actual chunking, search limits,
            # ordered positions, class checks, settings and library versions must match.
            omit = (*version, "workspace_bytes", "status", "outcome", "plots", "plot_sha256")
            return json.dumps({k: v for k, v in record.items() if k not in omit}, sort_keys=True, allow_nan=False)

        if evidence(prior) == evidence(current):
            return tuple(prior["plots"])
    except (IndexError, KeyError, OSError, TypeError, ValueError, OverflowError, RecursionError):
        pass
    return None
