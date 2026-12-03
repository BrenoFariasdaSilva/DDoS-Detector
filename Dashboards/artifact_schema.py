"""Bounded CSV schema screening; unknown artifacts remain visible as inventory."""
import csv
import io
from pathlib import Path

STACKING_SIGNATURES = (
    {"cache_family", "cache_identity", "experiment_run"},
    {"weighted_f1_score"}, {"accuracy"}, {"f1_score"}, {"per_class_f1_scores"},
    {"true_label"}, {"label", "precision", "recall", "f1-score"},
    {"feature", "shap_importance"}, {"feature", "permutation_importance_mean"},
    {"feature", "model_importance"}, {"status", "snapshot_started_utc", "file", "sha256"},
    {"baseline_identity", "candidate_identity"}, {"baseline", "candidate", "metric"},
    {"configuration_index", "cache_family"}, {"cache_family", "experiment_run"},
    {"contrast_index", "baseline", "candidate"}, {"feature_name", "total"},
    {"", "total"}, {"source_path", "status"}, {"classifier_type", "model_name"},
)


def recognized_stacking_header(columns):
    """Recognize persisted report signatures without assuming a path proves a schema."""
    return any(signature.issubset(columns) for signature in STACKING_SIGNATURES)


def screened_kind(path, producer, kind):
    """Screen bounded header bytes; defer unsupported or oversized headers to inventory."""
    if producer != "stacking" or kind != "csv":
        return kind
    try:
        with Path(path).open("rb") as stream:
            prefix = stream.read(65537)
        # A complete first line must be present, unless this is a complete short file.
        if len(prefix) > 65536 and b"\n" not in prefix[:65536]:
            return "unrecognized_csv"
        # Decode only the first physical line: data may end with a partial UTF-8 sequence.
        header = next(csv.reader(io.StringIO(prefix.split(b"\n", 1)[0].decode("utf-8-sig")), strict=True), [])
        if not header or len(header) != len(set(header)) or not recognized_stacking_header(set(header)):
            return "unrecognized_csv"
    except (OSError, ValueError, csv.Error):
        return "unrecognized_csv"
    return kind
