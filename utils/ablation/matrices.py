"""Enrich an exact observed result from its linked, ordered raw confusion counts."""

import json
from collections import defaultdict
from collections.abc import Iterable
from math import isclose
from pathlib import Path
from statistics import mean

from .effects import Record, class_scores
from .observations import Audit, Origin, Result, reconcile
from .readers import Artifact


def derive(matrix: Artifact, labels: list[str], total: int) -> Record:
    """Use zero division equal to zero and require observed support for every label."""
    if matrix.kind != "matrix" or len(matrix.records) != len(labels) or len(set(labels)) != len(labels) or not labels:
        raise ValueError("Expected a square raw matrix with unique labels")
    data = []
    for label, (_, row) in zip(labels, matrix.records, strict=True):
        if list(row) != ["true_label", *labels] or row["true_label"] != label:
            raise ValueError("Matrix order differs from label metadata")
        counts = [str(row[key]) for key in labels]
        if any(not count.isascii() or not count.isdecimal() for count in counts):
            raise ValueError("Counts must be nonnegative integers")
        data.append(list(map(int, counts)))
    support = list(map(sum, data))
    if not all(support) or sum(support) != total:
        raise ValueError("Unverified support or sample total")
    predicted = list(map(sum, zip(*data, strict=True)))
    scores: list[Record] = []
    for i, label in enumerate(labels):
        tp = data[i][i]
        scores.append(
            dict(
                class_label=label,
                precision=tp / predicted[i] if predicted[i] else 0.0,
                recall=tp / support[i],
                f1_score=2 * tp / (support[i] + predicted[i]),
            )
        )
    metrics: Record = dict(accuracy=sum(row[i] for i, row in enumerate(data)) / total, per_class_f1_scores=scores)
    for key in ("precision", "recall", "f1_score"):
        metrics["macro_" + key] = mean(score[key] for score in scores)
        metrics["weighted_" + key] = sum(s[key] * n for s, n in zip(scores, support, strict=True)) / total
    metrics["balanced_accuracy"] = metrics["macro_recall"]
    return metrics


def _check_labels(row: Record, mapping: Record, labels: list[str]) -> None:
    """Reject contradictory membership, order or encoded identities before enrichment."""
    for key in ("attack_types_combined", "classes", "class_label_mapping", "label_mapping"):
        value = row.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, str):
            value = json.loads(value)
        if isinstance(value, dict):
            value = [value[str(i)] for i in range(len(value))]
        if not isinstance(value, list) or sorted(map(str, value)) != sorted(labels):
            raise ValueError(f"Conflicting class evidence in {key}")
        if key != "attack_types_combined" and list(map(str, value)) != labels:
            raise ValueError(f"Conflicting class order in {key}")
    if "classification_report_order" in mapping and list(map(str, mapping["classification_report_order"])) != labels:
        raise ValueError("Conflicting classification report order")
    if "encoded_to_class" in mapping:
        entries = mapping["encoded_to_class"]
        if not isinstance(entries, list) or len(entries) != len(labels):
            raise ValueError("Incomplete encoded mapping")
        for index, entry in enumerate(entries):
            if (
                type(entry["encoded_label"]) is not int
                or entry["encoded_label"] != index
                or str(entry["class_label"]) != labels[index]
            ):
                raise ValueError("Conflicting encoded mapping")


def enrich(results: list[Result], artifacts: Iterable[Artifact]) -> tuple[list[Result], list[Audit]]:
    """Only enrich groups with colocated identity, mapping and raw counts. Preserve originals."""
    groups: dict[tuple[str, Path], dict[str, Artifact]] = defaultdict(dict)
    required = {"experiment_metrics_metadata.json", "class_label_mapping.json", "confusion_matrix_raw.csv"}
    for artifact in artifacts:
        path = Path(artifact.source)
        if path.name in required and not artifact.errors and artifact.records:
            groups[artifact.dataset, path.parent][path.name] = artifact
    index = {result.identity: result for result in results}
    audit = []
    for (dataset, _), group in sorted(groups.items()):
        if group.keys() != required:
            continue
        metadata = group["experiment_metrics_metadata.json"]
        mapping = group["class_label_mapping.json"]
        matrix = group["confusion_matrix_raw.csv"]
        sources = tuple(
            Origin(dataset, a.source, a.digest, number, a.kind, "", "", "")
            for a in (metadata, mapping, matrix)
            for number, _ in a.records
        )
        identity = ""
        try:
            if len(metadata.records) != 1 or len(mapping.records) != 1:
                raise ValueError("Ambiguous matrix metadata")
            raw = metadata.records[0][1]["artifact_identity"]["result"]
            if not isinstance(raw, dict):
                raise ValueError("Missing observed identity")
            linked, _issues = reconcile(
                [Artifact(dataset, metadata.source, "consolidated", metadata.digest, ((1, raw),))]
            )
            if len(linked) != 1:
                raise ValueError("Invalid observed identity")
            identity = linked[0].identity
            observed = index[identity]
            if not raw.get("experiment_id") or raw["experiment_id"] != observed.row.get("experiment_id"):
                raise ValueError("Experiment identity mismatch")
            labels = mapping.records[0][1]["confusion_matrix_order"]
            if not isinstance(labels, list):
                raise ValueError("Missing ordered labels")
            _check_labels(observed.row, mapping.records[0][1], list(map(str, labels)))
            metrics = derive(matrix, list(map(str, labels)), observed.row["n_samples_test"])
            row = dict(observed.row)
            added = []
            for key, value in metrics.items():
                if row.get(key) is None:
                    row[key] = value
                    added.append(key)
                elif key == "per_class_f1_scores":
                    old, new = class_scores(row), class_scores(metrics)
                    if old.keys() != new.keys() or any(not isclose(old[k], new[k], abs_tol=1e-10) for k in old):
                        raise ValueError("Conflicting class measurements")
                elif not isclose(row[key], value, abs_tol=1e-10):
                    raise ValueError(f"Conflicting {key}")
            row["derived_metrics"] = added
            index[identity] = Result(identity, row, observed.origins + sources)
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
            audit.append(Audit(identity, "unverified_matrix", sources, str(error)))
    return list(index.values()), audit
