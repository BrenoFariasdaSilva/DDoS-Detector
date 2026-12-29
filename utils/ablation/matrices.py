"""Enrich an exact observed result from its linked, ordered raw confusion counts."""

from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import mean

from utils.stacking.statistics_analysis import text

from .effects import Record
from .metric_recovery import check_contract, check_metrics, labels_for, metric_audit, verify_identity
from .observations import Audit, Origin, Result, reconcile
from .readers import Artifact

__all__ = ["derive", "enrich", "metric_audit"]


def derive(matrix: Artifact, labels: list[str], total: int) -> Record:
    """Use zero division equal to zero and require observed support for every label."""
    if (
        type(total) is not int
        or total <= 0
        or matrix.errors
        or any(not isinstance(x, str) or not x.strip() for x in labels)
    ):
        raise ValueError("Invalid sample total, labels or damaged matrix")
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
    # Stacking computes binary rates using the second encoded class as positive.
    # For multiclass data it uses support-weighted one-vs-rest rates.
    if len(labels) == 2:
        metrics.update(fpr=data[0][1] / support[0], fnr=data[1][0] / support[1])
    elif len(labels) > 2:
        metrics["fpr"] = sum(n * ((predicted[i] - data[i][i]) / (total - n)) for i, n in enumerate(support)) / total
        metrics["fnr"] = sum(n - data[i][i] for i, n in enumerate(support)) / total
    return metrics


_METADATA = "experiment_metrics_metadata.json"
_MAPPING = "class_label_mapping.json"
_COUNTS = "confusion_matrix_raw.csv"
_REQUIRED = {_METADATA, _MAPPING, _COUNTS}


def _recover(observed: Result, metadata: Record, mapping: Record, matrix: Artifact) -> Record:
    raw = metadata["artifact_identity"]["result"]
    row = observed.row
    if metadata.get("class_labels_file", _MAPPING) != _MAPPING:
        raise ValueError("Unverified mapping reference")
    experiment = metadata["experiment"]
    verify_identity(row, raw, experiment)
    if any(origin.experiment_id != raw["experiment_id"] for origin in observed.origins):
        raise ValueError("Conflicting experiment origins")
    published = metadata.get("metrics", {})
    if not isinstance(published, dict):
        raise ValueError("Invalid metric metadata")
    labels = labels_for(row, mapping)
    configuration = metadata.get("configuration", {})
    if not isinstance(configuration, dict) or not isinstance(configuration.get("evaluation", {}), dict):
        raise ValueError("Invalid metric configuration")
    evaluation = configuration.get("evaluation", {})
    averages: set[str] = set()
    for document in (row, raw, mapping, metadata, experiment, published, configuration, evaluation):
        check_contract(document, labels, averages)
    if evaluation.get("random_state") is not None:
        for field in ("seed", "random_state"):
            if text(row.get(field)) and text(row[field]) != text(evaluation["random_state"]):
                raise ValueError("Conflicting evaluation seed")
    recovered = derive(matrix, labels, row["n_samples_test"])
    for record in (raw, published, row):
        check_metrics(record, recovered)
    return recovered


def enrich(results: list[Result], artifacts: Iterable[Artifact]) -> tuple[list[Result], list[Audit]]:
    """Require a unique, coherent bundle. Keep evaluation and recovery origins separate."""
    groups: dict[tuple[str, Path], dict[str, list[Artifact]]] = defaultdict(lambda: defaultdict(list))
    for artifact in artifacts:
        path = Path(artifact.source)
        if path.name in _REQUIRED:
            groups[artifact.dataset, path.parent][path.name].append(artifact)
    index = {item.identity: item for item in results}
    audit: list[Audit] = []
    pending: dict[str, tuple[Record, str, list[Origin]]] = {}
    blocked = set()
    for (dataset, directory), group in sorted(groups.items()):
        sources = tuple(
            Origin(dataset, a.source, a.digest, a.records[0][0] if a.records else 0, a.kind, "", "", "")
            for name in sorted(group)
            for a in group[name]
        )
        identity = ""
        try:
            if group.keys() != _REQUIRED or any(len(items) != 1 for items in group.values()):
                raise ValueError("Incomplete or duplicate confusion evidence")
            meta, mapping, matrix = (group[name][0] for name in (_METADATA, _MAPPING, _COUNTS))
            if any(a.errors or not a.digest for a in (meta, mapping, matrix)):
                raise ValueError("Unverified matrix bundle")
            if any(a.kind != "metadata" or len(a.records) != 1 for a in (meta, mapping)):
                raise ValueError("Ambiguous matrix metadata")
            document = meta.records[0][1]
            snapshot = document["artifact_identity"]
            raw = snapshot["result"]
            if not isinstance(raw, dict):
                raise ValueError("Missing observed identity")
            linked, _issues = reconcile([Artifact(dataset, meta.source, "consolidated", meta.digest, ((1, raw),))])
            if len(linked) != 1:
                raise ValueError("Invalid observed identity")
            identity = linked[0].identity
            if identity not in index:
                raise ValueError("No matching observed result")
            if not directory.name or snapshot.get("directory_name") != directory.name:
                raise ValueError("Matrix directory identity mismatch")
            metrics = _recover(index[identity], document, mapping.records[0][1], matrix)
            if identity in pending:
                previous, digest, other = pending[identity]
                if previous != metrics or digest != matrix.digest:
                    sources = tuple(other) + sources
                    pending.pop(identity)
                    raise ValueError("Conflicting raw confusion evidence")
                other.extend(sources)
            else:
                pending[identity] = metrics, matrix.digest, list(sources)
        except (KeyError, TypeError, ValueError, OverflowError, RecursionError) as error:
            blocked.add(identity)
            audit.append(Audit(identity, "unverified_matrix", sources, str(error)))
    for identity, (metrics, _, origins) in pending.items():
        if identity in blocked:
            continue
        observed = index[identity]
        added = {name: value for name, value in metrics.items() if observed.row.get(name) is None}
        if added:
            evidence = [dict(source=s.source, sha256=s.digest, role=s.role) for s in origins]
            row = dict(observed.row, **added, derived_metrics=sorted(added), _metric_evidence=evidence)
            index[identity] = Result(identity, row, observed.origins)
    return list(index.values()), audit
