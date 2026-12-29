"""Cross-check matrix recovery directly against the full training dependencies."""

import numpy as np
import pytest
from sklearn import metrics as sk

from utils.ablation.matrices import derive
from utils.ablation.readers import Artifact
from utils.stacking.evaluation_metrics import compute_fpr_fnr


@pytest.mark.parametrize(
    "data",
    [
        [[3, 0], [1, 0]],
        [[1, 2], [0, 1]],
        [[1, 2, 0], [3, 1, 0], [1, 2, 4]],
        [[4, 0, 0], [1, 3, 0], [1, 2, 0]],
    ],
)
def test_parity_with_producer(data):
    labels = [str(i) for i in range(len(data))]
    records = tuple(
        (i + 2, dict(true_label=label, **dict(zip(labels, counts, strict=True))))
        for i, (label, counts) in enumerate(zip(labels, data, strict=True))
    )
    original, predicted = zip(
        *((i, j) for i, row in enumerate(data) for j, n in enumerate(row) for _ in range(n)), strict=True
    )
    matrix = Artifact("site", "confusion_matrix_raw.csv", "matrix", "raw", records)
    metrics = derive(matrix, labels, len(original))
    assert metrics["accuracy"] == sk.accuracy_score(original, predicted)
    assert metrics["balanced_accuracy"] == pytest.approx(sk.balanced_accuracy_score(original, predicted))
    for average in ("weighted", "macro"):
        for metric, function in (
            ("precision", sk.precision_score),
            ("recall", sk.recall_score),
            ("f1_score", sk.f1_score),
        ):
            assert metrics[f"{average}_{metric}"] == pytest.approx(
                function(original, predicted, average=average, zero_division=0)
            )
    assert [s["f1_score"] for s in metrics["per_class_f1_scores"]] == pytest.approx(
        sk.f1_score(original, predicted, average=None, zero_division=0)
    )
    assert (metrics["fpr"], metrics["fnr"]) == pytest.approx(
        compute_fpr_fnr(original, predicted, confusion_matrix=sk.confusion_matrix, np=np)
    )
