"""Observational exports of already completed RFE CV folds."""

import math
from pathlib import Path
from uuid import uuid4

from utils.dashboard_metadata import publish_metadata

METRICS = (
    "accuracy",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1_score",
    "fpr",
    "fnr",
    "training_time_s",
    "testing_time_s",
)


def publish_fold_observations(
    result_path, features, metrics, ranks, supports, seed, step, extraction_seconds, event_id=None
):
    """Preserve existing fold outputs; no additional selector fits or predictions."""
    try:
        features = [str(name) for name in features]
        n = len(metrics)
        if (
            not 1 <= n <= 100
            or not features
            or len(set(features)) != len(features)
            or len(features) * n > 100000
            or len(ranks) != n
            or len(supports) != n
        ):
            return False
        folds = []
        for index, (values, ranking, support) in enumerate(zip(metrics, ranks, supports), 1):
            if len(values) != len(METRICS) or len(ranking) != len(features) or len(support) != len(features):
                return False
            numbers = [float(value) for value in values]
            if not all(math.isfinite(value) and value >= 0 for value in numbers) or any(
                value > 1 for value in numbers[:6]
            ):
                return False
            if any(value < 1 or int(value) != value for value in ranking) or any(
                value not in (0, 1) for value in support
            ):
                return False
            folds.append(
                {
                    "fold": index,
                    **dict(zip(METRICS, numbers)),
                    "ranking": [int(value) for value in ranking],
                    "support": [int(value) for value in support],
                }
            )
        event = event_id if event_id is not None else uuid4().hex
        if not isinstance(event, str) or len(event) != 32 or any(ch not in "0123456789abcdef" for ch in event):
            return False
        path = Path(result_path)
        return publish_metadata(
            path.with_name(f"{path.stem}.{event}.rfe_folds_meta.json"),
            {
                "schema_version": 1,
                "event_id": event,
                "random_state": int(seed),
                "step": int(step),
                "feature_names": features,
                "fold_count": n,
                "total_feature_extraction_seconds_including_scaling": float(extraction_seconds),
                "folds": folds,
            },
        )
    except Exception:
        return False
