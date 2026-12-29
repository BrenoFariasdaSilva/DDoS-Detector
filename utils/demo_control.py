"""Small synthetic classification control using the shared Stacking score and CSV contracts."""

import csv
from dataclasses import dataclass
from functools import partial
import io
import json

import numpy as np
from sklearn import metrics
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from utils.ablation.matrices import derive
from utils.ablation.metric_recovery import check_metrics
from utils.ablation.readers import Artifact
from utils.stacking.cache_schema import CACHE_COLUMNS, CACHE_SCHEMA_VERSION, read_csv_rows
from utils.stacking.evaluation_metrics import compute_classification_metrics, compute_fpr_fnr

# Reference holdouts measured independently on scikit-learn 1.7.0.
PROFILES = {
    "tiny": (64, "1101100101100000", ((6, 1), (3, 6))),
    "small": (128, "11111100111110010110111110001010", ((10, 6), (1, 15))),
}
CLASSES = ("normal", "attack")
FEATURES = ("packets", "duration")
SEED = 42
PARAMETERS = dict(max_depth=2, random_state=SEED)
SCORES = (
    "accuracy",
    "weighted_precision",
    "weighted_recall",
    "weighted_f1_score",
    "fpr",
    "fnr",
    "macro_f1_score",
    "per_class_f1_scores",
)


@dataclass(frozen=True)
class Control:
    """Fixed synthetic row positions and disjoint, stratified memberships."""

    name: str
    predictors: np.ndarray
    labels: np.ndarray
    train: np.ndarray
    test: np.ndarray

    @classmethod
    def create(cls, profile: str) -> "Control":
        """Generate distinct predictor pairs with a noisy binary threshold."""
        rows = np.arange(PROFILES[profile][0])
        x = np.column_stack((rows * 13 % 67, rows * 31 % 79))
        y = ((x.sum(axis=1) > 72) ^ (rows % 13 == 0)).astype(int)
        train, test = train_test_split(rows, test_size=0.25, random_state=SEED, stratify=y)
        if len(test) * 4 != len(rows) or not np.array_equal(np.sort(np.concatenate([train, test])), rows):
            raise ValueError("Unexpected demo split")
        return cls(profile, x, y, train, test)

    def fixture(self) -> bytes:
        """Export predictors, target and ordered membership for exact replay."""
        data = dict(
            features=FEATURES,
            classes=CLASSES,
            rows=np.column_stack((self.predictors, self.labels)).tolist(),
            train=self.train.tolist(),
            test=self.test.tolist(),
            seed=SEED,
            parameters=PARAMETERS,
        )
        return json.dumps(data, sort_keys=True).encode()

    def fit_predict(self) -> bytes:
        """Train exactly one CPU tree and predict the untouched holdout once."""
        with threadpool_limits(limits=1):
            tree = DecisionTreeClassifier(max_depth=PARAMETERS["max_depth"], random_state=PARAMETERS["random_state"])
            tree.fit(self.predictors[self.train], self.labels[self.train])
            predicted = tree.predict(self.predictors[self.test])
        return json.dumps(predicted.tolist()).encode()

    def measure(self, predictions: bytes) -> dict:
        """Require exact discrete predictions before computing canonical metrics."""
        _, expected, reference = PROFILES[self.name]
        if predictions != json.dumps(list(map(int, expected))).encode():
            raise ValueError("Unexpected demo predictions")
        values = compute_classification_metrics(
            self.labels[self.test],
            np.asarray(json.loads(predictions)),
            CLASSES,
            accuracy_score=metrics.accuracy_score,
            compute_fpr_fnr=partial(compute_fpr_fnr, confusion_matrix=metrics.confusion_matrix, np=np),
            f1_score=metrics.f1_score,
            json=json,
            normalize_metadata_for_json=str,
            np=np,
            precision_score=metrics.precision_score,
            recall_score=metrics.recall_score,
        )
        scores = dict(zip(SCORES, values, strict=True))
        counts = metrics.confusion_matrix(self.labels[self.test], json.loads(predictions), labels=[0, 1])
        if not np.array_equal(counts, reference):
            raise ValueError("Unexpected demo confusion counts")
        records = [
            (i, dict(true_label=label, normal=row[0], attack=row[1]))
            for i, (label, row) in enumerate(zip(CLASSES, reference, strict=True), start=1)
        ]
        matrix = Artifact(self.name, "synthetic control", "matrix", records=records)
        expected_scores = derive(matrix, list(CLASSES), len(self.test))
        if any(scores[name] is None or scores[name] == "" for name in SCORES):
            raise ValueError("Incomplete demo metrics")
        check_metrics(scores, expected_scores)
        return scores

    def exports(self, scores: dict) -> dict[str, bytes]:
        """Build the single expected cache record and human-readable score report."""
        row = dict(
            experiment_id=1,
            experiment_run=1,
            experiment_mode="original_only",
            execution_mode="combined_files",
            data_source="synthetic",
            dataset=f"demo-v1-{self.name}",
            attack_types_combined=json.dumps(CLASSES),
            augmentation_ratio=0,
            feature_selection_enabled=False,
            hyperparameters_enabled=False,
            data_augmentation_enabled=False,
            hyperparameter_mode="Default Hyperparameters",
            feature_set="Full Features",
            classifier_type="Individual",
            model_name="DecisionTreeClassifier",
            model="DecisionTreeClassifier",
            n_features=len(FEATURES),
            n_samples_train=len(self.train),
            n_samples_test=len(self.test),
            cv_method="stratified holdout",
            hyperparameters=json.dumps(PARAMETERS),
            features_list=json.dumps(FEATURES),
            Hardware="CPU",
            cache_schema_version=CACHE_SCHEMA_VERSION,
            **scores,
        )
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=CACHE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerow(row)
        data = buffer.getvalue().encode()
        return {
            "cache.csv": data,
            "cache.bak.csv": data,
            "report.json": json.dumps(row, sort_keys=True, indent=2, allow_nan=False).encode(),
        }


def verify_cache(data: bytes, name: str) -> None:
    """Use the production reader to require one complete record."""
    rows = list(read_csv_rows(io.StringIO(data.decode()), name))
    if len(rows) != 1:
        raise ValueError("Expected a single demo result")
