"""UCI Wine adapter for the opt-in CPU demonstration. See examples/wine/README.md."""

import io
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from threadpoolctl import threadpool_limits

from classifiers.execution import fit_estimator, predict_estimator
from utils.demo_control import Control, SEED
from utils.wine_source import DIGEST, verified_bytes

SOURCE = Path(__file__).resolve().parents[1] / "examples/wine/wine.data"


def read_wine(source: Path) -> tuple[np.ndarray, np.ndarray]:
    """Check one exact, headerless UCI snapshot and separate the first column."""
    data = verified_bytes(source)
    rows = np.loadtxt(io.BytesIO(data), delimiter=",")
    if rows.shape != (178, 14) or not np.isfinite(rows).all():
        raise ValueError("Invalid Wine measurements")
    cultivar, measurements = rows[:, 0], rows[:, 1:]
    labels, counts = np.unique(cultivar, return_counts=True)
    if not np.array_equal(labels, [1, 2, 3]) or not np.array_equal(counts, [59, 71, 48]):
        raise ValueError("Invalid Wine cultivar codes or frequencies")
    return measurements.copy(), cultivar.astype(int) - 1


class WineControl(Control):
    """Use the shared classifier execution interface with fixed Gaussian naive Bayes."""

    features = (
        "alcohol",
        "malic_acid",
        "ash",
        "alcalinity_of_ash",
        "magnesium",
        "total_phenols",
        "flavanoids",
        "nonflavanoid_phenols",
        "proanthocyanins",
        "color_intensity",
        "hue",
        "od280_od315_of_diluted_wines",
        "proline",
    )
    classes = ("cultivar_1", "cultivar_2", "cultivar_3")
    source = "UCI Wine"
    model = "GaussianNB"
    parameters = {"priors": None, "var_smoothing": 1e-9}

    @classmethod
    def load(cls) -> "WineControl":
        """Use original positions, including the final Proline predictor."""
        x, y = read_wine(SOURCE)
        train, test = train_test_split(np.arange(len(y)), test_size=0.25, random_state=SEED, stratify=y)
        return cls("wine", x, y, train, test)

    def fixture(self) -> bytes:
        """Bind the source snapshot, class encoding and exact estimator to replay."""
        data = json.loads(super().fixture())
        data.update(doi="10.24432/C5PC7J", source_sha256=DIGEST, model=self.model, target="cultivar")
        return json.dumps(data, sort_keys=True).encode()

    def fit_predict(self) -> bytes:
        """Fit once on training measurements with no learned preprocessing."""
        with threadpool_limits(limits=1):
            model = GaussianNB(**self.parameters)
            fit_estimator(model, self.predictors[self.train], self.labels[self.train])
            predictions = predict_estimator(model, self.predictors[self.test])
        return json.dumps(predictions.tolist()).encode()
