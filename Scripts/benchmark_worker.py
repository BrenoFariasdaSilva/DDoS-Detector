"""Isolated children for the CPU benchmark. Public entry point is make benchmark-pipeline."""

import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from zipfile import ZipFile


def interrupt(config: Path) -> dict:
    """Inject a cooperative stop only after a real prediction checkpoint is durable."""
    from unittest.mock import patch
    import demo

    publish = demo.ensure

    class CheckpointReached(Exception):
        """An expected test boundary, never raised by a production job."""

    def stop(fd, name, data):
        publish(fd, name, data)
        if name == "predictions.json":
            raise CheckpointReached()

    with patch.object(demo, "ensure", stop):
        try:
            demo.run(["--config", str(config)])
        except CheckpointReached:
            return {"boundary": "predictions.json"}
    raise ValueError("Missing simulated interruption")


def export(source: Path) -> dict:
    """Exercise the dashboard publication path and verify lossless ZIP recovery."""
    import pandas as pd
    from Dashboards.research.exports import publication_bundle

    frame = pd.read_csv(source, keep_default_na=False, dtype=str)
    columns = ["dataset", "model_name", "n_samples_train", "n_samples_test", "accuracy", "weighted_f1_score"]
    selected = frame[columns]
    if len(selected) != 1:
        raise ValueError("Expected one control row")
    analysis = SimpleNamespace(title="CPU control", frame=selected, note="One held-out split")
    start = time.perf_counter()
    data = publication_bundle(analysis, {"profile": "tiny"})
    elapsed = time.perf_counter() - start
    with ZipFile(io.BytesIO(data)) as archive:
        if sorted(archive.namelist()) != ["analysis.csv", "analysis.tex", "manifest.json"]:
            raise ValueError("Unexpected publication members")
        manifest = json.loads(archive.read("manifest.json"))
        contents = {name: sha256(archive.read(name)).hexdigest() for name in ("analysis.csv", "analysis.tex")}
        rows = list(csv.DictReader(io.StringIO(archive.read("analysis.csv").decode("utf-8-sig"))))
        if rows != selected.to_dict("records") or manifest["files"] != contents or not archive.read("analysis.tex"):
            raise ValueError("Export verification failed")
        logical = sum(entry.file_size for entry in archive.infolist())
    with (source.parents[1] / "publication.zip").open("xb") as stream:
        stream.write(data)
    return dict(
        identity=contents,
        publish_s=elapsed,
        uncompressed_bytes=logical,
        archive_bytes=len(data),
        archive_fraction=len(data) / logical,
    )


def scale(rows: int, workers: int, trees: int) -> dict:
    """Keep the dataset, ordered split and forest budget stable across worker counts."""
    import numpy as np
    from sklearn.datasets import make_classification
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from threadpoolctl import threadpool_limits
    from classifiers.execution import fit_estimator, predict_estimator

    from utils.wgangp_benchmark_resources import available_cpu_budget

    if not (128 <= rows <= 50000 and 1 <= workers <= min(8, available_cpu_budget()) and 1 <= trees <= 128):
        raise ValueError("Scaling case exceeds the workload bounds")
    with threadpool_limits(limits=1):
        x, y = make_classification(n_samples=rows, n_features=12, n_informative=8, n_redundant=2, random_state=42)
        train, test = train_test_split(np.arange(rows), random_state=42, test_size=0.25, stratify=y)
        model = RandomForestClassifier(n_estimators=trees, n_jobs=workers, max_depth=8, random_state=42)
        start = time.perf_counter()
        fit_estimator(model, x[train], y[train])
        fitted = time.perf_counter()
        predicted = predict_estimator(model, x[test])
        done = time.perf_counter()
    if len(model.estimators_) != trees or predicted.shape != y[test].shape:
        raise ValueError("Incomplete scaling workload")
    identity = {
        k: sha256(v.tobytes()).hexdigest()
        for k, v in (("input", x), ("target", y), ("train", train), ("test", test), ("predictions", predicted))
    }
    return dict(
        identity=identity,
        train=len(train),
        test=len(test),
        correct=int((predicted == y[test]).sum()),
        fit_s=fitted - start,
        predict_s=done - fitted,
        training_rows_per_s=len(train) / (fitted - start),
    )


if __name__ == "__main__":
    action, *args = sys.argv[1:]
    if action == "interrupt":
        result = interrupt(Path(args[0]))
    elif action == "export":
        result = export(Path(args[0]))
    elif action == "scale":
        result = scale(int(args[0]), int(args[1]), int(args[2]))
    else:
        raise ValueError("Unknown benchmark worker")
    print(json.dumps(result, sort_keys=True, allow_nan=False))
