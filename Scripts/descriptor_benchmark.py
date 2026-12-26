"""Offline paired projection benchmark. Run each fixture in a fresh process for peak RSS."""

import argparse
import base64
import hashlib
import json
import sys
import time
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

import dataset_descriptor as descriptor

CASES = ("balanced", "rare", "limiting", "tails", "impossible")


def fixture(case):
    """Each row survives cleaning, so cleaned ordinals equal CSV data-row offsets."""
    rng = np.random.default_rng(9487)
    if case in ("limiting", "impossible"):
        period = 11 if case == "limiting" else 1000
        # For period 11 the minority needs one positive in eleven observations.
        # At period 1000 even one positive overshoots for every quota <=320.
        n = 110 if case == "limiting" else 1000
        return pd.DataFrame(
            {"flag": np.r_[np.zeros(4000), np.arange(n) % period == 0], "Label": ["common"] * 4000 + ["signal"] * n}
        )
    counts = {"balanced": [2048, 2048], "rare": [8192, 11, 2, 1], "tails": [12000, 600, 11]}[case]
    x = rng.normal(size=(sum(counts), 3))
    if case == "tails":
        x[:, 0] = np.exp(1.5 * x[:, 0])
        x[::17, 1] += 5
    data = pd.DataFrame(x, columns=["rate", "lag", "length"])
    data["Label"] = np.repeat(list("abcd"[: len(counts)]), counts)
    return data


def verify_rows(frame, record, sample, labels):
    """Reconstruct a sample independently and recompute ddof=0 class discrepancies."""
    raw = zlib.decompress(base64.b64decode(record["positions_zlib_base64"], validate=True))
    rows = np.frombuffer(raw, dtype="<i8")
    if hashlib.sha256(raw).hexdigest() != record["positions_sha256"]:
        raise ValueError("Row digest mismatch")
    if len(rows) != record["selected"] or rows[0] < 0 or rows[-1] >= len(frame) or (np.diff(rows) <= 0).any():
        raise ValueError("Invalid cleaned positions")
    values = frame.drop(columns="Label").to_numpy()
    target = frame.Label.to_numpy()
    np.testing.assert_array_equal(values[rows], sample)
    np.testing.assert_array_equal(target[rows], labels)
    scale = values.var(axis=0)
    scale[scale == 0] = 1
    checks = {entry["label"]: entry for entry in record["attempts"][-1]["classes"]}
    for key in np.unique(target):
        check = checks[key]
        population = values[target == key]
        selected = values[rows[target[rows] == key]]
        if not len(selected) or len(selected) != check["selected"] or len(population) != check["population"]:
            raise ValueError("Class count mismatch")
        reference = population.var(axis=0) / scale
        discrepancy = np.abs(selected.var(axis=0) / scale - reference).sum()
        loss = discrepancy / reference.sum() if reference.sum() else discrepancy
        np.testing.assert_allclose(loss, check["relative_error"], atol=1e-12)
        if loss > 0.05:
            raise ValueError("Accepted class exceeds 5% error")


class _MeasuredStream(descriptor._DescriptorCSV):
    passes = 0
    elapsed = 0.0
    selection = (None, None)

    def chunks(self):
        self.passes += 1
        yield from super().chunks()

    def sample(self, *args, **kwargs):
        start = time.perf_counter()
        self.selection = super().sample(*args, **kwargs)
        self.elapsed = time.perf_counter() - start
        return self.selection


def benchmark(case, directory):
    import resource

    path = directory / f"{case}.csv"
    fixture(case).to_csv(path, index=False)
    config = dict(dataset_descriptor=dict(descriptor_memory_mb=256, batch_threshold_gb=0.00025, tsne_max_samples=320))
    start = time.perf_counter()
    with patch.object(descriptor, "send_exception_via_telegram", lambda *args: None):
        stream = _MeasuredStream(path, config, descriptor.file_sha256(path))
        stream.statistics(False)
        names = descriptor.generate_tsne_plot(
            path, sample_size=128, n_iter=300, config=config, stream=stream, raise_on_failure=True
        )
    elapsed = time.perf_counter() - start
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)
    folder = directory / "Data_Separability"
    record = json.loads((folder / f"TSNE_sampling_{case}.json").read_bytes())
    completed = record["status"] == "completed"
    if completed:
        if list(names) != record["plots"] or len(set(names)) != 2:
            raise ValueError("Missing paired plots")
        for name in names:
            with Image.open(folder / name) as image:
                image.verify()
        # Historical versions have only a position digest.
        if "positions_zlib_base64" in record:
            verify_rows(pd.read_csv(path), record, *stream.selection)
    elif record["status"] != "skipped" or any(names) or list(folder.glob("*.png")):
        raise ValueError("Inconsistent skip")
    measured = [a for a in record["attempts"] if not a.get("quota_only")]
    scored = [a for a in measured if all(c["relative_error"] is not None for c in a["classes"])]
    best: dict = min(scored, key=lambda a: max(c["relative_error"] for c in a["classes"]), default={})
    if completed:
        best = record["attempts"][-1]
    elif record.get("best_candidate"):
        best = record["best_candidate"]
    checks = best.get("classes", [])
    return dict(
        case=case,
        population=record["population"],
        selected=record["selected"],
        plots=2 if completed else 0,
        coverage={c["label"]: c["selected"] for c in checks},
        agreement=min((1 - c["relative_error"] for c in checks), default=None),
        attempts=len(measured),
        passed=sum(all(c["passed"] for c in a["classes"]) for a in measured),
        sampling_seconds=stream.elapsed,
        total_seconds=elapsed,
        peak_mib=peak,
        scans=stream.passes,
        reason=record.get("reason"),
        digest=record.get("positions_sha256"),
        rows_checked=completed and "positions_zlib_base64" in record,
    )


if __name__ == "__main__":
    sys.excepthook = sys.__excepthook__
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    with TemporaryDirectory() as folder:
        print(json.dumps(benchmark(parser.parse_args().case, Path(folder)), allow_nan=False))
