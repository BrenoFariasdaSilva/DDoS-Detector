"""Isolated HPO study with a synchronous lease for each fit or trial batch."""

import json
import os
import sys
from dataclasses import asdict
from types import SimpleNamespace
from typing import Any, cast
from pathlib import Path
from threading import Lock
from functools import partial


def main() -> None:
    """Separate protocol output from native writes before any scientific imports."""
    pipe = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)

    output_lock = Lock()

    def send(kind, *values):
        """Serialize complete protocol lines from concurrent trial reporters."""
        with output_lock:
            print(json.dumps([kind, *values], allow_nan=False), file=pipe, flush=True)

    try:
        from utils import hpo_titles

        # A coordinator launched before the update can still dispatch a queued study.
        model = os.environ.pop("DDOS_HPO_CLASSIFIER", None)
        base = os.environ.pop("DDOS_HPO_PROCESS_NAME", None)
        if model:
            with hpo_titles.process(base, "Classifier", model):
                run(send)
        else:
            run(send)
    except Exception as error:
        from utils.oom_supervisor import is_memory_exhaustion

        send("error", type(error).__name__, is_memory_exhaustion(error))
        raise SystemExit(1) from None
    finally:
        pipe.close()


def run(send) -> None:
    """Consume only the parent's private pipe and read-only task-owned mappings."""
    import joblib
    import pandas as pd
    from threadpoolctl import threadpool_info

    from utils.hpo_reporting import Execution, current_study
    from utils.hpo_search import managed_worker, run_search
    import numpy as np
    from sklearn import metrics
    from classifiers.execution import predict_estimator
    from utils import hpo_evaluation

    # Bind the same scorer without importing CLI setup, GPU discovery or plotting.
    runtime = SimpleNamespace(
        f1_score=metrics.f1_score,
        accuracy_score=metrics.accuracy_score,
        precision_score=metrics.precision_score,
        recall_score=metrics.recall_score,
        matthews_corrcoef=metrics.matthews_corrcoef,
        cohen_kappa_score=metrics.cohen_kappa_score,
        confusion_matrix=metrics.confusion_matrix,
        roc_auc_score=metrics.roc_auc_score,
        np=np,
        cast=cast,
        Any=Any,
        predict_estimator=predict_estimator,
        log_hpo_exception=lambda kind, *_: send("message", f"[HPO] Metric failure: {kind.__name__}"),
    )
    runtime.compute_confusion_rates = partial(hpo_evaluation.compute_confusion_rates, _runtime=runtime)
    compute_metrics_from_predictions = partial(hpo_evaluation.compute_metrics_from_predictions, _runtime=runtime)

    stream = sys.stdin.buffer

    descriptor = Path(json.loads(stream.readline()))
    options, study = joblib.load(descriptor)
    descriptor = descriptor.parent / "inputs"
    arrays = joblib.load(descriptor, mmap_mode="r")
    dataset = SimpleNamespace(**arrays["dataset"])
    if study.name == "LSTM":
        dataset.sequence_metadata = joblib.load(descriptor.with_suffix(".sequence"))
    dataset.X = pd.DataFrame(arrays["columns"], index=arrays["index"], copy=False)

    class RemoteExecution(Execution):
        """Send measurements to the sole progress and notification writer."""

        def begin(self, index, experiment, recovered, *, next_name=None):
            send("begin", experiment, list(recovered))

        def reconcile(self, study, done):
            send("reconcile", done)

        def fold(self, event):
            send("fold", *asdict(event).values())

        def persisted(self, index, seconds):
            send("persisted", index, seconds)

        def failure(self, index):
            send("failure", index)

        def event(self, phase, detail):
            send("event", phase, detail)

    class Worker:
        """Report the active fit count before renewing CPU and memory reservations."""

        sample = arrays["sample"]
        labels = arrays["labels"]

        previous = 0

        def acquire(self, phase, index, active=0):
            """Return a total lease including active fits, keeping the legacy idle message."""
            if active:
                send("ready", phase, index, active)
            else:
                send("ready", phase, index)
            slots = int(stream.readline())
            if slots == 0 and active:
                return 0  # Drain and persist submitted work before acknowledging shutdown.
            if slots < 1:
                raise SystemExit(1)
            pools = [(p["internal_api"], p["num_threads"]) for p in threadpool_info()]
            if any(n != 1 for _, n in pools):
                raise RuntimeError(f"Unbounded native pools: {pools}")
            if slots != self.previous or phase == "batch":
                send("effective", slots, pools)
                self.previous = 1 if phase == "batch" else slots
            return slots

        def verify(self, estimator):
            """Reject estimators that exceed or ignore their per-fit CPU share."""
            if getattr(estimator, "n_jobs", 1) != self.previous:
                raise RuntimeError("Estimator did not honor the CPU lease")

    report = RemoteExecution(0, "worker")
    report.studies = [study]
    current_study.set((report, 0))
    managed_worker.set(Worker())
    with joblib.parallel_config(backend="threading", n_jobs=1):
        row = run_search(
            dataset=dataset,
            metric_fn=compute_metrics_from_predictions,
            metric_uses_config=True,
            progress=lambda line: send("message", line),
            progress_callback=lambda event: send("progress", asdict(event)),
            **options,
        )
    send("result", row)


if __name__ == "__main__":
    main()
