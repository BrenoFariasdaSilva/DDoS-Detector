"""Source-labelled comparisons that do not infer unseen evaluation protocols."""

import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.identity import canonical_observations
from Dashboards.research.structured import payload
from utils.stacking.statistics_analysis import metric_value


def source_analyses(frames):
    """Keep independent observation snapshots separate, including repeated identities."""
    records = []
    for frame in frames:
        for row in canonical_observations(frame):
            hardware = payload(row.get("Hardware", row.get("hardware")))
            hardware = hardware if isinstance(hardware, dict) else {}
            record = {
                key: row.get(key)
                for key in (
                    "source_artifact",
                    "dataset_scope",
                    "dataset",
                    "cache_family",
                    "cache_identity",
                    "experiment_run",
                    "model_name",
                    "feature_set",
                    "cv_method",
                    "n_samples_test",
                    "n_samples_train",
                    "train_dataset",
                    "test_dataset",
                    "evaluation_protocol",
                )
            }
            record.update(
                {
                    key: hardware.get(key)
                    for key in ("cpu_model", "cores", "ram_gb", "os")
                }
            )
            record.update(
                {
                    key: metric_value(row, key)
                    for key in (
                        "weighted_f1_score",
                        "accuracy",
                        "elapsed_time_s",
                        "training_time_s",
                        "inference_time_s",
                    )
                }
            )
            records.append(record)
    data = pd.DataFrame(records)
    if data.empty:
        return []
    output = [Analysis("Source-labelled experiment comparison", data)]
    for metric in (
        "weighted_f1_score",
        "accuracy",
        "elapsed_time_s",
        "training_time_s",
        "inference_time_s",
    ):
        valid = data.dropna(subset=[metric])
        if not valid.empty:
            output.append(
                Analysis(
                    f"Dataset observations — {metric}",
                    valid,
                    "dataset_scope",
                    metric,
                    "scatter",
                    "source_artifact",
                    "Separate evaluations, not transfer or a matched causal comparison.",
                )
            )
    hardware = data.dropna(
        subset=["cpu_model", "cores", "ram_gb", "os", "elapsed_time_s"]
    )
    if not hardware.empty:
        output.append(
            Analysis(
                "Recorded hardware and runtime",
                hardware,
                "cpu_model",
                "elapsed_time_s",
                "scatter",
                "source_artifact",
                "Hardware capacity and observed elapsed time, not utilization or speedup; inspect workload, run and protocol before comparing.",
            )
        )
    transfer = data.dropna(
        subset=[
            "train_dataset",
            "test_dataset",
            "evaluation_protocol",
            "weighted_f1_score",
        ]
    )
    transfer = transfer[
        (transfer.train_dataset != transfer.test_dataset)
        & transfer.train_dataset.astype(str).str.strip().ne("")
        & transfer.test_dataset.astype(str).str.strip().ne("")
        & transfer.evaluation_protocol.astype(str).str.strip().ne("")
    ]
    if not transfer.empty:
        output.append(
            Analysis(
                "Explicit cross-dataset transfer observations",
                transfer,
                "test_dataset",
                "weighted_f1_score",
                "scatter",
                "train_dataset",
                "Requires explicitly persisted training/testing dataset identities and protocol. No transfer is inferred from ordinary benchmark results.",
            )
        )
    return output
