"""Distribution and generation-count diagnostics from native WGAN-GP evidence."""

import numpy as np
import pandas as pd

from Dashboards.research.contracts import Analysis
from Dashboards.research.metric_validation import metric_number


def _count(value):
    number = metric_number("output_rows", value)
    return int(number) if number is not None else None


def distribution_analyses(frame, raw=None):
    """Use persisted quantiles and explicitly requested/accepted synthetic rows."""
    output = []
    if isinstance(raw, dict):
        rows = []
        for report in raw.get("classes", []):
            if not isinstance(report, dict) or not isinstance(report.get("class"), str):
                continue
            for feature in report.get("feature_quantiles", []):
                if not isinstance(feature, dict) or not isinstance(
                    feature.get("feature"), str
                ):
                    continue
                try:
                    q, r, g = (
                        np.asarray(feature[key], dtype=float)
                        for key in ("levels", "reference", "generated")
                    )
                    if (
                        q.ndim != 1
                        or q.shape != r.shape
                        or q.shape != g.shape
                        or len(q) < 2
                        or not np.isfinite([q, r, g]).all()
                        or q[0] < 0
                        or q[-1] > 1
                        or np.any(np.diff(q) <= 0)
                        or np.any(np.diff(r) < 0)
                        or np.any(np.diff(g) < 0)
                    ):
                        continue
                    delta = np.abs(r - g)
                    average = np.sum(np.diff(q) * (delta[:-1] + delta[1:]) / 2) / (
                        q[-1] - q[0]
                    )
                    if not np.isfinite(average):
                        continue
                    rows.append(
                        {
                            "class": report["class"],
                            "feature": feature["feature"],
                            "quantile_min": q[0],
                            "quantile_max": q[-1],
                            "observed_quantile_gap": average,
                            "max_quantile_gap": delta.max(),
                        }
                    )
                except (ValueError, TypeError, KeyError, OverflowError):
                    continue
        if rows:
            output.append(
                Analysis(
                    "Observed quantile-grid distribution differences",
                    pd.DataFrame(rows),
                    "feature",
                    "observed_quantile_gap",
                    "scatter",
                    "class",
                    "Trapezoidal average absolute difference on the persisted quantile interval, in original feature units. Not full Wasserstein distance; compare the same feature and quantile grid.",
                )
            )
        evidence = raw.get("generation_uniqueness", raw)
        if isinstance(evidence, dict) and evidence.get("verified") is True:
            requested = _count(evidence.get("requested_rows"))
            accepted = _count(evidence.get("accepted_unique_rows"))
            if (
                requested is not None
                and accepted is not None
                and requested > 0
                and accepted <= requested
            ):
                output.append(
                    Analysis(
                        "Verified requested versus accepted unique rows",
                        pd.DataFrame(
                            [
                                {
                                    "requested_rows": requested,
                                    "accepted_unique_rows": accepted,
                                    "fulfillment_fraction": accepted / requested,
                                }
                            ]
                        ),
                        note="Final verified generation uniqueness evidence, not downstream effective training augmentation.",
                    )
                )
    required = {"original_num_samples", "generated_num_samples", "generated_ratio"}
    if required.issubset(frame.columns):
        rows = []
        for row in frame.to_dict("records"):
            original, generated = (
                _count(row[name])
                for name in ("original_num_samples", "generated_num_samples")
            )
            ratio = metric_number("generated_ratio", row["generated_ratio"])
            if (
                original is not None
                and original > 0
                and generated is not None
                and ratio is not None
                and np.isclose(ratio, generated / original, rtol=1e-8, atol=1e-10)
            ):
                rows.append(
                    {
                        **row,
                        "observed_generated_to_original_ratio": generated / original,
                    }
                )
        if rows:
            output.append(
                Analysis(
                    "Verified generated-to-source ratios",
                    pd.DataFrame(rows),
                    "original_file" if "original_file" in frame else None,
                    "observed_generated_to_original_ratio",
                    "scatter",
                    note="Recorded output row counts, not classifier train-split composition.",
                )
            )
    return output
