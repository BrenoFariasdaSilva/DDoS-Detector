"""Matched complete-block classifier tests within producer-defined cohorts."""

from typing import Any

from collections import defaultdict
from itertools import combinations

import pandas as pd
from scipy import stats as scipy_stats

from Dashboards.research.contracts import Analysis
from Dashboards.research.critical_difference import critical_difference_table
from Dashboards.research.identity import canonical_observations
from Dashboards.research.statistical import holm
from utils.stacking import statistics_analysis as stats


def friedman_analyses(frame, raw=None):
    """Use only unique classifier/run cells and identical complete run coverage."""
    cohorts = defaultdict(list)
    for row in canonical_observations(frame):
        key = stats.factor_key(row, "Classifiers")
        if key is not None:
            cohorts[key[1:]].append(row)
    output = []
    for index, rows in enumerate(cohorts.values(), 1):
        for metric in ("weighted_f1_score", "macro_f1_score", "accuracy"):
            cells: defaultdict[Any, Any] = defaultdict(dict)
            ambiguous = False
            for row in rows:
                label = stats.level(row, "Classifiers")
                run = row["experiment_run"]
                if run in cells[label]:
                    ambiguous = True
                    break
                cells[label][run] = stats.metric_value(row, metric)
            if ambiguous or not 3 <= len(cells) <= 30:
                continue
            run_sets = [{run for run, value in values.items() if value is not None} for values in cells.values()]
            if len(run_sets[0]) < 3 or any(runs != run_sets[0] for runs in run_sets):
                continue
            runs = sorted(run_sets[0])
            matrix = pd.DataFrame(
                {name: [values[run] for run in runs] for name, values in cells.items()},
                index=runs,
            )
            if (matrix.nunique(axis=1) == 1).all():
                continue
            omnibus = scipy_stats.friedmanchisquare(*(matrix[name] for name in matrix))
            ranked = (
                matrix.rank(axis=1, ascending=False).mean().rename("mean_rank").rename_axis("classifier").reset_index()
            )
            ranked["matched_runs"] = len(runs)
            ranked["friedman_p"] = float(omnibus.pvalue)
            output.append(
                Analysis(
                    f"Friedman ranks — {metric}, cohort {index}",
                    ranked,
                    "classifier",
                    "mean_rank",
                    note=(
                        "Exploratory complete-block ranks. Independent blocks and adequate sample size are required;"
                        " asymptotic p-values may be unreliable with few runs."
                    ),
                )
            )
            output.append(
                Analysis(
                    f"Nemenyi critical difference — {metric}, cohort {index}",
                    critical_difference_table(ranked, len(runs)),
                    "mean_rank",
                    "mean_rank",
                    "critical_difference",
                    note=(
                        "Asymptotic Nemenyi comparison at alpha=0.05 across complete run blocks; small samples and"
                        " dependent runs can invalidate inference. Bars indicate ranks not separated by CD, not"
                        " equivalence. Distinct from Holm-Wilcoxon."
                    ),
                )
            )
            pairs = []
            for left, right in combinations(matrix, 2):
                delta = matrix[right] - matrix[left]
                pairs.append(
                    {
                        "baseline": left,
                        "candidate": right,
                        "matched_runs": len(runs),
                        "mean_delta": delta.mean(),
                        "p": float(scipy_stats.wilcoxon(delta).pvalue) if (delta != 0).any() else None,
                    }
                )
            for pair, adjusted in zip(pairs, holm([pair["p"] for pair in pairs])):
                pair["p_holm"] = adjusted
            output.append(
                Analysis(
                    f"Friedman post-hoc — {metric}, cohort {index}",
                    pd.DataFrame(pairs),
                    note=(
                        "Pairwise Wilcoxon; Holm adjustment within this cohort and metric, not across all explored"
                        " hypotheses."
                    ),
                )
            )
    return output
