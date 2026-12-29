"""Rank methods on complete within-run blocks and independent validation sources."""

from argparse import Namespace
from collections import defaultdict
from itertools import combinations
from statistics import mean

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, kendalltau, rankdata

from utils.augmentation_ablation import holm
from utils.stacking.statistics_analysis import DIRECTIONS, metric_value
from utils.stacking.statistics_identity import token

from ..matching import classifier_signature, controls, exclusion, level, _verified
from ..observations import SCORES, Result
from .compatibility import PROTOCOL, Record, endpoint, level as compatibility_level

NAMES = (
    "Classifier_Rankings",
    "Classifier_Ranking_Consistency",
    "Classifier_Rank_Correlations",
    "Classifier_Ranking_Coverage",
    "Classifier_Post_Hoc_Comparisons",
)
METHOD_FIELDS = {"model_name", "classifier_type", "model", "architecture", "base_classifiers"}


def agreement(scores: np.ndarray, sign: int) -> tuple[np.ndarray, float | None, list[Record]]:
    """Use midranks, tie-corrected concordance and pairwise rank associations."""
    ranks = rankdata(-sign * scores, method="average", axis=1)
    centered = ranks - (scores.shape[1] + 1) / 2
    denominator = float(len(ranks) * np.square(centered).sum())
    concordance = float(np.square(centered.sum(axis=0)).sum() / denominator) if denominator else None
    correlations = []
    for i, j in combinations(range(len(ranks)), 2):
        valid = bool(np.ptp(ranks[i]) and np.ptp(ranks[j]))
        correlations.append(
            dict(
                first=i,
                second=j,
                spearman=float(np.corrcoef(ranks[i], ranks[j])[0, 1]) if valid else None,
                kendall_tau_b=float(kendalltau(ranks[i], ranks[j]).statistic) if valid else None,
                status="available" if valid else "constant ranks",
            )
        )
    return ranks, concordance, correlations


def _test(scores: np.ndarray, methods: list[str], result: Record, minimum: int, eligible: bool) -> list[Record]:
    """Gate asymptotic Friedman and two-sided paired sign comparisons."""
    if not eligible:
        result["inference"] = "requires distinct declared sources and verified exact validation"
    elif len(scores) < max(11, minimum) or len(methods) < 7:
        result["inference"] = "insufficient independent blocks or methods for asymptotic Friedman"
    elif result["kendall_w"] is None:
        result["inference"] = "no rank separation"
    else:
        stat, p = friedmanchisquare(*scores.T)
        result.update(inference="tested", friedman=float(stat), friedman_p=float(p))
        tests = []
        for i, j in combinations(range(len(methods)), 2):
            delta = scores[:, i] - scores[:, j]
            n = int(np.count_nonzero(delta))
            tests.append(
                dict(
                    **{k: result[k] for k in ("design", "datasets", "metric")},
                    first=methods[i],
                    second=methods[j],
                    nonzero_sources=n,
                    sign_p=float(binomtest(int((delta > 0).sum()), n).pvalue) if n >= minimum else None,
                )
            )
        return tests
    return []


def _collect(sites: dict[str, list[Result]], options: Namespace) -> dict:
    """Separate classifier variants while preserving every non-method endpoint."""
    config = options.config["cross_dataset"]
    groups: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    for site, items in sites.items():
        for item in items:
            row = item.row
            if not row.get("task") or exclusion(row) or not level(row, "classifier"):
                continue
            ep = endpoint(row, site, config)
            grade = "A" if _verified(row) else "B"
            status, _ = compatibility_level(config["compatibility"], dict(grade=grade), row, row, ep, ep)
            if status == "excluded" or (options.strict and grade != "A"):
                continue
            terms = ep.original["mapped"] or ep.original
            context = token(
                [
                    [terms[k] for k in ("tasks", "features", "classes")],
                    [row.get(k) for k in PROTOCOL if k not in METHOD_FIELDS],
                ]
            )
            block = controls(row, frozenset({"classifier"}))
            method = (level(row, "classifier"), ep.key)
            for metric in SCORES:
                if metric.endswith("_s"):
                    continue
                score = metric_value(row, metric)
                if score is not None:
                    key = (context, status, grade, row.get("evaluation_population"), metric)
                    groups[key][site][block][method].append((score, item.identity))
    return groups


def tables(sites: dict[str, list[Result]], options: Namespace, units: Record) -> dict[str, list[Record]]:
    """Exclude incomplete blocks explicitly and give every site one ranking."""
    output: list[list[Record]] = [[] for _ in NAMES]
    rankings, consistency, correlations, coverage, tests = output
    budget = options.comparison_limit
    policy = options.config["cross_dataset"]["compatibility"]
    observations = {r.identity: r.row for items in sites.values() for r in items}
    for key, group in _collect(sites, options).items():
        _, status, grade, population, metric = key
        available = {s: set().union(*(set(r) for r in blocks.values())) for s, blocks in group.items()}
        common = sorted(set.intersection(*available.values()))
        names = [m[0] for m in common]
        base = dict(
            design=token([key, common]),
            metric=metric,
            grade=grade,
            compatibility=status,
            evaluation_population=population,
            datasets=sorted(group),
        )
        complete = {
            s: [r for r in blocks.values() if all(len(r.get(m, ())) == 1 for m in common)]
            for s, blocks in group.items()
        }
        reason = ""
        if len(group) < 2 or len(common) < 2:
            reason = "insufficient common methods or datasets"
        elif len(names) != len(set(names)):
            reason = "ambiguous classifier variants"
        elif not all(complete.values()):
            reason = "no complete matched block in at least one dataset"
        elif grade == "A" and any(
            len({classifier_signature(observations[block[method][0][1]]) for method in common}) != len(common)
            for runs in complete.values()
            for block in runs
        ):
            reason = "duplicate scientific classifier under different names"
        coverage.append(
            dict(
                base,
                status=reason or "available",
                methods=names,
                missing_datasets=sorted(sites.keys() - group.keys()),
                excluded_methods={s: sorted(m[0] for m in choices - set(common)) for s, choices in available.items()},
                blocks={s: len(v) for s, v in group.items()},
                complete_blocks={s: len(v) for s, v in complete.items()},
            )
        )
        if reason:
            continue
        budget -= len(group) ** 2 + len(common) ** 2
        if budget < 0:
            raise ValueError("Ranking budget exceeded. Narrow the selection.")
        samples = [complete[s] for s in base["datasets"]]
        scores = np.array([[mean(r[m][0][0] for r in runs) for m in common] for runs in samples])
        sign = -1 if DIRECTIONS.get(metric) == "lower" else 1
        ranks, w, pairs = agreement(scores, sign)
        sources = [units.get(s) for s in base["datasets"]]
        result = dict(base, kendall_w=w, methods=names, sources=sources, mean_ranks=ranks.mean(axis=0).tolist())
        fingerprints = [
            {str(observations[r[m][0][1]].get("dataset_sha256") or "").lower() for r in runs for m in common}
            for runs in samples
        ]
        distinct = all(len(f) == 1 and "" not in f for f in fingerprints) and len(set.union(*fingerprints)) == len(
            samples
        )
        result["distinct_fingerprints"] = distinct
        result["has_ties"] = any(len(set(line)) < len(line) for line in scores)
        eligible = (
            distinct
            and options.inference_enabled
            and status == "exact"
            and grade == "A"
            and population == "real_validation"
            and all(sources)
            and len(set(sources)) == len(group)
        )
        tests.extend(_test(scores, names, result, options.policy.minimum_sources, eligible))
        consistency.append(result)
        for i, site in enumerate(base["datasets"]):
            for j, m in enumerate(common):
                rankings.append(
                    dict(
                        base,
                        dataset=site,
                        method=m[0],
                        endpoint=m[1],
                        population_terms=(
                            endpoint(
                                observations[samples[i][0][m][0][1]], site, options.config["cross_dataset"]
                            ).original
                            if policy["mode"] == "harmonized"
                            else None
                        ),
                        estimand=policy["estimand"] if policy["mode"] == "harmonized" else None,
                        justification=policy["justification"] if policy["mode"] == "harmonized" else None,
                        rank=float(ranks[i, j]),
                        score=float(scores[i, j]),
                        observations=[r[m][0][1] for r in samples[i]],
                    )
                )
        for pair in pairs:
            for field in ("first", "second"):
                pair[field] = base["datasets"][pair[field]]
            correlations.append(dict(base, **pair))
    tested = [r for r in consistency if "friedman_p" in r]
    for row, p in zip(tested, holm([r["friedman_p"] for r in tested]), strict=True):
        row["friedman_holm"] = p
    valid = [r for r in tests if r["sign_p"] is not None]
    for row, p in zip(valid, holm([r["sign_p"] for r in valid]), strict=True):
        row["sign_holm"] = p
    if not coverage:
        coverage.append(dict(datasets=sorted(sites), status="no eligible task, endpoint and score evidence"))
    return dict(zip(NAMES, output, strict=True))


def includes(name: str, row: Record, site: str) -> bool:
    """Keep local rankings and incident correlations alongside shared summaries."""
    if name == "Classifier_Rankings":
        return row["dataset"] == site
    if name == "Classifier_Rank_Correlations":
        return site in (row["first"], row["second"])
    return site in row["datasets"]
