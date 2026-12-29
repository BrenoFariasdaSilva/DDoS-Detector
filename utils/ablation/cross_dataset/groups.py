"""Build auditable compatibility groups and coverage diagnostics from observed pairs."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from statistics import mean

from utils.stacking.statistics_identity import token

from ..observations import Result
from .compatibility import DEFAULTS, Endpoint, Record, endpoint, level

COVERAGE = "CD18_Compatibility"


def compare(
    edges: Iterable[Record],
    observations: Mapping[str, Result],
    sites: list[str],
    config: Record | None = None,
) -> tuple[list[Record], dict[str, list[Record]]]:
    """Keep matched effects by site and metric, including unsupported designs in the audit."""
    options = config or {"compatibility": DEFAULTS}
    policy = options["compatibility"]
    cache: dict[str, Endpoint] = {}
    groups: dict[tuple, dict[str, list[Record]]] = defaultdict(lambda: defaultdict(list))
    metadata = {}
    diagnostics: dict[str, list[Record]] = {site: [] for site in sites}
    for edge in edges:
        site = edge["dataset"]
        ref, alt = edge["reference"], edge["candidate"]
        left, right = observations[ref].row, observations[alt].row
        for identity, row in ((ref, left), (alt, right)):
            if identity not in cache:
                cache[identity] = endpoint(row, site, options)
        a, b = cache[ref], cache[alt]
        status, reason = level(policy, edge, left, right, a, b)
        factor = edge["factor"]
        before, after = edge["before"], edge["after"]
        if status == "harmonized" and factor == "feature":
            before, after = (ep.original["mapped"]["features"] for ep in (a, b))
        for metric, delta in edge["deltas"].items():
            if metric.endswith("_s"):
                continue
            key = (a.key, b.key, status, factor, before, after, edge["grade"], metric)
            groups[key][site].append(dict(reference=ref, candidate=alt, run=edge["run"], delta=delta))
            metadata[key, site] = (a.original, b.original, reason, left.get("evaluation_population"))
    shared = []
    coverage: dict[tuple, Record] = {}
    for design, by_site in groups.items():
        _, _, status, factor, before, after, grade, metric = design
        eligible = len(by_site) > 1 and status != "excluded"
        for site, pairs in by_site.items():
            original, variant, reason, population = metadata[design, site]
            if len(by_site) == 1 and status != "excluded":
                reason = "no other dataset with compatible endpoints, metric and grade"
            support = (site, design[:-1], len(pairs), tuple(sorted(by_site)), reason)
            if support not in coverage:
                coverage[support] = dict(
                    dataset=site,
                    metric_designs={},
                    compatibility=status,
                    grade=grade,
                    factor=factor,
                    before=before,
                    after=after,
                    reference_terms=original,
                    candidate_terms=variant,
                    paired_count=len(pairs),
                    shared=eligible,
                    reason=reason,
                    missing_datasets=sorted(set(sites) - by_site.keys()),
                    inference=(
                        "see metric_inference"
                        if eligible and status == "exact" and population == "real_validation"
                        else "not eligible for exact validation inference"
                    ),
                )
                diagnostics[site].append(coverage[support])
            coverage[support]["metric_designs"][metric] = token(design)
        if eligible:
            shared.append(
                dict(
                    design=design,
                    compatibility=status,
                    metric=metric,
                    grade=grade,
                    factor=factor,
                    before=before,
                    after=after,
                    estimand=policy["estimand"] if policy["mode"] == "harmonized" else None,
                    justification=policy["justification"] if policy["mode"] == "harmonized" else None,
                    population_terms=(
                        {
                            site: dict(reference=metadata[design, site][0], candidate=metadata[design, site][1])
                            for site in by_site
                        }
                        if policy["mode"] == "harmonized"
                        else None
                    ),
                    means={k: mean(pair["delta"] for pair in v) for k, v in by_site.items()},
                    sample_counts={k: len(v) for k, v in by_site.items()},
                    pairs=dict(by_site),
                )
            )
    for site, rows in diagnostics.items():
        if not rows:
            rows.append(
                dict(
                    dataset=site,
                    shared=False,
                    compatibility="excluded",
                    paired_count=0,
                    reason="no matched component pairs with predictive metrics",
                    inference="not eligible",
                )
            )
    return shared, diagnostics
