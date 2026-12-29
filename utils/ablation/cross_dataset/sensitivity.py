"""Bind source-level uncertainty to immutable comparisons and audit influence."""

from argparse import Namespace
from collections import defaultdict
from statistics import mean
from math import ulp

from utils.stacking.statistics_identity import token

from ..effects import Record
from ..observations import Result
from .heterogeneity import estimate

NAMES = {
    "heterogeneity": "CD13_Heterogeneity",
    "meta_analysis": "CD14_Meta_Analysis",
    "sensitivity_analysis": "CD15_Sensitivity",
    "methodological_robustness": "CD17_Robustness",
}


def _evidence(row: Record, site: str, unit: str | None, observations: dict[str, Result], config: Record) -> Record:
    """Invalidate variance evidence on changes to the pairs, measurements or original artifacts."""
    pairs = row["pairs"][site]
    items = [observations[p[key]] for p in pairs for key in ("reference", "candidate")]
    hashes = {str(item.row.get("dataset_sha256") or "").lower() for item in items}
    inputs = sorted({o.digest for item in items for o in item.origins})
    key = token([row["design"], site, unit, sorted(map(token, pairs)), sorted(hashes), inputs])
    declaration = config["sampling_variances"].get(key)
    validation = all(item.row.get("evaluation_population") == "real_validation" for item in items)
    valid = bool(declaration and declaration["source_unit"] == unit)
    return dict(
        dataset=site,
        source_unit=unit,
        variance_key=key,
        validation=validation,
        fingerprint=next(iter(hashes)) if len(hashes) == 1 else None,
        effect=row["means"][site],
        pairs=len(pairs),
        sampling=declaration if valid else None,
    )


def _fit(support: list[Record], policy: Record, eligible: bool) -> Record:
    """Require a distinct, declared source and a verified paired variance for every estimate."""
    units = {r["source_unit"] for r in support}
    fingerprints = {r["fingerprint"] for r in support}
    reasons = []
    if not eligible or not all(r["validation"] for r in support):
        reasons.append("requires_verified_exact_validation")
    if (
        len({u.strip() for u in units if u}) != len(support)
        or not all(units)
        or len(fingerprints) != len(support)
        or not all(fingerprints)
    ):
        reasons.append("unverified_independence")
    if not all(r["sampling"] for r in support):
        reasons.append("insufficient_sampling_variance")
    if len(units - {None}) < policy["minimum_independent_sources"]:
        reasons.append("insufficient_independent_sources")
    if reasons:
        return dict(status=reasons[0], reasons=reasons)
    return estimate([r["effect"] for r in support], [r["sampling"]["variance"] for r in support], policy)


def _leave_out(base: Record, support: list[Record], config: Record, full: Record) -> list[Record]:
    """Always compare like estimands. Preserve the full model eligibility boundary."""
    removals: dict[tuple[str, str], set[str]] = defaultdict(set)
    settings = config["sensitivity"]
    for item in support:
        site = item["dataset"]
        if settings["leave_one_dataset_out"]:
            removals["dataset", site].add(site)
        if settings["leave_one_source_out"] and item["source_unit"]:
            removals["source", item["source_unit"]].add(site)
    original = mean(r["effect"] for r in support)
    output = []
    cache: dict[tuple, Record] = {}
    for (kind, name), sites in removals.items():
        rest = [r for r in support if r["dataset"] not in sites]
        count = len({r["source_unit"] for r in rest if r["source_unit"]})
        value = mean(r["effect"] for r in rest) if rest else None
        delta = value - original if value is not None else None
        key = tuple(sorted(sites))
        if key not in cache:
            cache[key] = (
                _fit(rest, config["meta_analysis"], True)
                if full["status"] == "estimated"
                else dict(status="full_model_unavailable")
            )
        fit = cache[key]
        modeled = fit.get("estimate")
        output.append(
            dict(
                base,
                exclusion=kind,
                excluded=name,
                excluded_datasets=list(key),
                remaining_datasets=len(rest),
                remaining_declared_sources=count,
                interpretation="limited descriptive" if len(support) <= 2 or len(rest) < 2 else "descriptive",
                mean_delta=value,
                change=delta,
                absolute_change=abs(delta) if delta is not None else None,
                relative_change_percent=(
                    100 * delta / abs(original) if delta is not None and abs(original) > ulp(1.0) else None
                ),
                direction_reversal=(
                    value * original < 0 if value is not None and min(abs(value), abs(original)) > ulp(1.0) else None
                ),
                full_status=full["status"],
                remaining_status=fit["status"],
                full_estimate=full.get("estimate"),
                remaining_estimate=modeled,
                pooled_change=modeled - full["estimate"] if modeled is not None else None,
                full_interval=full.get("interval"),
                remaining_interval=fit.get("interval"),
            )
        )
    return output


def _robustness(base: Record, support: list[Record]) -> Record:
    """Show loss of support under stricter evidence and changed source weighting."""
    units: dict[str, list[float]] = defaultdict(list)
    for item in support:
        if item["source_unit"]:
            units[item["source_unit"]].append(item["effect"])
    strict = base["grade"] == "A" and base["compatibility"] == "exact"
    verified = [r["effect"] for r in support if strict and r["validation"]]
    return dict(
        base,
        verified_validation_count=len(verified),
        verified_validation_mean=mean(verified) if len(verified) > 1 else None,
        declared_source_mean=(
            mean(mean(v) for v in units.values())
            if len(units) > 1 and sum(map(len, units.values())) == len(support)
            else None
        ),
        interpretation="descriptive",
    )


def tables(
    shared: list[Record], observations: dict[str, Result], units: Record, options: Namespace, sites: list[str]
) -> dict[str, list[Record]]:
    """Report exclusions alongside eligible source-level analyses."""
    cfg = options.config["cross_dataset"]
    policy = dict(cfg["meta_analysis"])
    policy["minimum_independent_sources"] = max(policy["minimum_independent_sources"], options.policy.minimum_sources)
    config = dict(cfg, meta_analysis=policy)
    active = {k: name for k, name in NAMES.items() if config["studies"][k]}
    if not policy["enabled"]:
        active.pop("meta_analysis", None)
    if not config["sensitivity"]["enabled"] or not (
        config["sensitivity"]["leave_one_source_out"] or config["sensitivity"]["leave_one_dataset_out"]
    ):
        active.pop("sensitivity_analysis", None)
    output: dict[str, list[Record]] = {name: [] for name in active.values()}
    if not output:
        return output
    if not shared:
        for rows in output.values():
            rows.append(dict(datasets=sites, status="no_compatible_shared_designs"))
        return output
    budget = options.comparison_limit
    for row in shared:
        support = [_evidence(row, s, units.get(s), observations, config) for s in sorted(row["means"])]
        base = dict(
            design=token(row["design"]),
            datasets=sorted(row["means"]),
            metric=row["metric"],
            grade=row["grade"],
            compatibility=row["compatibility"],
            full_mean_delta=mean(row["means"].values()),
            declared_sources=len({r["source_unit"] for r in support if r["source_unit"]}),
        )
        eligible = row["compatibility"] == "exact" and row["grade"] == "A"
        if options.inference_enabled and ("heterogeneity" in active or "meta_analysis" in active):
            fit = _fit(support, policy, eligible)
        else:
            fit = dict(status="inference_disabled")
        if "heterogeneity" in active:
            fields = (
                "status",
                "reasons",
                "estimator",
                "confidence",
                "q",
                "df",
                "q_p",
                "i_squared_percent",
                "tau_squared",
                "tau_squared_interval",
            )
            output[NAMES["heterogeneity"]].append(
                dict(base, support=support, **{k: fit[k] for k in fields if k in fit})
            )
        if "meta_analysis" in active:
            output[NAMES["meta_analysis"]].append(dict(base, support=support, **fit))
        if "sensitivity_analysis" in active:
            budget -= len(support) ** 2
            if budget < 0:
                raise ValueError("Sensitivity budget exceeded. Narrow the selection.")
            model = fit if "meta_analysis" in active else dict(status="model_disabled")
            output[NAMES["sensitivity_analysis"]].extend(_leave_out(base, support, config, model))
        if "methodological_robustness" in active:
            output[NAMES["methodological_robustness"]].append(_robustness(base, support))
    return output
