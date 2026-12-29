"""Validate descriptor joins, historical costs and bounded scientific previews."""

from pathlib import Path
from xml.etree import ElementTree

import pytest

from utils.ablation.configuration import resolve
from utils.ablation.cross_dataset import associations, efficiency, plots
from utils.ablation.observations import Result, reconcile
from utils.ablation.readers import Artifact
from utils.ablation.render import render
from utils.ablation.reporting import _eligibility


def evidence(n=10):
    """Generate compatible file-level descriptors and timings with unequal training sizes."""
    observations: dict[str, Result] = {}
    units = {}
    descriptors = {}
    pairs = {}
    means = {}
    for i in range(n):
        s = f"site-{i}"
        units[s] = s
        descriptor = {
            "Dataset Name": "set.csv",
            "Number of Samples": f"{1000+i:,}",
            "Number of Features": str(20 + i),
            "Classes": "A, B",
            "Class Distribution": f"A: 800 (80%), B: {200+i} (20%)",
        }
        artifact = Artifact(s, "Dataset_Description/_description.csv", "context", "digest", ((2, descriptor),))
        descriptors[s] = associations.descriptors([artifact])
        means[s] = -0.01 * (i + 1)
        pairs[s] = [dict(reference=s + "a", candidate=s + "b", delta=means[s], run=1)]
        for role, cost, size, score in (("a", 10, 100, 0.5), ("b", 12, 150, 0.5 + means[s])):
            row = dict(
                dataset="set.csv",
                dataset_sha256=f"{i:064x}",
                evaluation_population="real_validation",
                Hardware="CPU",
                operating_system="system",
                thread_count=2,
                accelerator="none",
                timing_scope="fit only",
                training_time_s=cost,
                n_samples_train=size,
                fpr=score,
            )
            observations[s + role] = Result(s + role, row, ())
    design = dict(
        design=("a", "b"),
        metric="fpr",
        factor="augmentation",
        before="0",
        after="0.5",
        grade="A",
        compatibility="exact",
        means=means,
        pairs=pairs,
    )
    return [design], observations, descriptors, units


def test_descriptor_threshold_and_scope():
    """Keep missing descriptors visible and avoid treating duplicate sources as independent."""
    shared, obs, records, units = evidence()
    assert records["site-0"]["set.csv"]["values"]["minority_fraction"] == 0.2
    options = resolve([])
    rows = associations.associations(shared, obs, records, units, options)
    assert rows[0]["status"] == "exploratory" and rows[0]["spearman"] == pytest.approx(1)
    assert rows[0]["spearman_holm"] == pytest.approx(3 * rows[0]["spearman_p"])
    assert rows[2]["status"] == "constant characteristic or effect"
    assert rows[0]["omissions_evaluable"] == 10
    units["site-0"] = "site-1"
    assert associations.associations(shared, obs, records, units, options)[0]["reason"] == "unverified independence"
    records["site-0"] = {}
    item = associations.associations(shared, obs, records, units, options)[0]
    assert item["missing"] == ["site-0"] and "spearman_p" not in item
    assert item["reason"] == "insufficient independent sources"
    with pytest.raises(ValueError):
        resolve(["--associations-minimum-independent-sources", "9"])


def test_cost_eligibility():
    """Distinguish per-sample speed from total runtime and orient lower scores correctly."""
    shared, obs, _, units = evidence(2)
    studies = resolve([]).config["cross_dataset"]["studies"]
    result = efficiency.tables(shared, obs, studies, list(units))
    row, missing = result[efficiency.COST]
    assert row["reference_per_sample"] == 0.1 and row["candidate_per_sample"] == 0.08
    assert row["additional_seconds"] == 2 and row["speedup"] == pytest.approx(10 / 12)
    assert row["gain_per_additional_second"] == pytest.approx(0.0075)
    assert missing["status"].startswith("missing")
    assert [p["role"] for p in result[efficiency.FRONT] if p["efficient"]] == ["candidate"]
    obs["site-0b"].row["Hardware"] = "other"
    different = efficiency.tables(shared, obs, studies, list(units))
    assert different[efficiency.COST][0]["status"] == "incompatible timing environments"
    assert "efficient" not in different[efficiency.FRONT][0]
    obs["site-0b"].row.pop("thread_count")
    assert efficiency.tables(shared, obs, studies, list(units))[efficiency.COST][0]["status"].startswith("missing")


def panels():
    """Build measured panel inputs that exercise each graphical eligibility branch."""
    shared, obs, records, units = evidence()
    options = resolve([])
    studies = options.config["cross_dataset"]["studies"]
    tables = efficiency.tables(shared, obs, studies, list(units))
    tables[associations.TABLE] = associations.associations(shared, obs, records, units, options)
    sites = list(units)
    base = dict(grade="A", datasets=sites, compatibility="exact", metric="fpr", design="design")
    tables["CD01_Component_Contributions"] = [
        dict(
            base,
            factor="hp",
            after="optimized",
            threshold=0.01,
            site_effects={s: dict(improvement=0.01 * (i - 3)) for i, s in enumerate(sites)},
        )
    ]
    tables["CD07_Augmentation_Dose_Response"] = [
        dict(base, ratio=x, dose_series="matched", improvement=dict(mean=x / 10)) for x in (0.25, 0.5, 0.75)
    ]
    tables["Classifier_Rank_Correlations"] = [
        dict(base, first=sites[0], second=sites[1], spearman=-0.8, datasets=sites[:2])
    ]
    tables["Classifier_Ranking_Consistency"] = [
        dict(
            base,
            datasets=sites + ["one"],
            methods=list("ABCDEFG"),
            mean_ranks=list(range(1, 8)),
            friedman_holm=0.01,
            has_ties=False,
        )
    ]
    tables["CD13_Heterogeneity"] = [
        dict(base, status="estimated", tau_squared=0.02, tau_squared_interval=[0.01, 0.08], confidence=0.95)
    ]
    tables["CD14_Meta_Analysis"] = [
        dict(
            base,
            status="estimated",
            estimate=-0.055,
            interval=[-0.09, -0.02],
            confidence=0.95,
            support=[
                dict(dataset=s, effect=-0.01 * (i + 1), sampling=dict(variance=0.001)) for i, s in enumerate(sites)
            ],
        )
    ]
    tables["CD15_Sensitivity"] = [
        dict(base, exclusion="dataset", excluded=s, change=(i - 5) / 1000) for i, s in enumerate(sites)
    ]
    tables["interactions"] = [
        dict(
            dataset="A",
            grade="A",
            levels=[["x", "y"], ["a", "b"]],
            factors=["hp", "feature"],
            run=1,
            corners=["a", "b", "c", "d"],
            deltas={"fpr": 0.1},
        )
    ]
    tables["CD18_Compatibility"] = [dict(shared=False, reason="no task")]
    tables["Scientific_Eligibility"] = _eligibility(tables, sites)
    return tables


def test_scientific_plots(tmp_path: Path):
    """Check both output formats, support status, row references and labels."""
    tables = panels()
    assert tables["Scientific_Eligibility"][-1]["excluded"] == 1
    rendered = render(tmp_path, tables, ["png", "svg"])
    extras = [r for r in rendered if r["kind"].startswith("shared_")]
    assert {r["kind"] for r in extras} == {"shared_" + k for k in plots.PANELS}
    for panel in extras:
        assert all(1 <= i <= len(tables[panel["table"]]) for i in panel["rows"])
        png, svg = [tmp_path / name for name in panel["files"]]
        assert png.read_bytes().startswith(b"\x89PNG")
        text = "".join(ElementTree.parse(svg).getroot().itertext())
        assert "Grade" in text and "No causal inference" in text and "rows" in text
    tables["Classifier_Ranking_Consistency"][0]["has_ties"] = True
    assert "critical" not in dict(plots._panels(tables))


def test_duplicate_timing_context():
    """Keep a local timing but reject a cross-study transfer from another thread environment."""
    shared, obs, _, units = evidence(2)
    original = obs["site-0a"]
    row = dict(original.row, model_name="custom", experiment_run=1, accuracy=0.8)
    cache = Artifact("site-0", "cache.csv", "cache", "abc", ((1, dict(row, training_time_s=None)),))
    export = Artifact("site-0", "export.csv", "consolidated", "def", ((2, dict(row, thread_count=4)),))
    results, _ = reconcile([cache, export])
    (entry,) = results
    assert entry.row["training_time_s"] == 10 and entry.row["fpr"] == 0.5
    obs["site-0a"] = entry
    studies = resolve([]).config["cross_dataset"]["studies"]
    tables = efficiency.tables(shared, obs, studies, list(units))
    assert tables[efficiency.COST][0]["status"] == "conflicting timing provenance"
    assert "efficient" not in tables[efficiency.FRONT][0]


def test_bounded_pair_provenance(tmp_path):
    """A ninth focal site must stay visible with correct incident-pair references."""
    sites = [str(i) for i in range(9)]
    pairs = [
        dict(
            metric="accuracy",
            grade="A",
            compatibility="exact",
            design="D",
            datasets=sites,
            first=s,
            second="8",
            spearman=None if s == "0" else 0.8,
        )
        for s in sites[:-1]
    ]
    (panel,) = render(tmp_path, {"Classifier_Rank_Correlations": pairs}, ["svg"])
    assert panel["rows"] == list(range(2, 9)) and panel["available"] == 8
    text = "".join(ElementTree.parse(tmp_path / panel["files"][0]).getroot().itertext())
    assert "8 of 9 datasets" in text and "7 of 8 rows" in text
