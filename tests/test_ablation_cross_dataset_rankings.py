"""Protect dataset weights, recorded doses and complete-block rank inference."""

from hashlib import sha256

import numpy as np
import pytest

from utils.ablation.configuration import resolve
from utils.ablation.cross_dataset import contributions, rankings
from utils.ablation.cross_dataset.groups import compare
from utils.ablation.observations import reconcile
from utils.ablation.readers import Artifact
from utils.ablation.studies import analyze
from utils.stacking.statistics_analysis import ORIGINAL, AUGMENTED


def sample(site, method, score, run=1, ratio=0.0):
    """Construct a verified comparison without training or loading any estimator."""
    row = dict(
        dataset=site,
        model_name=method,
        model="Custom",
        classifier_type="Individual",
        feature_set="Full Features",
        features_list=["a", "b"],
        n_features=2,
        task="binary",
        classes=["a", "b"],
        hyperparameters={"kernel": method},
        seed=7,
        evaluation_population="real_validation",
        experiment_run=run,
        execution_mode="separate_files",
        experiment_mode=AUGMENTED if ratio else ORIGINAL,
        augmentation_ratio=ratio,
        data_source=f"TrainingAugmented@{ratio*100:g}%" if ratio else "Original",
        cv_method="split",
        n_samples_test=20,
        n_samples_train=int(20 * (1 + ratio)),
        hyperparameter_mode="default",
        fpr=score,
        per_class_f1_scores=[dict(class_label="a", f1_score=1 - score)],
    )
    for key in ("dataset_sha256", "train_indices_sha256", "test_indices_sha256"):
        row[key] = sha256(f"{key}-{site}".encode()).hexdigest()
    rows, errors = reconcile([Artifact(site, "results.csv", "consolidated", "digest", ((2, row),))])
    assert not errors
    return rows[0]


def test_contribution_and_doses(monkeypatch, tmp_path):
    """Repeated runs do not inflate weights. Neighboring doses use the same controls."""
    monkeypatch.chdir(tmp_path)
    cfg = resolve(["--practical-equivalence", "--neutral-threshold", "fpr=0.125", "--no-cross-direction-consistency"])
    edges = []
    rows = {}
    for site, repeats, delta in (("A", 3, 0.25), ("B", 1, -0.125)):
        items = [
            sample(site, "M", 0.5 - delta * dose * 4, run, dose)
            for run in range(1, repeats + 1)
            for dose in (0, 0.25, 0.5)
        ]
        rows.update({r.identity: r for r in items})
        edges.extend(analyze(items, selected=["pipeline_components"]).tables["pipeline_components"])
    shared, _ = compare(edges, rows, ["A", "B"])
    tables = contributions.tables(shared, rows, cfg.config["cross_dataset"], {"A": "u", "B": "u"})
    names = contributions.TABLES
    assert names[1] not in tables
    a, b = sorted(tables[names[6]], key=lambda r: r["ratio"])
    assert a["signed"]["mean"] == -0.0625 and a["improvement"]["mean"] == 0.0625
    assert a["declared_sources"] == 1 and a["dataset_count"] == 2
    assert a["improved"] == a["neutral"] == 1 and a["consistency_percent"] == 50
    assert a["site_effects"]["B"]["signed"]["sd"] is None
    assert a["site_effects"]["A"]["pairs"] == 3
    assert b["incremental_slope"] == 0.25 and b["previous_ratio"] == 0.25
    assert len(tables[names[9]]) == 2 and {r["label"] for r in tables[names[9]]} == {"a"}
    assert len(tables[names[5]]) == 2
    assert not tables[names[8]]


@pytest.mark.parametrize("value", ["fpr=nan", "fpr=-0.1", "unknown=0.1", "fpr=2", "accuracy", "training_time_s=0.1"])
def test_invalid_thresholds(value):
    """Reject invalid or ambiguous predeclared bands."""
    with pytest.raises(ValueError):
        resolve(["--neutral-threshold", value])


def test_ties_and_degeneracy():
    """Check midranks, perfect reversal and undefined agreement."""
    ranks, w, pairs = rankings.agreement(np.array([[1, 1, 2], [2, 2, 1]]), 1)
    assert ranks.tolist() == [[2.5, 2.5, 1], [1.5, 1.5, 3]]
    assert w == 0 and pairs[0]["spearman"] == pytest.approx(-1) and pairs[0]["kendall_tau_b"] == pytest.approx(-1)
    _, w, pairs = rankings.agreement(np.ones((2, 3)), 1)
    assert w is None and pairs[0]["spearman"] is pairs[0]["kendall_tau_b"] is None


def test_common_methods_and_missing_runs():
    """Exclude one extra method and an incomplete run before ranking lower FPR first."""
    sites = {s: [sample(s, m, v) for m, v in (("M", 0.2), ("N", 0.5))] for s in ("A", "B")}
    sites["A"].extend([sample("A", "O", 0.4), sample("A", "M", 1, 2)])
    t = rankings.tables(sites, resolve([]), {})
    ranks, summary, pairs, coverage, tests = (t[n] for n in rankings.NAMES)
    assert len(ranks) == 4 and not tests
    assert all(r["rank"] == 1 for r in ranks if r["method"].startswith("M /"))
    assert summary[0]["kendall_w"] == 1 and pairs[0]["spearman"] == pytest.approx(1)
    assert coverage[0]["complete_blocks"] == {"A": 1, "B": 1}
    assert coverage[0]["excluded_methods"]["A"] == ["O / Individual / Custom"]
    sites["B"][0].row["seed"] = 22
    assert not rankings.tables(sites, resolve([]), {})[rankings.NAMES[0]]


def test_rank_inference():
    """Use declared independent validation sources and adjust the complete pair family."""
    sites = {str(i): [sample(str(i), str(j), j / 10) for j in range(7)] for i in range(11)}
    options = resolve([])
    units = {s: s for s in sites}
    t = rankings.tables(sites, options, units)
    summary = t[rankings.NAMES[1]][0]
    tests = t[rankings.NAMES[-1]]
    assert summary["friedman"] == pytest.approx(66) and summary["friedman_holm"] < 0.001
    assert len(tests) == 21 and all(r["sign_holm"] == pytest.approx(21 / 1024) for r in tests)
    units["0"] = "1"
    assert not rankings.tables(sites, options, units)[rankings.NAMES[-1]]
    assert not rankings.tables(sites, resolve(["--no-cross-dataset-inference"]), {s: s for s in sites})[
        rankings.NAMES[-1]
    ]

    units["0"] = "0"
    for item in sites["0"]:
        item.row["dataset_sha256"] = sites["1"][0].row["dataset_sha256"]
    reused = rankings.tables(sites, options, units)
    assert not reused[rankings.NAMES[-1]]
    assert not reused[rankings.NAMES[1]][0]["distinct_fingerprints"]


def test_isolated_thresholds(tmp_path, monkeypatch):
    """No CLI override, including rejected input, may alter defaults or previous calls."""
    monkeypatch.chdir(tmp_path)
    first = resolve([])
    second = resolve(["--neutral-threshold", "accuracy=0.1"])
    with pytest.raises(ValueError):
        resolve(["--neutral-threshold", "accuracy=-1"])
    with pytest.raises(ValueError):
        resolve(["--practical-equivalence"])
    assert not first.config["cross_dataset"]["practical_equivalence"]["thresholds"]
    assert second.config["cross_dataset"]["practical_equivalence"]["thresholds"] == {"accuracy": 0.1}
    assert not resolve([]).config["cross_dataset"]["practical_equivalence"]["thresholds"]


def test_decimal_boundaries():
    """Allow unit-scale subtraction error only with positive margins."""
    values = [0.8 - 0.7, 0.7 - 0.8, 0.100000000001, -0.100000000001, 1e-17]
    means = {str(i): v for i, v in enumerate(values)}
    row = dict(
        design="D",
        means=means,
        pairs={s: [dict(delta=v)] for s, v in means.items()},
        factor="hp",
        metric="accuracy",
        before="default",
        after="optimized",
        grade="A",
        compatibility="exact",
    )
    for enabled, expected in ((True, (1, 1, 3)), (False, (3, 2, 0))):
        item = contributions.contribution(row, {}, dict(enabled=enabled, thresholds={"accuracy": 0.1}))
        assert (item["improved"], item["worsened"], item["neutral"]) == expected


@pytest.mark.parametrize("flags", [[], ["--strict-matching"]])
def test_aliases_cannot_supply_seven_methods(flags):
    """Eleven independent sources do not compensate for a repeated method."""
    sites = {str(i): [sample(str(i), str(j), j / 10) for j in range(7)] for i in range(11)}
    for items in sites.values():
        items[-1].row["hyperparameters"] = items[0].row["hyperparameters"]
    output = rankings.tables(sites, resolve(flags), {site: site for site in sites})
    assert not output[rankings.NAMES[0]] and not output[rankings.NAMES[-1]]
    assert output[rankings.NAMES[3]][0]["status"] == "duplicate scientific classifier under different names"
