"""Validate CD18 evidence boundaries and explicit, source-specific harmonization."""

import csv
from hashlib import sha256
import json
from pathlib import Path

import pytest
import yaml

import ablation
from utils.ablation.configuration import resolve
from utils.ablation.cross_dataset.compatibility import DOMAINS
from utils.ablation.cross_dataset.groups import COVERAGE
from utils.stacking.statistics_analysis import ORIGINAL, AUGMENTED

ARGS = [
    "--no-plots",
    "--quiet",
    "--studies",
    "cross-dataset",
    "--metrics",
    "accuracy",
    "--combined-report-mode",
    "compact",
]


@pytest.fixture
def sites(tmp_path, monkeypatch):
    """Two verified binary populations with different source digests."""
    monkeypatch.chdir(tmp_path)
    paths = []
    for site in ("A", "B"):
        source = Path("Datasets") / site / "Stacking" / "custom_Results.csv"
        source.parent.mkdir(parents=True)
        row = dict(
            dataset=site,
            model_name="M",
            model="UnregisteredEstimator",
            classifier_type="Individual",
            execution_mode="separate_files",
            experiment_mode=ORIGINAL,
            augmentation_ratio=0,
            data_source="Original",
            hyperparameter_mode="default",
            feature_set="Subset",
            features_list='["x","y"]',
            hyperparameters='{"n":1}',
            n_samples_test=20,
            n_samples_train=30,
            seed=7,
            experiment_run=3,
            cv_method="split",
            classes='["a","b"]',
            accuracy=0.5,
            task="binary",
            evaluation_population="real_validation",
        )
        for key in ("dataset_sha256", "train_indices_sha256", "test_indices_sha256"):
            row[key] = sha256(f"{site}-{key}".encode()).hexdigest()
        with source.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
            writer.writerow(
                dict(
                    row,
                    experiment_mode=AUGMENTED,
                    augmentation_ratio=0.4,
                    data_source="TrainingAugmented@40%",
                    n_samples_train=42,
                    accuracy=0.75,
                )
            )
        paths.append(source)
    return paths


def _table(name=COVERAGE, root=Path("Datasets/ablation")):
    directory = json.loads((root / "current.json").read_bytes())["locator"]["directory"]
    return json.loads((root / directory / (name + ".json")).read_bytes())


def _mapping(rows):
    mappings: dict[str, dict[str, dict[str, str]]] = {k: {} for k in DOMAINS}
    for row in rows:
        for field, role in (("reference_terms", "control"), ("candidate_terms", "treated")):
            for domain in DOMAINS:
                alias = role if domain == "components" else "common"
                mappings[domain].setdefault(row["dataset"], {})[row[field][domain]] = alias
    return dict(
        compatibility=dict(
            mode="harmonized",
            allow_harmonized=True,
            estimand="Accuracy change after adding training samples",
            justification="Equivalent binary tasks and measured features",
        ),
        mappings=mappings,
    )


def _save(settings):
    Path("config.yaml").write_text(yaml.safe_dump({"ablation": {"cross_dataset": settings}}))


@pytest.mark.parametrize(
    "old,new",
    [
        ("real_validation", "real_test"),
        ("binary", "multiclass"),
        ("split", "other"),
        ('""x""', '""z""'),
        ('""a""', '""alien""'),
        ("UnregisteredEstimator", "Other"),
    ],
)
def test_incompatible_designs(sites, old, new):
    """Prevent unsupported comparisons and disclose which population is missing."""
    source = sites[1]
    text = source.read_text()
    assert old in text
    source.write_text(text.replace(old, new))
    assert ablation.main(ARGS) == 0
    rows = _table()
    assert len(rows) == 2 and not _table("Cross_Dataset_Effects")
    assert all(not r["shared"] and r["reason"] and len(r["missing_datasets"]) == 1 for r in rows)
    if old in ("real_validation", "split", "UnregisteredEstimator"):
        _save(_mapping(rows))
        assert ablation.main(ARGS) == 0 and not _table("Cross_Dataset_Effects")


def test_cross_population_mapping(sites):
    """Require explicit semantic aliases and never pool harmonized comparisons as exact."""
    source = sites[1]
    source.write_text(source.read_text().replace('""x""', '""z""').replace('""a""', '""alien""'))
    assert ablation.main(ARGS) == 0
    rows = _table()
    assert not _table("Cross_Dataset_Effects")
    settings = _mapping(rows)
    _save(settings)
    assert ablation.main(ARGS) == 0
    (row,) = _table("Cross_Dataset_Effects")
    assert row["compatibility"] == "harmonized" and row["grade"] == "A"
    assert row["estimand"] == settings["compatibility"]["estimand"]
    assert len(row["population_terms"]) == 2
    assert not _table("Cross_Dataset_Inference")
    assert ablation.main([*ARGS, "--cross-dataset-compatibility", "exact"]) == 0
    assert not _table("Cross_Dataset_Effects")
    settings["mappings"]["features"][rows[0]["dataset"]] = {"a" * 64: "other"}
    _save(settings)
    assert ablation.main(ARGS) == 0 and not _table("Cross_Dataset_Effects")
    assert any("missing mapping" in r["reason"] for r in _table())


def test_descriptive_isolation_and_subsets(sites):
    """Keep matching grade distinct from compatibility and honor output controls."""
    assert ablation.main(ARGS) == 0
    assert all(r["compatibility"] == "exact" and r["shared"] for r in _table())
    assert ablation.main([*ARGS, "--cross-dataset-compatibility", "descriptive"]) == 0
    (row,) = _table("Cross_Dataset_Summary")
    assert all(r["metric_designs"] == {"accuracy": row["design"]} for r in _table())
    assert row["compatibility"] == "descriptive" and row["grade"] == "A"
    assert not _table("Cross_Dataset_Inference")
    assert ablation.main([*ARGS, "--no-combined-report"]) == 0
    assert len(_table(root=Path("Datasets/A/ablation"))) == 1
    assert ablation.main([*ARGS, "--no-coverage-compatibility"]) == 0
    with pytest.raises(FileNotFoundError):
        _table()


def test_invalid_declarations(sites):
    """Reject undeclared, duplicate and ambiguous mapping semantics."""
    assert ablation.main([*ARGS, "--cross-dataset-compatibility", "harmonized"]) == 2
    assert not Path("Datasets/ablation").exists()
    _save({"compatibility": {"require_metric_compatibility": False}})
    with pytest.raises(ValueError, match="safeguard"):
        resolve([])
    _save({"mappings": {"tasks": {"A": {"binary": "common", "multiclass": "common"}}}})
    with pytest.raises(ValueError, match="Ambiguous"):
        resolve([])
    Path("config.yaml").write_text("ablation: {cross_dataset: {mappings: {tasks: {A: {a: one, a: two}}}}}")
    with pytest.raises(ValueError, match="Duplicate"):
        resolve([])


def test_metric_definition(sites):
    """Equal metric names must not hide different evaluation protocols."""
    source = sites[1]
    lines = source.read_text().splitlines()
    source.write_text(lines[0] + ",metric_average\n" + "".join(line + ",macro\n" for line in lines[1:]))
    assert ablation.main(ARGS) == 0 and not _table("Cross_Dataset_Effects")
    _save(_mapping(_table()))
    assert ablation.main(ARGS) == 0 and not _table("Cross_Dataset_Effects")


@pytest.mark.parametrize("old,new", [('[""x"",""y""]', '[]'), ('[""a"",""b""]', '[""a"",""a""]')])
def test_invalid_semantic_evidence(sites, old, new):
    """Reject empty features and duplicate labels for matching and independent tests."""
    for site in sites:
        assert old in site.read_text()
        site.write_text(site.read_text().replace(old, new))
    assert ablation.main(ARGS) == 0
    assert all(r["compatibility"] == "descriptive" and r["grade"] == "B" for r in _table())
    _save(_mapping(_table()))
    assert ablation.main(ARGS) == 0
    (shared,) = _table("Cross_Dataset_Effects")
    assert shared["compatibility"] == "descriptive" and shared["population_terms"] and shared["justification"]
    assert ablation.main([*ARGS, "--no-include-descriptive"]) == 0
    assert not _table("Cross_Dataset_Effects") and not _table("Cross_Dataset_Inference")


def test_metric_decisions(sites):
    """Distinguish undeclared sources, insufficient counts and disabled testing."""
    assert ablation.main(ARGS) == 0
    assert all(r["metric_inference"] == {"accuracy": ["undeclared source"]} for r in _table())
    Path("config.yaml").write_text("ablation: {source_units: {Datasets/A: first, Datasets/B: second}}")
    assert ablation.main(ARGS) == 0
    assert all(r["metric_inference"] == {"accuracy": ["insufficient independent sources"]} for r in _table())
    assert ablation.main([*ARGS, "--no-cross-dataset-inference"]) == 0
    assert all(r["metric_inference"] == {"accuracy": ["cross-dataset inference disabled"]} for r in _table())


def test_study_publication_controls(sites):
    """Shared summaries survive individual-only publication and independent switches."""
    _save(
        {
            "studies": {"direction_consistency": False},
            "practical_equivalence": {"enabled": True, "thresholds": {"accuracy": 0.25}},
        }
    )
    assert ablation.main([*ARGS, "--no-combined-report"]) == 0
    root = Path("Datasets/A/ablation")
    (row,) = _table("CD01_Component_Contributions", root)
    assert row["neutral"] == row["dataset_count"] == 2
    assert row["signed"]["mean"] == 0.25
    with pytest.raises(FileNotFoundError):
        _table("CD02_Direction_Consistency", root)
    assert ablation.main([*ARGS, "--cross-direction-consistency", "--neutral-threshold", "accuracy=0.1"]) == 0
    (summary,) = _table("CD02_Direction_Consistency")
    assert summary["improved"] == 2 and summary["threshold"] == 0.1
    assert not _table("CD09_Ensemble_Contributions")


def test_rank_subsets(sites):
    """Keep site A free of unrelated B–C comparisons in a three-site publication."""
    for name in "ABC":
        source = Path("Datasets") / name / "Stacking" / sites[0].name
        source.parent.mkdir(parents=True, exist_ok=True)
        with sites[0].open(newline="") as stream:
            row = next(csv.DictReader(stream))
        with source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            for model, score in (("M", 0.5), ("N", 0.75)):
                writer.writerow(dict(row, dataset=name, model_name=model, model=model, accuracy=score))
    assert ablation.main(ARGS) == 0
    root = Path("Datasets/A/ablation")
    site = str(root.parent.resolve())
    ranks = _table("Classifier_Rankings", root)
    pairs = _table("Classifier_Rank_Correlations", root)
    assert len(ranks) == 2 and all(r["dataset"] == site for r in ranks)
    assert len(pairs) == 2 and all(site in (r["first"], r["second"]) for r in pairs)
    assert len(_table("Classifier_Rankings")) == 6
    assert len(_table("Classifier_Rank_Correlations")) == 3


def test_limited_sensitivity(sites):
    """A pair of datasets permits descriptive influence only."""
    assert ablation.main(ARGS) == 0
    (meta,) = _table("CD14_Meta_Analysis")
    assert "insufficient_sampling_variance" in meta["reasons"]
    assert "insufficient_independent_sources" in meta["reasons"]
    assert "estimate" not in meta
    rows = _table("CD15_Sensitivity")
    assert len(rows) == 2 and all(r["interpretation"] == "limited descriptive" for r in rows)
    assert all(r["change"] == 0 and r["remaining_interval"] is None for r in rows)
    assert ablation.main([*ARGS, "--no-cross-meta-analysis", "--no-sensitivity-enabled"]) == 0
    for table in ("CD14_Meta_Analysis", "CD15_Sensitivity"):
        with pytest.raises(FileNotFoundError):
            _table(table)


def test_variance_provenance_and_source_exclusion(sites):
    """Invalidate stale variances and reapply the five-source gate after deletion."""
    units = {}
    for i, name in enumerate("ABCDEF"):
        source = Path("Datasets") / name / "Stacking" / sites[0].name
        source.parent.mkdir(parents=True, exist_ok=True)
        with sites[0].open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        with source.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            for row, score in zip(rows, (0.5, 0.25 + 0.1 * i), strict=True):
                row.update(dataset=name, dataset_sha256=sha256(name.encode()).hexdigest(), accuracy=str(score))
                writer.writerow(row)
        units[f"Datasets/{name}"] = name
    declarations: dict[str, dict] = {}

    def execute():
        Path("config.yaml").write_text(
            yaml.safe_dump(dict(ablation=dict(source_units=units, cross_dataset=dict(sampling_variances=declarations))))
        )
        assert ablation.main(ARGS) == 0
        return _table("CD14_Meta_Analysis")[0]

    first = execute()
    assert first["status"] == "insufficient_sampling_variance"
    for item in first["support"]:
        declarations[item["variance_key"]] = dict(
            variance=0.005,
            verified=True,
            method="paired_analytic",
            source_unit=item["source_unit"],
            sample_size=20,
            evidence="paired test fixture",
        )
    result = execute()
    assert result["status"] == "estimated" and abs(result["estimate"]) < 1e-12
    rows = _table("CD15_Sensitivity")
    assert all(r["relative_change_percent"] is None for r in rows)
    assert len(rows) == 12 and all(r["remaining_declared_sources"] == 5 for r in rows)
    assert all(r["remaining_status"] == "estimated" and r["remaining_interval"] for r in rows)
    assert ablation.main([*ARGS, "--meta-minimum-independent-sources", "6"]) == 0
    assert all(r["remaining_status"] == "insufficient_independent_sources" for r in _table("CD15_Sensitivity"))
    assert ablation.main([*ARGS, "--no-cross-dataset-inference"]) == 0
    assert _table("CD14_Meta_Analysis")[0]["status"] == "inference_disabled"
    original = sites[1].read_text()
    sites[1].write_text(original.replace(sha256(b"B").hexdigest(), sha256(b"A").hexdigest()))
    assert execute()["status"] == "unverified_independence"
    assert not _table("Cross_Dataset_Inference")
    assert all(r["metric_inference"] == {"accuracy": ["unverified independent source fingerprints"]} for r in _table())
    sites[1].write_text(original + "\n")
    assert execute()["status"] == "insufficient_sampling_variance"
    units["Datasets/B"] = "A"
    assert execute()["status"] == "unverified_independence"
    group = [r for r in _table("CD15_Sensitivity") if r["exclusion"] == "source" and r["excluded"] == "A"]
    assert len(group) == 1 and group[0]["remaining_datasets"] == 4


@pytest.mark.parametrize("entries", ["A: a, A: b", "A: a, ./A: b", "A: 'lab '", "x.zip!/A: a, ./x.zip!/./A: b"])
def test_ambiguous_units(entries, tmp_path, monkeypatch):
    """Reject ambiguous dataset aliases and whitespace before any analysis."""
    monkeypatch.chdir(tmp_path)
    Path("config.yaml").write_text("ablation: {source_units: {" + entries + "}}")
    with pytest.raises(ValueError, match="Duplicate|Invalid"):
        resolve([])


def test_descriptor_inputs_and_exclusions(sites):
    """Resolve only recorded descriptor rows by exact experiment filename."""
    for index, path in enumerate(sites):
        table = path.parents[1] / "Dataset_Description" / "_description.csv"
        table.parent.mkdir()
        table.write_text(f"Dataset Name,Number of Samples,Number of Features\n{path.parents[1].name},{20+index},3\n")
    assert ablation.main(ARGS) == 0
    record = _table("CD16_Dataset_Associations")[0]
    assert len(record["points"]) == 2 and record["status"] == "constant characteristic or effect"
    assert all(r["status"].startswith("missing") for r in _table("CD11_Computational_Efficiency"))
    assert (
        ablation.main(
            [
                *ARGS,
                "--no-cross-dataset-associations",
                "--no-cross-computational-efficiency",
                "--no-cross-pareto-efficiency",
            ]
        )
        == 0
    )
    for name in ("CD11_Computational_Efficiency", "CD12_Pareto_Frontier", "CD16_Dataset_Associations"):
        with pytest.raises(FileNotFoundError):
            _table(name)


def test_reused_metric_order(sites, monkeypatch):
    """Keep shared multi-metric designs in fresh matching order after JSON replay."""
    from utils.ablation import incremental

    for path in sites:
        with path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            row["weighted_f1_score"] = row["accuracy"]
            row["macro_f1_score"] = row["accuracy"]
            row["balanced_accuracy"] = row["accuracy"]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    args = [
        "--no-plots",
        "--quiet",
        "--studies",
        "pipeline-components,cross-dataset",
        "--combined-report-mode",
        "compact",
    ]
    assert ablation.main(args) == 0
    original = _table("Cross_Dataset_Effects")
    assert [row["metric"] for row in original] == [
        "weighted_f1_score",
        "accuracy",
        "macro_f1_score",
        "balanced_accuracy",
    ]
    args.extend(["--random-seed", "811"])
    with monkeypatch.context() as patch:
        patch.setattr(incremental, "process", lambda *a: pytest.fail("matching should be reused"))
        assert ablation.main(args) == 0
    reused = _table("Cross_Dataset_Effects")
    assert ablation.main([*args, "--force"]) == 0
    assert original == _table("Cross_Dataset_Effects") == reused
