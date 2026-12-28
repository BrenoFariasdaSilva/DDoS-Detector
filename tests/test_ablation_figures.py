"""Verify deterministic rendering, population separation and unsupported panels."""

from pathlib import Path
from xml.etree import ElementTree

from matplotlib import pyplot as plt

from utils.ablation.effects import Record
from utils.ablation.figures import MAX_LABELS, previews
from utils.ablation.render import render


def test_empty_and_eligible_intervals(tmp_path: Path) -> None:
    """Show source intervals only once and never substitute within-run uncertainty."""
    assert not render(tmp_path, {}, ["svg"]) and not list(tmp_path.iterdir())
    row = dict(
        dataset="site",
        model_name="Example",
        pairs=[dict(reference=f"baseline-{i}") for i in range(3)],
        before="0",
        after="0.5",
        metric="accuracy",
        grade="A",
        Mean=-0.125,
        design="study",
        factor="augmentation",
        inference={},
        **{"Sample Count": 3},
    )
    rows = [dict(row, after=str(n / 100)) for n in range(1, 31)]
    tables: dict[str, list[Record]] = {"Effects": rows}
    assert {panel[0]["kind"] for panel in previews(tables)} == {"sensitivity", "contribution"}
    for item in rows:
        item["inference"] = dict(source_mean=0.01, confidence=0.95, source_count=6, interval=[-0.1, 0.2])
    panels = {panel[0]["kind"]: panel for panel in previews(tables)}
    assert len(panels["interval"]) == 1 and panels["interval"][0]["y"] == 0.01
    initial = plt.get_fignums()
    catalog = render(tmp_path, tables, ["svg", "png"])
    assert plt.get_fignums() == initial
    entry = next(r for r in catalog if r["kind"] == "contribution")
    assert entry["available"] == 30 and len(entry["rows"]) == MAX_LABELS
    files = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert len(files) == 6
    for p, data in files.items():
        if p.suffix == ".svg":
            assert "accuracy" in "".join(ElementTree.fromstring(data).itertext())
        else:
            assert data.startswith(b"\x89PNG")
    assert render(tmp_path, tables, ["png", "svg"]) == catalog
    assert files == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_no_pooling_or_fabricated_coverage(tmp_path: Path) -> None:
    """Choose a measured cohort and omit unresolved coverage and isolated steps."""
    point = dict(score="accuracy", cost="training_time_s", value=0.75, resource=10, efficient=True)
    tables: dict[str, list[Record]] = {
        "pareto": [dict(point, cohort=cohort) for cohort in ("a", "a", "b")],
        "Run_Coverage": [dict(coverage=None)],
        "generator_convergence": [
            dict(dataset="site", source="source", series="series", metric="loss", points=[(2, 3)])
        ],
    }
    catalog = render(tmp_path, tables, ["svg"])
    assert len(catalog) == 1 and catalog[0]["kind"] == "pareto" and catalog[0]["rows"] == [1, 2]


def test_secondary_views(tmp_path: Path) -> None:
    """Render secondary studies only from measured rows and explicit history steps."""
    pair = dict(deltas={"accuracy": 0.25}, grade="B", run=1)
    history = dict(dataset="example", series="example", source="history", metric="score")
    tables: dict[str, list[Record]] = {
        "feature_reduction": [dict(pair, reduction=0.5)],
        "xai_agreement": [dict(pair, importance=0.6)],
        "interactions": [dict(pair, factors=["augmentation", "feature"])],
        "stability": [dict(metric="accuracy", observations=["first", "second"], standard_deviation=0.1, count=2)],
        "generator_convergence": [dict(history, points=[(1, 2), (3, 1)])],
        "optimization_convergence": [dict(history, step=1, value=0.1), dict(history, step=2, value=0.3)],
        "cross_dataset": [
            dict(
                metric="accuracy",
                design=["shared"],
                means={"A": 0.25, "B": 0.125},
                grade="B",
                sample_counts={"A": 1, "B": 1},
            )
        ],
    }
    assert {item["kind"] for item in render(tmp_path, tables, ["svg"])} == set(tables)


def test_sensitivity_requires_shared_observations() -> None:
    """Exclude unrelated doses and preserve class and comparison labels."""
    row = dict(
        dataset="site",
        model_name="Very long classifier name " * 4,
        before="0",
        after="0.25",
        metric="accuracy",
        grade="B",
        Mean=0.1,
        design="study",
        factor="augmentation",
        inference={},
        pairs=[dict(reference="first")],
        **{"Sample Count": 1},
    )
    different = dict(row, after="0.5", pairs=[dict(reference="different")])
    panels = list(previews({"Effects": [row, different]}))
    assert len(panels) == 1 and panels[0][0]["endpoints"] == "0 to 0.25"
    interval = dict(source_mean=0.1, confidence=0.95, source_count=7, interval=[0.05, 0.12])
    item = dict(row, grade="A", metric="f1_score", label="rare", inference=interval)
    panel = next(p for p in previews({"Effects": [item]}) if p[0]["kind"] == "interval")
    assert panel[0]["label"].startswith("rare |")
