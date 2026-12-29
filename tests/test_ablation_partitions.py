"""Check scientific parity, replay and publication integrity under bounded storage."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

import ablation
from utils.ablation.configuration import resolve
from utils.ablation.observations import Result
from utils.ablation.partitions import Estimates
from utils.ablation.publication import encode, write_table
from utils.ablation.statistics import Policy, summary_rows
from utils.ablation.storage import workspace

ARGS = ["--execution-strategy", "streaming", "--chunk-size", "2", "--no-plots", "--quiet"]


def _family():
    """Include unequal replication and two correlated hypotheses per source."""
    sources = {str(i): f"unit{i}" for i in range(1, 7)}
    index = {}
    edges = []
    for site in sources:
        for run in range(1, 3 + int(site)):
            a, b = f"{site}-{run}-a", f"{site}-{run}-b"
            row = dict(
                cache_family="cache",
                task="binary",
                model_name="m",
                cv_method="fixed",
                evaluation_population="real_validation",
                features_list=["x"],
                classes=["a", "b"],
                dataset_sha256=site * 64,
                accuracy=0.5,
                f1_score=0.5,
            )
            index[a] = Result(a, dict(row, feature_set="A"), ())
            index[b] = Result(b, dict(row, feature_set="B"), ())
            delta = (int(site) + run / 10) / 100
            edges.append(
                dict(
                    reference=a,
                    candidate=b,
                    dataset=site,
                    grade="A",
                    factor="feature",
                    before="A",
                    after="B",
                    run=run,
                    deltas={"accuracy": delta, "f1_score": -delta},
                )
            )
    return edges + edges, index, sources


@pytest.mark.parametrize("conflict", [False, True])
def test_exact_family(conflict):
    """Keep interpolated quartiles, source conflicts, RNG and family correction identical."""
    edges, index, sources = _family()
    policy = Policy(iterations=129, symmetric=True)
    if conflict:
        index["2-1-a"].row["dataset_sha256"] = "1" * 64
    expected = summary_rows(edges, index, policy=policy, source_units=sources)
    if conflict:
        assert all("unverified" in row["inference"]["status"] for row in expected)
    else:
        assert len(expected) == 12
        assert all(row["inference"]["source_count"] == 6 and "sign_holm" in row["inference"] for row in expected)
    with workspace(resolve(ARGS)) as store:
        assert store
        actual = summary_rows(iter(edges), index, policy=policy, source_units=sources)
        assert isinstance(actual, Estimates)
        assert list(actual) == expected and actual[-1] == expected[-1]
        assert actual[:2] == expected[:2]
        assert list(Estimates(store, actual.batch, "2")) == [r for r in expected if r["dataset"] == "2"]
        with pytest.raises(IndexError):
            _ = actual[len(actual)]


def test_group_capacity():
    """Fail the entire analysis instead of reducing support to fit scratch memory."""
    edges, index, _ = _family()
    with pytest.raises(ValueError, match="single comparison group"), workspace(resolve(ARGS)) as store:
        assert store
        store.memory = 100
        summary_rows(edges, index)


@pytest.mark.parametrize("rows", [[], [{"text": "=a,b\r\nç", "nested": [None, 2]}, {"different": True}]])
def test_incremental_encoding(rows, tmp_path):
    """Preserve strict JSON, column union, spreadsheet protection and exact file digests."""
    hashes: dict[str, str] = {}
    info = write_table(tmp_path, "table", rows, dict(export_json=True, export_csv=True), digests=hashes)
    assert info["rows"] == len(rows)
    assert (tmp_path / "table.json").read_bytes() == (encode(rows) + "\n").encode()
    assert hashes == {p.name: sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    if rows:
        assert b"'=a,b" in (tmp_path / "table.csv").read_bytes()


def test_interrupted_incremental_export(tmp_path, monkeypatch):
    """An interrupted array cannot replace a valid snapshot pointer."""
    monkeypatch.chdir(tmp_path)
    root = Path("Datasets/site")
    source = root / "Stacking/Cache_Results/Cache-X_Results_Run_37.csv"
    source.parent.mkdir(parents=True)
    source.write_text("model_name,feature_set,execution_mode,accuracy\nA,Full Features,separate_files,0.75\n")
    assert ablation.main(ARGS) == 0
    pointer = root / "ablation/current.json"
    before = pointer.read_bytes()
    snapshots = set(pointer.parent.glob("*s-*/manifest.json"))
    assert json.loads(before)["snapshot"]

    def interrupt(row):
        if isinstance(row, dict) and "identity" in row:
            raise OSError("interrupted table")
        return encode(row)

    monkeypatch.setattr("utils.ablation.publication.encode", interrupt)
    assert ablation.main([*ARGS, "--force"]) == 2
    assert pointer.read_bytes() == before and set(pointer.parent.glob("*s-*/manifest.json")) == snapshots


def test_indexed_interactions():
    """Compare four-corner effects in source order and enforce the attempt limit."""
    from utils.ablation.effects import interactions
    from utils.ablation.interaction_index import InteractionIndex

    edges = [
        dict(
            dataset="site",
            reference=a,
            candidate=b,
            factor=kind,
            run=1,
            grade="B",
            before="x",
            after="y",
            deltas={"accuracy": value},
        )
        for a, b, kind, value in [
            ("a", "b", "feature", 0.1),
            ("a", "c", "hp", 0.2),
            ("b", "d", "hp", 0.4),
            ("c", "d", "feature", 0.3),
        ]
    ]
    expected = list(interactions(edges, 1))
    assert len(expected) == 1 and expected[0]["deltas"]["accuracy"] == pytest.approx(0.2)
    with workspace(resolve(ARGS)) as store:
        assert store
        graph = InteractionIndex(store)
        for edge in edges:
            graph.add(edge)
        assert list(interactions(graph, 1)) == expected
        with pytest.raises(ValueError, match="Interaction budget"):
            list(interactions(graph, 0))


def test_ordering_indexes():
    """Avoid an in-memory sort when replaying every payload in a batch."""
    from utils.ablation.interaction_index import InteractionIndex
    from utils.ablation.partitions import Partitions

    with workspace(resolve(ARGS)) as store:
        assert store
        InteractionIndex(store)
        Partitions(store)
        for sql in (
            "SELECT payload FROM estimates WHERE batch=1 ORDER BY rowid",
            "SELECT payload FROM estimates WHERE batch=1 AND site='x' ORDER BY rowid",
            "SELECT source FROM vertices WHERE batch=1 ORDER BY rowid",
            "SELECT identity,payload FROM measurements WHERE batch=1 ORDER BY identity,rowid",
        ):
            plan = list(store.db.execute("EXPLAIN QUERY PLAN " + sql))
            assert not any("TEMP B-TREE" in r[-1] for r in plan), plan


@pytest.mark.parametrize("mode", ["full", "standard"])
def test_combined_replay(mode, tmp_path):
    """Keep original site order and override embedded dataset fields without mutating them."""
    from utils.ablation.runner import DatasetReport
    from utils.ablation.studies import Analysis
    from utils.ablation.effects import Record

    from utils.ablation.combined import RowView, combined_tables

    sites = ["b", "empty", "a"]
    expected: list[Record] = []
    reports = []
    for site in sites:
        rows = [] if site == "empty" else [dict(dataset="old", value=v) for v in (3, 1)]
        expected.extend(dict(row, dataset=site) for row in rows)
        reports.append(
            DatasetReport(
                dataset=site,
                results=[],
                analysis=Analysis({}, []),
                components=[],
                coverage={
                    "Study_Availability": [],
                    "Source_Files": rows,
                    "Experimental_Dimensions": [],
                    "Run_Coverage": [],
                    "Missing_Experiments": [],
                },
            )
        )
    settings = dict(export_json=True, export_csv=True)
    options = resolve([*ARGS, "--combined-report-mode", mode])
    with workspace(options):
        tables = combined_tables(reports, {}, options, lambda r, _: dict(r.coverage))
        view = tables["Source_Files"]
        assert isinstance(view, RowView)
        assert list(view) == expected and view[-1] == expected[-1] and view[::2] == expected[::2]
        assert write_table(tmp_path, "view", view, settings) == write_table(tmp_path, "expected", expected, settings)
        for ext in ("csv", "json"):
            assert (tmp_path / f"view.{ext}").read_bytes() == (tmp_path / f"expected.{ext}").read_bytes()
        assert reports[0].coverage["Source_Files"][0]["dataset"] == "old"
