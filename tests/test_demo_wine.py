"""Compare the Wine adapter and estimator to an independent local reference."""

import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.datasets import load_wine
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

import demo
from Scripts import demo_container
from utils import demo_wine as wine, provenance_store


@pytest.fixture
def home(tmp_path, monkeypatch):
    """Keep all artifacts private and isolate the demo configuration."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_wine_profile(home, monkeypatch):
    """Check the source, schema, split, training inputs, ordered predictions and replay."""
    x, y = load_wine(return_X_y=True)
    train, test = train_test_split(np.arange(178), test_size=0.25, random_state=42, stratify=y)
    reference = GaussianNB().fit(x[train], y[train]).predict(x[test])
    assert confusion_matrix(y[test], reference).tolist() == [[15, 0, 0], [1, 17, 0], [0, 0, 12]]
    fits = []
    fit = GaussianNB.fit

    def fitted(model, features, labels):
        fits.append(model)
        np.testing.assert_array_equal(features, x[train])
        np.testing.assert_array_equal(labels, y[train])
        return fit(model, features, labels)

    monkeypatch.setattr(GaussianNB, "fit", fitted)
    path = home / "config.yaml"
    path.write_text("demo: {profile: wine}")
    assert demo.options(["--demo-profile", "tiny"])[0] == "tiny"
    assert demo_container.options(["demo-container-run", "--config", str(path)])[3][:2] == ["--demo-profile", "wine"]
    first = demo.run([])
    folder = Path(first["directory"])
    fixture = json.loads((folder / "fixture.json").read_bytes())
    assert fixture["features"][-1] == "proline" and len(set(fixture["features"])) == 13
    assert fixture["source_sha256"] == wine.DIGEST and fixture["target"] == "cultivar"
    np.testing.assert_array_equal(fixture["rows"], np.column_stack((x, y)))
    assert fixture["train"] == train.tolist() and fixture["test"] == test.tolist()
    assert json.loads((folder / "predictions.json").read_bytes()) == reference.tolist()
    assert first["fits"] == 1 and first["pending"] == 0
    assert first["weighted_f1"] == pytest.approx(f1_score(y[test], reference, average="weighted"), rel=0, abs=1e-12)
    report = json.loads((folder / "report.json").read_bytes())
    assert report["model_name"] == "GaussianNB" and report["data_source"] == "UCI Wine"
    assert json.loads(report["features_list"]) == fixture["features"]
    assert json.loads(report["attack_types_combined"]) == fixture["classes"]
    assert report["n_samples_train"] == 133 and report["n_samples_test"] == 45
    assert (folder / "cache.csv").read_bytes() == (folder / "cache.bak.csv").read_bytes()
    times = {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    cached = demo.run(["--resume"])
    assert len(fits) == 1 and cached["fits"] == cached["pending"] == 0
    record = provenance_store.read(Path(cached["manifest"]))
    assert record["state"] == "cached"
    assert provenance_store.verify(Path(first["manifest"]).parents[2], "strict")["attempts"] == 2
    assert demo.run(["--disable-provenance"])["manifest"] is None
    assert len(fits) == 1 and times == {p: p.stat().st_mtime_ns for p in folder.iterdir()}
    fresh = demo.run(["--fresh"])
    assert fresh["fits"] == 1 and len(fits) == 2 and fresh["directory"] != first["directory"]


@pytest.mark.parametrize("failure", ["truncated", "different", "symlink", "missing"])
def test_invalid_source_blocks_replay(home, monkeypatch, failure):
    args = ["--demo-profile", "wine"]
    result = demo.run(args)
    original = wine.SOURCE.read_bytes()
    path = home / "wine.data"
    if failure == "truncated":
        path.write_bytes(original[:-1])
    if failure == "different":
        path.write_bytes(b"3" + original[1:])
    if failure == "symlink":
        path.symlink_to(wine.SOURCE)
    monkeypatch.setattr(wine, "SOURCE", path)
    cache = Path(result["directory"]) / "cache.csv"
    prior = cache.read_bytes()
    with pytest.raises((ValueError, FileNotFoundError)):
        demo.run(args)
    assert cache.read_bytes() == prior


@pytest.mark.parametrize("file", ["fixture.json", "cache.csv", "predictions.json", "report.json"])
def test_invalid_result_blocks_reuse(home, file):
    args = ["--demo-profile", "wine"]
    path = Path(demo.run(args)["directory"]) / file
    path.write_bytes(b"[]")
    with pytest.raises(ValueError):
        demo.run(args)
    assert path.read_bytes() == b"[]"


@pytest.mark.parametrize("contents", [b"replacement", b"x" * 10783, wine.SOURCE.read_bytes().replace(b"\n", b"\r\n")])
def test_image_refuses_substituted_data(tmp_path, contents):
    root = tmp_path.resolve()
    policy = root / demo_container.POLICY
    policy.parent.mkdir()
    policy.write_text("**\n!examples/wine/wine.data\n")
    source = root / "examples/wine/wine.data"
    source.parent.mkdir(parents=True)
    source.write_bytes(contents)
    with pytest.raises(ValueError, match="Wine dataset checksum"):
        demo_container.context(root)
