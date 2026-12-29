"""Check training selection contracts using generated classroom measurements."""

import numpy as np
import pandas as pd
import pytest

import stacking
from utils import selection_evidence as evidence
from utils.selection_evidence import SelectionConflict
from utils.stacking.extra_trees_resolution import ranking_scope
from utils.stacking.selection_validation import inspect_import, split


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(stacking, "send_exception_via_telegram", lambda *a: None)


@pytest.fixture
def dataset(tmp_path):
    source = tmp_path / "measurements.csv"
    frame = pd.DataFrame(dict(x=range(40), y=np.arange(40) % 7, label=["low", "high"] * 20))
    frame.to_csv(source, index=False)
    return source, frame


def table(source, method, name, scoped=False):
    root = source.parent / "Feature_Analysis" / method
    if scoped:
        root = evidence.training_directory(root, source)
    root.mkdir(parents=True, exist_ok=True)
    return root / name


def test_only_training_scores_determine_choices(dataset):
    source, _ = dataset
    pca = table(source, "PCA", "PCA_Results.csv")
    ga = table(source, "Genetic_Algorithm", "Genetic_Algorithm_Results.csv")
    for a, b in [(0, 1), (1, 0)]:
        pca.write_text(
            "n_components,cv_f1_score,test_f1_score,test_fnr,test_fpr,explained_variance\n"
            f"2,.5,{b},0,0,.9\n1,.95,{a},1,1,.7\n"
        )
        ga.write_text(f'best_features,cv_f1_score,test_f1_score\n["x"],.95,{a}\n["y"],.5,{b}\n')
        assert stacking.extract_principal_component_analysis_features(source, config={}) == 1
        assert stacking.extract_genetic_algorithm_features(source, config={}) == ["x"]
    pca.write_text("n_components,cv_f1_score\n2,.8\n1,.8\n")
    assert stacking.extract_principal_component_analysis_features(source, config={}) == 1
    ga.write_text('best_features,test_f1_score\n["x"],.1\n["y"],.9\n')
    with pytest.raises(SelectionConflict, match="CV metric"):
        stacking.locate_and_verify_artifacts(source, config={})


@pytest.mark.parametrize("row", ["1,nan", "2,inf", "1.5,.7", "-1,.9", "2,.8\n2,.2"])
def test_invalid_components(dataset, row):
    source, _ = dataset
    table(source, "PCA", "PCA_Results.csv").write_text("n_components,cv_f1_score\n" + row)
    with pytest.raises(SelectionConflict):
        stacking.extract_principal_component_analysis_features(source, config={})


@pytest.mark.parametrize(
    "train,test", [([1, 2], [2]), ([1, 1], [3]), ([5], [7, 7]), ([], [0]), ([-1], [1]), ([1.2], [5])]
)
def test_invalid_membership(train, test):
    with pytest.raises(SelectionConflict):
        evidence.membership(train, test)


def test_strict_compatibility_and_changed_inputs(dataset):
    source, frame = dataset
    path = table(source, "PCA", "PCA_Results.csv")
    path.write_text("n_components,cv_f1_score\n2,.9\n")
    strict = {"provenance": {"enabled": False, "policy": "strict"}}
    extract = stacking.extract_principal_component_analysis_features
    assert extract(source, config={}) == 2
    with pytest.raises(SelectionConflict, match="requires"):
        extract(source, config=strict)
    assert extract(source, config=dict(strict, stacking={"feature_sets_config": {"use_pca": False}})) is None
    corrected = table(source, "PCA", path.name, scoped=True)
    corrected.write_text("n_components,cv_f1_score\n1,.8\n")
    with pytest.raises(SelectionConflict, match="requires"):
        extract(source, config={})
    train, test = split(frame, {})
    record = evidence.build("pca", source, "label", ["x", "y"], train, test, 42)
    evidence.publish(corrected, record)
    assert evidence.matches(corrected, record)
    with ranking_scope("separate_files") as imports:
        assert extract(source, config=strict) == 1
    imports.validate(frame, {})
    with pytest.raises(SelectionConflict, match="predictors"):
        imports.validate(frame[["y", "x", "label"]], {})
    with pytest.raises(SelectionConflict, match="row order"):
        imports.validate(frame.iloc[::-1], {})
    with pytest.raises(SelectionConflict, match="seed"):
        extract(source, config={"evaluation": {"random_state": 17}})
    source.write_text("changed")
    with pytest.raises(SelectionConflict, match="identity"):
        extract(source, config={})
    corrected.write_text("changed")
    with pytest.raises(SelectionConflict, match="changed"):
        extract(source, config={})
    evidence.receipt(corrected).write_bytes(b"\xff")
    with pytest.raises(SelectionConflict, match="Invalid"):
        evidence.read(corrected)
    assert path.read_text().endswith("2,.9\n")


def test_combined_scope_and_order(dataset, tmp_path):
    source, frame = dataset
    other = tmp_path / "other.csv"
    other.write_text("x,y,label\n3,7,high\n")
    artifact = tmp_path / "ranking.csv"
    artifact.write_text("ranked")
    train, test = split(frame, {})
    record = evidence.build("extra_trees", [source, other], "label", ["x", "y"], train, test, 42)
    evidence.publish(artifact, record)
    for paths in [[source, source], [other, source], [other]]:
        with pytest.raises(SelectionConflict, match="identity"):
            inspect_import(artifact, "extra_trees", source, {}, (True, paths, {}))
    with pytest.raises(SelectionConflict, match="duplicate"):
        evidence.build("pca", [source, source], "label", ["x"], train, test, 42)


def test_mask_does_not_see_held_out_only_variation(dataset):
    _, frame = dataset
    train, test = split(frame, {})
    frame.insert(0, "constant", 0)
    for value in [0, 100]:
        current = frame.copy()
        current.loc[test, "constant"] = value
        cleaned = stacking.preprocess_dataframe(current, config={})
        assert list(cleaned) == ["x", "y", "label"]
        assert len(cleaned) == len(train) + len(test)


@pytest.mark.parametrize("selection", [["x", "x"], ["x", "label"], ["absent"]])
def test_never_shrink_an_imported_projection(selection):
    with pytest.raises(SelectionConflict):
        stacking.sanitize_and_verify_feature_selections(selection, None, None, ["x", "y"], config={})


@pytest.mark.parametrize("combined", [True, False])
def test_extra_trees_round_trip(dataset, monkeypatch, combined):
    import extratrees

    monkeypatch.setattr(extratrees, "send_telegram_notice", lambda *a, **kw: None)
    monkeypatch.delenv(extratrees.SUPERVISED_ENV, raising=False)
    source, frame = dataset
    settings = extratrees.get_default_config()
    settings["extra_trees"]["model"].update(n_estimators=3, n_jobs=1)
    settings["extra_trees"]["cross_validation"]["n_folds"] = 2
    settings["execution"]["combined_files"] = combined
    other = source.with_name("other.csv")
    second = frame.iloc[:20].copy()
    second.loc[2, "x"] = np.nan
    second.to_csv(other, index=False)
    paths = [source, other]
    config = {"provenance": {"policy": "strict"}}
    extratrees.run_extra_trees_feature_selection(settings, str(source.parent if combined else source))
    if combined:
        frames = [
            (str(path), stacking.preprocess_dataframe(df, False, config=config), "label", ["x", "y"], "low")
            for path, df in zip(paths, [frame, second])
        ]
        clean, _ = stacking.concat_files_into_combined_files_df(frames, ["x", "y"], {"low", "high"}, config)
    else:
        clean = stacking.preprocess_dataframe(frame, config=config)
    with ranking_scope("combined_files" if combined else "separate_files", paths) as imports:
        names = stacking.extract_extra_trees_features(str(source), config=config)
    assert names is not None
    assert set(names) == {"x", "y"}
    imports.validate(clean, config)
    if not combined:
        for candidate in (second, frame.iloc[::-1]):
            candidate.to_csv(other, index=False)
            with pytest.raises(SelectionConflict, match="prove disjointness"):
                stacking.extract_extra_trees_features(str(other), config=config)
        frame.assign(x=frame.x + 1000).to_csv(other, index=False)
        with ranking_scope("separate_files") as transfer:
            assert stacking.extract_extra_trees_features(str(other), config={}) == names
            assert transfer["resolution"] == "sibling"
        other.write_bytes(source.read_bytes())
        with pytest.raises(SelectionConflict, match="overlaps"):
            stacking.extract_extra_trees_features(str(other), config={})


def test_forecast_never_reads_source(dataset, monkeypatch):
    from utils.stacking import selection_validation

    source, frame = dataset
    artifact = table(source, "PCA", "PCA_Results.csv", scoped=True)
    artifact.write_text("n_components,cv_f1_score\n2,.9\n")
    train, test = split(frame, {})
    evidence.publish(artifact, evidence.build("pca", source, "label", ["x", "y"], train, test, 42))
    monkeypatch.setattr(selection_validation, "file_digest", lambda _: pytest.fail("read raw source"))
    with ranking_scope("separate_files", forecast=True) as imports:
        assert stacking.extract_principal_component_analysis_features(source, config={}) == 2
        assert imports.unresolved == {"PCA Components"}


def test_current_rfe_name_and_repeated_ga_winners(dataset):
    source, frame = dataset
    artifact = table(source, "RFE", "RFE_Results.csv", scoped=True)
    artifact.write_text('top_features\n["x"]\n')
    train, test = split(frame, {})
    evidence.publish(artifact, evidence.build("rfe", source, "label", ["x", "y"], train, test, 42))
    assert stacking.extract_recursive_feature_elimination_features(source, config={}) == ["x"]
    ga = table(source, "Genetic_Algorithm", "Genetic_Algorithm_Results.csv")
    ga.write_text('run_index,best_features,cv_f1_score,test_f1_score\nbest,["x"],.2,.9\nbest,["y"],.8,.1\n')
    assert stacking.extract_genetic_algorithm_features(source, config={}) == ["y"]


@pytest.mark.parametrize("yaml,cli", [("strict", "compatibility"), ("compatibility", "strict")])
def test_import_policy_precedence(dataset, monkeypatch, yaml, cli):
    import sys

    source, _ = dataset
    path = source.with_suffix(".yaml")
    path.write_text(f"provenance: {{policy: {yaml}}}")
    settings = stacking.load_config_file(path)
    assert stacking.merge_configs(stacking.get_default_config(), settings, None)["provenance"]["policy"] == yaml
    monkeypatch.setattr(sys, "argv", ["stacking.py", "--provenance-policy", cli])
    config = stacking.merge_configs(stacking.get_default_config(), settings, stacking.parse_cli_args())
    assert config["provenance"]["policy"] == cli


@pytest.mark.parametrize("method", ["GA Features", "RFE Features", "Extra Trees Features", "PCA Components"])
def test_strict_ensemble_requires_independent_feature_choice(method, capsys):
    from utils.stacking.selection_validation import check_ensemble_projection

    strict = {"provenance": {"policy": "strict"}}
    check_ensemble_projection(method, {})
    assert "fixed before ensemble folds" in capsys.readouterr().out
    with pytest.raises(SelectionConflict, match="disable-stacking"):
        check_ensemble_projection(method, strict)
    check_ensemble_projection("Full Features", strict)


def test_strict_grid_checks_eligible_ensembles_before_dispatch():
    from utils.stacking.grid_planning import select_configured_grid

    def planned(skip):
        return select_configured_grid(
            [],
            [],
            [],
            True,
            {"provenance": {"policy": "strict"}},
            build_plan=lambda *_: [("GA Features", False, None, "StackingClassifier")],
            retain_ensemble=lambda plan, _: plan,
            apply_only=lambda plan, *_: (plan, {}),
            format_only_summary=str,
            apply_skip=lambda plan, *_: ([] if skip else plan, {}),
            get_run=lambda _: 1,
            warn=pytest.fail,
        )

    assert not planned(True).plan
    with pytest.raises(SelectionConflict, match="disable-stacking"):
        planned(False)


@pytest.mark.parametrize("warm", [True, False])
def test_strict_direct_evaluation_refuses_fixed_choice_before_cache(warm):
    from inspect import signature
    from utils.stacking.classifier_execution import run_stacking_evaluation_for_feature_set as evaluate

    args: dict[str, object] = {
        name: None for name, param in signature(evaluate).parameters.items() if param.default is param.empty
    }
    args.update(
        name="PCA Components", config={"provenance": {"policy": "strict"}}, cache_dict={"hit": 1} if warm else {}
    )
    with pytest.raises(SelectionConflict, match="disable-stacking"):
        evaluate(**args)
