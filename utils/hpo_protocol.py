"""Verify the tuning population and deterministic winner independently of run manifests."""

import json
import math
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from utils.hpo_features import FoldPlan, canonical, digest, file_digest, indices_digest


def _sample(train, y, fraction):
    if fraction is None:
        return train
    if type(fraction) not in (int, float) or not 0 < fraction <= 1:
        raise ValueError("Invalid HPO sample fraction")
    if fraction == 1:
        return train
    return train_test_split(train, test_size=fraction, random_state=42, stratify=y[train])[1]


def _same(actual, expected, role):
    values = np.asarray(actual)
    if values.dtype.kind not in "iu" or not np.array_equal(values, expected):
        raise ValueError(f"HPO {role} membership differs from the seeded training protocol")


def membership(data, row_ids, y, train, test, *, live=None):
    """Reconstruct ordered sample and folds, including gaps in the source CSV."""
    sample = _sample(train, y, data["sample_fraction"])
    if live is not None:
        _same(live.train, train, "training")
        _same(live.test, test, "holdout")
        _same(live.sample, sample, "tuning sample")
    if np.bincount(y[sample], minlength=len(data["classes"])).min() < 10:
        raise ValueError("HPO sample cannot support ten stratified folds")
    expected = FoldPlan(y[sample])
    actual = live.folds if live is not None else expected
    folds = []
    for (fit, validation), (a, b) in zip(expected, actual, strict=True):
        _same(a, fit, "fold training")
        _same(b, validation, "fold validation")
        folds.append([indices_digest(row_ids[sample[fit]]), indices_digest(row_ids[sample[validation]])])
    claims = {
        "seed": 42,
        "test_size": 0.2,
        "fold_count": len(folds),
        "clean_rows_sha256": indices_digest(row_ids),
        "train_rows_sha256": indices_digest(row_ids[train]),
        "test_rows_sha256": indices_digest(row_ids[test]),
        "sample_rows_sha256": indices_digest(row_ids[sample]),
        "folds_sha256": digest(folds),
    }
    for key, value in claims.items():
        if data.get(key) != value:
            raise ValueError(f"HPO membership conflict for {key}")
    return folds, len(sample)


def verify_search(dataset, representation):
    """Reject changed roles before opening the trial cache, including warm exports."""
    ids = dataset.X.index
    if not ids.is_unique or ids.dtype.kind not in "iu" or len(ids) != len(dataset.y):
        raise ValueError("Invalid HPO source row coordinates")
    if not set(representation.inputs).issubset(dataset.identity["predictors"]):
        raise ValueError("HPO representation includes non-predictors")
    train, test = train_test_split(np.arange(len(ids)), test_size=0.2, random_state=42, stratify=dataset.y)
    return membership(dataset.identity, ids.to_numpy(), dataset.y, train, test, live=dataset)[0]


def receipt_path(results, experiment):
    """Place the immutable selection record beside the existing table, outside its schema."""
    path = Path(results)
    receipt = path.with_name(path.name + ".selection") / (experiment + ".json")
    if receipt.is_symlink() or receipt.parent.is_symlink() or receipt.with_suffix(".lock").is_symlink():
        raise ValueError("Invalid HPO selection receipt path")
    return receipt


def selection(experiment, folds, scores):
    """Use grid order to break ties, identically for serial and scheduled searches."""
    if not scores or any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1 for v in scores):
        raise ValueError("Invalid HPO validation scores")
    return {
        "version": 1,
        "experiment": experiment,
        "roles": ["inner_fit", "inner_validation"],
        "folds": folds,
        "refit": "outer_train",
        "held_out_test_used": False,
        "budget": len(scores),
        "scores": scores,
        "winner": scores.index(max(scores)),
    }


def check_claims(record):
    """Even partial artifacts cannot contradict known score and holdout constraints."""
    value = record.get("best_cv_f1_score")
    if value not in (None, "") and (isinstance(value, bool) or not 0 <= float(value) <= 1):
        raise ValueError("Invalid HPO validation score")
    if str(record.get("held_out_test_used", "")).strip().lower() not in ("", "false", "0"):
        raise ValueError("HPO source reports holdout use in tuning")
    holdout = record.get("test_rows_sha256")
    if holdout and holdout in (record.get("train_rows_sha256"), record.get("sample_rows_sha256")):
        raise ValueError("HPO holdout overlaps tuning")
    for key in ("train_rows_sha256", "sample_rows_sha256", "test_rows_sha256", "source_sha256"):
        if record.get(key) and not re.fullmatch("[0-9a-f]{64}", str(record[key])):
            raise ValueError(f"Invalid HPO digest for {key}")


def check_legacy(row, config, source=None):
    """Do not infer independent evaluation from historical parameter tables."""
    if config.get("provenance", {}).get("policy") == "strict":
        raise ValueError("Strict policy requires verified HPO membership and winner")
    check_claims(row)
    if row.get("source_sha256"):
        if source is None or not Path(source).is_file() or file_digest(source) != row["source_sha256"]:
            raise ValueError("Historical HPO source digest mismatch")
    evaluation = config.get("evaluation", {})
    for key, default in (("random_state", 42), ("test_size", 0.2), ("seed", 42)):
        value = row.get(key)
        setting = "random_state" if key == "seed" else key
        if value not in (None, "") and float(value) != evaluation.get(setting, default):
            raise ValueError(f"Incompatible historical HPO {key}")
    print("[WARNING] Historical HPO tuning membership and winner unverified (compatibility mode)")


def verify_import(row, identity, folds, results, config):
    """Recompute the winner from validation scores without reading a fitted model."""
    exp = row["experiment_id"]
    for record in (row, identity, identity["dataset"]):
        check_claims(record)
    if row.get("best_cv_f1_score") in (None, ""):
        raise ValueError("Missing HPO validation score")
    for key in ("train_rows_sha256", "sample_rows_sha256", "test_rows_sha256", "folds_sha256"):
        if row.get(key) and row[key] != identity["dataset"].get(key):
            raise ValueError(f"HPO contradictory membership in {key}")
    grid = identity["ordered_grid"]
    transformer = {
        "scaler": "StandardScaler",
        "pca_solver": "full",
        "pca_whiten": False,
        "fit": "optimizer_rows_before_windows" if "sequence" in identity else "fold_train_then_outer_train",
    }
    if identity.get("scoring") != "mean_fold_weighted_f1" or identity.get("transformer") != transformer:
        raise ValueError("HPO scoring or preprocessing differs from the training protocol")
    path = receipt_path(results, exp)
    if not path.exists():
        if config.get("provenance", {}).get("policy") == "strict":
            raise ValueError("Strict policy requires an HPO winner receipt")
        print("[WARNING] Historical HPO folds reconstructed, winning trial unverified")
        return
    proof = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(proof, dict) or not isinstance(proof.get("scores"), list):
        raise ValueError("Invalid HPO winner receipt")
    expected = selection(exp, folds, proof["scores"])
    if (
        canonical(proof) != canonical(expected)
        or len(grid) != expected["budget"]
        or canonical(json.loads(row["best_params"])) != canonical(grid[expected["winner"]])
        or not math.isclose(float(row["best_cv_f1_score"]), max(proof["scores"]), rel_tol=1e-14, abs_tol=1e-15)
    ):
        raise ValueError("HPO winner or fold evidence contradicts the result")
