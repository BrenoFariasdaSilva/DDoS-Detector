"""Compare a bounded shortlist of domain-accepted candidates on real validation."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.synthetic_class_consistency import validate_synthetic_class_labels
from utils.synthetic_utility import LabeledPopulation, evaluate_validation_utility, reference_estimators
from utils.synthetic_validation_inputs import read_validation_csv, validation_overlap
from utils.wgangp_distribution_quality import distribution_quality, quality_sample_indices
from utils.wgangp_training_identity import source_revision, stable_source_digest

VALIDATION_POLICIES = ("utility_v1", "distribution_v1", "diversity_v1", "class_consistency_v1", "hybrid_v2")


@dataclass(frozen=True)
class ValidationPolicy:
    kind: str
    training: Path
    validation: Path
    rows_per_class: int
    shortlist: int
    min_utility_delta: float
    min_class_delta: float
    max_inconsistent_fraction: float

    def identity(self) -> dict[str, Any]:
        """Bind the policy to exact data content instead of workstation paths."""
        return {
            "kind": self.kind,
            "training_sha256": stable_source_digest(self.training, source_revision(self.training)),
            "validation_sha256": stable_source_digest(self.validation, source_revision(self.validation)),
            "rows_per_class": self.rows_per_class,
            "shortlist": self.shortlist,
            "min_utility_delta": self.min_utility_delta,
            "min_class_delta": self.min_class_delta,
            "max_inconsistent_fraction": self.max_inconsistent_fraction,
        }


def resolve_validation_policy(value: Any) -> ValidationPolicy | None:
    """Require explicit training and validation paths for every adaptive strategy."""
    if value is None:
        return None
    if not isinstance(value, dict) or value.get("policy") not in VALIDATION_POLICIES:
        raise ValueError(f"Candidate validation policy must be one of {', '.join(VALIDATION_POLICIES)}")
    if not value.get("real_training") or not value.get("real_validation"):
        raise ValueError("Candidate selection requires real_training and real_validation files")
    training = Path(value["real_training"])
    validation = Path(value["real_validation"])
    if training.samefile(validation) or stable_source_digest(
        training, source_revision(training)
    ) == stable_source_digest(validation, source_revision(validation)):
        raise ValueError("Candidate validation requires separate real training and validation files")
    rows = value.get("rows_per_class", 512)
    shortlist = value.get("shortlist", 3)
    utility_floor = float(value.get("min_weighted_f1_delta", 0))
    class_floor = float(value.get("min_class_f1_delta", -0.05))
    mismatch_ceiling = float(value.get("max_inconsistent_fraction", 0.25))
    if type(rows) is not int or not 20 <= rows <= 4096 or type(shortlist) is not int or not 1 <= shortlist <= 8:
        raise ValueError("Candidate validation requires 20–4096 rows per class and 1–8 shortlisted candidates")
    if not -1 <= class_floor <= 1 or not -1 <= utility_floor <= 1 or not 0 <= mismatch_ceiling <= 1:
        raise ValueError("Candidate validation metric limits are outside their supported ranges")
    return ValidationPolicy(
        value["policy"], training, validation, rows, shortlist, utility_floor, class_floor, mismatch_ceiling
    )


def choose_validation_candidate(
    accepted: list[tuple],
    policy: ValidationPolicy,
    features: list[str],
    label: str,
    generated_label: str,
    *,
    seed: int,
) -> tuple[tuple, dict]:
    """Rank only strict domain passers and enforce class-level validation floors before selection."""
    if not accepted:
        raise ValueError("No domain-valid complete candidates are available for validation selection")
    cap = policy.rows_per_class
    identity = policy.identity()
    x, y, training = read_validation_csv(policy.training, features, label, rows_per_class=cap, seed=seed)
    vx, vy, validation = read_validation_csv(policy.validation, features, label, rows_per_class=cap, seed=seed)
    if training["csv_sha256"] == validation["csv_sha256"]:
        raise ValueError("Candidate validation duplicates training data")
    if (training["csv_sha256"], validation["csv_sha256"]) != (
        identity["training_sha256"],
        identity["validation_sha256"],
    ):
        raise ValueError("Candidate validation sources changed during selection")
    overlap = validation_overlap(policy.training, features, training["csv_sha256"], vx)
    classes = np.unique(y)
    if len(classes) < 2 or not np.array_equal(classes, np.unique(vy)):
        raise ValueError("Candidate validation needs every real training class in real validation")
    reference = reference_estimators(["Logistic Regression"])
    scaler = StandardScaler().fit(x)
    fit = LabeledPopulation(scaler.transform(x), y)
    test = LabeledPopulation(scaler.transform(vx), vy)
    evidence = []
    ranked = []
    for entry in sorted(accepted, key=lambda item: (item[0], item[1]))[: policy.shortlist]:
        _, attempt, path, _ = entry
        # Paths refer solely to snapshots created by the enclosing generation recovery workspace.
        frame = pd.read_pickle(path)
        labels = frame[generated_label].astype(str).to_numpy()
        if not np.array_equal(classes, np.unique(labels)):
            raise ValueError("Candidate labels do not match the validation class vocabulary")
        rng = np.random.default_rng(seed)
        rows = []
        for class_label in classes:
            positions = np.flatnonzero(labels == class_label)
            rows.append(positions[quality_sample_indices(len(positions), cap, rng)])
        positions = np.sort(np.concatenate(rows))
        sx = frame.iloc[positions][features].to_numpy(dtype=float)
        sy = labels[positions]
        del frame
        fake = LabeledPopulation(scaler.transform(sx), sy)
        metrics = evaluate_validation_utility(
            fit,
            fake,
            test,
            estimators=reference,
            seed=seed,
            max_rows_per_class=cap,
            max_validation_rows_per_class=cap,
        )["classifiers"]["Logistic Regression"]
        baseline, augmented = metrics["TRTR"], metrics["TR+STR"]
        utility = augmented["weighted_f1"]
        utility_delta = utility - baseline["weighted_f1"]
        worst_class = min(augmented["per_class"][name]["f1"] - baseline["per_class"][name]["f1"] for name in classes)
        consistency = validate_synthetic_class_labels((x, y), (vx, vy), (sx, sy), seed=seed)
        worst_mismatch = max(item["inconsistent_fraction"] for item in consistency["classes"].values())
        coverage = fidelity = None
        if policy.kind in {"distribution_v1", "diversity_v1", "hybrid_v2"}:
            diagnostics = [
                distribution_quality(
                    test.X[vy == name],
                    fake.X[sy == name],
                    features,
                    sample_rows=cap,
                    pairwise_rows=min(256, cap),
                    seed=seed,
                    standardize_geometry=False,
                )["joint"]
                for name in classes
            ]
            if any(item.get("status") != "measured" for item in diagnostics):
                raise ValueError("Candidate validation needs measurable coverage for every class")
            coverage = min(item["beta_recall_centroid_balls"][-1] for item in diagnostics)
            fidelity = 1 / (1 + max(item["mmd_squared_biased_rbf"] for item in diagnostics))
        eligible = (
            utility_delta >= policy.min_utility_delta
            and worst_class >= policy.min_class_delta
            and worst_mismatch <= policy.max_inconsistent_fraction
        )
        score = {
            "utility_v1": utility,
            "distribution_v1": fidelity,
            "diversity_v1": coverage,
            "class_consistency_v1": 1 - worst_mismatch,
            "hybrid_v2": (
                None if coverage is None or fidelity is None else 0.65 * utility + 0.175 * (coverage + fidelity)
            ),
        }[policy.kind]
        assert score is not None
        evidence.append(
            {
                "attempt": attempt,
                "eligible": eligible,
                "utility": utility,
                "utility_delta": utility_delta,
                "worst_class_f1_delta": worst_class,
                "worst_class_inconsistent_fraction": worst_mismatch,
                "worst_class_coverage": coverage,
                "worst_class_fidelity": fidelity,
                "score": score,
            }
        )
        if eligible:
            ranked.append((score, -attempt, entry))
    if not ranked:
        raise ValueError("No shortlisted candidate passed the configured class-consistency and class-utility floors")
    return max(ranked, key=lambda item: item[:2])[2], {
        "policy": policy.kind,
        "policy_identity": identity,
        "real_training": training,
        "real_validation": validation,
        "overlap": overlap,
        "shortlist": evidence,
    }
