"""Rank evaluated WGAN-GP checkpoints independently of training recovery."""

from dataclasses import dataclass
from math import isfinite
from typing import Any, Sequence


@dataclass(frozen=True)
class CheckpointEvidence:
    """Validation evidence for one immutable checkpoint."""

    epoch: int
    checkpoint_sha256: str
    real_validation_sha256: str
    domain_accepted: bool
    fidelity: float
    diversity: float
    utility: float
    smallest_class_delta: float


def rank_checkpoints(
    candidates: Sequence[CheckpointEvidence],
    *,
    configured_final_epoch: int,
    baseline_utility: float,
    weights: tuple[float, float, float] = (1, 1, 1),
    min_fidelity: float = 0,
    min_diversity: float = 0,
    min_utility_delta: float = 0,
    min_class_delta: float = -0.05,
) -> dict:
    """Select only domain-valid candidates that pass predeclared validation floors."""
    if not candidates or configured_final_epoch < 1:
        raise ValueError("Provide evaluated checkpoints and a positive configured final epoch")
    if len(weights) != 3 or any(not isfinite(weight) or weight < 0 for weight in weights) or not max(weights):
        raise ValueError("Provide three finite nonnegative weights with positive total weight")
    if (
        any(not 0 <= value <= 1 for value in (baseline_utility, min_fidelity, min_diversity))
        or not -1 <= min_utility_delta <= 1
        or not -1 <= min_class_delta <= 1
    ):
        raise ValueError("Validation score floors must be in [0, 1] and delta floors in [-1, 1]")
    if len({candidate.epoch for candidate in candidates}) != len(candidates):
        raise ValueError("Checkpoints must have distinct epochs")
    populations = {candidate.real_validation_sha256 for candidate in candidates}
    if len(populations) != 1 or not next(iter(populations)):
        raise ValueError("Every checkpoint must be evaluated against the same identified real validation population")

    decisions: list[dict[str, Any]] = []
    scaled_weights = tuple(weight / max(weights) for weight in weights)
    total_weight = sum(scaled_weights)
    for candidate in sorted(candidates, key=lambda item: item.epoch):
        scores = candidate.fidelity, candidate.diversity, candidate.utility
        if (
            not 1 <= candidate.epoch <= configured_final_epoch
            or not candidate.checkpoint_sha256
            or any(not 0 <= value <= 1 for value in scores)
            or not -1 <= candidate.smallest_class_delta <= 1
        ):
            raise ValueError(f"Invalid validation evidence for epoch {candidate.epoch}")
        utility_delta = candidate.utility - baseline_utility
        rejected = [
            criterion
            for criterion, passed in (
                ("domain", candidate.domain_accepted),
                ("fidelity", candidate.fidelity >= min_fidelity),
                ("diversity", candidate.diversity >= min_diversity),
                ("utility", candidate.utility >= baseline_utility + min_utility_delta),
                ("per_class_utility", candidate.smallest_class_delta >= min_class_delta),
            )
            if not passed
        ]
        decisions.append(
            {
                "epoch": candidate.epoch,
                "checkpoint_sha256": candidate.checkpoint_sha256,
                "fidelity": candidate.fidelity,
                "diversity": candidate.diversity,
                "utility": candidate.utility,
                "utility_delta": utility_delta,
                "smallest_class_delta": candidate.smallest_class_delta,
                "rejected": rejected,
                "score": sum(
                    weight / total_weight * score for weight, score in zip(scaled_weights, scores, strict=True)
                ),
            }
        )
    eligible = [decision for decision in decisions if not decision["rejected"]]

    def best(key: str) -> int | None:
        return max(eligible, key=lambda item: (item[key], -item["epoch"]))["epoch"] if eligible else None

    return {
        "schema_version": 1,
        "real_validation_sha256": next(iter(populations)),
        "latest_evaluated_epoch": decisions[-1]["epoch"],
        "configured_final_epoch": configured_final_epoch,
        "best_fidelity_epoch": best("fidelity"),
        "best_utility_epoch": best("utility"),
        "best_overall_epoch": best("score"),
        "decisions": decisions,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Compare generated checkpoint candidates on one explicitly supplied real validation population."""
    import argparse
    from itertools import combinations
    import json
    from pathlib import Path

    import numpy as np
    from sklearn.preprocessing import StandardScaler

    from utils.synthetic_integrity import validate_population
    from utils.synthetic_class_consistency import validate_synthetic_class_labels
    from utils.synthetic_utility import (
        TABULAR_CLASSIFIERS,
        LabeledPopulation,
        evaluate_validation_utility,
        reference_estimators,
    )
    from utils.synthetic_validation_inputs import infer_training_features, read_validation_csv, validation_overlap
    from utils.wgangp_distribution_quality import distribution_quality
    from utils.wgangp_training_identity import source_revision, stable_source_digest

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--real-training", type=Path, required=True)
    parser.add_argument("--real-validation", type=Path, required=True)
    parser.add_argument("--candidate", action="append", nargs=3, required=True, metavar=("EPOCH", "CHECKPOINT", "CSV"))
    parser.add_argument("--final-epoch", type=int, required=True)
    parser.add_argument("--interval", type=int, default=1, help="Checkpoint evaluation interval in epochs")
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--rows-per-class", type=int, default=512)
    parser.add_argument("--pairwise-rows", type=int, default=256)
    parser.add_argument("--classifier", choices=TABULAR_CLASSIFIERS, default="Logistic Regression")
    parser.add_argument("--label-column", default="Label")
    parser.add_argument("--feature", action="append", help="Ordered predictor (repeatable)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--weights", nargs=3, type=float, default=(1, 1, 1))
    parser.add_argument("--min-fidelity", type=float, default=0)
    parser.add_argument("--min-diversity", type=float, default=0)
    parser.add_argument("--min-utility-delta", type=float, default=0)
    parser.add_argument("--min-class-delta", type=float, default=-0.05)
    parser.add_argument("--output", type=Path, required=True, help="Write a new JSON report")
    args = parser.parse_args(argv)
    try:
        requested = [(int(epoch), Path(checkpoint), Path(csv)) for epoch, checkpoint, csv in args.candidate]
        if not 1 <= len(requested) <= args.max_candidates or args.interval < 1:
            raise ValueError("Provide a positive evaluation interval and a bounded number of candidates")
        if any(epoch % args.interval and epoch != args.final_epoch for epoch, _, _ in requested):
            raise ValueError("Candidate epochs must follow the evaluation interval or be the final epoch")
        if not 2 <= args.pairwise_rows <= 2048 or args.rows_per_class < 2:
            raise ValueError("Require at least two rows per class and between 2 and 2048 pairwise rows")
        if args.output.exists():
            raise ValueError(f"Output already exists: {args.output}")
        population_paths = [args.real_training, args.real_validation, *(csv for _, _, csv in requested)]
        if any(first.samefile(second) for first, second in combinations(population_paths, 2)):
            raise ValueError("Provide separate input files for all population roles and candidate checkpoints")
        features = tuple(args.feature or infer_training_features(args.real_training, args.label_column))
        seeds = np.random.SeedSequence(args.seed).generate_state(3).tolist()

        def read(path: Path, seed: int):
            return read_validation_csv(path, features, args.label_column, rows_per_class=args.rows_per_class, seed=seed)

        x, y, training_source = read(args.real_training, seeds[0])
        validation_x, validation_y, validation_source = read(args.real_validation, seeds[1])
        if training_source["csv_sha256"] == validation_source["csv_sha256"]:
            raise ValueError("Checkpoint validation duplicates training data")
        overlap = validation_overlap(args.real_training, features, training_source["csv_sha256"], validation_x)
        classes = np.unique(y)
        if not np.array_equal(classes, np.unique(validation_y)):
            raise ValueError("Real validation must cover the real training classes")
        scaler = StandardScaler().fit(x)
        training = LabeledPopulation(scaler.transform(x), y)
        validation = LabeledPopulation(scaler.transform(validation_x), validation_y)
        estimators = reference_estimators([args.classifier])

        candidates = []
        details: dict[int, Any] = {}
        baseline = 0.0
        quota = None
        quality_policy = None
        for epoch, checkpoint, csv_path in requested:
            checkpoint_digest = stable_source_digest(checkpoint, source_revision(checkpoint))
            synthetic_x, synthetic_y, population = read(csv_path, seeds[2])
            manifest = json.loads(csv_path.with_suffix(".provenance.json").read_text(encoding="utf-8"))
            binding = manifest["population"]
            report_path = csv_path.with_suffix(".quality.json")
            quality_bytes = report_path.read_bytes()
            from hashlib import sha256

            if (
                binding.get("version") != 1
                or binding.get("generator_identity_kind") != "checkpoint_bytes"
                or binding.get("generator_epoch") != epoch
                or binding.get("generator_sha256") != checkpoint_digest
                or binding.get("sha256") != population["csv_sha256"]
                or binding.get("quality_report_sha256") != sha256(quality_bytes).hexdigest()
            ):
                raise ValueError(f"Candidate at epoch {epoch} lacks matching checkpoint, CSV and quality evidence")
            if population["csv_sha256"] in (training_source["csv_sha256"], validation_source["csv_sha256"]):
                raise ValueError("Synthetic candidate duplicates an original population")
            training_input = manifest.get("training_input_population", {})
            if (
                "generation_source_sha256" in binding
                and binding["generation_source_sha256"] != training_source["csv_sha256"]
            ):
                raise ValueError("Generation reference differs from real training")
            if not isinstance(training_input, dict) or (
                "source_sha256" in training_input and training_input["source_sha256"] != training_source["csv_sha256"]
            ):
                raise ValueError("Generator training source disagrees with the reference population")
            validate_population(csv_path, manifest)
            quality = json.loads(quality_bytes)
            policy = quality.get("quality_policy_sha256")
            if not policy or quality_policy not in (None, policy):
                raise ValueError("All candidates must use the same domain quality policy")
            quality_policy = policy
            counts = population["selected_rows_per_class"]
            if quota not in (None, counts) or set(counts) != set(classes) or min(counts.values()) < 2:
                raise ValueError("Candidate populations must supply the same evaluation quotas for every class")
            quota = counts
            synthetic = LabeledPopulation(scaler.transform(synthetic_x), synthetic_y)
            comparison = evaluate_validation_utility(
                training,
                synthetic,
                validation,
                estimators=estimators,
                seed=args.seed,
                max_rows_per_class=args.rows_per_class,
                max_validation_rows_per_class=args.rows_per_class,
                workers=args.workers,
            )["classifiers"][args.classifier]
            control, augmented = comparison["TRTR"], comparison["TR+STR"]
            baseline = control["weighted_f1"]
            deltas = [augmented["per_class"][label]["f1"] - item["f1"] for label, item in control["per_class"].items()]
            diagnostics = {
                label: distribution_quality(
                    validation.X[validation_y == label],
                    synthetic.X[synthetic_y == label],
                    features,
                    sample_rows=args.rows_per_class,
                    pairwise_rows=args.pairwise_rows,
                    seed=args.seed,
                    standardize_geometry=False,
                )["joint"]
                for label in classes
            }
            if any(item.get("status") != "measured" for item in diagnostics.values()):
                raise ValueError("Statistical validation requires at least two finite observations per class")
            discrepancy = max(item["mmd_squared_biased_rbf"] for item in diagnostics.values())
            coverage = min(item["beta_recall_centroid_balls"][-1] for item in diagnostics.values())
            candidates.append(
                CheckpointEvidence(
                    epoch,
                    checkpoint_digest,
                    validation_source["csv_sha256"],
                    quality.get("accepted") is True and quality.get("invalid_feature_values") == 0,
                    1 / (1 + discrepancy),
                    coverage,
                    augmented["weighted_f1"],
                    min(deltas),
                )
            )
            details[epoch] = {
                "population": population,
                "training_source": "matched" if training_input.get("source_sha256") else "unknown",
                "utility": comparison,
                "distribution_by_class": diagnostics,
                "class_consistency": validate_synthetic_class_labels(
                    (x, y),
                    (validation_x, validation_y),
                    (synthetic_x, synthetic_y),
                    seed=args.seed,
                    workers=args.workers,
                ),
            }
        result = rank_checkpoints(
            candidates,
            configured_final_epoch=args.final_epoch,
            baseline_utility=baseline,
            weights=tuple(args.weights),
            min_fidelity=args.min_fidelity,
            min_diversity=args.min_diversity,
            min_utility_delta=args.min_utility_delta,
            min_class_delta=args.min_class_delta,
        )
        result.update(
            policy="worst_class_mmd_and_coverage_with_weighted_f1_v1",
            domain_quality_policy=quality_policy,
            seed=args.seed,
            classifier=args.classifier,
            features=list(features),
            training=training_source,
            validation=validation_source,
            overlap=overlap,
            candidate_evidence=details,
        )
        serialized = json.dumps(result, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8") as stream:
            stream.write(serialized + "\n")
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
