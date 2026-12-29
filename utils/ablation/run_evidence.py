"""Join immutable output digests to run evidence without opening any training input."""

from dataclasses import replace

from utils.provenance_options import Settings
from utils.stacking.statistics_analysis import text
from utils.stacking.statistics_identity import token

from .manifest_index import Index
from .matching import training_count_matches
from .observations import Audit, Result
from .readers import Artifact


def _summary(records: tuple[dict, ...], errors: tuple[str, ...], strict: bool) -> dict:
    """Collapse a run only when all observed inputs and partitions are unambiguous."""
    proof = dict(fingerprint=token([records, errors, strict]), strict=strict)
    if errors:
        return dict(proof, issue="Incomplete provenance inventory")
    if len(records) != 1:
        return dict(proof, issue="Multiple attempts observed this output" if records else "No matching output digest")
    record = records[0]
    if record["cache_hits"] or record["state"] == "cached":
        return dict(proof, issue="Cache lookup cannot establish original training")
    if not record["_complete"] or record["state"] != "completed":
        return dict(proof, issue="Incomplete run evidence")
    events = record["evidence"]
    sources = {e["sha256"] for e in events if e["role"] == "input"}
    splits = {token(e): e for e in events if e["role"] in ("holdout", "validation")}
    if len(sources) != 1 or len(splits) != 1:
        return dict(proof, issue="Run lacks a unique source and evaluation split")
    split = next(iter(splits.values()))
    evaluation = record["effective"].get("evaluation", {})
    base = evaluation.get("random_state") if isinstance(evaluation, dict) else None
    if split.get("seed") is None or type(base) is not int or not 0 <= base < 2**32:
        return dict(proof, issue="Missing split seed or effective run settings")
    return dict(
        proof,
        attempt=record["attempt_id"],
        source=next(iter(sources)),
        split=split,
        settings=token(record["effective"]),
        base_seed=base,
    )


def attach(items: list[Artifact], index: Index, settings: Settings) -> list[Artifact]:
    """Bind only evidence for the decoded bytes, including archived copies."""
    if not settings.enabled:
        return items
    output = []
    summaries: dict[tuple, dict] = {}
    strict = settings.policy == "strict"
    for item in items:
        if item.kind in {"cache", "consolidated", "evaluation"}:
            records = index.lookup(item.digest)
            if records or index.errors or strict:
                key = tuple((record["logical_id"], record["attempt_id"]) for record in records)
                if key not in summaries:
                    summaries[key] = _summary(records, index.errors, strict)
                item = replace(item, run_evidence=summaries[key])
        output.append(item)
    return output


def _check(row: dict, proof: dict) -> tuple[str, str]:
    """A file observation alone cannot supply missing row membership in a cumulative export."""
    if "issue" in proof:
        return "unknown", proof["issue"]
    attempt = text(row.get("provenance_attempt_id"))
    if attempt and attempt != proof["attempt"]:
        return "conflict", "Row refers to another provenance attempt"
    split = proof["split"]
    train, test = split["train"], split["test"]
    run = row.get("experiment_run")
    if not run:
        return "unknown", "Missing run for seed verification"
    # Mirror stacking.derive_experiment_run_seed without importing the training runtime.
    base = proof["base_seed"]
    expected_seed = base if run == 1 else (base + run - 1) % (2**32 - 1)
    if split["seed"] != expected_seed:
        return "conflict", "Split seed disagrees with the run and evaluation settings"
    fields = {
        "dataset_sha256": proof["source"],
        "train_indices_sha256": train["sha256"],
        "test_indices_sha256": test["sha256"],
    }
    controls = {
        "run_settings_sha256": proof["settings"],
        "split_counts_sha256": token([train["count"], test["count"]]),
    }
    for name, expected in (fields | controls).items():
        if text(row.get(name)) and text(row[name]).lower() != expected:
            return "conflict", f"Run disagrees with {name}"
    if train["sha256"] == test["sha256"]:
        return "conflict", "Run repeats the training membership for evaluation"
    for name in ("seed", "random_state", "random_seed", "split_seed"):
        if text(row.get(name)) and text(row[name]) != str(split["seed"]):
            return "conflict", "Run disagrees with the recorded seed"
    if not row.get("n_samples_test"):
        return "unknown", "Missing evaluation count"
    if row["n_samples_test"] != test["count"]:
        return "conflict", "Evaluation count differs from the recorded split"
    count = row.get("n_samples_train")
    if not count:
        return "unknown", "Missing training count"
    augmented = bool(row.get("augmentation_ratio"))
    if (augmented and not training_count_matches(train["count"], row)) or (not augmented and count != train["count"]):
        return "conflict", "Training count differs from the recorded split"
    population = text(row.get("evaluation_population")).casefold()
    if population not in {"real_test", "test", "real_validation", "validation"}:
        return "unknown", "Unspecified evaluation partition"
    if population.endswith("validation") != (split["role"] == "validation"):
        return "conflict", "Evaluation role disagrees with the recorded split"
    if not attempt and any(not text(row.get(name)) for name in fields):
        return "unknown", "Output digest alone cannot bind a historical row to a split"
    if not attempt and not (text(row.get("seed")) or text(row.get("random_state"))):
        return "unknown", "Output digest alone cannot supply a historical seed"
    row.update(fields)
    if not text(row.get("seed")) and not text(row.get("random_state")):
        row["seed"] = split["seed"]
    row.update(controls)
    return "verified", "Output, source, split, counts, seed and run settings checked"


def validate(results: list[Result], artifacts: list[Artifact]) -> list[Audit]:
    """Check every origin after deduplication, before comparison or inference."""
    proofs = {a.digest: a.run_evidence for a in artifacts if a.run_evidence}
    audit = []
    for result in results:
        if all(o.role == "evaluation" for o in result.origins) and not result.row.get("execution_mode"):
            continue
        matches = [proofs[o.digest] for o in result.origins if o.digest in proofs]
        if not matches:
            if text(result.row.get("provenance_attempt_id")):
                reason = "Explicit provenance attempt has no verified output binding"
                result.row.update(_run_status="unknown", _run_reason=reason)
                audit.append(Audit(result.identity, "run_unknown", result.origins, reason))
            continue
        proof = matches[0]
        if any(p != proof for p in matches) or len(matches) != len(result.origins):
            status, reason = "unknown", "Multiple origins lack common run evidence"
        else:
            status, reason = _check(result.row, proof)
        if proof["strict"] and status != "verified":
            raise ValueError(f"Strict provenance requires verified output evidence. {reason}")
        result.row.update(_run_status=status, _run_reason=reason)
        audit.append(Audit(result.identity, "run_" + status, result.origins, reason))
    return audit
