"""Keep descriptive analyses distinct across persisted scientific populations."""

import json
from hashlib import sha256

from utils.stacking.canonical_cache import metadata
from utils.stacking.cache_identity import scientific_parameters


def normalized(value, run=1, *, fixed=False):
    """Express derived run seeds relative to their base without collapsing different splits."""
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key in ("seed", "random_state") and not fixed and isinstance(item, int) and not isinstance(item, bool):
                result[key] = item - (run - 1)
            else:
                result[key] = normalized(item, run, fixed=fixed or key == "pca_policy")
        return result
    if isinstance(value, (tuple, list)):
        return [normalized(item, run, fixed=fixed) for item in value]
    return value


def payload(row):
    """Read the producer's provenance without claiming missing historical evidence."""
    proof = metadata(row)
    if proof is None:
        return None
    if proof["status"] == "verified":
        context = proof.get("context")
    elif proof["status"] in ("legacy_trusted", "migrated"):
        context = proof.get("scope")
    else:
        context = proof.get("available_evidence", {})
    if not isinstance(context, dict):
        raise ValueError("Missing scientific analysis context")
    return {"status": proof["status"], "context": normalized(context, int(row.get("experiment_run", 1)))}


def token(value):
    """Return deterministic grouping text without exposing source contents."""
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def persisted_value(row, name):
    """Normalize optional serialized configuration while retaining unavailable values."""
    value = row.get(name)
    if value is None or (isinstance(value, float) and value != value) or value == "":
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            pass
    if name == "hyperparameters" and isinstance(value, dict):
        value = scientific_parameters(value)
    return normalized(value, int(row.get("experiment_run", 1)))


def observation_variant(row):
    """Distinguish same-label observations before aggregating across logical runs."""
    return token(
        {
            "proof": payload(row),
            "features": persisted_value(row, "features_list"),
            "parameters": persisted_value(row, "hyperparameters"),
            "model": persisted_value(row, "model"),
            "training_samples": persisted_value(row, "n_samples_train"),
        }
    )


def cohort(row, dimension):
    """Hold known population and non-target settings fixed for one contrast."""
    proof = payload(row)
    if proof is None:
        return ""
    context = dict(proof["context"])
    if dimension == "Augmentation":
        # Each candidate population is compared to the shared original baseline.
        for key in ("synthetic", "allocation", "selection"):
            context.pop(key, None)
    if dimension == "Feature_Selection":
        context.pop("feature_basis", None)
        context.pop("pca_policy", None)
    if dimension == "Hyperparameters":
        context.pop("hpo_context", None)
        context.pop("hpo_legacy_context", None)
    result = {"status": proof["status"], "context": context}
    if dimension != "Feature_Selection":
        result["features"] = persisted_value(row, "features_list")
    if dimension not in ("Classifiers", "Hyperparameters"):
        result["parameters"] = persisted_value(row, "hyperparameters")
    return token(result)
