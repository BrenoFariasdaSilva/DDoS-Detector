"""Admit cached augmentation results without reloading training matrices."""

from hashlib import sha256
import json
import sys
from pathlib import Path

from utils.stacking.artifact_inputs import describe_source_bytes


class ScopedConfig(dict):
    """Local runtime metadata must not enter serialized settings or training identities."""

    synthetic_scope: dict

    def __reduce__(self):
        return dict, (dict(self),)


_MODE = "original_training_augmented_training"


def configure_exploration(config):
    """Separate this invocation's exploratory output from ordinary results and recovery.

    :param config: Merged runtime configuration, mutated after target and output overrides.
    :raises ValueError: If strict provenance requires an independent holdout.
    """
    if config.get("provenance", {}).get("policy") == "strict":
        raise ValueError("--allow-generator-holdout conflicts with strict provenance")
    settings = config["stacking"]
    settings["_allow_generator_holdout"] = True
    settings["results_dir"] = str(Path(settings.get("results_dir", "Stacking")) / "GeneratorHoldout")
    settings["model_export_base"] = str(Path(settings["results_dir"]) / "Models")
    filename = Path(settings.get("augmentation_comparison_filename", "Data_Augmentation_Comparison_Results.csv"))
    settings["augmentation_comparison_filename"] = str(filename.with_name("GeneratorHoldout-" + filename.name))
    print(
        "[WARNING] --allow-generator-holdout enabled. Exploratory results only. "
        "The generator may have seen the test rows. Scores may be optimistic.",
        file=sys.stderr,
    )


def scope(config, originals, samples):
    """Keep the current destination separate from other datasets and historical run snapshots."""
    return {
        "originals": [str(p) for p in originals],
        "samples": [str(p) for p in samples if p],
        "allow_generator_holdout": config.get("stacking", {}).get("_allow_generator_holdout", False),
        "strict": config.get("provenance", {}).get("policy") == "strict",
        "seed": int(config.get("evaluation", {}).get("random_state", 42)),
        "metadata_only": bool(config.get("execution", {}).get("cache_recovery_only")),
    }


def bind(config, originals, samples):
    """Bind only paths and existing policy during planning. Never open candidates here."""
    active = ScopedConfig(config)
    active.synthetic_scope = scope(config, originals, samples)
    return active


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _evidence(manifest):
    """Bind scientific evidence only. Exclude paths, timestamps and host details."""
    population = manifest.get("population", {})
    identity = manifest.get("identity", {})
    recovery = manifest.get("generation_quality_recovery") or {}
    if not all(isinstance(section, dict) for section in (population, identity, recovery)):
        raise ValueError("Invalid cached augmentation evidence")
    if "sha256" in manifest and _digest(identity) != manifest["sha256"]:
        raise ValueError("Cached generator identity digest changed")
    return _digest(
        {
            "target": manifest.get("generation_output_label_col"),
            "uniqueness": manifest.get("generation_uniqueness"),
            "training": manifest.get("training_input_population"),
            "legacy": manifest.get("training_population_has_legacy_history"),
            "validation": manifest.get("validation_source_sha256"),
            "adaptive": recovery.get("validation_selection"),
            "selection": manifest.get("generation_selection"),
            "settings": identity.get("settings"),
            "population": population,
        }
    )


def validated(config, originals, manifests, snapshots):
    """Store only small path-free evidence after successful source validation."""
    context = getattr(config, "synthetic_scope", None)
    if not context:
        return
    context["validated"] = {
        "version": 1,
        "strict": context["strict"],
        "seed": context["seed"],
        "originals": [describe_source_bytes(p)[2] for p in originals],
        "samples": [item["sha256"] for item in snapshots],
        "evidence": [_evidence(item) if item else None for item in manifests],
    }


def attach(row, config):
    """Reuse the existing non-estimator audit field without changing resume identities."""
    proof = getattr(config, "synthetic_scope", {}).get("validated")
    exploratory = config.get("stacking", {}).get("_allow_generator_holdout", False)
    if (not proof and not exploratory) or row.get("experiment_mode") != _MODE:
        return
    raw = row.get("hyperparameters")
    parameters = json.loads(raw) if isinstance(raw, str) else raw
    if not isinstance(parameters, dict):
        return
    audit = parameters.get("effective_training_configuration", {})
    if not isinstance(audit, dict):
        return
    audit = dict(audit)
    if proof:
        audit["synthetic_lineage"] = proof
    if exploratory:
        audit["generator_holdout_allowed"] = True
    updated = {**parameters, "effective_training_configuration": audit}
    row["hyperparameters"] = json.dumps(updated) if isinstance(raw, str) else updated


def _read(path):
    if path.is_symlink():
        raise ValueError("Unsafe synthetic cache sidecar")
    if not path.exists():
        return {}, None
    if not path.is_file():
        raise ValueError("Invalid synthetic cache sidecar")
    data = path.read_bytes()
    item = json.loads(data)
    if not isinstance(item, dict):
        raise ValueError("Invalid synthetic cache sidecar")
    return item, sha256(data).hexdigest()


def _unknown(context):
    reason = "Cached augmentation lacks verified source and holdout isolation"
    if context["strict"]:
        raise ValueError(reason)
    if not context.get("warned"):
        print(f"[WARNING] {reason}")
        context["warned"] = True


def admit(row, context):
    """Check matched rows only. A later manifest cannot certify an earlier fit."""
    if not context or row.get("experiment_mode") != _MODE:
        return
    from utils.stacking.synthetic_lineage import _check_references, allow_legacy_source

    parameters = row.get("hyperparameters") or {}
    if isinstance(parameters, str):
        parameters = json.loads(parameters)
    audit = parameters.get("effective_training_configuration") or {}
    proof = audit.get("synthetic_lineage") if isinstance(audit, dict) else None
    exploratory = context.get("allow_generator_holdout", False) and not context["strict"]
    marked = isinstance(audit, dict) and audit.get("generator_holdout_allowed") is True
    if marked != exploratory:
        raise ValueError("Cached generator holdout policy differs from this invocation")
    paths = context["samples"]
    originals = [Path(path).resolve() for path in context["originals"]]
    if proof is not None:
        if (
            not isinstance(proof, dict)
            or proof.get("version") != 1
            or proof.get("seed") != context["seed"]
            or not all(isinstance(proof.get(key), list) for key in ("samples", "evidence", "originals"))
            or len(proof["samples"]) != len(proof["evidence"])
        ):
            raise ValueError("Invalid cached augmentation lineage or split seed")
        if paths and len(proof["samples"]) != len(paths):
            raise ValueError("Cached augmentation population count changed")
        if not context["metadata_only"] and proof["originals"] != [describe_source_bytes(p)[2] for p in originals]:
            raise ValueError("Cached augmentation destination changed")
    if not paths:
        _unknown(context)
    for i, name in enumerate(paths):
        source = Path(name).resolve()
        manifest, _ = _read(source.with_suffix(".provenance.json"))
        quality, quality_hash = _read(source.with_suffix(".quality.json"))
        from utils.synthetic_integrity import validate_metadata

        validate_metadata(manifest, quality)
        actual = _evidence(manifest)
        population = manifest.get("population", {})
        expected = population.get("quality_report_sha256")
        if expected and expected != quality_hash:
            raise ValueError("Cached synthetic quality digest changed")
        location = manifest.get("identity", {}).get("source_path")
        if location is not None and not isinstance(location, str):
            raise ValueError("Invalid cached generator source path")
        if location and Path(location).resolve() in originals and not allow_legacy_source(manifest, exploratory):
            raise ValueError("Cached generator input includes the classification holdout")
        training = manifest.get("training_input_population", {})
        if not isinstance(training, dict):
            raise ValueError("Invalid cached generator training population")
        _check_references(manifest, training, [] if context["metadata_only"] else originals, {})
        if not manifest or not proof or proof["evidence"][i] is None:
            _unknown(context)
        elif actual != proof["evidence"][i]:
            raise ValueError("Cached generator evidence changed")
        if not context["metadata_only"]:
            if source.is_file():
                expected_digest = population.get("sha256")
                if proof or expected_digest:
                    observed = describe_source_bytes(source)[2]
                    if (proof and observed != proof["samples"][i]) or (expected_digest and observed != expected_digest):
                        raise ValueError("Cached synthetic population changed")
            else:
                _unknown(context)
    if not proof or proof.get("strict") is not True:
        _unknown(context)
