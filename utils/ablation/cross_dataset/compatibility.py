"""Validate cross-population estimands and preserve observed endpoint semantics."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any

import yaml

from utils.stacking.statistics_identity import persisted_value, token

from ..observations import LABELS, OUTCOME_FIELDS, verified_terms

Record = dict[str, Any]
DOMAINS = ("tasks", "classes", "features", "components")
DEFAULTS = dict(
    mode="exact",
    allow_harmonized=False,
    include_descriptive=True,
    estimand="",
    justification="",
    require_explicit_task_mapping=True,
    require_metric_compatibility=True,
    require_component_compatibility=True,
    require_evaluation_compatibility=True,
)
PROTOCOL = (
    "execution_mode",
    "cv_method",
    "evaluation_population",
    "train_test_split",
    *OUTCOME_FIELDS,
    "model_name",
    "model",
    "classifier_type",
    "architecture",
    "base_classifiers",
    "hyperparameter_mode",
    "augmentation_ratio",
    "experiment_mode",
    "augmentation_method",
    "augmentation_allocation",
)


def validate_keys(text: str) -> None:
    """Reject duplicate declarations that a last-value-wins YAML loader would conceal."""

    def visit(node: Any, path: tuple[str, ...], parents: set[int]) -> None:
        if not isinstance(node, yaml.MappingNode):
            return
        if id(node) in parents:
            raise ValueError("Recursive compatibility settings")
        seen = set()
        for key, value in node.value:
            if not isinstance(key, yaml.ScalarNode):
                continue
            if not path and key.value != "ablation":
                continue
            if len(path) == 1 and key.value not in ("source_units", "cross_dataset"):
                continue
            if len(path) >= 2 and key.tag == "tag:yaml.org,2002:merge":
                raise ValueError("Ambiguous merged source declaration")
            if len(path) >= 2 and key.tag != "tag:yaml.org,2002:str" and path[1] == "source_units":
                raise ValueError("Invalid independent source declaration")
            if key.value in seen:
                raise ValueError("Duplicate cross-dataset declaration")
            seen.add(key.value)
            visit(value, (*path, key.value), parents | {id(node)})

    visit(yaml.compose(text, Loader=yaml.SafeLoader), (), set())


def configure(config: Record, args: Record) -> None:
    """Require explicit harmonization and one-to-one aliases within each source."""
    policy = config["compatibility"]
    for flag, key in (
        ("cross_dataset_compatibility", "mode"),
        ("allow_harmonized", "allow_harmonized"),
        ("include_descriptive", "include_descriptive"),
    ):
        if flag in args:
            policy[key] = args.pop(flag)
    if "coverage_compatibility" in args:
        config["studies"]["coverage_compatibility"] = args.pop("coverage_compatibility")
    mode = policy["mode"]
    if mode not in ("exact", "harmonized", "descriptive") or not all(
        v for k, v in policy.items() if k.startswith("require_")
    ):
        raise ValueError("Unsupported compatibility mode or disabled scientific safeguard")
    if mode == "descriptive" and not policy["include_descriptive"]:
        raise ValueError("Descriptive mode requires descriptive output")
    if mode == "harmonized" and not (
        policy["allow_harmonized"] and policy["estimand"].strip() and policy["justification"].strip()
    ):
        raise ValueError("Harmonization requires explicit opt-in, estimand and justification")
    for domain in DOMAINS:
        sources = config["mappings"][domain]
        normalized: Record = {}
        for site, aliases in sources.items():
            if not isinstance(site, str) or not site.strip() or not isinstance(aliases, dict) or not aliases:
                raise ValueError("Invalid source mapping")
            path = site if "!/" in site else str(Path(site).resolve())
            if path in normalized:
                raise ValueError("Ambiguous mapping source")
            for raw, target in aliases.items():
                if (
                    not isinstance(raw, str)
                    or not raw.strip()
                    or not isinstance(target, str)
                    or not target.strip()
                    or raw != raw.strip()
                    or target != target.strip()
                    or domain != "tasks"
                    and not re.fullmatch("[a-f0-9]{64}", raw)
                ):
                    raise ValueError("Expected observed semantic keys and nonempty aliases")
            if len(set(aliases.values())) != len(aliases):
                raise ValueError("Ambiguous many-to-one mapping")
            normalized[path] = aliases
        if mode == "harmonized" and len(normalized) < 2:
            raise ValueError(f"Harmonization needs {domain} mappings for at least two datasets")
        config["mappings"][domain] = normalized


def semantics(row: Record) -> Record:
    """Identify exact source terms without embedding feature lists in every diagnostic."""
    return dict(
        tasks=str(row.get("task") or ""),
        classes=token([persisted_value(row, k) for k in LABELS]),
        features=token(
            [
                row.get("feature_set"),
                persisted_value(row, "features_list"),
                row.get("n_features"),
                persisted_value(row, "feature_groups"),
            ]
        ),
        components=token(
            [
                row.get(k)
                for k in (
                    "feature_set",
                    "hyperparameter_mode",
                    "augmentation_ratio",
                    "augmentation_method",
                    "augmentation_allocation",
                    "classifier_type",
                    "model_name",
                    "architecture",
                    "base_classifiers",
                )
            ]
        ),
    )


def protocol(row: Record) -> str:
    """Preserve evaluation and model settings even under explicit population mapping."""
    return token([*(row.get(key) for key in PROTOCOL), persisted_value(row, "hyperparameters")])


@dataclass(frozen=True)
class Endpoint:
    """Keep the mapping source, comparison key and any missing declarations."""

    original: Record
    key: str
    missing: tuple[str, ...]


def endpoint(row: Record, site: str, config: Mapping[str, Any]) -> Endpoint:
    """Map only explicitly registered terms. A missing alias never permits a relaxed join."""
    raw = semantics(row)
    signature = protocol(row)
    missing = []
    terms = raw
    if config["compatibility"]["mode"] == "harmonized":
        terms = {}
        for domain, value in raw.items():
            alias = config["mappings"][domain].get(site, {}).get(value)
            if alias is None:
                missing.append(domain)
            terms[domain] = alias
    return Endpoint(
        dict(raw, protocol=signature, mapped=terms if terms is not raw else None),
        token([terms, signature, raw if missing else None]),
        tuple(missing),
    )


def level(policy: Record, edge: Record, left: Record, right: Record, a: Endpoint, b: Endpoint) -> tuple[str, str]:
    """Separate the scientific comparison level from the unchanged within-site grade."""
    if not left.get("task") or not right.get("task"):
        return "excluded", "missing task definition"
    if a.missing or b.missing:
        return "excluded", "missing mapping: " + ", ".join(sorted(set(a.missing + b.missing)))
    if any(
        left.get(k) != right.get(k)
        for k in (
            "evaluation_population",
            *OUTCOME_FIELDS,
        )
    ):
        return "excluded", "incompatible evaluation or metric definition within pair"
    if policy["mode"] == "descriptive":
        return "descriptive", "descriptive policy"
    if edge["grade"] != "A" or any(
        not row.get("evaluation_population") or not row.get("cv_method") or not verified_terms(row)
        for row in (left, right)
    ):
        if policy["include_descriptive"]:
            return "descriptive", "incomplete verified design or evaluation context"
        return "excluded", "verified matching and explicit evaluation required"
    return policy["mode"], "verified endpoint evidence"


def source_units(declarations: Record) -> dict[str, str]:
    """Resolve dataset paths and ZIP roots once without last-value-wins aliases."""
    result: dict[str, str] = {}
    for site, unit in declarations.items():
        if not all(isinstance(value, str) and value and value.strip() == value for value in (site, unit)):
            raise ValueError("Invalid independent source declarations")
        archive, sep, root = site.partition("!/")
        key = str(Path(archive).resolve())
        if sep:
            if not archive or not root or Path(root).is_absolute() or ".." in Path(root).parts:
                raise ValueError("Invalid source archive root")
            key += sep + str(Path(root))
        if key in result:
            raise ValueError("Duplicate independent source path")
        result[key] = unit
    return result
