"""Stacking-specific exact skip rules and restart command transformation."""

from typing import Callable, Optional

from utils.skip_combinations import normalize_plan_augmentation_ratio


def first_alias(
    canonical_value: str, aliases_by_value: dict
) -> Optional[str]:  # Resolve the preferred short alias for one canonical value.
    """
    Resolve the preferred short alias for one canonical value.

    :param canonical_value: Runtime canonical value.
    :param aliases_by_value: Canonical-to-alias mapping.
    :return: Preferred alias text, or None.
    """

    aliases = aliases_by_value.get(canonical_value)  # Read aliases for canonical value.
    if not aliases:  # Reject missing alias mapping.
        return None  # Report missing alias.
    return str(tuple(aliases)[0])  # Return first configured alias.


def build_exact_oom_skip_rule(
    task: Optional[dict], feature_aliases: dict, classifier_aliases: dict, hyperparameter_aliases: dict
) -> dict:  # Build exact four-dimensional OOM skip rule.
    """
    Build exact four-dimensional OOM skip rule.

    :param task: Authoritative task metadata.
    :param feature_aliases: Runtime feature aliases.
    :param classifier_aliases: Runtime classifier aliases.
    :param hyperparameter_aliases: Runtime hyperparameter aliases.
    :return: Rule result mapping.
    """

    if not isinstance(task, dict):  # Require authoritative task metadata.
        return {"ok": False, "rule": None, "missing": ["task"]}  # Report missing task.
    hyperparameter_label = (
        "Optimized Hyperparameters"
        if task.get("hyperparameters_enabled")
        else "Default Hyperparameters" if task.get("hyperparameters_enabled") is not None else None
    )  # Resolve exact hyperparameter label.
    values = {
        "feature_set": task.get("feature_set"),
        "classifier": task.get("classifier_name"),
        "hyperparameters": hyperparameter_label,
        "augmentation_ratio": (
            normalize_plan_augmentation_ratio(task.get("augmentation_ratio")) if "augmentation_ratio" in task else None
        ),
    }  # Build required dimensions.
    missing = [field for field, value in values.items() if value is None]  # Identify unresolved dimensions.
    if missing:  # Abort when any required dimension is missing.
        return {"ok": False, "rule": None, "missing": missing}  # Return missing field list.
    feature_alias = first_alias(str(values["feature_set"]), feature_aliases)  # Resolve feature alias.
    classifier_alias = first_alias(str(values["classifier"]), classifier_aliases)  # Resolve classifier alias.
    hyperparameter_alias = first_alias(
        str(values["hyperparameters"]), hyperparameter_aliases
    )  # Resolve hyperparameter alias.
    alias_missing = [
        name
        for name, value in (
            ("feature_set", feature_alias),
            ("classifier", classifier_alias),
            ("hyperparameters", hyperparameter_alias),
        )
        if value is None
    ]  # Identify missing aliases.
    if alias_missing:  # Abort when aliases are unavailable.
        return {"ok": False, "rule": None, "missing": alias_missing}  # Return missing alias list.
    rule = (  # Build exact four-dimensional rule.
        f"{feature_alias}&{classifier_alias}&{hyperparameter_alias}&{values['augmentation_ratio']}"
    )
    return {"ok": True, "rule": rule, "missing": [], "details": values}  # Return generated rule.


def remove_skip_tokens(tokens: list[str]) -> list[str]:  # Remove repeated skip arguments from tokens.
    """
    Remove repeated skip-combination arguments from tokens.

    :param tokens: Command tokens.
    :return: Tokens without skip-combination arguments.
    """

    result = []  # Accumulate non-skip tokens.
    index = 0  # Track current token index.
    while index < len(tokens):  # Walk every token.
        token = tokens[index]  # Read current token.
        if token in ("--skip-combinations", "--skip-combination"):  # Remove split skip option and value.
            index += 2  # Skip option and value.
            continue  # Continue scanning.
        if token.startswith(("--skip-combinations=", "--skip-combination=")):  # Remove equals-form skip option.
            index += 1  # Skip this token.
            continue  # Continue scanning.
        result.append(token)  # Preserve all other tokens.
        index += 1  # Advance normally.
    return result  # Return filtered tokens.


def extract_skip_values(tokens: list[str]) -> list[str]:  # Extract skip-combination values from tokens.
    """
    Extract skip-combination values from tokens.

    :param tokens: Command tokens.
    :return: Ordered skip values.
    """

    values = []  # Accumulate skip values.
    index = 0  # Track current token index.
    while index < len(tokens):  # Walk every token.
        token = tokens[index]  # Read current token.
        if token in ("--skip-combinations", "--skip-combination") and index + 1 < len(tokens):  # Read split skip option.
            values.append(tokens[index + 1])  # Store following value.
            index += 2  # Skip option and value.
            continue  # Continue scanning.
        if token.startswith(("--skip-combinations=", "--skip-combination=")):  # Read equals-form skip option.
            values.append(token.split("=", 1)[1])  # Store attached value.
        index += 1  # Advance token index.
    return values  # Return ordered values.


def transform_argv_with_skip_rule(
    argv: list[str],
    new_rule: str,
    effective_rule_texts: list[str],
    new_rule_canonical: str,
    existing_canonical_rules: set[str],
    canonicalize_rule: Callable[[str], str],
) -> dict:
    """Append only exact skip arguments to the running Python invocation."""
    if new_rule_canonical in existing_canonical_rules:
        return {"ok": False, "reason": "generated exact skip rule already effective"}
    existing_cli_values = extract_skip_values(argv)
    added = ([] if existing_cli_values else list(effective_rule_texts)) + [new_rule]
    updated_argv = list(argv)
    for value in added:
        updated_argv.extend(("--skip-combinations", value))
    updated_canonical = {canonicalize_rule(value) for value in existing_cli_values + added}
    return {
        "ok": True,
        "reason": None,
        "updated_argv": updated_argv,
        "previous_skip_count": len(existing_canonical_rules),
        "updated_skip_count": len(updated_canonical),
        "only_skip_args_changed": remove_skip_tokens(argv) == remove_skip_tokens(updated_argv),
    }
