"""Stacking-specific exact skip rules and restart command transformation."""

import re
import shlex
from typing import Callable, Optional

from utils.skip_combinations import normalize_plan_augmentation_ratio

ARGS_ASSIGNMENT_PATTERN = re.compile(r'ARGS=(["\'])(.*?)\1')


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


def split_command_tokens(command: str) -> list[str]:  # Split a command for comparison.
    """
    Split a command for comparison.

    :param command: Shell command text.
    :return: Shell tokens, or whitespace tokens on malformed input.
    """

    try:  # Prefer shell-compatible parsing.
        return shlex.split(command)  # Return parsed tokens.
    except ValueError:  # Fall back for incomplete history lines.
        return command.split()  # Return coarse tokens.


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
        if token == "--skip-combination":  # Remove split skip option and value.
            index += 2  # Skip option and value.
            continue  # Continue scanning.
        if token.startswith("--skip-combination="):  # Remove equals-form skip option.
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
        if token == "--skip-combination" and index + 1 < len(tokens):  # Read split skip option.
            values.append(tokens[index + 1])  # Store following value.
            index += 2  # Skip option and value.
            continue  # Continue scanning.
        if token.startswith("--skip-combination="):  # Read equals-form skip option.
            values.append(token.split("=", 1)[1])  # Store attached value.
        index += 1  # Advance token index.
    return values  # Return ordered values.


def append_skip_to_args_text(args_text: str, skip_values: list[str]) -> str:  # Append skip arguments to Make ARGS text.
    """
    Append skip arguments to Make ARGS text.

    :param args_text: Existing ARGS value.
    :param skip_values: Skip values to append.
    :return: Updated ARGS value.
    """

    suffix = "".join(
        f" --skip-combination {shlex.quote(value)}" for value in skip_values
    )  # Build safely quoted skip suffix.
    return f"{args_text}{suffix}"  # Return updated ARGS text.


def transform_command_with_skip_rule(
    command: str,
    new_rule: str,
    effective_rule_texts: list[str],
    new_rule_canonical: str,
    existing_canonical_rules: set[str],
    canonicalize_rule: Callable[[str], str],
) -> dict:  # Append exact skip rule to a launch command.
    """
    Append exact skip rule to a launch command.

    :param command: Original shell command.
    :param new_rule: Exact generated skip rule.
    :param effective_rule_texts: Effective YAML or CLI rule texts.
    :param new_rule_canonical: Canonical generated rule.
    :param existing_canonical_rules: Existing canonical rule set.
    :param canonicalize_rule: Callable returning canonical rule text.
    :return: Transformation result.
    """

    if new_rule_canonical in existing_canonical_rules:  # Prevent duplicate exact restarts.
        return {
            "ok": False,
            "reason": "generated exact skip rule already effective",
            "updated_command": None,
            "previous_skip_count": len(existing_canonical_rules),
            "updated_skip_count": len(existing_canonical_rules),
            "only_skip_args_changed": True,
        }  # Return duplicate reason.
    match = ARGS_ASSIGNMENT_PATTERN.search(command)  # Locate Make ARGS value when present.
    if match:  # Update only ARGS skip arguments.
        args_text = match.group(2)  # Read existing ARGS text.
        args_tokens = split_command_tokens(args_text)  # Parse ARGS value.
        existing_cli_values = extract_skip_values(args_tokens)  # Read existing CLI skip values.
        prepend_values = (
            [] if existing_cli_values else list(effective_rule_texts)
        )  # Preserve YAML effective rules when CLI would replace them.
        append_values = [value for value in prepend_values + [new_rule]]  # Build values to append.
        updated_args_text = append_skip_to_args_text(args_text, append_values)  # Append skip args.
        updated_command = (  # Splice updated ARGS text into original command.
            f"{command[:match.start(2)]}{updated_args_text}{command[match.end(2):]}"
        )
        original_compare_tokens = remove_skip_tokens(
            split_command_tokens(args_text)
        )  # Remove skip args from original ARGS tokens.
        updated_compare_tokens = remove_skip_tokens(
            split_command_tokens(updated_args_text)
        )  # Remove skip args from updated ARGS tokens.
    else:  # Append skip arguments to the command itself.
        existing_cli_values = extract_skip_values(split_command_tokens(command))  # Read existing CLI skip values.
        prepend_values = (
            [] if existing_cli_values else list(effective_rule_texts)
        )  # Preserve YAML effective rules when CLI would replace them.
        append_values = prepend_values + [new_rule]  # Build skip values to append.
        updated_command = (  # Append skip args to command.
            f"{command}{''.join(f' --skip-combination {shlex.quote(value)}' for value in append_values)}"
        )
        original_compare_tokens = remove_skip_tokens(
            split_command_tokens(command)
        )  # Remove skip args from original command tokens.
        updated_compare_tokens = remove_skip_tokens(
            split_command_tokens(updated_command)
        )  # Remove skip args from updated command tokens.
    updated_values = existing_cli_values + append_values  # Combine visible old and new CLI rule values.
    updated_canonical_rules = {
        canonicalize_rule(value) for value in updated_values
    }  # Canonicalize updated visible skip values.
    only_skip_args_changed = (
        original_compare_tokens == updated_compare_tokens
    )  # Verify non-skip command tokens are unchanged.
    if not only_skip_args_changed:  # Abort unsafe transformation.
        return {
            "ok": False,
            "reason": "command transformation changed non-skip arguments",
            "updated_command": updated_command,
            "previous_skip_count": len(existing_canonical_rules),
            "updated_skip_count": len(updated_canonical_rules),
            "only_skip_args_changed": False,
        }  # Return mismatch reason.
    return {
        "ok": True,
        "reason": None,
        "updated_command": updated_command,
        "previous_skip_count": len(existing_canonical_rules),
        "updated_skip_count": len(updated_canonical_rules),
        "only_skip_args_changed": True,
        "added_skip_values": append_values,
    }  # Return successful transformation.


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
        updated_argv.extend(("--skip-combination", value))
    updated_canonical = {canonicalize_rule(value) for value in existing_cli_values + added}
    return {
        "ok": True,
        "reason": None,
        "updated_argv": updated_argv,
        "previous_skip_count": len(existing_canonical_rules),
        "updated_skip_count": len(updated_canonical),
        "only_skip_args_changed": remove_skip_tokens(argv) == remove_skip_tokens(updated_argv),
    }
