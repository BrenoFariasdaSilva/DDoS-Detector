"""
Small runtime execution identity helpers.
"""

import os
import uuid  # For collision-resistant execution identifiers
from typing import Optional  # For optional type hints

EXECUTION_ID_LENGTH = 3  # Keep the default execution ID very short for manual Telegram targeting.


def _inherited_execution_id() -> Optional[str]:
    """Reuse the original logical identity across automatic process restarts."""
    value = os.environ.get("DDOS_DETECTOR_OOM_EXECUTION_ID") or os.environ.get("DDOS_DETECTOR_BOOT_RUN_ID")
    if value is None:
        return None
    return str(value).strip() or None


def create_execution_id(length: int = EXECUTION_ID_LENGTH) -> str:
    """
    Create a short uppercase execution identifier from UUID4 randomness.

    :param length: Number of hexadecimal characters to keep.
    :return: Short uppercase execution identifier.
    """

    safe_length = max(2, min(32, int(length)))  # Allow very short IDs while still rejecting empty identifiers.
    return uuid.uuid4().hex[:safe_length].upper()  # Return a compact UUID4-derived identifier.


def assign_execution_id(config: dict, execution_id: Optional[str] = None) -> str:
    """
    Assign one execution identifier to a runtime configuration.

    :param config: Runtime configuration dictionary.
    :param execution_id: Optional pre-created execution identifier.
    :return: Assigned execution identifier.
    """

    runtime_config = config.setdefault(
        "runtime", {}
    )  # Keep transient runtime identity outside user-facing experiment sections.
    inherited = _inherited_execution_id() if execution_id is None else None
    assigned_execution_id = inherited or str(execution_id or create_execution_id()).strip().upper()
    runtime_config["execution_id"] = assigned_execution_id  # Store one picklable scalar for child processes.
    if execution_id is not None:
        runtime_config["_execution_id_explicit"] = True
    else:
        runtime_config.pop("_execution_id_explicit", None)
    return assigned_execution_id  # Return assigned value for logging and Telegram setup.


def ensure_execution_id(config: dict) -> str:
    """
    Return existing runtime execution identifier, creating one only when absent.

    :param config: Runtime configuration dictionary.
    :return: Stable execution identifier for this runtime config.
    """

    runtime_config = config.setdefault("runtime", {})  # Resolve transient runtime section.
    if runtime_config.get("_execution_id_explicit") is True:
        explicit = str(runtime_config.get("execution_id", "")).strip().upper()
        if explicit:
            runtime_config["execution_id"] = explicit
            return explicit
    inherited = _inherited_execution_id()
    if inherited:
        runtime_config["execution_id"] = inherited
        return inherited
    execution_id = str(runtime_config.get("execution_id", "")).strip().upper()  # Read normalized existing value.
    if execution_id:  # Preserve existing top-level execution identity.
        runtime_config["execution_id"] = execution_id  # Normalize case in-place.
        return execution_id  # Return stable value.
    return assign_execution_id(
        config
    )  # Create an identifier only for config paths that skipped top-level initialization.
