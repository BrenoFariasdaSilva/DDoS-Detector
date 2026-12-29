"""Validate resource-history records without taking a writer lease."""

from pathlib import Path
import re
from typing import Any

from utils.stacking.statistics_identity import token

Record = dict[str, Any]

SCHEMA = "ablation-resources-v1"
SUPPORTED = {
    "Resource_Summary.json",
    "Resource_Summary.csv",
    "Resource_By_Stage.csv",
    "Resource_By_Dataset.csv",
    "Storage_Summary.csv",
    "Resource_Samples.csv",
    "plots/Resource_Usage.png",
}


def validated(folder: Path, data: Record) -> list[Record]:
    """Check owner, integrity and unique execution identities."""
    entries = data["entries"]
    if not isinstance(entries, list) or not entries:
        raise ValueError("Missing resource entries")
    if (
        data["schema"] != SCHEMA
        or data["owner"] != token(str(folder.resolve()))
        or data["digest"] != token(entries)
        or data["execution_id"] != entries[0]["id"]
    ):
        raise ValueError("Invalid resource index")
    seen = set()
    for entry in entries:
        key = entry["id"]
        if not re.fullmatch("[0-9a-f]{32}", key) or key in seen or not set(entry["files"]) <= SUPPORTED:
            raise ValueError("Invalid execution reference")
        if (
            entry["summary"]["execution_id"] != key
            or type(entry["history"]) is not bool
            or not isinstance(entry["time"], (int, float))
            or not isinstance(entry["files"], dict)
        ):
            raise ValueError("Invalid execution metadata")
        seen.add(key)
    return entries
