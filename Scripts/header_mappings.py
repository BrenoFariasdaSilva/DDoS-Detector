"""Verify external file headers against reviewed path rules and exact Git blob bytes.

================================================================================
Protected Header Mapping Reader (header_mappings.py)
================================================================================
Author      : Breno Farias
Created     : 2027-01-02
Description :
    Checks a partitioned Markdown manifest without reading or modifying a checkout.

Core capabilities:
    - Restricts external records to reviewed path and reason combinations.
    - Checks each full header, target basename and SHA-256 across all partitions.

Usage:
    - Pass a repository-relative map of Git paths to original bytes to read_mappings.

Outputs:
    - Returns records by target path or raises ValueError without writing any files.

Notes & conventions:
    - Missing coverage, factual accuracy and historical provenance require separate checks.

Execution Modes:
    - Static library calls only. All partitions use the same format and policy.

TODOs:
    - No additional mapping reasons have been approved.

Dependencies:
    - Requires the standard library and repository inventory and header readers.
"""

from collections.abc import Mapping
from hashlib import sha256
from pathlib import PurePosixPath
import re
from typing import NamedTuple

from Scripts.file_header import validate_header
from Scripts.source_inventory import classify
from Scripts.web_headers import inspect_header

MANIFEST = "docs/headers/manifest.md"
_PARTITION = re.compile(r"docs/headers/[a-z0-9]+(?:-[a-z0-9]+)*\.md")
_RECORD = re.compile(r"Path: ([^\n]+)\nReason: ([a-z-]+)\nSHA-256: ([0-9a-f]{64})\n(.+)\n~~~", re.DOTALL)
_OPEN = "\n\n~~~text\n"

# dataset_descriptor._descriptor_code_digest hashes the raw bytes of these seven modules.
_REASONS = {
    "source-identity": {
        f"utils/descriptor_{name}.py"
        for name in ("checkpoint", "statistics", "sampling", "groups", "neighbors", "retry", "inputs")
    },
    "paired-output": {"config.yaml", "config.yaml.example"},
    "generated": {
        "requirements.txt",
        "requirements-demo.lock",
        "docs/architecture/experimental-path/index.html",
        "website/package-lock.json",
    },
    "legal": {"LICENSE", "NOTICE"},
    "strict-format": {
        "Scripts/generated.sha256",
        "Scripts/reviewer.sha256",
        "Scripts/zenodo_references.json",
        "containers/demo.Dockerfile.dockerignore",
        "dashboard-config.example.json",
        "docs/architecture/experimental-path/experimental-path.architecture.json",
        "website/.node-version",
        "website/package.json",
        ".assets/Icons/Icons URLs.txt",
    },
    "fixture": {
        "examples/demo-analysis/Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv",
        "examples/demo-analysis/manifest.json",
        "examples/wine/wine.data",
        "tests/fixtures/telegram_notification_source_edits.json",
        "utils/ga_legacy_raw_v3.json.gz",
    },
}


class Record(NamedTuple):
    """Locate a verified header by partition and one-based first rule line, retaining its evidence."""

    partition: str
    line: int
    reason: str
    digest: str
    text: str


def reason_for(path: str) -> str | None:
    """Return the approved external reason or None for unreviewed, noncanonical or inline paths."""
    file = PurePosixPath(path)
    if not path.isprintable() or "\\" in path or file.is_absolute() or ".." in file.parts or str(file) != path:
        return None
    for reason, names in _REASONS.items():
        if path in names:
            return reason
    try:
        return "media" if classify(path) in {"media", "SVG"} else None
    except ValueError:
        return None
