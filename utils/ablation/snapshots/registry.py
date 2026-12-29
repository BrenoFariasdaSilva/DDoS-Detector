"""Store maintenance state separately from immutable scientific generations."""

import csv
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import time
from typing import Any

from utils.ablation.publication import cell, encode
from utils.stacking.statistics_identity import token

from .inventory import Generation, directory, regular
from .layout import locator
from .retention import Registration

Record = dict[str, Any]


def folder(root: Path) -> Path:
    """Validate existing ancestors before any maintenance writes."""
    directory(root)
    target = root / "maintenance"
    if target.exists() or target.is_symlink():
        directory(target)
    return target


def read(root: Path, name: str) -> Record:
    """Fail closed on malformed, relocated or damaged state."""
    path = folder(root) / name
    if not path.exists() and not path.is_symlink():
        return {}
    regular(path)
    if path.stat().st_size > 16 * 1024**2:
        raise ValueError("Oversized maintenance state")
    state = json.loads(path.read_bytes())
    if not isinstance(state, dict) or state.get("root") != str(root.resolve()):
        raise ValueError("Unexpected maintenance location")
    payload = state.get("data")
    if not isinstance(payload, dict) or token(payload) != state.get("digest"):
        raise ValueError("Damaged maintenance state")
    return payload


def write(root: Path, name: str, data: Record) -> None:
    """Replace a single checksummed maintenance record atomically."""
    target = folder(root)
    target.mkdir(exist_ok=True)
    content = encode(dict(root=str(root.resolve()), data=data, digest=token(data)))
    if len(content.encode()) > 16 * 1024**2:
        raise ValueError("Maintenance state capacity exceeded")
    with TemporaryDirectory(dir=target) as stage:
        path = Path(stage) / name
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(path, target / name)


def export(root: Path, name: str, records: list[Record], *, history: bool = False) -> None:
    """Persist CSV plus JSON or line-delimited history outside scientific output."""
    target = folder(root)
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=target) as stage:
        base = Path(stage) / name
        with base.with_suffix(".csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            for record in records:
                writer.writerow({k: cell(v) for k, v in record.items()})
        if history:
            with base.with_suffix(".jsonl").open("x", encoding="utf-8") as stream:
                for record in records:
                    stream.write(encode(record) + "\n")
        else:
            base.with_suffix(".json").write_text(json.dumps(records, default=str) + "\n", encoding="utf-8")
        for file in Path(stage).iterdir():
            os.replace(file, target / file.name)


def registrations(roots: list[Path]) -> dict[str, Registration]:
    """Load only explicit publication registrations within the locked scope."""
    output = {}
    for root in roots:
        for version, item in read(root, "retention.json").items():
            if (
                not re.fullmatch("[0-9a-f]{32}", version)
                or version in output
                or not isinstance(item, dict)
                or type(item.get("created")) not in (float, int)
                or not 0 < item["created"] <= 2**63
                or not math.isfinite(item["created"])
                or type(item.get("pinned")) is not bool
                or item.get("owner") != str(root.resolve())
                or not isinstance(item.get("digest"), str)
                or not isinstance(item.get("roots"), list)
                or not all(isinstance(p, str) for p in item["roots"])
                or str(root.resolve()) not in item["roots"]
            ):
                raise ValueError("Invalid publication registration")
            leaf = None
            if "directory" in item:
                leaf = locator(dict(snapshot=version, locator=dict(version=1, directory=item["directory"])))
            output[version] = Registration(
                item["digest"], item["created"], tuple(item["roots"]), item["owner"], item["pinned"], leaf
            )
    return output


def register(rows: list[Generation], generation: str) -> None:
    """Enroll only generations produced in this invocation after verifying every current pointer."""
    current = [row for row in rows if row.current]
    scope = tuple(sorted(str(row.root.resolve()) for row in current))
    created = time()
    for row in current:
        if row.location is None or sum(other.version == row.version for other in rows) != 1:
            raise ValueError("Cannot register legacy or ambiguous generation")
        if row.version in read(row.root, "retention.json"):
            raise ValueError("Snapshot identifier already registered")
        path = row.folder / "manifest.json"
        regular(path)
        manifest = json.loads(path.read_bytes())
        refresh = manifest.get("refresh") if isinstance(manifest, dict) else None
        if (
            row.errors
            or not isinstance(refresh, dict)
            or refresh.get("generation") != generation
            or token(manifest) != row.digest
        ):
            raise ValueError("Publication verification failed")
    for row in current:
        state = read(row.root, "retention.json")
        state[row.version] = asdict(
            Registration(row.digest, created, scope, str(row.root.resolve()), directory=row.location)
        )
        write(row.root, "retention.json", state)


def pins(root: Path) -> set[str]:
    """Treat a damaged pin list as a maintenance failure."""
    state = read(root, "pinned_snapshots.json")
    if any(not re.fullmatch("[0-9a-f]{32}", key) or value is not True for key, value in state.items()):
        raise ValueError("Invalid pins")
    return set(state)
