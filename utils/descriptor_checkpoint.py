"""Verified per-CSV descriptor results, accessed under the parent report lock."""

import hashlib
import json
from pathlib import Path

import numpy as np

from utils.atomic_file import atomic_write
from utils.oom_artifact import file_sha256


def _scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported checkpoint value {type(value).__name__}")


def _encode(record):
    return json.dumps(record, allow_nan=False, default=_scalar, separators=(",", ":")).encode("utf-8")


class FileCheckpoint:
    """Bind a row and its preprocessing metrics to the exact sampling record and plots."""

    def __init__(self, filepath: Path, report_path: Path, identity: str, plot_dir: Path):
        key = [str(filepath.resolve()), str(report_path.resolve()), str(plot_dir.resolve())]
        slot = hashlib.sha256(_encode(key)).hexdigest()
        self.path = report_path.parent / ".descriptor-checkpoints" / f"{slot}.json"
        self.identity = [1, slot, identity]
        self.metadata = plot_dir / f"TSNE_sampling_{filepath.stem}.json"
        self.plots = [plot_dir / f"TSNE_{dim}D_{filepath.stem}.png" for dim in (2, 3)]

    def _artifacts(self, info, metrics):
        # Derive paths from the input, never from cache contents.
        if not isinstance(info, dict) or not isinstance(metrics, list) or not all(isinstance(m, dict) for m in metrics):
            raise ValueError("Invalid descriptor rows")
        status = info["t-SNE Status"]
        if status not in ("completed", "skipped") or info["t-SNE Metadata"] != self.metadata.name:
            raise ValueError("Incomplete sampling result")
        artifacts = {self.metadata.name: file_sha256(self.metadata)}
        record = json.loads(self.metadata.read_bytes())
        if not isinstance(record, dict) or record["status"] != status:
            raise ValueError("Inconsistent sampling record")
        if status == "completed":
            names = [path.name for path in self.plots]
            if list(info["t-SNE Plot"]) != names or record["plots"] != names:
                raise ValueError("Incorrect plot names")
            for path in self.plots:
                artifacts[path.name] = file_sha256(path)
                if (
                    record.get("algorithm") == "adaptive-v2"
                    and artifacts[path.name] != record["plot_sha256"][path.name]
                ):
                    raise ValueError("Plot does not match the accepted sample record")
        elif tuple(info["t-SNE Plot"]) != (None, None) or any(p.exists() or p.is_symlink() for p in self.plots):
            raise ValueError("Stale plots for skipped input")
        return artifacts

    def save(self, info: dict, metrics: list[dict]) -> bool:
        """Publish only terminal rows whose artifacts are all present and consistent."""
        try:
            hashes = self._artifacts(info, metrics)
            payload = [self.identity, info, metrics, hashes]
            record = _encode({"payload": payload, "sha256": hashlib.sha256(_encode(payload)).hexdigest()})
        except (KeyError, OSError, TypeError, ValueError, RecursionError):
            return False
        atomic_write(self.path, lambda staged: Path(staged).write_bytes(record))
        return True

    def _read(self):
        """Treat a missing, truncated, incompatible or modified checkpoint as a cache miss."""
        if self.path.is_symlink() or not self.path.is_file():
            return None
        try:
            record = json.loads(self.path.read_bytes())
            payload = record["payload"]
            if hashlib.sha256(_encode(payload)).hexdigest() != record["sha256"]:
                return None
            identity, info, metrics, hashes = payload
            if len(identity) != 3 or identity[:2] != self.identity[:2] or hashes != self._artifacts(info, metrics):
                return None
            info["t-SNE Plot"] = tuple(info["t-SNE Plot"])
            return identity, info, metrics, hashes
        except (KeyError, OSError, TypeError, ValueError, RecursionError):
            return None

    def load(self) -> tuple[dict, list[dict]] | None:
        """Report rows require the entire original context, including all headers."""
        result = self._read()
        if result is not None and result[0] == self.identity:
            return result[1], result[2]
        return None

    def projection(self):
        """Malformed projection evidence is a miss even during a concurrent replacement."""
        try:
            return self._projection()
        except (KeyError, OSError, TypeError, ValueError, RecursionError):
            return None

    def _projection(self):
        """Return only the artifact evidence for independent sample verification."""
        if self.metadata.is_symlink() or any(path.is_symlink() for path in self.plots):
            return None
        result = self._read()
        if result is None or result[1]["t-SNE Status"] != "completed":
            return None
        payload = self.metadata.read_bytes()
        if hashlib.sha256(payload).hexdigest() != result[3][self.metadata.name]:
            return None
        record = json.loads(payload)
        if record["selected"] == result[1]["t-SNE Samples"]:
            return record
        return None
