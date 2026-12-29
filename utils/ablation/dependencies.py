"""Separate execution policy from the scientific dependencies of a publication."""

from argparse import Namespace
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
import re

from utils.stacking.statistics_identity import token

from .effects import Record

FORMATS = {"export_csv", "export_json", "export_latex", "export_markdown", "generate_plots", "plot_formats"}


def layout(config: Record) -> Record:
    """Identify table selection independently of its physical representations."""
    return {k: v for k, v in config["reporting"].items() if k not in FORMATS}


def fingerprints(options: Namespace, sources: dict[str, str], revision: str) -> Record:
    """Bind local matches to one source and shared calculations to the full selection."""
    config = options.config
    cross = dict(config["cross_dataset"])
    subsets = cross.pop("publish_individual_subsets")
    discovery = {
        k: v for k, v in config["discovery"].items() if k not in {"dataset_paths", "archives", "exclude_datasets"}
    }
    science = token(
        [
            revision,
            str(Path.cwd()),
            options.stage_names,
            discovery,
            config["sources"],
            config["filters"],
            config["matching"],
            config["studies"],
            config["references"],
            config["limits"],
        ]
    )
    source = token(list(sources.items()))
    local = {token(site): token([site, digest, science]) for site, digest in sources.items()}
    stats = token([science, config["statistics"]])
    shared = token([source, stats, cross, config["source_units"]])
    reporting = token([config["reporting"], subsets, config["output"]])
    domains = dict(
        source=source,
        scientific=stats,
        cross_dataset=shared,
        reporting=reporting,
        execution=token(config["execution"]),
        maintenance=token(asdict(options.retention)),
        telemetry=token(options.resources),
    )
    return dict(
        sources=source,
        analysis=revision,
        settings=token([stats, shared, reporting]),
        fingerprints=domains,
        local_evidence=local,
    )


@dataclass(frozen=True)
class Snapshot:
    """Access only named tables in a verified, immutable publication."""

    folder: Path
    manifest: Record

    @property
    def refresh(self) -> Record:
        """Return prior generation metadata without using unverified inputs."""
        return self.manifest["refresh"]

    def table(self, name: str) -> list[Record]:
        """Recheck the bytes consumed for reuse against their original digest."""
        if not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError("Invalid table name")
        path = self.folder / (name + ".json")
        digest = self.manifest["files"][path.name]
        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid evidence table")
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError("Evidence changed during reuse")
        rows = json.loads(raw)
        if (
            not isinstance(rows, list)
            or len(rows) != self.manifest["tables"][name]["rows"]
            or any(not isinstance(r, dict) for r in rows)
        ):
            raise ValueError("Incomplete intermediate evidence")
        return rows

    def supports(self, dataset: str, key: Record) -> bool:
        """Never restore a local study from another site or a selection-wide summary."""
        return (
            self.refresh.get("summary", {}).get("dataset") == dataset
            and self.refresh.get("local_evidence", {}).get(token(dataset)) == key["local_evidence"][token(dataset)]
            and self.manifest["settings"]["reporting"]["export_json"]
        )

    def transformable(self, options: Namespace, key: Record) -> bool:
        """Allow a format-only change when the complete scientific graph is identical."""
        prior = self.manifest["settings"]
        return (
            self.refresh["fingerprints"]["cross_dataset"] == key["fingerprints"]["cross_dataset"]
            and prior["reporting"]["export_json"]
            and layout(prior) == layout(options.config)
            and prior["cross_dataset"]["publish_individual_subsets"] == options.publish_individual_subsets
            and self.refresh["settings"] != key["settings"]
        )
