"""Execution-local input snapshots for numbered Stacking runs."""

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

import joblib
import numpy as np

from utils.stacking.combined_data import CombinedDatasetSession, check_source_signatures
from utils.stacking.disk_arrays import DiskSyntheticSource, close_matrix


@dataclass(frozen=True)
class Population:
    """Reopenable descriptors only. No model, frame or label vector crosses the process boundary."""

    directory: Path
    paths: tuple
    signatures: tuple
    sample_count: int
    numeric_columns: tuple
    target_column: str
    synthetic_paths: tuple
    synthetic_signatures: tuple
    disk_shape: tuple = ()
    disk_dtype: str = ""
    columns: tuple = ()
    candidate_metadata_bytes: int | None = None

    @classmethod
    def publish(cls, owner: CombinedDatasetSession) -> "Population":
        """Publish the existing matrix in place and spill only its remaining metadata."""
        source = owner.synthetic
        shape, dtype, columns = (), "", ()
        metadata_bytes = None
        if isinstance(source, DiskSyntheticSource):
            if source.matrix is None:
                raise RuntimeError("Cannot share a closed synthetic pool")
            shape, dtype, columns = source.matrix.shape, source.matrix.dtype.str, source.columns
            import pandas as pd
            from utils.stacking.augmentation_selection import CandidateLabels, compact_labels

            targets = compact_labels(source.labels, np=np, pd=pd)
            path = owner.directory / "metadata.joblib"
            joblib.dump((targets, source.source_codes, source.row_order), path)
            # Charge every mapped code and provenance byte, plus the decoded
            # string dictionary. An object sidecar needs the legacy allowance.
            if isinstance(targets, CandidateLabels) and all(
                sidecar is None or not sidecar.dtype.hasobject for sidecar in (source.source_codes, source.row_order)
            ):
                metadata_bytes = path.stat().st_size + targets.values.nbytes + sum(map(sys.getsizeof, targets.values))
            close_matrix(source.matrix)
            source.matrix = source.labels = source.source_codes = source.row_order = None
        elif source is not None:
            joblib.dump(source, owner.directory / "synthetic.joblib", compress=0)
            owner.synthetic = None
        return cls(
            owner.directory,
            owner.paths,
            owner.signatures,
            owner.sample_count,
            owner.numeric_columns,
            owner.target_column,
            owner.synthetic_paths or (),
            owner.synthetic_signatures or (),
            shape,
            dtype,
            columns,
            metadata_bytes,
        )

    def verify(self) -> None:
        """Check ordered file identity at admission and again inside the lane."""
        check_source_signatures(self.paths, self.signatures)
        check_source_signatures(self.synthetic_paths, self.synthetic_signatures)


class RunView(CombinedDatasetSession):
    """Borrow immutable snapshots. Only the coordinator owns their directory."""

    def __init__(self, population: Population, augmented: bool):
        """Open only the mappings needed by this lane."""
        population.verify()
        self.directory = population.directory
        self.original_path = self.directory / "original.joblib"
        self.paths = population.paths
        self.signatures = population.signatures
        self.sample_count = population.sample_count
        self.numeric_columns = population.numeric_columns
        self.target_column = population.target_column
        self.synthetic_paths = population.synthetic_paths
        self.synthetic_signatures = population.synthetic_signatures
        self.synthetic: Any = None
        if augmented:
            if population.disk_shape:
                source = DiskSyntheticSource.__new__(DiskSyntheticSource)
                source.directory = self.directory / "synthetic"
                source.columns = population.columns
                source.labels, source.source_codes, source.row_order = joblib.load(
                    self.directory / "metadata.joblib", mmap_mode="r"
                )
                source.matrix = np.memmap(
                    source.directory / "synthetic.dat",
                    mode="r",
                    dtype=population.disk_dtype,
                    shape=population.disk_shape,
                )
                self.synthetic = source
            else:
                self.synthetic = joblib.load(self.directory / "synthetic.joblib", mmap_mode="r")

    def load_original(self):
        """Return a fresh pandas view with read-only numeric blocks."""
        self.assert_original_sources()
        return joblib.load(self.original_path, mmap_mode="r")

    def get_synthetic(self, paths, builder, columns, min_bytes, chunk_rows):
        """Require a prepared source without invoking a raw reader."""
        if self.synthetic is None:
            raise RuntimeError("Missing prepared synthetic population")
        self.assert_synthetic_sources(paths)
        return self.synthetic

    def close(self):
        """Release only local views, never unlink the coordinator's files."""
        if isinstance(self.synthetic, DiskSyntheticSource):
            close_matrix(self.synthetic.matrix)
        self.synthetic = None
