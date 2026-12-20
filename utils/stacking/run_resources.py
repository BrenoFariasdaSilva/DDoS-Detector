"""Translate planned identities and observed array shapes into phase reservations."""

from dataclasses import dataclass, replace
import json
import sys
from pathlib import Path

import numpy as np

from utils.stacking.planning import models_for_feature
from utils.stacking.run_budget import AdmissionError, RunTask, probe
from utils.stacking.run_demand import FitDemand, estimate_fit


def bind_resources(tasks, maps, serialize):
    """Retain execution settings that scientific identity deliberately excludes."""
    for task in tasks:
        models = models_for_feature(maps[task["hyperparameters_enabled"]], task["feature_set"])
        model = models.get(task["classifier_name"])
        if model is not None and hasattr(model, "get_params"):
            task["resource_parameters"] = json.loads(serialize(model))


def ensemble_group(task, plan, maps, config, runtime):
    """Resolve the evaluator's eligible ensemble members, including per-feature overrides."""
    feature, optimized = task["feature_set"], task["hyperparameters_enabled"]
    base = models_for_feature(maps[optimized], feature)
    group, _, _ = runtime.filter_models_for_plan_group(base, plan, feature, optimized, task["augmentation_ratio"])
    if task["execution_mode"] == "separate_files" and optimized and config["stacking"].get("hpo_sources_by_feature"):
        group = base
    task["ensemble_parameters"] = {
        name: json.loads(runtime.serialize_effective_estimator_parameters(member)) for name, member in group.items()
    }
    return group


def storage_paths(reference, config, runtime):
    """Resolve probe targets without creating results or cleaning spill directories."""
    settings = config["stacking"]
    output = runtime.resolve_dataset_root_path(str(reference)) / settings["results_dir"]
    configured = settings.get("memory_management", {}).get("spill_directory")
    return (Path(configured).expanduser() if configured else output / "Array_Cache"), output


def preflight(reference, config, runtime, required=1, *, mode="combined_files"):
    """Screen only mandatory snapshot storage. An evaluator may never be needed."""
    from utils.stacking.run_scheduler import emit
    from utils.stacking.run_selection import selected_run_ids

    scratch, output = storage_paths(reference, config, runtime)
    budget = probe(config, scratch, output)
    emit(
        runtime.ensure_execution_id(config),
        0,
        "preflight",
        dataset=str(reference),
        mode=mode,
        selected_ids=list(selected_run_ids(config)),
        minimum_snapshot_bytes=required,
        available_scratch_bytes=budget.scratch_bytes,
        admission="pending_staging",
        **budget.evidence,
    )
    volume = budget.evidence.get("scratch", {})
    inodes = volume.get("free_inodes")
    minimum = volume.get("missing_directories", 0) + 2  # Owned staging directory and original snapshot.
    if inodes is not None and inodes < minimum:
        raise AdmissionError(f"Snapshot inode capacity at {scratch}: need at least {minimum}, available {inodes}.")
    if budget.scratch_bytes < required:
        raise AdmissionError(
            f"Snapshot disk capacity at {scratch}: need at least {required} bytes, "
            f"usable {budget.scratch_bytes} bytes. Free space or configure spill_directory."
        )


def frame_dtype(frame) -> str:
    """Resolve numeric promotion without consolidating the data into a dense array."""
    numeric = frame.iloc[:0, :-1].select_dtypes(include="number")
    return (
        str(np.result_type(*(getattr(d, "numpy_dtype", d) for d in numeric.dtypes)))
        if len(numeric.columns)
        else "float64"
    )


def _metadata_bytes(column) -> int:
    """Count only identity sharing preserved inside a single pickled object array."""
    if column.dtype == np.dtype(object):
        values = column.to_numpy(copy=False)
        distinct: dict[int, str] = {}
        for value in values:
            if type(value) is not str or len(distinct) >= 65536:
                break
            distinct[id(value)] = value
        else:
            # Reserve the pointer array, the pickle list and room for its reallocation.
            return 3 * values.nbytes + sum(map(sys.getsizeof, distinct.values()))
    # Keep the scan bounded in space even for unique labels or extension arrays.
    return int(column.memory_usage(index=False, deep=True))


@dataclass(frozen=True)
class Dimensions:
    """Compact observations only. Never retain a view into a staging frame."""

    rows: int
    dtype: str
    classes: int
    metadata_bytes: int
    synthetic_rows: int | None = None
    synthetic_dtype: str = "float64"
    disk_backed: bool = False
    column_gather: bool = False
    mapped_splits: bool = False
    candidate_metadata_bytes: int | None = None
    candidate_row_bytes: int = 0

    @classmethod
    def original(cls, frame, distribution):
        """Measure original objects separately from the fallback for unstaged candidate labels."""
        sample = frame.iloc[:4096].select_dtypes(exclude="number")
        sampled = int(sample.memory_usage(index=False, deep=True).sum())
        fallback = (sampled + len(sample) - 1) // max(1, len(sample))
        metadata = sum(
            _metadata_bytes(frame.iloc[:, i])
            for i, dtype in enumerate(frame.dtypes)
            if not isinstance(dtype, np.dtype) or dtype.kind not in "iufc"
        )
        classes = len(distribution) if distribution else int(frame.iloc[:, -1].nunique())
        # Unknown pandas extension layouts retain the full materialization allowance.
        numeric = frame.iloc[:0, :-1].select_dtypes(include="number")
        gather = bool(
            frame.columns.is_unique
            and len(numeric.columns)
            and all(isinstance(dtype, np.dtype) and dtype.kind in "iuf" for dtype in numeric.dtypes)
        )
        from classifiers.lstm import LSTM_ROW_ORDER_COLUMN, LSTM_SOURCE_FILE_COLUMN

        # A numeric provenance index can promote the frame even when the
        # actual gathered predictors are narrower or require conversion.
        dtype = frame_dtype(frame)
        if gather:
            columns = [c for c in numeric if str(c) not in (LSTM_SOURCE_FILE_COLUMN, LSTM_ROW_ORDER_COLUMN)]
            gather = bool(columns and numeric[columns].to_numpy(copy=False).dtype == np.dtype(dtype))
        return cls(len(frame), dtype, classes, metadata, column_gather=gather, candidate_row_bytes=fallback)

    def augmented(self, source):
        """Identify the actual staged pool, independent of a particular training quota."""
        if hasattr(source, "matrix"):
            return replace(
                self, synthetic_rows=source.matrix.shape[0], synthetic_dtype=str(source.matrix.dtype), disk_backed=True
            )
        return replace(self, synthetic_rows=len(source), synthetic_dtype=frame_dtype(source))


def sequence_groups(plan):
    """Identify the groups that can construct row-aligned provenance."""
    return frozenset(key[:3] for key in plan if key[3] in ("LSTM", "StackingClassifier"))


class Reservations:
    """Own pending estimates in the coordinator. Workers send keys and scalar observations."""

    def __init__(self, grid, dimensions, include_metadata, *, groups=None):
        """Index the bound estimator parameters by the original grid keys."""
        self.tasks = dict(zip(grid.selection.plan, grid.tasks, strict=True))
        self.grid = grid
        self.dimensions = dimensions
        self.include_metadata = include_metadata
        self.sequence_groups = sequence_groups(self.tasks) if groups is None else groups

    def estimate(self, key, train_rows=None, test_rows=None, dtype=None) -> FitDemand:
        """Refine a single grant after the production splitter and augmentation sampler."""
        task = self.tasks[key]
        quota = None
        if train_rows is not None and task["original_train_count"] is not None:
            quota = max(0, train_rows - task["original_train_count"])
        return estimate_fit(
            task,
            **vars(self.dimensions),
            width=len(self.grid.features),
            config=self.grid.config,
            include_metadata=self.include_metadata,
            sequence_group=self.include_metadata and key[:3] in self.sequence_groups,
            synthetic_quota=quota,
            train_rows=train_rows,
            test_rows=test_rows,
            fit_dtype=dtype,
        )

    @staticmethod
    def phase(demand: FitDemand) -> FitDemand:
        """Reserve only allocations alive through the fit and its publication."""
        return replace(
            demand,
            private_bytes=demand.fit_bytes,
            # The selected arrays, split and active ratio are already reflected in
            # free space at this boundary. They cannot fund future model files.
            scratch_bytes=demand.details["future_fit_disk_bytes"],
            resident_bytes=demand.details["fit_resident_bytes"],
            details={
                **demand.details,
                "phase": "fit",
                "peak_phase": demand.details["fit_peak_phase"],
                "split_disk_bytes": 0,
                "ratio_disk_bytes": 0,
            },
        )

    def build(self, run, work):
        """Reserve the first group at launch. Gate each following preparation and fit separately."""
        phases = {}
        maximum = max(key[2] or 0 for key in work.pending)
        for key in work.pending:
            demand = self.estimate(key)
            demand.details["maximum_pending_ratio"] = maximum
            phases[key] = self.phase(demand)
            group = key[:3]
            previous = phases.get(group)
            limiting = previous if previous and previous.private_bytes >= demand.preparation_bytes else demand
            phases[group] = replace(
                demand,
                private_bytes=max(demand.preparation_bytes, previous.private_bytes if previous else 0),
                scratch_bytes=max(demand.preparation_scratch_bytes, previous.scratch_bytes if previous else 0),
                resident_bytes=max(demand.resident_bytes, previous.resident_bytes if previous else 0),
                accelerator_bytes=0,
                details={
                    # The first pending classifier opens the group. Later
                    # siblings contribute to the maximum, not its identity.
                    **(previous.details if previous else demand.details),
                    "output_bytes": 0,
                    "phase": "prepare",
                    "selected_width": limiting.details["selected_width"],
                    "selected_matrix_bytes": limiting.details["selected_matrix_bytes"],
                    "phase_bytes": limiting.details["phase_bytes"],
                    "preparation_peak_phase": limiting.details["preparation_peak_phase"],
                    "peak_phase": limiting.details["preparation_peak_phase"],
                },
            )
        initial = phases[work.pending[0][:3]]
        return RunTask(
            run,
            work,
            initial.private_bytes,
            initial.scratch_bytes,
            resident_bytes=initial.resident_bytes,
            details=initial.details,
            phases=phases,
        )
