"""Scope feature and HPO artifact parsing to a single coordinator preparation pass."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
import sys


@dataclass
class ArtifactReads:
    """Share parses, but apply feature selection and HPO rules independently per run."""

    frames: dict = field(default_factory=dict)
    signatures: dict = field(default_factory=dict)
    constituents: dict[Path, Path] = field(default_factory=dict)

    def verify(self) -> None:
        """Reject a change even when an optional feature reader caught the original exception."""
        from utils.stacking.combined_data import check_source_signatures

        for path, signature in self.signatures.items():
            check_source_signatures([path], signature)


_reads: ContextVar[ArtifactReads | None] = ContextVar("stacking_artifact_reads", default=None)


@contextmanager
def preparing_inputs() -> Iterator[ArtifactReads]:
    """Limit the artifact table lifetime to the planning phase of one dataset."""
    reads = _reads.get() or ArtifactReads()
    token = _reads.set(reads)
    try:
        yield reads
        reads.verify()
    finally:
        reads.frames.clear()
        for snapshot in reads.constituents.values():
            snapshot.unlink(missing_ok=True)
        reads.constituents.clear()
        _reads.reset(token)


def read_artifact(reader, path, **options):
    """Return an independent table since existing readers normalize columns in place."""
    reads = _reads.get()
    if reads is None:
        return reader(path, **options)
    from utils.stacking.combined_data import check_source_signatures, source_signatures

    path = Path(path).absolute()
    signature = reads.signatures.setdefault(path, source_signatures([path]))
    check_source_signatures([path], signature)
    key = (signature, tuple(sorted(options.items())))
    if key not in reads.frames:
        reads.frames[key] = reader(path, **options)
        check_source_signatures([path], signature)
    value = reads.frames[key]
    return value if isinstance(value, str) else value.copy()


@contextmanager
def combined_inputs(paths, config, runtime):
    """Retain raw CSVs only when HPO provenance needs the original per-file representation."""
    from utils.stacking.run_selection import selected_run_ids

    settings = config.get("stacking", {})
    if not selected_run_ids(config) or any(config["evaluation"].get("feature_set_workers", {}).values()):
        yield
        return
    from utils.stacking.run_resources import preflight

    reference = runtime.resolve_combined_files_dataset_identity(paths)
    preflight(reference, config, runtime)
    if not settings.get("methods", {}).get("hyperparameter_optimization", True) or settings.get("automl_only"):
        yield
        return
    from tempfile import TemporaryDirectory
    from utils.stacking.dataset_hpo import artifact_paths

    with TemporaryDirectory() as directory, preparing_inputs() as reads:
        required = set()
        for table in artifact_paths(reference, config):
            if table.is_file():
                data = read_artifact(runtime.pd.read_csv, table, dtype=str, keep_default_na=False)
                data.columns = data.columns.str.strip()
                if {"base_csv", "experiment_id"} <= set(data.columns):
                    required.update(data.loc[data.experiment_id.ne(""), "base_csv"])
                del data
        for index, path in enumerate(paths):
            if Path(path).name in required:
                reads.constituents[Path(path).resolve()] = Path(directory) / f"{index}.joblib"
        yield


def retain_constituent(path, frame, config):
    """Snapshot before per-file preprocessing removes predictors or reorders columns."""
    reads = _reads.get()
    if reads and reads.constituents and not config.get("execution", {}).get("low_memory", False):
        target = reads.constituents.get(Path(path).resolve())
        if target and Path(path).suffix.lower() == ".csv":
            import joblib

            joblib.dump(frame, target, compress=0)


def read_constituent(reader, path):
    """Reopen one source for independent validation of the recorded HPO split."""
    reads = _reads.get()
    target = reads.constituents.get(Path(path).resolve()) if reads else None
    if target is None:
        return reader(path, low_memory=False)
    import joblib

    if not target.exists():
        # The evaluation reader used different parser options.
        joblib.dump(reader(path, low_memory=False), target, compress=0)
    return joblib.load(target, mmap_mode="r")


_lane: ContextVar[Path | None] = ContextVar("stacking_lane", default=None)


@contextmanager
def evaluating_run(directory: Path) -> Iterator[None]:
    """Bind resource locks to this invocation without changing scientific configuration."""
    token = _lane.set(directory)
    try:
        yield
    finally:
        _lane.reset(token)


def requires_exclusive_fit(name: str, config: dict | None) -> bool:
    """Share the actual model-lock policy with the read-only overlap projection."""
    from utils.stacking.gradient_capacity import gradient_feature_fit_cap

    accelerators = {"FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder", "LSTM", "StackingClassifier"}
    return name in accelerators or bool(gradient_feature_fit_cap({"run": [{"classifier_name": name}]}, config or {}))


@contextmanager
def model_capacity(name: str, config: dict | None) -> Iterator[None]:
    """Serialize accelerator and high-variance tree fits across the active run processes."""
    directory = _lane.get()
    if directory is None or sys.platform not in ("linux", "darwin"):
        yield
        return
    import fcntl
    from utils.stacking.run_scheduler import report_phase

    limited = requires_exclusive_fit(name, config)
    with (directory / "model.lock").open("a+b") as stream:
        # Ordinary CPU fits may overlap. A high-variance fit requires the entire fit budget.
        fcntl.flock(stream, fcntl.LOCK_EX if limited else fcntl.LOCK_SH)
        report_phase("evaluating")
        yield


def in_run_lane() -> bool:
    """Only the parent handles external notifications."""
    return _lane.get() is not None
