"""Worker-local observations. No training identity, checkpoint or RNG depends on these records."""

from __future__ import annotations

import atexit
from collections.abc import Iterable
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
from types import CodeType, FrameType
from uuid import uuid4

from utils import provenance_store as store
from utils.provenance_options import load_settings

_NUMERIC = frozenset(
    "random_state seed test_size n_trials cv_folds n_folds epochs batch_size learning_rate latent_dim "
    "runs n_generations min_pop max_pop cxpb mutpb early_stop_folds early_stop_gens folds "
    "critic_steps lr beta1 beta2 lambda_gp n_estimators population_size generations automl_trials num_runs n_splits"
    .split()
)
_SECTIONS = frozenset(
    "execution hyperparameters_optimization dataset genetic_algorithm extra_trees stacking evaluation automl pca rfe"
    " wgangp training generator discriminator gradient_penalty generation dataloader input split model early_stop"
    " cross_validation".split()
)
_LIMIT = 4096
_active: Attempt | None = None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _settings(config: dict, depth: int = 0) -> dict:
    """Retain only known scientific keys and numeric values, never arbitrary YAML strings or keys."""
    result: dict = {}
    for key, value in config.items():
        if key in _NUMERIC and type(value) in (int, float) and -1e100 < value < 1e100:
            result[key] = value
        elif key in _SECTIONS and depth < 4 and isinstance(value, dict):
            child = _settings(value, depth + 1)
            if child:
                result[key] = child
    return result


def _arguments(argv: list[str]) -> dict:
    result: dict = {}
    for index, token in enumerate(argv):
        if not token.startswith("--"):
            continue
        option, sep, value = token[2:].partition("=")
        key = option.replace("-", "_")
        if not sep and index + 1 < len(argv):
            value = argv[index + 1]
        if key in _NUMERIC and re.fullmatch(r"[+-]?(?:\d{1,18}(?:\.\d{0,18})?|\.\d{1,18})(?:[Ee][+-]?\d{1,2})?", value):
            result[key] = float(value) if "." in value or "e" in value.lower() else int(value)
        if key == "mode" and value in {"train", "gen", "both"}:
            result[key] = value
    return result


def _effective(producer: str, config: dict, cli: dict) -> dict:
    """Project known scientific overrides without confusing similarly named settings across sections."""
    paths: dict[str, dict[str, tuple[str, ...]]] = {
        "wgangp": {
            "seed": ("wgangp.seed",),
            **{
                key: (f"training.{key}",)
                for key in ("epochs", "batch_size", "lr", "critic_steps", "beta1", "beta2", "lambda_gp")
            },
            "latent_dim": ("generator.latent_dim",),
            "mode": ("wgangp.mode",),
        },
        "genetic_algorithm": {
            "runs": ("execution.runs",),
            "test_size": ("dataset.test_size",),
            "cv_folds": ("genetic_algorithm.cross_validation.n_folds",),
            "early_stop_folds": ("genetic_algorithm.early_stop.folds",),
            "early_stop_gens": ("genetic_algorithm.early_stop.generations",),
            **{key: (f"genetic_algorithm.{key}",) for key in ("n_generations", "min_pop", "max_pop", "cxpb", "mutpb")},
        },
        "stacking": {"automl_trials": ("automl.n_trials",)},
        "extra_trees": {
            "random_state": ("extra_trees.model.random_state", "dataset.random_state"),
            "n_estimators": ("extra_trees.model.n_estimators",),
            "cv_folds": ("extra_trees.cross_validation.n_folds",),
        },
    }
    for selector in ("rfe", "pca"):
        paths[selector] = {
            "random_state": (f"{selector}.model.random_state",),
            "n_folds": (f"{selector}.cross_validation.n_folds",),
        }
    result = _settings(config)
    for key, value in cli.items():
        for path in paths.get(producer, {}).get(key, ()):
            *sections, field = path.split(".")
            node = result
            for section in sections:
                node = node.setdefault(section, {})
            node[field] = value
    return result


def _source(script: Path) -> dict:
    result: dict = {"execution_revision": None, "dirty": None, "package_revision": None}
    try:
        result["entry_sha256"] = store.file_digest(script)
        if (script.parent / ".git").exists():

            def git(*args: str) -> str:
                return subprocess.check_output(
                    ["git", "--no-optional-locks", *args],
                    cwd=script.parent,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                    text=True,
                ).strip()

            revision = git("rev-parse", "HEAD")
            if re.fullmatch("[0-9a-f]{40,64}", revision):
                result["execution_revision"] = revision
                result["dirty"] = bool(git("status", "--porcelain", "--untracked-files=normal"))
    except (OSError, ValueError, subprocess.SubprocessError):
        pass  # Distributed archives and inaccessible repositories have unknown revisions.
    return result


def _environment() -> dict:
    versions = {}
    for name in ("numpy", "pandas", "scikit-learn", "torch", "optuna"):
        try:
            version = metadata.version(name).partition("+")[0]
        except metadata.PackageNotFoundError:
            continue
        if re.fullmatch(r"[0-9.]+(?:[abrcevd]+\d+)?", version):
            versions[name] = version
    return dict(
        python=platform.python_version(),
        system=platform.system(),
        machine=platform.machine(),
        cpu_count=os.cpu_count(),
        packages=versions,
    )


def _ordered(values: Iterable, *, indices: bool) -> dict:
    """Length-frame ordered membership without retaining rows or concatenating indices."""
    digest = hashlib.sha256()
    count = 0
    for value in values:
        data = (str(int(value)) if indices else str(value)).encode("utf-8")
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
        count += 1
    return {"count": count, "sha256": digest.hexdigest()}


class Attempt:
    """A single coordinator lifetime, including a possible lookup of old artifacts."""

    def __init__(self, root: Path, producer: str, script: Path, argv: list[str], config: dict):
        self.pid = os.getpid()
        self.root = root.absolute()
        token = os.getenv("DDOS_DETECTOR_BOOT_RUN_ID") or os.getenv("DDOS_DETECTOR_OOM_EXECUTION_ID") or uuid4().hex
        self.identity = dict(
            schema_version=1,
            producer=producer,
            logical_id=store.stable_digest([producer, token]),
            attempt_id=uuid4().hex,
        )
        cli = _arguments(argv)
        self.start = dict(
            **self.identity,
            observed_at=_now(),
            state="started",
            source=_source(script),
            environment=_environment(),
            yaml=_settings(config),
            cli=cli,
            effective=_effective(producer, config, cli),
        )
        self.events: list[dict] = []
        self.seen: set[tuple] = set()
        self.omitted = 0
        self.hits = 0
        self.cache_only = False
        self.trained = False
        self.outcome = "interrupted"
        store.publish(self.root, self.start)

    def add(self, **event) -> None:
        """Cap retained evidence explicitly, even for unbounded parameter sweeps."""
        if len(self.events) < _LIMIT:
            self.events.append(event)
        else:
            self.omitted += 1

    def observe(self, path: str | Path, role: str) -> None:
        """Deduplicate identical snapshots while retaining changes at the same path."""
        if len(self.events) >= _LIMIT:
            self.omitted += 1
            return
        try:
            artifact = Path(path)
            if artifact.absolute().is_relative_to(self.root):
                self.add(role=role, sha256=None)
                return
            info = artifact.stat()
            key = (role, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
            if key not in self.seen:
                self.add(role=role, sha256=store.file_digest(artifact), size=info.st_size)
                self.seen.add(key)
        except (OSError, ValueError):
            self.add(role=role, sha256=None)

    def finish(self) -> Path:
        """Finalize once, without attributing any historical training to this invocation."""
        record = dict(
            **self.identity,
            observed_at=_now(),
            state=self.outcome,
            start_sha256=store.stable_digest(self.start),
            original_training_revision=None,
            cache_hits=self.hits,
            evidence=self.events,
            omitted=self.omitted,
        )
        return store.publish(self.root, record)


def enabled() -> bool:
    """Only the process owning the current attempt may add observations."""
    return _active is not None and _active.pid == os.getpid()


def record_input(path: str | Path) -> None:
    """Observe an input at a producer boundary."""
    if _active and enabled():
        _active.observe(path, "input")


def record_output(path: str | Path) -> None:
    """Observe a committed output outside the manifest store."""
    if _active and enabled():
        _active.observe(path, "output")


def record_digest(role: str, sha256: object, *, size: object = None) -> None:
    """Use an existing producer hash only when it has the expected shape."""
    if _active and enabled() and role in ("input", "output"):
        digest = sha256 if isinstance(sha256, str) and re.fullmatch("[0-9a-f]{64}", sha256) else None
        if type(size) is int and size >= 0:
            _active.add(role=role, sha256=digest, size=size)
        else:
            _active.add(role=role, sha256=digest)


def record_features(names: Iterable) -> None:
    """Observe ordered feature names without storing their text."""
    if _active and enabled():
        _active.add(role="features", **_ordered(names, indices=False))


def record_split(train_indices: Iterable, test_indices: Iterable, *, seed=None, role: str = "holdout") -> None:
    """Hash local ordered row positions separately for each split role."""
    if _active and enabled():
        _active.add(
            role=role if role in ("holdout", "fold", "validation") else "unknown",
            train=_ordered(train_indices, indices=True),
            test=_ordered(test_indices, indices=True),
            seed=seed if type(seed) is int else None,
        )


def record_hpo(identity: dict, experiment: str) -> None:
    """Reuse HPO's verified membership and search digests without reading samples twice."""
    if not _active or not enabled():
        return
    keys = (
        "source_sha256",
        "train_rows_sha256",
        "test_rows_sha256",
        "sample_rows_sha256",
        "folds_sha256",
        "clean_rows_sha256",
    )
    evidence = {key: identity.get(key) for key in keys}
    evidence["experiment"] = experiment
    safe = {
        key: value for key, value in evidence.items() if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)
    }
    safe.update({key: identity[key] for key in ("seed", "fold_count") if type(identity.get(key)) is int})
    _active.add(role="tuning", **safe)


def record_selection(row: dict, recovered: int, reused: bool) -> None:
    """Bind the winning parameters and actual reuse to the verified tuning population."""
    if _active and enabled():
        _active.add(
            role="tuning",
            experiment=row["experiment_id"],
            source_sha256=row["source_sha256"],
            parameters_sha256=store.stable_digest(row["best_params"]),
            budget=int(row["n_trials"]),
            recovered=recovered,
            refit=not reused,
            held_out_test_used=False,
        )


_relay: ContextVar = ContextVar("augmentation_relay", default=None)


@contextmanager
def relay_augmentation(channel):
    """Send only bounded selection digests back to a supervising process."""
    token = _relay.set(channel)
    try:
        yield
    finally:
        _relay.reset(token)


def accept_augmentation(event: dict) -> None:
    """Validate a worker observation before storing it in the coordinator's manifest."""
    if not _active or not enabled():
        return
    if event.get("role") == "generation":
        store.validate_generation_event(event)
        _active.add(**event)
        return
    expected = {"role", "ratio", "seed", "selected", "allocation_sha256", "selection_sha256"}
    if set(event) != expected or event["role"] != "augmentation" or not store.valid_augmentation(event):
        raise ValueError("Invalid worker augmentation evidence")
    _active.add(**event)


def record_augmentation(indices: Iterable, ratio: float, seed: int, *, quotas=None, selection=None) -> None:
    """Bind the actual ordered synthetic selection to its requested ratio and seed."""
    channel = _relay.get()
    if channel is not None or (_active and enabled()):
        allocation = {str(i): int(n) for i, n in quotas.items()} if quotas is not None else None
        event = dict(
            role="augmentation",
            ratio=float(ratio),
            seed=int(seed),
            selected=_ordered(indices, indices=True),
            allocation_sha256=store.stable_digest(allocation) if allocation is not None else None,
            selection_sha256=store.stable_digest(selection) if selection is not None else None,
        )

        if channel is not None:
            channel({"status": "augmentation_evidence", "event": event})
        elif _active:
            _active.add(**event)


def record_generation(manifest: dict) -> None:
    """Record producer evidence without exposing labels, filenames or settings text."""
    channel = _relay.get()
    if channel is None and (not _active or not enabled()):
        return
    population = manifest.get("population")
    if not isinstance(population, dict):
        return
    training = manifest.get("training_input_population") or {}
    settings = manifest.get("identity", {}).get("settings", {})
    safe = {}
    for field in ("source_sha256", "train_rows_sha256", "encoded_sha256"):
        value = training.get(field)
        if isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value):
            safe[field] = value
    counts = population.get("class_counts")
    validation = manifest.get("validation_source_sha256")
    if isinstance(validation, str) and re.fullmatch("[0-9a-f]{64}", validation):
        safe["validation_source_sha256"] = validation
    if counts:
        safe["allocation_sha256"] = store.stable_digest(counts)
    if settings:
        safe["settings_sha256"] = store.stable_digest(settings)
    if type(settings.get("seed")) is int:
        safe["seed"] = settings["seed"]
    if type(population.get("rows")) is int:
        safe["rows"] = population["rows"]
    for name in ("sha256", "generator_sha256", "quality_report_sha256"):
        digest = population.get(name)
        if isinstance(digest, str) and re.fullmatch("[0-9a-f]{64}", digest):
            safe[name] = digest
    event = dict(
        role="generation",
        complete_history=manifest.get("training_population_has_legacy_history") is False,
        **safe,
    )
    if channel is not None:
        channel({"status": "augmentation_evidence", "event": event})
    elif _active:
        _active.add(**event)


def record_cache_hit(*, count: int = 1, complete: bool = False) -> None:
    """Count validated reuse. Only an entirely replayed invocation can be called cached."""
    if _active and enabled():
        _active.hits += count
        _active.add(role="cache", state="cached", count=count)
        if complete:
            _active.cache_only = True


def record_study(*, reused: bool) -> None:
    """For HPO, all observed studies must reuse every trial and the validated winning export."""
    if _active and enabled() and _active.identity["producer"] == "hyperparameters_optimization":
        _active.trained |= not reused
        _active.cache_only = not _active.trained and _active.hits > 0


def _close() -> None:
    global _active
    if _active and enabled():
        attempt, _active = _active, None
        try:
            attempt.finish()
        except (OSError, ValueError):
            print("Provenance finalization failed. The attempt remains unconfirmed.", file=sys.stderr)


def _watch_return(code: CodeType, attempt: Attempt) -> None:
    """Observe only normal entry-module return without changing byte-hashed producer scripts."""
    monitor = getattr(sys, "monitoring", None)
    if monitor is None:
        attempt.outcome = "unknown"
        return
    for tool in (3, 4):
        if monitor.get_tool(tool) is None:
            break
    else:
        attempt.outcome = "unknown"
        return

    def returned(*args) -> None:
        attempt.outcome = "cached" if attempt.cache_only else "completed"
        monitor.set_local_events(tool, code, 0)
        monitor.register_callback(tool, monitor.events.PY_RETURN, None)
        monitor.free_tool_id(tool)

    monitor.use_tool_id(tool, "experiment provenance")
    monitor.register_callback(tool, monitor.events.PY_RETURN, returned)
    monitor.set_local_events(tool, code, monitor.events.PY_RETURN)


def begin_cli(script_path: str, producer: str) -> None:
    """Attach once to an actual entry module, never the supervising parent or imported libraries."""
    global _active
    from utils.boot_recovery import INSPECTION

    argv = sys.argv[1:]
    if enabled() or any(arg.partition("=")[0] in INSPECTION for arg in argv):
        return
    script = Path(script_path).resolve()
    frame: FrameType | None = sys._getframe(1)
    while frame and not (frame.f_code.co_name == "<module>" and Path(frame.f_code.co_filename).resolve() == script):
        frame = frame.f_back
    if frame is None or frame.f_globals.get("__name__") != "__main__":
        return
    settings, config = load_settings(script_path, producer, argv)
    if not settings.enabled:
        return
    if os.name != "posix":
        print("Provenance unavailable. Safe local publication requires POSIX.", file=sys.stderr)
        return
    try:
        _active = Attempt(settings.directory, producer, script, argv, config)
    except OSError as exc:
        raise ValueError("Cannot publish provenance. Check the dedicated provenance directory.") from exc
    atexit.register(_close)
    _watch_return(frame.f_code, _active)
    _declared_input(producer, argv, config)


def _declared_input(producer: str, argv: list[str], config: dict) -> None:
    """Identify explicit file inputs only. Directory discovery belongs to individual loaders."""
    keys: tuple[str, ...]
    if producer in {"extra_trees", "pca", "rfe"}:
        keys = (producer, "execution", "dataset_path")
    elif producer == "wgangp":
        keys = ("wgangp", "csv_path")
    elif producer == "genetic_algorithm":
        keys = ("paths", "csv_path")
    else:
        return
    value: object = config
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    for index, token in enumerate(argv):
        flag, sep, raw = token.partition("=")
        if flag.replace("-", "_") == "__" + keys[-1]:
            value = raw if sep else (argv[index + 1] if index + 1 < len(argv) else None)
    if isinstance(value, str) and value and _active:
        _active.observe(Path(value), "declared_input")
