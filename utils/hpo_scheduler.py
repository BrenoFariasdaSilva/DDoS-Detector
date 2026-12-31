"""Schedule isolated classifier studies in stable order within one representation."""

from collections import deque
from dataclasses import dataclass, field, replace
import json
import math
import os
from pathlib import Path
from queue import Empty, Full, Queue
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread
import time
from typing import Any

import joblib
import psutil

from classifiers.hpo_catalog import NEURAL_NAMES
from utils import hpo_titles
from utils.hpo_adaptive import MEASURED_MODELS, TrialMemory, renewal
from utils.oom_restart import AUTO_RESTART_ATTEMPT_ENV
from utils.hpo_progress import SearchProgress, emit_progress
from utils.hpo_reporting import Execution, Fold, Unit, label
from utils.hpo_resources import Request, limits, plan

_MIB = 1024**2
_NATIVE = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMEXPR_MAX_THREADS",
    "GOTO_NUM_THREADS",
)


def _request(name, model, grid, controls, jobs, size, rows, classes):
    """Bound private fold copies, native workspaces and retained trees conservatively."""
    params = model.get_params(deep=False)
    if not grid:
        raise ValueError(f"{name}: no valid parameter combinations")
    if type(model).__module__.startswith("thundersvm"):
        raise ValueError("ThunderSVM cannot verify classifier CPU limits; use legacy sequential HPO")
    for choice in grid:
        effective = params | choice
        if name == "XGBoost" and effective.get("booster") == "gblinear":
            raise ValueError("Managed XGBoost excludes gblinear because its shotgun updater is nondeterministic")
        if any(effective.get(key) is not None for key in ("nthread", "num_threads", "nthreads", "num_thread")):
            raise ValueError(f"{name}: conflicting native thread override")
        if any(
            str(effective.get(key, "")).lower().startswith(("gpu", "cuda"))
            for key in ("device", "device_type", "tree_method", "predictor")
        ):
            raise ValueError(f"{name}: accelerator isolation is unavailable for managed HPO")
        if "random_state" in effective and effective["random_state"] is None:
            raise ValueError(f"{name}: managed studies require a deterministic random_state")
    trials = controls.get("trial_workers_by_model", {}).get(name, 1)
    threads = controls["classifier_threads_by_model"].get(name, controls["classifier_threads"])
    if threads is None:
        # Single-worker legacy default retains a smaller inner reservation.
        from utils.hpo_search import available_jobs

        threads = -1 if trials > 1 else available_jobs(jobs)
    scalable = name in {"Random Forest", "Extra Trees", "XGBoost"}
    cap = jobs if jobs > 0 else sys.maxsize
    private = 384 + 10 * size
    if name in {"Random Forest", "Extra Trees"}:
        trees = max(c.get("n_estimators", params["n_estimators"]) for c in grid)
        cap = min(cap, trees)
        private += math.ceil(trees * 2 * rows * (80 + 8 * classes) / _MIB)
    if name in {"XGBoost", "LightGBM"}:
        trees = max(c.get("n_estimators", params.get("n_estimators")) or 100 for c in grid)
        private += math.ceil(trees * classes * min(2 * rows, 2**12) * 128 / _MIB)
    if name == "SVM":
        private += math.ceil(max(c.get("cache_size", params["cache_size"]) for c in grid))
    neural = name in NEURAL_NAMES
    if neural:
        if params.get("torch_threads", 1) != 1 or params.get("data_loader_workers", 0):
            raise ValueError(f"{name}: managed HPO requires torch_threads=1 and data_loader_workers=0")
        private += 1024
    if trials > 1:
        if neural:
            raise ValueError(f"{name}: Torch requires one trial per process")
        # Each parallel fit owns the same fold copies and estimator as a serial fit.
        # Keep idle process overhead reserved between batches.
        return Request(threads, min(trials, len(grid), jobs if jobs > 0 else trials), 384, private + 16 + size)
    return Request(threads, cap if scalable else 1, private, 16 + size, neural)


def _stage(path, dataset, representation):
    """Persist numeric arrays once. Preserve per-column dtypes and the original refit index."""
    selected = dataset.X.loc[:, list(representation.inputs)]
    sample = selected.iloc[dataset.sample].to_numpy()
    columns = {key: selected[key].to_numpy() for key in selected}
    if any(a.dtype.hasobject for a in [sample, *columns.values(), dataset.y]):
        raise ValueError("HPO shared inputs require numeric arrays")
    values = vars(dataset).copy()
    del values["X"]
    values["folds"] = tuple(dataset.folds)
    # Only an exclusive LSTM consumes sequence metadata. Never map object arrays.
    metadata = values.pop("sequence_metadata")
    values["sequence_metadata"] = None
    joblib.dump(
        dict(
            dataset=values,
            sample=sample,
            labels=dataset.y[dataset.sample],
            columns=columns,
            index=selected.index.to_numpy(),
        ),
        path,
    )
    if metadata is not None:
        joblib.dump(metadata, path.with_suffix(".sequence"))


@dataclass
class StudyState:
    """Local progress and process ownership remain separate from the global counter."""

    index: int
    options: dict
    observer: Any
    context: str
    process_name: str | None = field(default=None, kw_only=True)
    seen: set[int] = field(default_factory=set)
    failed: set[int] = field(default_factory=set)
    samples: deque[float] = field(default_factory=lambda: deque(maxlen=31))
    process: subprocess.Popen | None = None
    reader: Thread | None = None
    stopping: Event = field(default_factory=Event)
    started: float = 0
    slots: int = 0
    row: dict | None = None
    recovered: int = 0
    reused: bool = False
    memory: TrialMemory = field(default_factory=TrialMemory)

    def activate(self, execution, queued):
        """Restore the local state before delivering a single ordered event."""
        execution.active = execution.studies[self.index]
        execution.seen, execution.failed, execution.samples = self.seen, self.failed, self.samples
        execution.workers = max(1, min(self.slots, self.options.get("trial_limit", 1)))
        successor = next((s for s in queued if s.done != s.total), None)
        execution.next_name = "none"
        if successor is not None:
            execution.next_name = "unknown" if successor.done is None else label(successor.name)

    def launch(self, descriptor, study, events):
        """Use exec with private environment limits, never fork an initialized runtime."""
        env = dict(os.environ, **dict.fromkeys(_NATIVE, "1"))
        env["DDOS_HPO_CLASSIFIER"] = study.name
        env["DDOS_HPO_PROCESS_NAME"] = self.process_name or ""
        env["OMP_DYNAMIC"] = "FALSE"
        env["OMP_MAX_ACTIVE_LEVELS"] = "1"
        root = str(Path(__file__).resolve().parents[1])
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (root, env.get("PYTHONPATH"))))
        job = descriptor.parent / f"study-{self.index}"
        joblib.dump((self.options, study), job)
        self.started = time.monotonic()
        process = subprocess.Popen(
            [sys.executable, *("-W" + option for option in sys.warnoptions), "-m", "utils.hpo_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        self.process = process
        assert process.stdout and process.stdin
        output = process.stdout

        def publish(event):
            while not self.stopping.is_set():
                try:
                    events.put((study.name, event), timeout=0.2)
                    return
                except Full:
                    continue

        @hpo_titles.thread(self.process_name, "Events", study.name)
        def read():
            try:
                for line in output:
                    publish(json.loads(line))
            except (OSError, ValueError) as exc:
                publish(["error", type(exc).__name__, False])
            finally:
                publish(["exit"])

        self.reader = Thread(target=read, name=f"HPO events: {study.name}")
        self.reader.start()
        process.stdin.write((json.dumps(str(job)) + "\n").encode())
        process.stdin.flush()

    def grant(self, slots):
        """Send a positive lease or stop a drained worker with zero."""
        assert self.process and self.process.stdin and slots >= 0
        self.process.stdin.write(f"{slots}\n".encode())
        self.process.stdin.flush()

    def close(self):
        """Wait for actual process exit before releasing mappings or reservations."""
        process = self.process
        if process is None:
            return 0
        self.stopping.set()
        try:
            code = process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            code = process.wait()
        if self.reader:
            self.reader.join()
        if process.stdout:
            process.stdout.close()
        if process.stdin:
            process.stdin.close()
        self.process = None
        return code


def _resident(states, requests):
    total = 0
    for name, state in states.items():
        if state.process:
            try:
                private = psutil.Process(state.process.pid).memory_full_info().uss // _MIB
                total += min(private, requests[name].private_mb)
            except (psutil.Error, AttributeError, NotImplementedError):
                continue
    return total


def run_scope(
    runtime,
    dataset,
    representation,
    models,
    plans,
    paths,
    dataset_name,
    settings,
    hardware,
    execution,
    offset,
    controls,
    skip_existing,
):
    """Own admission, ordered event delivery and cleanup for one compatible input scope."""
    if execution is None:
        execution = Execution(time.monotonic(), "standalone")
        execution.plan(
            [Unit.from_dataset(dataset_name, dataset.path, dataset.identity)],
            [representation.strategy],
            {k: len(v) for k, v in plans.items()},
        )
        offset = 0
    config = runtime.HPO_RUNTIME_CONFIG
    hpo = config["hyperparameters_optimization"]
    jobs = int(hpo["execution"].get("n_jobs", -2))
    if not jobs:
        raise ValueError("n_jobs cannot be zero")
    size = max(1, math.ceil(len(dataset.X) * len(representation.inputs) * 8 / _MIB))
    # Budget index arrays and page alignment as well as the two feature views.
    shared = 2 * size + math.ceil(
        (len(dataset.X) * (64 + 8 * len(dataset.folds)) + 512 * len(representation.inputs)) / _MIB
    )
    if dataset.sequence_metadata is not None:
        shared += math.ceil(dataset.sequence_metadata.memory_usage(deep=True).sum() / _MIB)
    requests = {}
    states = {}
    adaptive = controls.get("adaptive_trials", False)
    retry = int(os.environ.get(AUTO_RESTART_ATTEMPT_ENV, "0")) if adaptive else 0
    if retry:
        controls = {**controls, "classifier_workers": 1}
    for i, (name, (model, _)) in enumerate(models.items()):
        execution.studies[offset + i].width = len(representation.outputs)
        requests[name] = _request(
            name, model, plans[name], controls, jobs, size, len(dataset.train), len(dataset.identity["classes"])
        )
        if retry:
            # A large configured cap may far exceed the failed lease. Retry serially.
            requests[name] = replace(requests[name], cap=1)
        context = f"{dataset_name} | {dataset.path.name} | {representation.strategy} | {name} ({i+1}/{len(models)})"
        observer = runtime.SearchNotifier(runtime.notify_hpo, context, settings.progress_pct)
        options = dict(
            representation=representation,
            model_name=name,
            trial_limit=controls.get("trial_workers_by_model", {}).get(name, 1),
            adaptive_trials=adaptive and not retry,
            model=model,
            combinations=plans[name],
            cache_root=paths[0],
            export_root=paths[1],
            results_path=paths[2],
            dataset_name=dataset_name,
            linear_substitution=runtime.USE_LINEAR_SVC_FOR_LINEAR_KERNEL and name == "SVM",
            svm_max_iter=runtime.SVM_MAX_ITER,
            skip_existing=skip_existing,
            hardware=hardware,
            performance_config={
                "stacking": {k: v for k, v in config.get("stacking", {}).items() if k.endswith("_performance")},
                "hyperparameters_optimization": {"classifier_performance": hpo.get("classifier_performance", {})},
            },
        )
        states[name] = StudyState(
            offset + i,
            options,
            observer if runtime.TELEGRAM_BOT is not None else None,
            context,
            process_name=getattr(runtime, "CURRENT_RUNTIME_PROCESS_NAME", None),
        )
    if skip_existing:
        from utils.hpo_reporting import current_study
        from utils.hpo_search import NeedsWorker, cache_only, run_search

        # A locked recheck must prove both the complete grid and the fitted export
        # before the coordinator may finish a study without starting a worker.
        for name, state in states.items():
            study = execution.studies[state.index]
            if study.done != study.total:
                continue
            token = current_study.set((execution, state.index))
            mode = cache_only.set(True)
            try:
                state.started = time.monotonic()
                state.row = run_search(
                    dataset=dataset,
                    metric_fn=runtime.compute_metrics_from_predictions,
                    progress_callback=state.observer,
                    **state.options,
                )
            except NeedsWorker:
                state.started = 0
            else:
                del requests[name]
                _complete(runtime, state)
            finally:
                cache_only.reset(mode)
                current_study.reset(token)
    if not requests:
        return [state.row for state in states.values()]
    with TemporaryDirectory(prefix="hpo-") as folder:
        descriptor = Path(folder) / "inputs"
        if shutil.disk_usage(folder).free < (shared + 64) * _MIB:
            raise OSError("Insufficient temporary storage for HPO mappings")

        def budget(staging=0):
            return limits(
                controls,
                shared_mb=shared,
                low_memory=runtime.LOW_MEMORY,
                n_jobs=jobs,
                staging_mb=staging,
                resident_mb=_resident(states, requests),
            )

        plan(requests, {}, budget(shared + 2 * size))
        _stage(descriptor, dataset, representation)
        try:
            _coordinate(runtime, execution, states, requests, descriptor, controls, budget)
        except BaseException:
            # A worker may have committed a trial before dying without an event.
            from utils.hpo_search import preview

            for name, state in states.items():
                if not state.started or state.row is not None:
                    continue
                try:
                    recovered = preview(
                        dataset,
                        representation,
                        name,
                        models[name][0],
                        plans[name],
                        paths[0],
                        state.options["linear_substitution"],
                        runtime.SVM_MAX_ITER,
                    )
                except (ValueError, OSError):
                    recovered = None
                execution.reconcile(execution.studies[state.index], recovered)
            raise
    # Process-local observers never run inside the isolated study workers.
    # Only the coordinator's locked, validated fast path proves a cache-only invocation.
    from utils import provenance

    if provenance.enabled():
        provenance.record_study(reused=False)
        for name in requests:
            row = states[name].row
            if row is not None:
                provenance.record_hpo(dataset.identity, row["experiment_id"])
                provenance.record_selection(row, states[name].recovered, states[name].reused)
            provenance.record_features(representation.outputs)
        provenance.record_output(paths[2])
    return [state.row for state in states.values()]


def _complete(runtime, state):
    """Notify once after durable results and successful worker exit."""
    runtime.notify_hpo(
        f"HPO complete | {state.context} | CV F1={state.row['best_cv_f1_score']:.6f} | Results saved |"
        f" Trials: {state.row['n_trials']} | Elapsed: {time.monotonic()-state.started:.0f}s"
    )


def _trial_request(state, original, name, phase, active):
    """Cap a study by its unfinished grid and sample private MiB only during rolling fits."""
    if phase != "batch":
        return replace(original, cap=1)
    remaining = len(state.options["combinations"]) - len(state.seen)
    if not 0 <= active <= remaining:
        raise RuntimeError("Trial count exceeds remaining grid")
    cost = original.per_slot_mb
    if state.options.get("adaptive_trials") and name in MEASURED_MODELS:
        private = None
        if active:
            try:
                private = math.ceil(psutil.Process(state.process.pid).memory_full_info().uss / _MIB)
            except (psutil.Error, AttributeError, NotImplementedError, OSError):
                pass
        cost = state.memory.estimate(cost, private, active, time.monotonic())

    return replace(original, cap=max(1, min(original.cap, remaining)), per_slot_mb=cost)


def _coordinate(runtime, execution, states, requests, descriptor, controls, budget):
    """Replan from actual leases, never resizing a running fit or anticipating a release."""
    events: Queue = Queue(maxsize=128)
    leased: dict[str, int] = {}
    previous = None
    reason = "initial"
    old: dict[str, int] = {}
    errors: list[BaseException] = []
    pending = dict(requests)
    stop = False
    deadline = math.inf

    def log(detail):
        execution.write(f"[HPO][SCHEDULE] | Execution: {execution.execution_id} | {detail}")

    caps = {k: r.cap if r.cap < sys.maxsize else "CPU budget" for k, r in requests.items()}
    log(f"requested={controls} | useful caps={caps} | serial fallback for unverified scaling")
    try:
        while pending:
            if time.monotonic() >= deadline:
                errors.append(TimeoutError("HPO worker drain timed out"))
                break
            if reason and not stop:
                capacity = budget()
                # A paused process keeps its base reservation even after returning compute.
                resident = {k for k in pending if states[k].process is not None}
                decision = plan(pending, leased, capacity, resident=resident)
                for key, slots in decision.grants.items():
                    state = states[key]
                    if state.slots != slots:
                        state.samples.clear()
                    state.slots = slots
                    leased[key] = slots
                    if state.process is None:
                        state.launch(descriptor, execution.studies[state.index], events)
                    else:
                        state.grant(slots)
                signature = (capacity.cpu, decision.target, leased.copy(), decision.waiting)
                if previous != signature:
                    deferred = {k: v for k, v in decision.target.items() if leased.get(k) != v}
                    used = sum(pending[k].private_mb for k in resident - leased.keys())
                    used += sum(pending[k].memory(n) for k, n in leased.items())
                    log(
                        f"{reason} | {' '.join(capacity.reasons)} | old={old} target={decision.target} "
                        f"leased={leased} free={capacity.cpu-sum(leased.values())} private={used}MiB "
                        f"waiting={decision.waiting} deferred={deferred}"
                    )
                    previous = signature
                    old = leased.copy()
            reason = ""
            try:
                name, (kind, *args) = events.get(timeout=1)
            except Empty:
                reason = "resource check"
                continue
            state = states[name]
            queued = [execution.studies[states[k].index] for k in pending if states[k].process is None]
            state.activate(execution, queued)
            if kind == "ready":
                active = args[2] if len(args) == 3 else 0
                if state.options.get("trial_limit", 1) > 1:
                    updated = _trial_request(state, requests[name], name, args[0], active)
                    if updated.per_slot_mb != pending[name].per_slot_mb:
                        log(
                            f"{name} active={active} peak/fit={state.memory.peak}MiB"
                            f" estimate/fit={updated.per_slot_mb}MiB"
                        )
                    pending[name] = updated
                elif name in {"Random Forest", "Extra Trees"}:
                    choice = state.options["combinations"][args[1]]
                    trees = choice.get("n_estimators", state.options["model"].n_estimators)
                    pending[name] = replace(requests[name], cap=min(requests[name].cap, trees))
                reason = f"{name} {args[0]} {args[1]+1}"
                if active:
                    if not state.options.get("adaptive_trials") or args[0] != "batch":
                        raise RuntimeError("Unexpected active HPO lease")
                    if stop:
                        state.grant(0)
                        continue
                    capacity = budget()
                    resident = {k for k in pending if states[k].process is not None}
                    target = plan(pending, leased, capacity, resident=resident).target.get(name, 0)
                    slots = renewal(name, active, target, pending, leased, resident, capacity)
                    if state.slots != slots:
                        state.samples.clear()
                    state.slots = leased[name] = slots
                    state.grant(slots)
                else:
                    del leased[name]
                    if stop:
                        state.grant(0)
            elif kind == "begin":
                execution.begin(state.index, *args, next_name=execution.next_name)
                state.recovered = len(args[1])
                if args[1]:
                    from utils import provenance

                    if provenance.enabled():
                        provenance.record_cache_hit(count=len(args[1]))
                reason = f"{name} recovery"
                state.seen = execution.seen
            elif kind == "reconcile":
                execution.reconcile(execution.active, *args)
            elif kind == "fold":
                execution.fold(Fold(*args))
            elif kind == "persisted":
                execution.persisted(*args)
            elif kind == "failure":
                execution.failure(*args)
                errors.append(RuntimeError(f"{name} trial {args[0]+1} failed"))
            elif kind == "event":
                execution.event(*args)
            elif kind == "progress":
                progress = SearchProgress(**args[0])
                state.reused = progress.phase == "reuse"
                emit_progress(state.observer, progress)
            elif kind == "message":
                execution.write(args[0])
            elif kind == "effective":
                if args[0] != leased[name]:
                    raise RuntimeError(f"{name} reported inconsistent estimator settings")
                log(f"{name} study={execution.active.experiment} slots={args[0]} native={args[1]}")
            elif kind == "result":
                state.row = args[0]
            elif kind == "error":
                errors.append((MemoryError if args[1] else RuntimeError)(f"{name}: {args[0]}"))
            elif kind == "exit":
                code = state.close()
                leased.pop(name, None)
                del pending[name]
                reason = f"{name} exit={code}"
                if code or state.row is None:
                    errors.append(RuntimeError(f"{name} worker exited {code} without completing the study"))
                else:
                    _complete(runtime, state)
            else:
                raise RuntimeError(f"Unexpected HPO worker event: {kind}")
            if errors and not stop:
                stop = True
                deadline = time.monotonic() + 60
                for key in list(pending):
                    if states[key].process is None:
                        del pending[key]
                    elif key not in leased:
                        states[key].grant(0)
        if not pending:
            log("drained | leased={} waiting={}")
        if errors:
            raise next((e for e in errors if isinstance(e, MemoryError)), errors[0])
    finally:
        for state in states.values():
            state.stopping.set()
            if state.process and state.process.poll() is None:
                state.process.terminate()
        for state in states.values():
            state.close()
        execution.failed = {s.index * execution.total + i for s in states.values() for i in s.failed}
