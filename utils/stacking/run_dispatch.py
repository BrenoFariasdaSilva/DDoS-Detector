"""Prepare one dataset scope, admit pending runs and publish in numeric order."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from contextlib import contextmanager, redirect_stderr, redirect_stdout, closing
from dataclasses import dataclass, replace
from pathlib import Path
from time import monotonic

from utils.stacking.worker_planning_history import timing_key, timing_scope
from utils.stacking import combined_orchestration, separate_orchestration
from utils.stacking.cache_identity import bind_task_models
from utils.stacking.combined_data import CombinedDatasetSession, source_signatures
from utils.stacking.combined_grid_execution import execute_combined_grid
from utils.stacking.dashboard_plan import publish_runtime_plan
from utils.stacking.grid_planning import ConfiguredGrid, GridPlan, compare_augmented_grid_results
from utils.stacking.historical_hpo import recover
from utils.stacking.pending_sort import resolve_policy
from utils.stacking.run_artifacts import ArtifactReads, evaluating_run, preparing_inputs
from utils.stacking.run_inputs import Population, RunView
from utils.stacking.run_resources import (
    Dimensions,
    Reservations,
    bind_resources,
    ensemble_group,
    preflight,
    sequence_groups,
    storage_paths,
)
from utils.stacking.runtime_planning import add_explicit_metadata
from utils.stacking.run_selection import selected_run_ids
from utils.stacking.run_budget import AdmissionError
from utils.stacking.run_outcome import batch, current_outcomes
from utils.stacking.run_context import scope as run_scope, encode, current, telegram_dataset_field
from utils.stacking.run_scheduler import Notice, RunTask, emit, execute_runs, report_phase, write_event


@dataclass(frozen=True)
class Grid:
    """Coordinator-only evidence and ordered scientific intent for one numbered run."""

    config: dict
    features: list
    selectors: separate_orchestration._FeatureSelectors
    parameters: dict
    selection: ConfiguredGrid
    metadata: dict
    modes: list
    synthetic: list
    ratios: list
    tasks: list[dict]
    members: dict


@dataclass(frozen=True)
class Evaluation:
    """The complete spawn payload, without cache rows or fitted state."""

    config: dict
    reference: str
    attacks: list | None
    features: list
    selectors: separate_orchestration._FeatureSelectors
    parameters: dict
    members: dict
    pending: GridPlan
    population: Population
    artifacts: ArtifactReads
    estimates: dict
    log_path: str | None = None


def _independent_candidates(work: Evaluation, tasks: dict):
    """Limit a bypass to the next eight slots with fixed features and independent estimator state."""
    for key in work.pending[:9]:
        feature, _, _, name = key
        # A cold PCA cache, a sequence sidecar or an ensemble couples adjacent evaluations.
        if feature == "PCA Components" or name == "LSTM" or key[:3] in work.members:
            break
        if feature not in ("Full Features", "GA Features", "RFE Features", "Extra Trees Features"):
            continue
        if name in ("KNN", "Nearest Centroid"):
            yield key
        elif name in ("Decision Tree", "XGBoost") and isinstance(
            tasks[key].get("resource_parameters", {}).get("random_state"), int
        ):
            yield key


def _models(runtime, config, parameters):
    defaults = runtime.get_models(config=config)
    runs: list[tuple[bool, dict, dict]] = [(False, defaults, {})]
    if parameters:
        scoped = {
            feature: {name: runtime.clone(defaults[name]).set_params(**values) for name, values in models.items()}
            for feature, models in parameters[runtime.HPO_SCOPED].items()
        }
        runs.append((True, {runtime.HPO_SCOPED: scoped}, parameters))
    return runs


def _evaluate(task: RunTask) -> None:
    """Run just the missing groups through the established locked evaluation path."""
    from utils.stacking.pca_replay import replay_scope

    with (
        evaluating_run(task.payload.population.directory),
        timing_scope(estimates=task.payload.estimates),
        replay_scope(task.payload.population.directory, task.run_id),
    ):
        context = current()
        if task.payload.log_path and context and context.role == "Evaluator":
            from Logger import Logger, SAO_PAULO_TIMEZONE_NAME
            from utils.stacking.run_sinks import contextual_streams

            sink = Logger(task.payload.log_path, clean=False, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME)
            with closing(sink), redirect_stdout(sink), redirect_stderr(sink), contextual_streams():
                _execute_grid(task.payload)
        else:
            _execute_grid(task.payload)


def _execute_grid(work: Evaluation) -> None:
    import stacking as runtime

    config = work.config
    work.artifacts.verify()
    view = RunView(work.population, any(item[2] is not None for item in work.pending))
    from utils.stacking.synthetic_cache import bind

    config = bind(config, view.paths, work.population.synthetic_paths)
    progress = runtime.create_grid_progress(len(work.pending), f"Run {runtime.get_current_experiment_run(config)} grid")
    progress.update(evaluation_plan=work.pending, plan_printed=True, ensemble_members=work.members)
    previous = runtime.CONFIG
    runtime.CONFIG = config
    try:
        report_phase("opened")
        models = _models(runtime, config, work.parameters)
        selectors = work.selectors
        methods = config["stacking"].get("methods", {})
        metric_sort = resolve_policy(config).enabled
        if work.attacks is None:
            separate_orchestration._execute_separate_grid(
                work.reference,
                view.load_original(),
                work.features,
                selectors,
                models,
                work.pending,
                progress,
                {},
                set(),
                config,
                metric_sort_active=metric_sort,
                fs_toggle=methods.get("feature_selection", True),
                _prepared=view,
                _runtime=runtime,
            )
        else:
            execute_combined_grid(
                [],
                list(view.paths),
                list(work.population.synthetic_paths),
                work.reference,
                work.attacks,
                work.reference,
                work.features,
                selectors.ga,
                selectors.pca,
                selectors.rfe,
                selectors.extra_trees,
                models,
                work.pending,
                progress,
                {},
                set(),
                config,
                methods,
                metric_sort_active=metric_sort,
                _data_session=view,
                _runtime=runtime,
            )
        work.artifacts.verify()
        work.population.verify()
    finally:
        runtime.CONFIG = previous
        progress["progress_bar"].close()
        view.close()


def _revision(path: str) -> tuple:
    try:
        return source_signatures([path])
    except FileNotFoundError:
        if Path(path).is_symlink():
            raise
        return ()


class Scope:
    """One owner per combined dataset or separate input file."""

    def __init__(self, reference, attacks, owner, config, runtime, dimensions, feature_names=None):
        """Isolate all cache and plan state for one source population."""
        self.reference = reference
        self.dataset_name = ""
        self.attacks = attacks
        self.mode = "separate_files" if attacks is None else "combined_files"
        self.owner = owner
        self.config = config
        self.runtime = runtime
        self.dimensions = dimensions
        self.feature_names = feature_names
        self.execution_id = runtime.ensure_execution_id(config)
        self.identities: dict[tuple, str] = {}
        self.grids: dict[int, Grid] = {}
        self.index: dict[int, dict] = {}
        self.revisions: dict[int, tuple] = {}
        self.history: dict[str, dict] = {}
        self.estimates: dict[int, dict] = {}
        self.committed: dict[int, set[str]] = {}
        self.blocked: dict[int, dict[tuple, dict]] = {}
        self.denials: Counter[tuple] = Counter()

    def add(self, config, features, selectors, hp_runs, selection, metadata, modes, paths, ratios):
        """Bind the same effective parameters as the evaluator before releasing prototypes."""
        rt = self.runtime
        run = rt.get_current_experiment_run(config)
        summary = selection.skip_summary
        add_explicit_metadata(metadata, modes, features, config, rt.sanitize_feature_name)
        tasks = rt.build_feature_process_plan(
            selection.plan,
            metadata,
            self.owner.sample_count,
            self.reference,
            self.mode,
            run,
            summary["global_ids"],
            summary["canonical_total"],
        )
        maps = {enabled: models for enabled, models, _ in hp_runs}
        bind_task_models(tasks, maps, rt.serialize_effective_estimator_parameters)
        bind_resources(tasks, maps, rt.serialize_effective_estimator_parameters)
        members = {}
        for task, item in zip(tasks, selection.plan, strict=True):
            self.identities[run, item] = encode(
                rt.build_resume_cache_key(
                    task["execution_mode"],
                    task["data_source_label"],
                    task["experiment_mode"],
                    task["augmentation_ratio"],
                    self.attacks,
                    task["feature_set"],
                    task["classifier_name"],
                    task["hyperparameters_enabled"],
                )
            )
            _, optimized, _, classifier = item
            if classifier != "StackingClassifier":
                continue
            group = ensemble_group(task, selection.plan, maps, config, rt)
            members[item[:3]] = tuple(group)
            model = rt.build_evaluation_stacking_model(group, config=config)
            bind_task_models([task], {optimized: {classifier: model}}, rt.serialize_effective_estimator_parameters)
        parameters: dict = next((params for enabled, _, params in hp_runs if enabled), {})
        self.grids[run] = Grid(
            config, features, selectors, parameters, selection, metadata, modes, paths, ratios, tasks, members
        )

    def _prepare_synthetic(self):
        # Prune only with the same full scientific matcher used at final classification.
        needed = [
            grid
            for run, grid in self.grids.items()
            if grid.synthetic
            and any(
                item[2] is not None and match is None
                for item, match in zip(grid.selection.plan, self._matches(run), strict=True)
            )
        ]
        if not needed:
            return
        first = needed[0]
        started = monotonic()
        emit(
            self.execution_id,
            0,
            "synthetic_needed",
            dataset=self.reference,
            mode=self.mode,
            runs=len(needed),
            selected_ids=list(self.grids),
            original_rows=self.dimensions.rows,
            dtype=self.dimensions.dtype,
            width=len(first.features),
            synthetic_rows=None,
        )
        preflight(self.reference, self.config, self.runtime, mode=self.mode)
        if any(grid.synthetic != first.synthetic or grid.features != first.features for grid in needed):
            raise ValueError("Incompatible synthetic input scopes across selected runs")
        rt = self.runtime
        metadata = any(
            item[3] == "StackingClassifier" or rt.is_lstm_classifier_name(item[3])
            for grid in needed
            for item in grid.selection.plan
        )

        def build():
            if self.attacks is None:
                return rt.load_and_validate_augmented_data(
                    self.reference, self.owner.load_original(), config=first.config, include_lstm_metadata=metadata
                )
            return rt.combine_files_for_combined_evaluation(
                first.synthetic, config={**first.config, '_synthetic_input': True}
            )[0]

        memory = first.config["stacking"].get("memory_management", {})
        threshold = int(memory.get("spill_min_array_nbytes", 1073741824) or 0)
        if self.attacks is None or not memory.get("spill_full_feature_arrays_after_full_eval", True):
            threshold = 2**63
        source = self.owner.get_synthetic(
            first.synthetic,
            build,
            first.features,
            threshold,
            max(1, int(memory.get("process_memmap_chunk_rows", 100000))),
        )
        if source is None or source.empty:
            raise ValueError("Required synthetic population is unavailable")
        self.dimensions = self.dimensions.augmented(source)
        emit(
            self.execution_id,
            0,
            "synthetic_ready",
            dataset=self.reference,
            mode=self.mode,
            selected_ids=list(self.grids),
            files=len(first.synthetic),
            elapsed_seconds=monotonic() - started,
            **vars(self.dimensions),
        )

    def _load(self, run: int) -> dict:
        """Reuse unchanged validated snapshots. A concurrent change requires locked reconciliation."""
        grid = self.grids[run]
        rt = self.runtime
        primary = rt.get_cache_file_path(self.reference, config=grid.config)
        backup = rt.get_cache_backup_path(primary)
        for _ in range(3):
            before = (_revision(primary), _revision(backup))
            if self.revisions.get(run) == before:
                return self.index[run]
            cache = rt.load_cache_results(self.reference, config=grid.config, notify_discovery=False)
            if before == (_revision(primary), _revision(backup)):
                self.index[run] = cache
                self.revisions[run] = before
                return cache
        raise RuntimeError(f"Run {run} cache kept changing during planning")

    def _matches(self, run: int) -> list:
        cache = self._load(run)
        return [self.runtime.feature_process_cache_result(task, cache, self.attacks) for task in self.grids[run].tasks]

    def _timings(self, run: int, pending: list[dict]) -> dict:
        """Load earlier runs once per cache namespace. Never derive a seed from a derived run."""
        rt = self.runtime
        config = self.grids[run].config
        evidence = {}
        for prior in rt.discover_cache_artifact_run_numbers(self.reference, config=config):
            if prior >= run:
                continue
            path = rt.get_cache_file_path(self.reference, config=config, experiment_run=prior)
            if prior in self.grids and rt.get_cache_file_path(self.reference, config=self.grids[prior].config) == path:
                evidence[prior] = self._load(prior)
            else:
                if path not in self.history:
                    historical = dict(config, stacking=dict(config["stacking"], experiment_run=prior))
                    self.history[path] = rt.load_cache_results(
                        self.reference, config=historical, notify_discovery=False
                    )
                evidence[prior] = self.history[path]
        with timing_scope(history=evidence):
            rt.annotate_previous_run_durations(pending, self.reference, config, self.attacks, self.index[run])
        fields = (
            "previous_run_duration_seconds",
            "previous_run_duration_label",
            "eta_runtime_estimate_s",
            "eta_runtime_estimate_source",
        )
        return {timing_key(task): {key: task[key] for key in fields if key in task} for task in pending}

    def _deliver(self, notice: Notice) -> bool:
        """Acknowledge only durable acceptance by the existing coordinator outbox."""
        context, messages, event_id, stream_id = notice
        if context.run_id not in self.grids or context.execution_id != self.execution_id:
            raise RuntimeError("notification scope does not belong to this coordinator")
        with run_scope(context):
            return (
                self.runtime._accept_telegram_message(
                    self.runtime.TELEGRAM_BOT, messages, event_id=event_id, stream_id=stream_id
                )
                is True
            )

    def _pending_label(self, run: int) -> str:
        estimates = self.estimates.get(run)
        if estimates is None:
            return "unavailable"
        committed = self.committed.get(run, ())
        return self.runtime.build_eta_pending_run_experiments_label(
            [entry for key, entry in estimates.items() if self.identities[run, key] not in committed]
        )

    def _event(self, event: dict) -> None:
        """Invalidate only committed partitions and reconcile them from disk before export."""
        run = event["run_id"]
        key = event.get("phase_key")
        if key is not None and len(key) == 4:
            event.update(identity=self.identities[run, key], scope="experiment")
        if event["state"] == "committed":
            seen = self.committed.setdefault(run, set())
            if event["identity"] in seen:
                return  # A later model filename update is part of the same experiment.
            seen.add(event["identity"])
            event["eligible"] = len(self.grids[run].selection.plan)
            self.revisions.pop(run, None)
        event.update(
            dataset=self.reference,
            mode=self.mode,
            committed=len(self.committed.get(run, ())),
            aggregate_committed=sum(map(len, self.committed.values())),
        )
        write_event(event)
        if event["state"] in ("active", "failed", "cancelled") and self.runtime.TELEGRAM_BOT is not None:
            with run_scope(run_id=run, phase=event["state"], attempt=event["attempt"]):
                self.runtime.send_telegram_message(
                    self.runtime.TELEGRAM_BOT,
                    f"{telegram_dataset_field(self.dataset_name)}{self.mode} | {event['role']} {event['state']} |"
                    f" {self.reference} | ETA Pending Run Experiments: {self._pending_label(run)}",
                )

    def _pending(self, run: int) -> GridPlan:
        grid = self.grids[run]
        matches = self._matches(run)
        missing = [i for i, match in enumerate(matches) if match is None]
        plan = [grid.selection.plan[i] for i in missing]
        emit(
            self.execution_id,
            run,
            "classified",
            on_event=self._event,
            canonical=grid.selection.skip_summary["canonical_total"],
            eligible=len(matches),
            recovered=len(matches) - len(plan),
            pending=len(plan),
        )
        payload = dict(
            config=grid.config, file=self.reference, execution_mode=self.mode, attack_types_combined=self.attacks
        )
        if plan:
            self.estimates[run] = self._timings(run, [grid.tasks[i] for i in missing])
        if plan and resolve_policy(grid.config).enabled:
            return self.runtime.order_sequential_tasks_by_metrics(
                plan, grid.metadata, self.owner.sample_count, self.index[run], payload, grid.selection.skip_summary
            )
        if plan and grid.config["stacking"].get("sort_pending_by_elapsed_time"):
            return self.runtime.order_sequential_combined_tasks_by_runtime(
                [grid.tasks[i] for i in missing], self.index[run], payload
            )
        return plan

    def _finalize(self, run: int) -> None:
        """Reconstruct the complete export from verified rows, even after an all-hit run."""
        grid = self.grids[run]
        rt = self.runtime
        rows = self._matches(run)
        if any(row is None for row in rows):
            raise RuntimeError(f"Run {run} ended with {rows.count(None)} uncommitted results")
        originals: dict = {}
        ratios: dict = {False: {}, True: {}}
        for item, row in zip(grid.selection.plan, rows, strict=True):
            feature, optimized, ratio, name = item
            target = originals.setdefault(optimized, {}) if ratio is None else ratios[optimized].setdefault(ratio, {})
            target[feature, name] = row
        comparisons = compare_augmented_grid_results(
            [(False, {}, {}), (True, {}, {})],
            originals,
            ratios,
            compare=lambda original, augmented: rt.generate_ratio_comparison_report(
                original, augmented, config=grid.config
            ),
        )
        if self.attacks is None:
            rt.save_stacking_results(self.reference, rows, config=grid.config)
            if comparisons:
                rt.save_augmentation_comparison_results(self.reference, comparisons, config=grid.config)
        else:
            grid.config["stacking"]["_completed_historical_hpo"] = recover(
                self.reference,
                grid.metadata,
                self.owner.sample_count,
                grid.modes,
                grid.ratios,
                self.attacks,
                self.index[run],
                grid.config,
                rt,
            )
            directory = rt.save_combined_files_results_to_csv(self.reference, rows, config=grid.config)
            if comparisons:
                rt.save_combined_files_augmentation_comparison(
                    None, None, directory, config=grid.config, comparison_results=comparisons
                )
            if grid.config["stacking"].get("methods", {}).get("automl", True):
                rt.run_automl_pipeline(
                    self.reference,
                    self.owner.load_original(),
                    grid.features,
                    data_source_label="Original Combined Files",
                    config=grid.config,
                )
        rt.remove_cache_file(self.reference, config=grid.config)

    def _verify_outcome(self, run: int) -> tuple[dict, GridPlan]:
        """Only still-missing, explicitly blocked identities can remain incomplete."""
        grid = self.grids[run]
        rows = self._matches(run)
        unresolved = [key for key, row in zip(grid.selection.plan, rows, strict=True) if row is None]
        blocked = self.blocked.get(run, {})
        if any(key not in blocked or self.identities[run, key] in self.committed.get(run, ()) for key in unresolved):
            raise RuntimeError(f"Run {run} lost verified cache evidence or failed to commit")
        reasons: Counter[str] = Counter()
        unsupported = 0
        for key in unresolved:
            detail = blocked[key]
            reasons[detail["reason"]] += 1
            unknown = detail["reason"] in ("unknown demand", "accelerator capacity unknown")
            unsupported += int(unknown)
            emit(
                self.execution_id,
                run,
                "unsupported" if unknown else "resource_deferred",
                on_event=self._event,
                phase_key=key,
                **detail,
            )
        total = len(rows)
        committed = len(self.committed.get(run, ()))
        verified = total - len(unresolved)
        counts = dict(
            eligible=total,
            committed=committed,
            recovered=verified - committed,
            verified=verified,
            pending=len(unresolved),
            deferred=len(unresolved) - unsupported,
            unsupported=unsupported,
            reasons=dict(reasons),
        )
        current_outcomes().record((self.mode, self.reference, run), counts)
        if verified > committed:
            from utils import provenance

            if provenance.enabled():
                provenance.record_cache_hit(count=verified - committed)
        return counts, unresolved

    @batch
    def dispatch(self, artifacts: ArtifactReads):
        """Stage once, reconcile each partition and reserve resources only for misses."""
        if not self.grids:
            return
        started = monotonic()
        if self.attacks is not None and self.runtime.sequential_combined_reuse_enabled(self.config):
            self.dimensions = replace(self.dimensions, mapped_splits=True)
        original_dimensions = self.dimensions
        self._prepare_synthetic()
        population = Population.publish(self.owner)
        self.dimensions = replace(self.dimensions, candidate_metadata_bytes=population.candidate_metadata_bytes)
        population.verify()
        artifacts.verify()
        self.runtime.gc.collect()
        shared = sum(p.stat().st_size for p in population.directory.rglob("*") if p.is_file())
        emit(
            self.execution_id,
            0,
            "staging_released",
            dataset=self.reference,
            mode=self.mode,
            selected_ids=list(self.grids),
            shared_bytes=shared,
            elapsed_seconds=monotonic() - started,
        )
        tasks = []
        planners = {}
        tails: dict[int, list] = {}

        def planner_for(run, work):
            # Match the exact inputs RunView and CombinedRunSplits open for
            # this assignment, including a cache refresh or narrowed retry.
            inputs = self.dimensions if any(item[2] is not None for item in work.pending) else original_dimensions
            groups = sequence_groups(work.pending)
            key = (run, inputs, groups)
            if key not in planners:
                planners[key] = Reservations(self.grids[run], inputs, bool(groups), groups=groups)
            return planners[key]

        def build(run, work):
            # The scheduled slice can shrink on resume. Keep display counters on the eligible grid.
            total = len(self.grids[run].tasks)
            recovered = total - len(work.estimates)
            for position, item in enumerate(work.pending, start=recovered + 1):
                work.estimates[item].update(eta_position=position, eta_total=total)
            return planner_for(run, work).build(run, work)

        def alternatives(task):
            """Price one independent identity at a time, including every input it will open."""
            work = task.payload
            if (
                work.attacks is None
                or not work.config["stacking"].get("sort_pending_by_elapsed_time")
                or resolve_policy(work.config).enabled
                or not self.runtime.sequential_combined_reuse_enabled(work.config)
                or len(work.pending) < 2
            ):
                return
            run = task.run_id
            bound = planner_for(run, work).tasks
            for key in _independent_candidates(work, bound):
                # Keep the complete timing history and canonical cache positions.
                # A single original-only evaluation never opens the candidate pool.
                estimates = work.estimates.copy()
                estimates[key] = dict(estimates[key], eta_position=estimates[work.pending[0]]["eta_position"])
                single = replace(work, pending=[key], estimates=estimates)
                proposal = planner_for(run, single).build(run, single)
                fit = proposal.phases[key]
                if fit.accelerator_bytes or fit.details["confidence"] != "modeled":
                    continue
                yield key, proposal, replace(
                    proposal,
                    private_bytes=fit.private_bytes,
                    resident_bytes=fit.resident_bytes,
                    scratch_bytes=proposal.scratch_bytes + fit.scratch_bytes,
                    details=fit.details,
                )

        for run, grid in self.grids.items():
            with run_scope(run_id=run, phase="planning"):
                pending = self._pending(run)
            if not pending:
                emit(self.execution_id, run, "cached", on_event=self._event)
                continue
            work = Evaluation(
                grid.config,
                self.reference,
                self.attacks,
                grid.features,
                grid.selectors,
                grid.parameters,
                grid.members,
                pending,
                population,
                artifacts,
                self.estimates[run],
                getattr(getattr(self.runtime, "logger", None), "logfile_path", None),
            )
            tasks.append(build(run, work))

        def refine(task, key, train_rows, test_rows, dtype):
            planner = planner_for(task.run_id, task.payload)
            demand = planner.phase(planner.estimate(key, train_rows, test_rows, dtype))
            demand.details["maximum_pending_ratio"] = task.details["maximum_pending_ratio"]
            return demand

        def refresh(task: RunTask, *, reconcile: bool = False) -> RunTask | None:
            """Rebuild just the remaining work in the assignment's original order."""
            population.verify()
            artifacts.verify()
            run = task.run_id
            if reconcile:
                self.revisions.pop(run, None)
            before = self.revisions.get(run)
            self._load(run)
            if before == self.revisions[run]:
                return task
            with run_scope(run_id=run, phase="planning"):
                remaining = set(self._pending(run))
            blocked = self.blocked.get(run, {})
            assigned = [*task.payload.pending, *tails.pop(run, ())]
            if not remaining.issubset(set(assigned).union(blocked)) or any(
                self.identities[run, key] in self.committed.get(run, ()) for key in remaining
            ):
                raise RuntimeError(f"Run {run} lost committed cache evidence while waiting")
            # Once a concurrent writer has supplied a deferred identity it
            # must stay present, even if an unrelated refusal follows.
            for key in set(blocked).difference(remaining):
                del blocked[key]
            ordered = [key for key in assigned if key in remaining and key not in blocked]
            if not ordered:
                return None
            if reconcile:
                # Do not deny an original-only or ordinary group solely
                # because a later group would open a pool or sidecars.
                group = ordered[0][:3]
                end = next((i for i, key in enumerate(ordered) if key[:3] != group), len(ordered))
                head, tail = ordered[:end], ordered[end:]
                if (group[2] is None and any(k[2] is not None for k in tail)) or (
                    not sequence_groups(head) and sequence_groups(tail)
                ):
                    tails[run] = tail
                    ordered = head
            return build(run, replace(task.payload, pending=ordered, estimates=self.estimates[run]))

        def drained(task):
            if task.run_id not in tails:
                return None
            next_task = refresh(task, reconcile=True)
            if next_task and set(next_task.payload.pending).intersection(task.payload.pending):
                raise RuntimeError("Isolated assignment returned without durable results")
            return next_task

        def refused(task: RunTask, key: tuple | None, decision: dict) -> RunTask | None:
            """Handle only an explicit negative grant received in isolation."""
            run = task.run_id
            reason = decision["reason"]
            if (
                decision["allowed"]
                or decision["active_peers"]
                or reason
                not in {
                    "CPU capacity",
                    "memory capacity",
                    "scratch capacity",
                    "output capacity",
                    "scratch_inodes capacity",
                    "output_inodes capacity",
                    "accelerator capacity",
                    "accelerator capacity unknown",
                    "unknown demand",
                }
            ):
                raise AdmissionError(f"Unexpected isolated refusal for Run {run}: {reason}")
            key = task.payload.pending[0][:3] if key is None else key
            if len(key) not in (3, 4) or key not in task.phases:
                raise RuntimeError(f"Unknown refused phase in Run {run}")
            affected = [item for item in task.payload.pending if item[: len(key)] == key]
            self.denials[run, key] += 1
            attempt = self.denials[run, key]
            if attempt > 2 or not affected:
                raise RuntimeError(f"Run {run} refused an exhausted or inactive phase")
            detail = dict(
                phase="prepare" if len(key) == 3 else "fit",
                attempt=attempt,
                role="Inline",
                reason=reason,
                resources=decision,
                refused_at=datetime.now(timezone.utc).isoformat(),
            )
            if attempt == 2:
                for item in affected:
                    self.blocked.setdefault(run, {})[item] = detail
            emit(
                self.execution_id,
                run,
                "resource_retry" if attempt == 1 else "isolation_denied",
                on_event=self._event,
                phase_key=key,
                affected=len(affected),
                **detail,
            )
            return refresh(task, reconcile=True)

        for grid in self.grids.values():
            publish_runtime_plan(
                self.runtime,
                self.reference,
                grid.config,
                grid.selection.plan,
                grid.selection.skip_summary,
                self.mode,
                self.attacks,
            )
        if tasks:
            with run_scope(execution_id=self.execution_id, mode=self.mode, dataset=self.dataset_name):
                execute_runs(
                    tasks,
                    _evaluate,
                    config=self.config,
                    refresh=refresh,
                    refine=refine,
                    alternatives=alternatives,
                    on_refusal=refused,
                    on_drained=drained,
                    output_dir=storage_paths(self.reference, self.config, self.runtime)[1],
                    scratch_dir=str(population.directory),
                    shared_bytes=shared,
                    execution_id=self.execution_id,
                    on_event=self._event,
                    delivery=self._deliver if self.runtime.TELEGRAM_BOT is not None else None,
                )
        population.verify()
        artifacts.verify()
        for run in self.grids:
            counts, unresolved = self._verify_outcome(run)
            if unresolved:
                # Historical metrics can share a lookup key without matching this run's scientific inputs.
                grid = self.grids[run]
                published = publish_runtime_plan(
                    self.runtime,
                    self.reference,
                    grid.config,
                    grid.selection.plan,
                    grid.selection.skip_summary,
                    self.mode,
                    self.attacks,
                    resource_pending=set(unresolved),
                )
                emit(
                    self.execution_id,
                    run,
                    "incomplete",
                    on_event=self._event,
                    dashboard_plan_published=published,
                    **counts,
                )
                if self.runtime.TELEGRAM_BOT is not None:
                    with run_scope(run_id=run, phase="incomplete"):
                        self.runtime.send_telegram_message(
                            self.runtime.TELEGRAM_BOT,
                            f"{telegram_dataset_field(self.dataset_name)}{self.mode} | {self.reference} | Verified"
                            f" {counts['verified']}/{counts['eligible']} | Pending: {counts['pending']} | Deferred:"
                            f" {counts['deferred']} | Unsupported: {counts['unsupported']} | Reasons:"
                            f" {counts['reasons']} | ETA Pending Run Experiments: {self._pending_label(run)}",
                        )
                continue
            with run_scope(run_id=run, phase="finalized"):
                self._finalize(run)
                emit(self.execution_id, run, "finalized", on_event=self._event, **counts)
                if self.runtime.TELEGRAM_BOT is not None and run in self.committed:
                    self.runtime.send_telegram_message(
                        self.runtime.TELEGRAM_BOT,
                        f"Run {run} finalized | {self.reference} | Verified commits: {len(self.committed[run])}"
                        f" | ETA Pending Run Experiments: {self.runtime.build_eta_pending_run_experiments_label([])}",
                    )


@contextmanager
def _scope(holder, paths, reference, attacks, signatures, config, runtime, features=None):
    mode = "separate_files" if attacks is None else "combined_files"
    directory = runtime.create_feature_process_temp_directory(reference, config=config)
    owner = None
    execution_id = runtime.ensure_execution_id(config)
    try:
        started = monotonic()
        frame = holder.pop()
        preflight(reference, config, runtime, int(frame.memory_usage(deep=False).sum()), mode=mode)
        distribution = runtime.compute_class_distribution(frame, "attack_type") if attacks is not None else None
        dimensions = Dimensions.original(frame, distribution)
        owner = CombinedDatasetSession(frame, paths, directory, signatures, distribution)
        del frame
        emit(
            execution_id,
            0,
            "original_ready",
            mode=mode,
            files=len(paths),
            dataset=reference,
            selected_ids=list(selected_run_ids(config)),
            elapsed_seconds=monotonic() - started,
            **vars(dimensions),
        )
        scope = Scope(reference, attacks, owner, config, runtime, dimensions, features)
        with preparing_inputs() as reads:
            yield scope
        scope.dispatch(reads)
    finally:
        try:
            if owner is not None:
                owner.close()
        finally:
            runtime.cleanup_feature_process_directory(directory)
            emit(execution_id, 0, "cleanup", dataset=reference, mode=mode, selected_ids=list(selected_run_ids(config)))


def combined_runs(holder, paths, attacks, name, signatures, ids, config, runtime):
    """Resolve feature artifacts per run against one immutable combined population."""
    reference = runtime.resolve_combined_files_dataset_identity(paths).rstrip("/")
    with _scope(holder, paths, reference, attacks, signatures, config, runtime) as scope:
        scope.dataset_name = name
        for run in ids:
            derived = runtime.build_experiment_run_config(config, run)
            if derived["stacking"].get("automl_only"):
                names = runtime.feature_columns_without_lstm_metadata(list(scope.owner.columns[:-1]))
                runtime.run_automl_pipeline(
                    reference,
                    scope.owner.load_original(),
                    names,
                    data_source_label="Original Combined Files",
                    config=derived,
                )
                continue
            combined_orchestration.process_combined_files_evaluation(
                paths, [None], attacks, name, derived, scope.owner, _runtime=runtime, _planning=scope
            )


@batch
def separate_runs(input_path, ids, config, runtime, *, dataset_name=None):
    """Keep only one file's input snapshots and recovery evidence alive at a time."""
    csv = config.get("execution", {}).get("csv_file")
    files = (
        [input_path]
        if not csv and Path(input_path).is_file()
        else runtime.determine_files_to_process(csv, input_path, config=config)
    )
    methods = config["stacking"].get("methods", {})
    for index, file in enumerate(files, 1):
        preflight(file, config, runtime, mode="separate_files")
        signatures = source_signatures([file])
        frame, features = runtime.load_and_preprocess_dataset(file, None, config=config)
        if frame is None:
            raise ValueError(f"Cannot prepare separate dataset {file}")
        holder = [frame]
        del frame
        with _scope(holder, [file], file, None, signatures, config, runtime, features) as scope:
            scope.dataset_name = dataset_name or ""
            for run in ids:
                derived = runtime.build_experiment_run_config(config, run)
                if derived["stacking"].get("automl_only"):
                    runtime.run_automl_pipeline(file, scope.owner.load_original(), features, config=derived)
                    continue
                separate_orchestration._run_separate_dataset(
                    file,
                    index,
                    len(files),
                    derived,
                    feature_selection_enabled=methods.get("feature_selection", True),
                    hyperparameters_requested=methods.get("hyperparameter_optimization", True),
                    stacking_enabled=methods.get("stacking", True),
                    augmentation_requested=methods.get("augmentation", True)
                    and config.get("execution", {}).get("test_data_augmentation", False),
                    rerun_count=0,
                    _runtime=runtime,
                    _planning=scope,
                    dataset_name=dataset_name,
                )
