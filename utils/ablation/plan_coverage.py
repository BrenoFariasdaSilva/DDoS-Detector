"""Reconcile producer-declared tasks without projecting a grid or inferring runtime failures."""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
import json
import math
from pathlib import PurePosixPath

import pandas as pd

from Dashboards.research.coverage import coverage
from utils.stacking.statistics_analysis import ORIGINAL, AUGMENTED, metric_value
from utils.stacking.statistics_cache import parse_logical_run_filename

from .effects import Record
from .observations import Audit, Result, _normalize, scoped_family
from .readers import Artifact

Scope = tuple[str, int]
Key = tuple[str, int | None, str]
_INVALID = (ValueError, TypeError, KeyError, IndexError, RecursionError, OverflowError)


def _scope(artifact: Artifact, record: Record) -> Scope:
    family, run = record.get("cache_family"), record.get("experiment_run")
    if not isinstance(family, str) or not family.strip() or type(run) is not int or run < 1:
        raise ValueError("Invalid producer family or run")
    return scoped_family(artifact, family), run


def _identity(value: object) -> str:
    """Use the producer's absent-attack sentinel and ordered attack vocabulary."""
    parts = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parts, list) or len(parts) != 8 or not all(isinstance(v, str) for v in parts):
        raise ValueError("Invalid cache identity")
    mode, source, experiment, ratio, attacks, hp, features, model = parts
    if (
        mode not in ("combined_files", "separate_files")
        or hp not in ("default", "optimized")
        or not all(x.strip() for x in (model, features))
    ):
        raise ValueError("Invalid cache identity levels")
    amount = float(ratio)
    if not math.isfinite(amount * 100) or amount < 0 or experiment != (ORIGINAL if amount == 0 else AUGMENTED):
        raise ValueError("Invalid experiment mode or ratio")
    expected = "Original" if not amount else f"TrainingAugmented@{int(amount*100)}%"
    if mode == "combined_files":
        expected += " Combined Files" if not amount else "_CombinedFiles"
    if source != expected:
        raise ValueError("Inconsistent planned data source")
    scope = [] if attacks in ("None", "") else json.loads(attacks)
    if (
        not isinstance(scope, list)
        or not all(isinstance(name, str) and name.strip() for name in scope)
        or len(scope) != len(set(scope))
    ):
        raise ValueError("Invalid planned attack scope")
    attack = json.dumps(sorted(scope)) if scope else "None"
    return json.dumps([mode, source, experiment, str(amount), attack, hp, features, model])


def _path(value: str) -> tuple[str, ...]:
    parts = PurePosixPath(value.replace(chr(92), "/")).parts
    if "Datasets" in parts:
        return parts[parts.index("Datasets") + 1 :]
    return parts


def _reference(artifact: Artifact, payload: Record) -> tuple[str, ...]:
    reference = payload.get("dataset_reference")
    if reference is None:
        return ()
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("Invalid dataset reference")
    source = _path(reference)
    parent = source[:-1] if payload["execution_mode"] == "separate_files" else source
    root = _path(artifact.dataset.split("!/")[-1])
    if not parent or ".." in source or root[-len(parent) :] != parent:
        raise ValueError("Dataset reference mismatch")
    return source


def _plan(artifact: Artifact, payload: Record) -> tuple[Scope, dict[str, Record]]:
    """Validate the entire plan before admission. Copies do not create extra opportunities."""
    if (
        payload.get("plan_kind") != "runtime_stacking_plan"
        or type(payload.get("schema_version")) is not int
        or payload["schema_version"] != 1
    ):
        raise ValueError("Unsupported plan")
    scope = _scope(artifact, payload)
    records = payload.get("records")
    if not isinstance(records, list) or not 1 <= len(records) <= 50000:
        raise ValueError("Invalid plan size")
    reference = _reference(artifact, payload)
    copies: Counter[str] = Counter()
    unique: dict[str, Record] = {}
    for task in records:
        if not isinstance(task, dict) or _scope(artifact, task) != scope or type(task.get("skip")) is not bool:
            raise ValueError("Inconsistent plan scope")
        identity = _identity(task.get("cache_identity"))
        copies[identity] += 1
        pending = task.get("resource_pending", False)
        if json.loads(identity)[0] != payload.get("execution_mode") or type(pending) is not bool:
            raise ValueError("Invalid plan mode or resource status")
        record = dict(
            cache_family=task["cache_family"],
            experiment_run=task["experiment_run"],
            cache_identity=identity,
            skip=task["skip"],
            resource_pending=pending,
        )
        if unique.setdefault(identity, record) != record:
            raise ValueError("Contradictory duplicate planned identity")
    coverage(list(unique.values()), pd.DataFrame())
    for identity, task in unique.items():
        task.update(plan=artifact.source, reference=reference, copies=copies[identity])
    return scope, unique


@dataclass
class Evidence:
    """Index optional plan and persistence evidence independently of observed measurements."""

    dataset: str
    plans: dict[Scope, dict[str, Record]] = field(default_factory=dict)
    disputed: set[Scope] = field(default_factory=set)
    incomplete: set[Scope] = field(default_factory=set)
    errors: list[Record] = field(default_factory=list)
    conflicts: set[Key] = field(default_factory=set)
    events: dict[Key, Counter[str]] = field(default_factory=lambda: defaultdict(Counter))
    ids: dict[str, tuple[Key, str, str] | None] = field(default_factory=dict)
    repeated: Counter[str] = field(default_factory=Counter)

    def _declare(self, artifact: Artifact, payload: Record) -> None:
        scope, tasks = _plan(artifact, payload)
        if scope not in self.plans:
            self.plans[scope] = tasks
            return
        previous = self.plans[scope]
        # Two full plans with different sets are alternatives, never complementary shards.
        if previous.keys() != tasks.keys() or any(
            any(previous[k][name] != task[name] for name in ("reference", "skip", "resource_pending"))
            for k, task in tasks.items()
        ):
            self.disputed.add(scope)
            self.errors.append(dict(source=artifact.source, reason="Conflicting plans for one family and run"))
        for k, task in tasks.items():
            if k in previous:
                previous[k]["copies"] += task["copies"]
                previous[k]["plan"] = min(previous[k]["plan"], task["plan"])
            else:
                previous[k] = task

    def _event(self, artifact: Artifact, payload: Record) -> None:
        if payload.get("event_kind") != "stacking_cache_persistence":
            return
        event, state = payload.get("event_id"), payload.get("state")
        if (
            type(payload.get("schema_version")) is not int
            or payload["schema_version"] != 1
            or not isinstance(event, str)
            or not event.strip()
            or state not in ("persistence_failed", "persistence_verified")
        ):
            raise ValueError("Invalid cache persistence event")
        stamp = datetime.fromisoformat(payload["recorded_utc"])
        if stamp.tzinfo is None:
            raise ValueError("Missing event time zone")
        family, run = _scope(artifact, payload)
        key = family, run, _identity(payload["cache_identity"])
        details = (key, state, stamp.isoformat())
        if event not in self.ids:
            self.ids[event] = details
            return
        previous = self.ids[event]
        if previous != details:
            if previous is not None:
                self.conflicts.add(previous[0])
            self.conflicts.add(key)
            self.ids[event] = None
            raise ValueError("Conflicting persistence event identity")
        self.repeated[event] += 1

    def count_events(self) -> None:
        """Exclude all copies of a conflicting event, independent of encounter order."""
        for event, details in self.ids.items():
            if details is not None:
                key, state, _ = details
                self.events[key][state] += 1
                self.events[key]["duplicates"] += self.repeated[event]

    def add(self, artifact: Artifact) -> None:
        name = PurePosixPath(artifact.source).name
        plan = artifact.kind == "plan" or name.endswith(".plan_meta.json")
        event = artifact.kind == "event" or name.endswith(".lifecycle_meta.json")
        if not plan and not event and not artifact.errors:
            return
        parsed = parse_logical_run_filename(name.removesuffix(".plan_meta.json") + ".csv" if plan else name)
        named_scope = (scoped_family(artifact, parsed[0]), parsed[1]) if parsed else None
        if not plan and not event:
            if named_scope and name.endswith(".csv") and artifact.kind in ("cache", "invalid"):
                self.incomplete.add(named_scope)
            return
        if artifact.errors or not artifact.records:
            self.errors.append(dict(source=artifact.source, reason="Incomplete plan or event artifact"))
            if plan:
                if named_scope:
                    self.disputed.add(named_scope)
                for _, payload in artifact.records:
                    self._dispute(artifact, payload)
            return
        for _, payload in artifact.records:
            try:
                if plan:
                    if named_scope and _scope(artifact, payload) != named_scope:
                        raise ValueError("Producer plan filename disagrees with declared family or run")
                    self._declare(artifact, payload)
                else:
                    self._event(artifact, payload)
            except _INVALID as error:
                self.errors.append(dict(source=artifact.source, reason=str(error)))
                if plan and payload.get("plan_kind") != "projection":
                    self._dispute(artifact, payload)
                    if named_scope:
                        self.disputed.add(named_scope)

    def _dispute(self, artifact: Artifact, payload: Record) -> None:
        try:
            self.disputed.add(_scope(artifact, payload))
        except _INVALID:
            # An unscoped document cannot be attributed to an unrelated run.
            return


def _key(result: Result) -> Key:
    row = result.row
    identity = row["cache_identity"]
    try:
        identity = _identity(identity)
    except _INVALID:
        # A historical observation can still be reported outside the producer plan.
        pass
    return row["cache_family"], row["experiment_run"], identity


def _status(
    task: Record | None, items: list[Result], events: Counter[str], conflict: bool, declared: bool, incomplete: bool
) -> tuple[str, str, str]:
    """Keep scheduling, measurement and persistence facts separate."""
    if task is None:
        if declared:
            return "out_of_plan", "excluded", "Not a declared task in this run"
        return "unknown_completion", "unknown", "No runtime plan for this family and run"
    if task["skip"]:
        return "planner_skipped", "excluded", "Planner excluded this identity regardless of historical observations"
    if conflict or any(item.row.get("_run_status") == "conflict" for item in items):
        return "inconsistent", "inconsistent", "Conflicting observations or run evidence"
    if len(items) > 1:
        return "ambiguous_observation", "inconsistent", "Several scientific observations share this plan identity"
    if items and task["reference"]:
        recorded = _path(str(items[0].row.get("dataset", "")))
        expected = task["reference"]
        if recorded != expected:
            return "source_mismatch", "inconsistent", "Observation dataset differs from the producer reference"
    if task["resource_pending"]:
        return "resource_pending", "pending", "Planner marked the identity unresolved even if historical rows exist"
    if incomplete:
        return "unknown_completion", "unknown", "Cache member was unreadable or truncated"
    if items:
        if "weighted_f1_score" in items[0].row.get("_invalid_metrics", ()):
            return "inconsistent", "inconsistent", "Invalid weighted F1 evidence"
        if metric_value(items[0].row, "weighted_f1_score") is None:
            return "missing_metric", "pending", "Observed without valid weighted F1"
        return "completed", "completed", "Eligible unique observation with weighted F1"
    if events["persistence_verified"]:
        return "unknown_completion", "unknown", "Persistence was reported but no current observation is available"
    if events["persistence_failed"]:
        return "persistence_failed", "failed", "Cache persistence failed. Model execution outcome is unknown"
    return "planned_not_observed", "pending", "No measured result or failed persistence event"


def _summary(family: str, run: int, entries: list[Record], disputed: bool) -> Record:
    counts = Counter(r["category"] for r in entries)
    eligible = None if disputed else sum(r["plan_eligible"] is True for r in entries)
    fraction = counts["completed"] / eligible if eligible else None
    reason = (
        "Conflicting or incomplete runtime plan"
        if disputed
        else (
            "Completed eligible identities divided by unique eligible tasks"
            if eligible
            else "No eligible planned tasks"
        )
    )
    return dict(
        family=family,
        run=run,
        eligible=eligible,
        completed=counts["completed"],
        skipped=sum(r["resolved_status"] == "planner_skipped" for r in entries),
        coverage=fraction,
        status="unknown" if fraction is None else "complete" if fraction == 1 else "partial",
        pending=counts["pending"],
        failed=counts["failed"],
        excluded=counts["excluded"],
        inconsistent=counts["inconsistent"],
        unknown=counts["unknown"],
        duplicates=sum(r["duplicate_count"] for r in entries),
        reason=reason,
    )


def reconcile_plans(
    dataset: str, results: dict[str, Result], artifacts: list[Artifact], audit: list[Audit]
) -> tuple[list[Record], list[Record], list[Record], list[Record]]:
    """Reconcile exact planner identities, including rows quarantined during observation reconciliation."""
    evidence = Evidence(dataset)
    observed: dict[Key, list[Result]] = defaultdict(list)
    for result in results.values():
        observed[_key(result)].append(result)
    # Revisit only quarantined origins. They have no surviving Result to match against a plan.
    rejected = {
        (o.source, o.digest, o.number): o
        for a in audit
        if a.status in ("conflict", "ambiguous") and a.identity not in results
        for o in a.origins
        if o.dataset == dataset and o.role == "cache"
    }
    rejected_sources = {source for source, _, _ in rejected}
    for artifact in artifacts:
        evidence.add(artifact)
        if artifact.source in rejected_sources:
            for number, raw in artifact.records:
                if origin := rejected.get((artifact.source, artifact.digest, number)):
                    evidence.conflicts.add(_key(_normalize(artifact, number, raw, origin)))
    evidence.count_events()
    keys = set(observed) | set(evidence.events) | evidence.conflicts
    keys.update((family, run, identity) for (family, run), tasks in evidence.plans.items() for identity in tasks)
    rows, missing = [], []
    groups: dict[Scope, list[Record]] = defaultdict(list)
    for key in sorted(keys, key=str):
        family, run, identity = key
        tasks = evidence.plans.get((family, run), {}) if run is not None else {}
        disputed = run is not None and (family, run) in evidence.disputed
        task = tasks.get(identity)
        items = observed.get(key, [])
        events = evidence.events.get(key, Counter())
        if disputed:
            status, category, reason = "ambiguous_plan", "inconsistent", "Conflicting or incomplete plan scope"
        else:
            status, category, reason = _status(
                task,
                items,
                events,
                key in evidence.conflicts,
                bool(tasks),
                run is not None and (family, run) in evidence.incomplete,
            )
        copies = task["copies"] - 1 if task and not disputed else 0
        duplicates = copies + sum(len(r.origins) - 1 for r in items) + events["duplicates"]
        levels = json.loads(identity)
        entry = dict(
            dataset=dataset,
            run=run,
            family=family,
            cache_identity=identity,
            classifier=levels[7],
            feature_set=levels[6],
            hyperparameter_mode=levels[5],
            augmentation_ratio=levels[3],
            plan=task["plan"] if task and not disputed else None,
            plan_eligible=not task["skip"] if task and not disputed else None,
            status="ambiguous_plan" if copies else status,
            resolved_status=status,
            category=category,
            reason=reason,
            duplicate_count=duplicates,
            metric_source=(
                ("derived" if "weighted_f1_score" in items[0].row.get("derived_metrics", ()) else "recorded")
                if category == "completed"
                else None
            ),
            failed_events=events["persistence_failed"],
            verified_events=events["persistence_verified"],
            observations=sorted(item.identity for item in items),
        )
        rows.append(entry)
        if run is not None and (disputed or tasks):
            groups[family, run].append(entry)
        if entry["plan_eligible"] and category in ("pending", "failed", "unknown"):
            missing.append(dict(entry, expected_from_plan=True))
    summaries = [
        _summary(f, r, groups[f, r], (f, r) in evidence.disputed)
        for f, r in sorted(evidence.plans.keys() | evidence.disputed, key=str)
    ]
    return summaries, rows, missing, evidence.errors
