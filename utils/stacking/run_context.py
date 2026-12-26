"""Execution and experiment labels shared by Stacking's local and notification sinks."""

from __future__ import annotations

import json
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from utils.runtime_timing import calculate_execution_time
from utils.stacking.process_titles import base_title, process_title

DEFAULT_TRAINING_PROGRESS_INTERVAL_MINUTES = 15.0


@dataclass(frozen=True)
class RunContext:
    """Small, immutable metadata. No live runtime, fitted model, or transport crosses spawn."""

    execution_id: str = ""
    run_id: int = 0
    phase: str = ""
    role: str = "Coordinator"
    identity: str = ""
    attempt: int = 1
    mode: str = ""
    dataset: str = ""


_context: ContextVar[RunContext | None] = ContextVar("stacking_context", default=None)


def current() -> RunContext | None:
    """Read the current callback's context without guessing a run from its PID."""
    return _context.get()


@contextmanager
def scope(context: RunContext | None = None, **changes: Any) -> Iterator[RunContext]:
    """Restore the previous scope even when a fit, notification or cleanup raises."""
    parent = context or current() or RunContext()
    if changes.get("run_id", parent.run_id) != parent.run_id:
        changes.setdefault("identity", "")
        changes.setdefault("attempt", 1)
    value = replace(parent, **changes)
    token = _context.set(value)
    try:
        yield value
    finally:
        _context.reset(token)


@contextmanager
def grid_scope(config: dict, planning: bool, dataset: str, mode: str) -> Iterator[None]:
    """Separate coordinator planning from an actual legacy or feature-pool run."""
    settings = config.get("stacking", {})
    run = settings.get("cached_rerun_target_run") or settings.get("experiment_run")
    if not run:
        yield
        return
    role = "Coordinator" if planning else "Inline"
    with scope(
        run_id=int(run),
        dataset=dataset,
        mode=mode,
        role=role,
        execution_id=config.get("runtime", {}).get("execution_id") or (current() or RunContext()).execution_id,
        phase="planning" if planning else "evaluation",
    ):
        if planning:
            yield
        else:
            with process_title(base_title(), role, int(run)):
                yield


def encode(identity: tuple) -> str:
    """Use the same eight-field resume key serialization as durable cache events."""
    return json.dumps(identity, separators=(",", ":"))


@contextmanager
def task_scope(task: dict, attacks: list | None, runtime: Any) -> Iterator[RunContext]:
    """Bind a feature worker or its parent notification to the authoritative task."""
    parent = current() or RunContext()
    run = task.get("experiment_run") or parent.run_id
    identity = parent.identity if run == parent.run_id else ""
    # Sequential callbacks inherit the active fit. A complete worker task owns both fields.
    dataset = parent.dataset if identity else ""
    if hasattr(runtime, "build_resume_cache_key") and all(
        field in task
        for field in ("execution_mode", "data_source_label", "experiment_mode", "feature_set", "classifier_name")
    ):
        identity = encode(
            runtime.build_resume_cache_key(
                task["execution_mode"],
                task["data_source_label"],
                task["experiment_mode"],
                task.get("augmentation_ratio"),
                attacks,
                task["feature_set"],
                task["classifier_name"],
                task.get("hyperparameters_enabled", False),
            )
        )
        dataset = task.get("notification_dataset", "")
    with scope(run_id=int(run), identity=identity, phase="evaluation", dataset=dataset) as bound:
        yield bound


_start: ContextVar[Callable[[], Any] | None] = ContextVar("stacking_training_start", default=None)


@contextmanager
def at_fit_entry(callback: Callable[[], Any]) -> Iterator[None]:
    """Discard the pending notification if preparation fails or the model is recovered."""
    token = _start.set(callback)
    try:
        yield
    finally:
        _start.reset(token)


def announce_fit() -> None:
    """Send once, after the actual fitting boundary has been reached."""
    callback = _start.get()
    if callback is not None:
        _start.set(None)
        callback()


def _description(value: RunContext) -> str:
    if not value.identity:
        return ""
    mode, _, _, ratio, _, hp, feature, classifier = json.loads(value.identity)
    percent = 0 if ratio == "None" else float(ratio) * 100
    return f"{mode} | {feature} | {classifier} | {hp} | {percent:g}% | Attempt {value.attempt} | "


def local_message(text: str) -> str:
    """Keep legacy markers and machine-readable lifecycle lines intact."""
    value = current()
    if value is None or not text.strip() or text.startswith("[RUN] "):
        return text
    label = f"RUN {value.run_id}" if value.run_id else "COORDINATOR"
    phase = f"[{value.phase.upper()}]" if value.phase else ""
    return f"[{label}]{phase} {_description(value)}{text}"


def _dataset_label(name: str | None) -> str:
    """Keep a single plain-text field within the relay's repeated header budget."""
    if not isinstance(name, str) or "/" in name or "\\" in name:
        return "unavailable"
    label = "".join(
        " " if char == "|" or unicodedata.category(char) in {"Cc", "Cf", "Cs", "Zl", "Zp"} else char for char in name
    ).strip()
    if label.casefold() in {"", ".", "..", "converted"} or label.casefold().endswith(".csv"):
        return "unavailable"
    return label if len(label) <= 256 else label[:255].rstrip() + "…"


def telegram_dataset_field(name: str | None) -> str:
    """Prefix a combination or lifecycle execution mode before Markdown escaping."""
    return f"Dataset: {_dataset_label(name)} | "


def telegram_message(text: str) -> str:
    """Add scope before escaping and splitting. The transport supplies the execution ID."""
    value = current()
    if value is None:
        return text
    label = f"Experiment Run: {value.run_id}" if value.run_id else "[COORDINATOR]"
    phase = f"[{value.phase.upper()}] | " if value.phase else ""
    dataset = telegram_dataset_field(value.dataset) if value.identity else ""
    return f"{label} | {phase}{dataset}{_description(value)}{text}"


def _candidate(event: dict, details: dict) -> list[str]:
    """Use the durable identity when available, otherwise the priced proposal."""
    identity = event.get("identity")
    if isinstance(identity, str) and identity.startswith("["):
        try:
            _, _, _, ratio, _, mode, feature, classifier = json.loads(identity)
        except ValueError:
            return []
        mode = str(mode).capitalize()
    else:
        feature = details.get("feature_set")
        classifier = details.get("classifier")
        ratio = details.get("augmentation_ratio")
        optimized = details.get("hyperparameters_enabled")
        if key := event.get("phase_key"):
            feature, optimized, ratio = key[:3]
            if len(key) == 4:
                classifier = key[3]
        if not feature and not classifier:
            return []
        mode = ("Optimized" if optimized else "Default") if optimized is not None else ""
    percent = 0 if ratio in (None, "None") else float(ratio) * 100
    return [label for label in (classifier, feature, mode, f"{percent:g}%") if label]


def _capacity(size: int) -> str:
    """Keep small, nonzero deficits visible when GiB rounding would hide them."""
    return f"{size:,} B" if 0 < size < 2**20 else f"{size / 2**30:.3f} GiB"


def lifecycle_message(event: dict) -> str:
    """Render a single local line without dumping keys, paths or nested resource evidence."""
    run = event["run_id"]
    label = f"RUN {run}" if run else "COORDINATOR"
    state = event["state"]
    phase = event["phase"] if state == "heartbeat" else state
    resources = event.get("resources", {})
    details = resources.get("details", event)
    parts = _candidate(event, details)
    if state in ("phase_granted", "phase_denied"):
        parts.append(event["phase"].capitalize())
    reason = event.get("reason")
    if reason:
        if peak := details.get("peak_phase"):
            parts.append("Scaling" if peak == "scale" else str(peak).replace("_", " ").title())
        parts.append(str(reason)[:160])
        resource = str(reason).partition(" ")[0]
        needed = resources.get(f"required_{resource}_bytes")
        available = resources.get(f"available_{resource}_bytes")
        if needed is not None and available is not None:
            for key, value in (("Need", needed), ("Available", available), ("Short", max(0, needed - available))):
                parts.append(f"{key} {_capacity(value)}")
        elif resource == "CPU" or resource.endswith("_inodes"):
            unit = "cpus" if resource == "CPU" else resource
            parts.append(f"Need {resources.get('required_' + unit)} | Available {resources.get('available_' + unit)}")
    if phase == "prediction" and event.get("reserved_private_bytes") is not None:
        parts.append(f"Reserved {_capacity(event['reserved_private_bytes'])}")
        if shared := event.get("shared_input_bytes"):
            parts.append(f"Reused {_capacity(shared)}")
    if elapsed := event.get("elapsed_seconds"):
        if elapsed >= 60:
            units = calculate_execution_time(elapsed).split()
            duration = " ".join(unit for unit in units if unit not in ("0h", "0m", "0s"))
        else:
            duration = f"{elapsed:.3g}s"
        parts.append(f"Elapsed {duration}")
    if state == "heartbeat":
        parts.append("Row progress unavailable")
    if state == "waiting":
        parts.append(f"Retry on {event['retry']}")
    if state in ("classified", "committed", "finalized", "incomplete", "partial"):
        for field in ("eligible", "recovered", "committed", "pending", "deferred", "verified"):
            if field in event:
                parts.append(f"{field.title()} {event[field]}")
    return " ".join(f"[{label}][{phase.upper()}] {' | '.join(parts)}".split())
