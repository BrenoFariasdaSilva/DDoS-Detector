"""Execution and experiment labels shared by Stacking's local and notification sinks."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from utils.stacking.process_titles import base_title, process_title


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
    with scope(run_id=int(run), identity=identity, phase="evaluation") as bound:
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


def telegram_message(text: str) -> str:
    """Add scope before escaping and splitting. The transport supplies the execution ID."""
    value = current()
    if value is None:
        return text
    label = f"Experiment Run: {value.run_id}" if value.run_id else "[COORDINATOR]"
    phase = f"[{value.phase.upper()}] | " if value.phase else ""
    return f"{label} | {phase}{_description(value)}{text}"
