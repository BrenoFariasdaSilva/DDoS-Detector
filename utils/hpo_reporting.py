"""Account for durable HPO trials across sequential studies and concurrent folds."""

from __future__ import annotations

from collections import deque
from contextvars import ContextVar
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
import math
from pathlib import Path
from statistics import median
from threading import Lock
import time

from Logger import ANSI_ESCAPE_REGEX
from utils.hpo_features import logical_source
from utils.runtime_progress import emit_progress_record


def label(value: str) -> str:
    """Keep external labels inside a single field on a single physical line."""
    return " ".join(ANSI_ESCAPE_REGEX.sub("", str(value)).split()).replace("|", "¦").replace("\x1b", "")


def count(done: int, total: int) -> str:
    """Reserve 100 percent for complete plans."""
    if not total:
        return "0/0 (empty)"
    percent = 100.0 if done == total else min(99.99, done * 100 / total)
    return f"{done}/{total} ({percent:.2f}%)"


def duration(seconds: float | None, *, estimate: bool = False) -> str:
    """Round estimates to minutes beyond an hour and retain exact elapsed seconds."""
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "unavailable"
    if estimate and seconds == 0:
        return "0s"
    value = max(1, round(seconds)) if estimate else int(seconds)
    if estimate and value >= 3600:
        value = round(seconds / 60) * 60
    hours, remainder = divmod(value, 3600)
    minutes, secs = divmod(remainder, 60)
    parts = [f"{hours}h"] if hours else []
    if hours or minutes:
        parts.append(f"{minutes:02d}m")
    if not (hours and estimate):
        parts.append(f"{secs:02d}s" if parts else f"{secs}s")
    return ("~" if estimate else "") + " ".join(parts)


@dataclass(frozen=True)
class Unit:
    """One scheduled file or logical group, in dataset order."""

    dataset: str
    path: Path
    dataset_index: int = 1
    datasets: int = 1
    file_index: int = 1
    files: int = 1
    sources: int | str | None = None

    @cached_property
    def namespace(self) -> tuple[Path, str]:
        """Match both the resolved storage location and the scientific source name."""
        return self.path.resolve().parent, logical_source(self.path)

    @classmethod
    def from_dataset(cls, name: str, path: Path, identity: dict) -> Unit:
        """Treat a combined scientific population as a single logical search unit."""
        if identity.get("scope") != "combined_files":
            return cls(name, path)
        sources = (identity.get("scientific_context") or {}).get("original")
        return cls(name, path, sources=len(sources) if isinstance(sources, list) else "unknown")

    def describe(self) -> str:
        """Render ordinals within the resolved dataset."""
        prefix = f"{self.dataset_index}/{self.datasets} - " if self.datasets > 1 else ""
        name = self.path.name if self.sources is None else f"combined ({self.sources} sources)"
        return f"Dataset: {prefix}{label(self.dataset)} | File: {self.file_index}/{self.files} - {label(name)}"


@dataclass
class Study:
    """Store counts only for inactive studies, without retaining data or grids."""

    unit: Unit
    strategy: str
    features: str
    name: str
    position: str
    total: int
    done: int | None = None
    width: int = 0
    experiment: str = ""
    skipped: int = 0

    def describe(self) -> str:
        """Describe the resolved representation and classifier."""
        return (
            f"{self.unit.describe()} | Features: {self.features} - {label(self.strategy)} ({self.width})"
            f" | Classifier: {self.position} - {label(self.name)}"
        )


@dataclass(frozen=True)
class Fold:
    """Worker measurement with zero-based trial index and one-based fold number."""

    index: int
    number: int
    folds: int
    f1: float | None


class Execution:
    """Serialize observations and update counts only after recovery or atomic publication."""

    def __init__(
        self,
        started: float,
        execution_id: str,
        *,
        write: Callable[[str], None] = emit_progress_record,
        clock: Callable[[], float] = time.monotonic,
        legacy_sink: bool = False,
    ) -> None:
        """Start with an unresolved plan and no timing history."""
        self.legacy_sink = legacy_sink
        self.started = started
        self.execution_id = label(execution_id)
        self.write = write
        self.clock = clock
        self.lock = Lock()
        self.studies: list[Study] = []
        self.offsets: dict[tuple[Path, str], int] = {}
        self.total = self.completed = self.unresolved = 0
        self.failed: set[int] = set()
        self.invalidated = 0
        self.planned = False
        self.seen: set[int] = set()
        self.samples: deque[float] = deque(maxlen=31)
        self.workers = 1
        self.next_name = "unknown"
        self.active: Study | None = None

    @staticmethod
    def _studies(unit: Unit, strategies: list[str], sizes: dict[str, int]) -> list[Study]:
        return [
            Study(unit, strategy, f"{i}/{len(strategies)}", name, f"{j}/{len(sizes)}", size)
            for i, strategy in enumerate(strategies, 1)
            for j, (name, size) in enumerate(sizes.items(), 1)
        ]

    def plan(self, units: Iterable[Unit], strategies: list[str], sizes: dict[str, int]) -> None:
        """Follow execution order with one count per filtered model grid."""
        self.planned = True
        for unit in units:
            # A directory can appear under more than one configured dataset label.
            key = unit.namespace
            if key not in self.offsets:
                self.offsets[key] = len(self.studies)
                self.studies.extend(self._studies(unit, strategies, sizes))
        self.total = sum(s.total for s in self.studies)
        self.unresolved = len(self.studies)
        self.summary("PLAN")

    def resolve_unit(self, unit: Unit, strategies: list[str], sizes: dict[str, int]) -> int:
        """Reconcile the actual filtered grids if model availability changes between files."""
        start = self.offsets[unit.namespace]
        expected = [(strategy, name, size) for strategy in strategies for name, size in sizes.items()]
        end = start
        while end < len(self.studies) and self.studies[end].unit.namespace == unit.namespace:
            end += 1
        existing = self.studies[start:end]
        if expected != [(s.strategy, s.name, s.total) for s in existing]:
            self.total -= sum(s.total for s in existing)
            self.completed -= sum(s.done or 0 for s in existing)
            self.unresolved -= sum(s.done is None for s in existing)
            replacement = self._studies(unit, strategies, sizes)
            self.studies[start:end] = replacement
            self.total += sum(s.total for s in replacement)
            self.unresolved += len(replacement)
            for key, offset in self.offsets.items():
                if offset > start:
                    self.offsets[key] += len(replacement) - len(existing)
            self.summary("PLAN CHANGED - filtered grids")
        else:
            for study in existing:
                study.unit = unit
        return start

    def global_count(self) -> str:
        """Expose the verified lower bound while future identities are unresolved."""
        if not self.planned:
            return "unknown"
        if self.unresolved:
            return f"{self.completed}/{self.total} (partial, {self.unresolved} studies unresolved)"
        return count(self.completed, self.total)

    def summary(self, phase: str) -> None:
        """Report execution status even when no study could start."""
        pending = (
            "unknown" if not self.planned or self.unresolved else str(self.total - self.completed - len(self.failed))
        )
        eta = "0s" if self.total and not self.unresolved and self.completed == self.total else "unavailable"
        self.write(
            f"[HPO][{phase}] | Execution: {self.execution_id} | Global: {self.global_count()} | Skipped cached:"
            f" {sum(s.skipped for s in self.studies)} | Failed: {len(self.failed)} | Invalidated: {self.invalidated} |"
            f" Pending: {pending} | Elapsed: {duration(self.clock() - self.started)} | Global ETA: {eta}"
        )

    def reconcile(self, study: Study, done: int | None) -> None:
        """Replace speculative counts with a fresh validated snapshot under the search lock."""
        prior = study.done
        self.unresolved += int(done is None) - int(prior is None)
        self.completed += (done or 0) - (prior or 0)
        study.done = done
        if prior is not None and prior != done:
            self.invalidated += max(0, prior - (done or 0))
            self.summary("PLAN CHANGED - cache revalidated")

    def begin(self, index: int, experiment: str, recovered: Iterable[int], *, next_name: str | None = None) -> None:
        """Recheck membership and compute the successor once per classifier."""
        study = self.studies[index]
        self.active = study
        study.experiment = experiment
        self.seen = set(recovered)
        study.skipped = len(self.seen)
        self.reconcile(study, len(self.seen))
        self.samples.clear()
        self.failed.clear()
        self.workers = 1
        self.next_name = "none"
        for i in range(index + 1, len(self.studies)):
            future = self.studies[i]
            if future.done == future.total:
                continue
            if future.done is None:
                self.next_name = "unknown"
            else:
                self.next_name = label(future.name)
                if (future.unit, future.strategy) != (study.unit, study.strategy):
                    self.next_name += f" ({future.unit.describe().replace(' | ', ', ')}, {label(future.strategy)})"
            break
        if next_name is not None:
            self.next_name = next_name
        if not self.legacy_sink:
            self.event("START", f"Recovered: {len(self.seen)} | Pending: {study.total - len(self.seen)}")

    def estimates(self) -> tuple[float | None, float | None]:
        """Use measured service times and full worker waves for this study only."""
        study = self.active
        assert study is not None
        remaining = study.total - len(self.seen)
        local: float | None = None
        if not remaining:
            local = 0.0
        elif not self.failed and len(self.samples) >= 3:
            typical = median(self.samples)
            if max(self.samples) <= 4 * min(self.samples):
                local = typical * math.ceil(remaining / self.workers)
        covered = not self.unresolved and self.total - self.completed == remaining
        return local, local if covered else None

    def snapshot(self, detail: str) -> str:
        """Render one consistent view with no I/O or search through future studies."""
        study = self.active
        assert study is not None
        local, overall = self.estimates()
        return (
            f"{study.describe()} | Global: {self.global_count()} | Local: {count(len(self.seen), study.total)}"
            f" | {detail} | Elapsed: {duration(self.clock() - self.started)}"
            f" | Classifier ETA: {duration(local, estimate=True)} | Global ETA: {duration(overall, estimate=True)}"
            f" | Next: {self.next_name}"
        )

    def event(self, phase: str, detail: str) -> None:
        """Keep IDs in lifecycle records and out of the fold line."""
        assert self.active is not None
        self.write(
            f"[HPO][{phase}] | Execution: {self.execution_id} | Study: {self.active.experiment} | "
            + self.snapshot(detail)
        )

    def fold(self, event: Fold) -> None:
        """Consume a worker event without counting it as completion."""
        with self.lock:
            assert self.active is not None
            score = f"{event.f1:.6f}" if event.f1 is not None and math.isfinite(event.f1) else "unavailable"
            detail = f"Trial: {event.index + 1}/{self.active.total} | Fold: {event.number}/{event.folds} | F1: {score}"
            self.write("[HPO][FOLD] | " + self.snapshot(detail))

    def failure(self, index: int) -> None:
        """Account for failed attempts separately until a successful retry."""
        with self.lock:
            if index not in self.seen:
                self.failed.add(index)
                self.event("FAILED", f"Trial: {index + 1}")

    def persisted(self, index: int, seconds: float) -> None:
        """Accept each committed index once even when workers finish out of order."""
        with self.lock:
            study = self.active
            assert study is not None
            if index in self.seen or not 0 <= index < study.total:
                return
            self.seen.add(index)
            self.failed.discard(index)
            self.completed += 1
            study.done = len(self.seen)
            if math.isfinite(seconds) and seconds > 0:
                self.samples.append(seconds)
            if not self.legacy_sink:
                self.event("PERSISTED", f"Trial: {index + 1}/{study.total}")


@dataclass(frozen=True)
class TrialReporter:
    """Bind immutable trial coordinates before dispatch to a worker."""

    execution: Execution
    index: int
    diagnostic: Callable[[str], None]

    def __call__(self, message: str) -> None:
        """Preserve stage-worker diagnostics on the existing output channel."""
        with self.execution.lock:
            self.diagnostic(message)

    def measured(self, number: int, folds: int, score: float) -> None:
        """Forward a numeric measurement without parsing a formatted log."""
        self.execution.fold(Fold(self.index, number, folds, score))


current_study: ContextVar[tuple[Execution, int] | None] = ContextVar("hpo_study", default=None)
