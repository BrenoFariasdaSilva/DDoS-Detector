"""Bound rolling CPU trial admission independently of scoring and checkpoint identity."""

from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from typing import Callable

from utils.hpo_resources import Limits, Request

# Only these CPU models have the LATAM-style fold-copy estimate without a tree/cache surcharge.
MEASURED_MODELS = frozenset({"Logistic Regression", "Gradient Boosting", "MLP (Neural Net)"})
POLL_SECONDS = 5


@dataclass
class TrialMemory:
    """Track a study-local high water mark in MiB, never persisted across restarts."""

    peak: int = 0
    samples: int = 0
    last: float | None = None

    def estimate(self, static: int, private: int | None, active: int, now: float) -> int:
        """Reserve at least twice sampled private MiB per fit and 60% of the cold charge.

        Count observations at least five monotonic seconds apart. Missing private
        memory or no active fits resets warmup, retaining all prior peaks. A high
        reading increases the charge immediately, even above the static estimate.
        """
        if not private or private < 0 or active < 1:
            self.samples = 0
            self.last = None
        else:
            self.peak = max(self.peak, (private + active - 1) // active)
            if self.last is None or now - self.last >= POLL_SECONDS:
                self.samples += 1
                self.last = now
        floor = static if self.samples < 3 else (3 * static + 4) // 5
        return max(floor, 2 * self.peak)


def renewal(
    name: str,
    active: int,
    target: int,
    requests: dict[str, Request],
    leased: dict[str, int],
    resident: set[str],
    capacity: Limits,
) -> int:
    """Return the total slots for one continuing study, retaining every running fit.

    Replace only the caller's old lease. Account for paused processes and all
    other reservations at their actual sizes. A shrinking budget drains excess
    work without starting replacements. Expand by at most one beyond the last grant.
    """
    if not 0 < active <= leased[name]:
        raise ValueError("Invalid count of running HPO trials")
    others = {k: n for k, n in leased.items() if k != name}
    used = sum(requests[k].private_mb for k in resident | leased.keys())
    used += sum(requests[k].per_slot_mb * n for k, n in others.items())
    memory_slots = (capacity.memory_mb - used) // requests[name].per_slot_mb
    cpu_slots = capacity.cpu - sum(others.values())
    return max(active, min(target, cpu_slots, memory_slots, leased[name] + 1))


def run_window(
    indices: list[int],
    limit: int,
    acquire: Callable[[str, int, int], int],
    evaluate: Callable[[int], dict],
    persist: Callable[[int, dict], None],
    failure: Callable[[int], None],
    report: Callable[[str], None],
    is_oom: Callable[[BaseException], bool],
) -> None:
    """Run pending indices in order of dispatch, committing successes on the caller thread.

    Renew after completions and during long fits, including the final stragglers.
    The worker reports still-running futures and receives a total lease, never
    an incremental grant. After a fit or write fails, drain submitted siblings,
    report failures, and propagate an allocation error ahead of ordinary errors.
    A zero grant requests shutdown after draining, raising SystemExit.
    """
    offset = 0
    running: dict[Future, int] = {}
    errors: list[tuple[int, Exception]] = []
    previous = 0
    stopped = False
    with ThreadPoolExecutor(max_workers=limit) as pool:
        while running or (not stopped and not errors and offset < len(indices)):
            if not stopped and not errors:
                index = indices[offset] if offset < len(indices) else next(iter(running.values()))
                slots = acquire("batch", index, len(running))
                if slots == 0:
                    stopped = True
                    continue
                if not max(1, len(running)) <= slots <= limit:
                    raise RuntimeError("Invalid rolling HPO lease")
                if previous != slots:
                    report(f"trial workers={slots}, estimator jobs=1, leased slots={slots}")
                    previous = slots
                while len(running) < slots and offset < len(indices):
                    index = indices[offset]
                    running[pool.submit(evaluate, index)] = index
                    offset += 1
            done, _ = wait(running, timeout=POLL_SECONDS, return_when=FIRST_COMPLETED)
            for future in done:
                index = running.pop(future)
                try:
                    persist(index, future.result())
                except Exception as error:
                    errors.append((index, error))
    if errors:
        for index, _ in errors:
            failure(index)
        raise next((error for _, error in errors if is_oom(error)), errors[0][1])
    if stopped:
        raise SystemExit(1)
