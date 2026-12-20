"""Stacking resource ledger. Every decision is relative to fresh, post-staging headroom."""

from __future__ import annotations

import os
import shutil
import stat
import sys
import time
from datetime import datetime, timezone
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psutil

from utils.oom_restart import read_cgroup_paths
from utils.stacking.memory_telemetry import is_fresh, sample_process
from utils.stacking.storage_capacity import constrain, inode_demand

if TYPE_CHECKING:
    from utils.stacking.run_demand import FitDemand


class AdmissionError(RuntimeError):
    """A planned allocation cannot safely begin, even in isolation."""


@dataclass(frozen=True)
class RunTask:
    """A descriptor with the current phase's *total* incremental peak, not its delta."""

    run_id: int
    payload: Any
    private_bytes: int
    scratch_bytes: int = 0
    exclusive: str = ''
    resident_bytes: int = 0
    accelerator_bytes: int = 0
    details: dict = field(default_factory=dict)
    phases: dict[tuple, FitDemand] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class RunBudget:
    """Available resources after existing processes, staging, and safety reserves."""

    memory_bytes: int
    scratch_bytes: int
    cpus: int
    max_workers: int | None = None
    accelerator_bytes: int | None = None
    evidence: dict = field(default_factory=dict)
    interpreter_bytes: int = 0
    output_bytes: int | None = None  # None shares the scratch filesystem.


@dataclass(frozen=True)
class Reservation:
    """A live or proposed phase and the subset already charged to system usage."""

    task: RunTask
    overhead: int = 0
    observed: int = 0
    scratch_used: int = 0
    measured: int | None = None
    cpus: int | None = None


_CGROUP = Path('/sys/fs/cgroup')


def _groups() -> list[Path]:
    if sys.platform != 'linux':
        return []
    groups = {_CGROUP}
    for path in read_cgroup_paths():
        if '..' not in path.parts and path.is_relative_to(_CGROUP):
            groups.update(p for p in (path, *path.parents) if p.is_relative_to(_CGROUP))
    return sorted(groups)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except FileNotFoundError:
        return None


def _disk(path: str | Path) -> dict:
    """Use user-available space on the existing destination mount, never create it."""
    directory = Path(path).resolve()
    missing = 0
    while not directory.exists():
        missing += 1
        directory = directory.parent
    free = shutil.disk_usage(directory).free
    device = directory.stat().st_dev
    mount = directory
    while mount.parent != mount and mount.parent.stat().st_dev == device:
        mount = mount.parent
    limits = constrain(directory, free)
    limits["filesystem_free_bytes"] = free
    return {
        "mount": str(mount),
        "device": device,
        **limits,
        "usable_bytes": limits["free_bytes"] * 9 // 10,
        "missing_directories": missing,
        "allocation_unit": os.statvfs(directory).f_frsize if hasattr(os, "statvfs") else None,
    }


def probe(config: dict, scratch_dir: str | Path, output_dir: str | Path | None = None) -> RunBudget:
    """Apply the watcher's pressure boundary to host and each visible cgroup v2 ancestor."""
    threshold = config.get('memory_watcher', {}).get('system_memory_threshold_percent')
    fraction = min(1.0, max(0.0, float(90 if threshold is None else threshold) / 100))
    memory = psutil.virtual_memory()
    available = memory.available - (memory.total - int(memory.total * fraction))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    quota_cpus: float | None = None
    groups: list[dict] = []
    evidence = {
        'sampled_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'sampled_monotonic': time.monotonic(),
        'pressure_scope': 'host_and_visible_cgroups',
        'memory_limiter': 'host',
        'host_used_bytes': memory.total - memory.available,
        'host_headroom_bytes': max(0, available),
        'host_available_bytes': memory.available,
        'host_total_bytes': memory.total,
        'threshold_percent': fraction * 100,
        'affinity_cpus': cpus,
        'cgroups': groups,
    }
    for group in _groups():
        fields = {name: _read(group / name) for name in ('memory.max', 'memory.high', 'cpu.max')}
        if all(value is None for value in fields.values()):
            continue
        current = _read(group / 'memory.current')
        for name in ('memory.max', 'memory.high'):
            limit = fields[name]
            if limit is not None and limit != 'max':
                if current is None or not current.isdecimal() or not limit.isdecimal():
                    raise AdmissionError(f'Cannot verify usage for finite cgroup {name}')
                headroom = int(int(limit) * fraction) - int(current)
                if headroom < available:
                    available = headroom
                    evidence["memory_limiter"] = f"cgroup[{len(groups)}].{name}"
        if fields["cpu.max"] is not None:
            values = fields["cpu.max"].split()
            if len(values) != 2 or not values[1].isdecimal() or not int(values[1]):
                raise AdmissionError("Cannot verify cgroup cpu.max period")
            quota, period = values
            if quota != "max":
                if not quota.isdecimal() or not int(quota):
                    raise AdmissionError("Cannot verify cgroup cpu.max quota")
                cores = int(quota) / int(period)
                quota_cpus = min(cores, quota_cpus) if quota_cpus is not None else cores
                cpus = min(cpus, max(1, int(cores)))
        # Expose reclaimable/file-backed usage for interpretation. A cache
        # estimate never relaxes a finite cgroup limit or counts as extra RAM.
        stats = _read(group / 'memory.stat') or ''
        cache = {
            name: int(value)
            for name, value in (line.split() for line in stats.splitlines())
            if name in ('anon', 'file', 'shmem', 'inactive_file', 'file_dirty', 'file_writeback')
        }
        groups.append(
            {
                **fields,
                'level': len(group.parts) - len(_CGROUP.parts),
                'memory.current': current,
                'memory.stat': cache,
                'memory.peak': _read(group / 'memory.peak'),
                'memory.events': _read(group / 'memory.events'),
            }
        )
    scratch = _disk(scratch_dir)
    scratch["model_lock_present"] = (Path(scratch_dir) / "model.lock").is_file()
    output = _disk(output_dir) if output_dir is not None else scratch
    evidence.update(
        scratch=scratch,
        output=output,
        effective_memory_bytes=max(0, available),
        quota_cpus=quota_cpus,
        effective_cpus=cpus,
    )
    output_limit = None if output['device'] == scratch['device'] else output['usable_bytes']
    if output_limit is None:
        # A default Array_Cache often lives inside the output directory.
        # Count that absent ancestor once when both paths require creation.
        def missing(path, volume):
            resolved = Path(path).resolve()
            return set((resolved, *resolved.parents)[: volume.get("missing_directories", 0)])

        evidence["shared_missing_directories"] = len(
            missing(scratch_dir, scratch) & missing(output_dir or scratch_dir, output)
        )
    usable = (
        scratch["usable_bytes"] if output_limit is not None else min(scratch["usable_bytes"], output["usable_bytes"])
    )
    return RunBudget(max(0, available), usable, cpus, evidence=evidence, output_bytes=output_limit)


def interpreter_private(pid: int) -> int:
    """Legacy Linux startup estimate, distinct from a run's attributable credit."""
    report = sample_process(pid, pressure=False)
    return min(report["pss_anon_bytes"] or 0, report["private_dirty_bytes"] or 0)


def observed_private(pid: int, *, expected_start: float | None = None) -> int:
    """Lower bound on charged private anonymous dirty pages for an owned runtime.

    This does not prove any model allocation is reusable. Apply only against
    the process startup commitment. A sum of two possibly overlapping sets
    minus the entire universe bounds their intersection from below.
    """
    if expected_start is None:
        return 0
    report = sample_process(pid, expected_start=expected_start, pressure=False)
    if report["tgid"] != pid or report["started"] != expected_start or not is_fresh(report):
        return 0
    if sys.platform == "darwin":
        return report["uss_bytes"] or 0
    if sys.platform != "linux" or report["rss_source"] != "smaps_rollup":
        return 0
    rss, anon, dirty = [report[key + "_bytes"] for key in ("rss", "anonymous", "private_dirty")]
    if rss is None or anon is None or dirty is None or not (0 <= anon <= rss and 0 <= dirty <= rss):
        return 0
    return max(0, anon + dirty - rss)


def cpu_claim(task: RunTask, config: dict, available: int, *, spawned: bool) -> int:
    """Reserve configured fan-out, without modifying scientific thread settings.

    Spawned evaluators already enter threadpool_limits(1). A direct inline
    call may enter an existing native pool. Neither setting limits explicit
    Python stage workers, loader processes or an estimator's own thread override.
    """
    details = task.details
    evaluation = config.get("evaluation", {})
    fit = details.get("phase") != "prepare"
    name = details.get("classifier") if fit else None

    def jobs(value):
        return max(1, available) if int(value or 1) < 0 else max(1, int(value or 1))

    workers = jobs(evaluation.get("n_jobs" if fit else "feature_extraction_n_jobs"))
    if fit:
        workers = max(workers, jobs(details.get("estimator_jobs")))
    settings = config.get("stacking", {})
    stage = 1
    if (
        name == "Gradient Boosting"
        and workers == 1
        and (details.get("classes") or 0) >= 3
        and (details.get("train_rows") or 0) >= 4096
    ):
        value = settings.get("gradient_boosting_performance", {}).get("training_workers", "auto")
        stage = min(details["classes"], 4 if value == "auto" else max(1, int(value)))
    if name == "KNN" and workers == 1:
        requested = os.environ.get(
            "DDOS_KNN_NATIVE_THREADS", str(settings.get("knn_performance", {}).get("native_threads", 0))
        )
        if requested.isdecimal():
            stage = max(1, int(requested))
    if name in ("LSTM", "FT-Transformer", "Tabular ResNet", "ResNet18", "AutoEncoder"):
        from classifiers.catalog import MODULES

        model = {**config.get("models", {}).get(MODULES.get(name), {}), **details.get("estimator_threads", {})}
        stage = max(1, int(model.get("torch_threads", 1))) + max(0, int(model.get("data_loader_workers", 0)))
    if name == "StackingClassifier":
        # Several estimators can launch nested native pools and fold workers.
        # Keep this fit isolated even from other lanes' preparation.
        stage = max(stage, available)
    if not spawned:
        from threadpoolctl import threadpool_info

        stage = max(stage, max((int(pool.get("num_threads") or 1) for pool in threadpool_info()), default=1))
    return max(workers, stage)


def observed_scratch(directory: str | Path, task: RunTask) -> int:
    """Credit allocated blocks of known live spill files only, never staging, links or outputs."""
    root = Path(directory) / f'run-{task.run_id}'
    ratio = root / 'active-ratio'
    try:
        if root.is_symlink() or ratio.is_symlink():
            return 0
        paths = [root / 'split.joblib', root / 'metadata.joblib']
        paths.extend(root / f'partition-{index}.dat' for index in range(2))
        paths.extend(ratio.glob('*.dat'))
        paths.extend(ratio.glob('*.joblib'))
        device = Path(directory).stat().st_dev
        split_used = ratio_used = 0
        for path in paths:
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_dev == device:
                used = min(info.st_size, info.st_blocks * 512)
                if path.parent == ratio:
                    ratio_used += used
                else:
                    split_used += used
        # An old ratio can remain present during a baseline group. Its bytes
        # cannot pay for a new selected-feature or model spill.
        return min(split_used, task.details.get('split_disk_bytes', 0)) + min(
            ratio_used, task.details.get('ratio_disk_bytes', 0)
        )
    except (OSError, AttributeError):
        return 0


def accelerator_available(device: str) -> int | None:
    """Inspect an explicitly requested accelerator only. Unknown capacity cannot authorize a fit."""
    try:
        import torch

        if device.split(':')[0] == 'cuda':
            free, total = torch.cuda.mem_get_info(device)
            return int(free) if 0 <= free <= total else None
        if device == 'mps':
            limit, allocated = torch.mps.recommended_max_memory(), torch.mps.driver_allocated_memory()
            return max(0, int(limit - allocated)) if limit > 0 and allocated >= 0 else None
    except (ImportError, RuntimeError, AssertionError, AttributeError, OSError, ValueError, TypeError, OverflowError):
        pass
    return None


def decide(
    task: RunTask,
    *,
    budget: RunBudget,
    shared_bytes: int = 0,
    overhead: int = 0,
    cpus: int = 1,
    observed: int = 0,
    scratch_used: int = 0,
    measured: int | None = None,
    active: Iterable[Reservation] = (),
) -> dict:
    """Replace this lane's prior grant. Retain peers' *unconsumed* promises against fresh headroom.

    The immutable population shares a single working-set estimate. Staged file lengths
    are evidence only. Scratch/output estimates represent future writes, never the
    population. No credits for mapped pages or files without attributable ownership.
    """
    peers = [r for r in active if r.task.run_id != task.run_id]
    claims = [*peers, Reservation(task, overhead, observed, scratch_used, measured)]
    if budget.cpus < 1 or (budget.max_workers is not None and budget.max_workers < 1):
        raise ValueError('run budget must admit at least one CPU and one worker')
    if cpus < 1 or any(peer.cpus is not None and peer.cpus < 1 for peer in peers):
        raise ValueError("nonpositive lane CPU count")
    if shared_bytes < 0 or any(
        min(
            r.task.private_bytes,
            r.task.scratch_bytes,
            r.task.resident_bytes,
            r.task.accelerator_bytes,
            r.observed,
            r.overhead,
            r.scratch_used,
        )
        < 0
        for r in claims
    ):
        raise ValueError('negative run reservation')
    private = sum(r.task.private_bytes + r.overhead for r in claims)
    credit = sum(min(r.task.private_bytes + r.overhead, r.observed) for r in claims)
    # The original snapshot has one backing file. Two random samples
    # can read disjoint candidate pages even for identical quotas.
    shared = [
        min(r.task.resident_bytes, r.task.details.get("original_resident_bytes", r.task.resident_bytes)) for r in claims
    ]
    resident = max(shared) + sum(r.task.resident_bytes for r in claims) - sum(shared)
    needed = private - credit + resident
    requested_cpus = cpus + sum(r.cpus if r.cpus is not None else cpus for r in peers)
    scratch_files = output_files = 0
    output = scratch = disk_credit = 0
    for r in claims:
        future_output = int(r.task.details.get('output_bytes', 0))
        if not 0 <= future_output <= r.task.scratch_bytes:
            raise ValueError('output reservation exceeds total future disk demand')
        replay = r.task.details.get("pca_replay_bytes", 0)
        if replay and r.task.details.get("phase") != "fit":
            unit = budget.evidence.get("scratch", {}).get("allocation_unit") or 1
            scratch += (-replay) % unit
        output += future_output
        scratch += r.task.scratch_bytes - future_output
        remaining = max(0, r.task.scratch_bytes - future_output - r.scratch_used)
        new_scratch, new_output = inode_demand(r.task.details, remaining, future_output)
        scratch_files += new_scratch
        output_files += new_output
        disk_credit += min(r.scratch_used, r.task.scratch_bytes - future_output)
    scratch -= disk_credit
    scratch_volume = budget.evidence.get("scratch", {})
    output_volume = budget.evidence.get("output", {})
    scratch_inodes = scratch_volume.get("free_inodes")
    output_inodes = output_volume.get("free_inodes")
    if not scratch_volume.get("model_lock_present") and any(
        r.task.details.get("phase") in ("fit", "forecast_fit") for r in claims
    ):
        scratch_files += 1
    if scratch_files:
        scratch_files += scratch_volume.get("missing_directories", 0)
    if output_files:
        output_files += output_volume.get("missing_directories", 0)
    if budget.output_bytes is None:
        scratch += output
        if scratch_files and output_files:
            scratch_files -= budget.evidence.get("shared_missing_directories", 0)
        scratch_files += output_files
        scratch_inodes = min((n for n in (scratch_inodes, output_inodes) if n is not None), default=None)
        output_files = 0
        output_inodes = None
    accelerator = sum(r.task.accelerator_bytes for r in claims)
    reason = ''
    if peers and (task.exclusive or any(r.task.exclusive for r in peers)):
        reason = task.exclusive or 'exclusive run in progress'
    elif budget.max_workers is not None and len(claims) > budget.max_workers:
        reason = 'worker limit'
    elif peers and requested_cpus > budget.cpus:
        reason = 'CPU capacity'
    elif scratch_inodes is not None and scratch_files > scratch_inodes:
        reason = "scratch_inodes capacity"
    elif output_inodes is not None and output_files > output_inodes:
        reason = "output_inodes capacity"
    elif scratch > budget.scratch_bytes:
        reason = 'scratch capacity'
    elif budget.output_bytes is not None and output > budget.output_bytes:
        reason = 'output capacity'
    elif task.details.get('confidence') == 'unknown' and task.details.get('phase') != 'prepare':
        reason = 'unknown demand'
    elif needed > budget.memory_bytes:
        reason = 'memory capacity'
    elif task.accelerator_bytes and accelerator > task.accelerator_bytes:
        reason = 'accelerator in use'
    elif task.accelerator_bytes and budget.accelerator_bytes is None:
        reason = 'accelerator capacity unknown'
    elif task.accelerator_bytes > (budget.accelerator_bytes or 0):
        reason = 'accelerator capacity'
    return {
        'allowed': not reason,
        'reason': reason,
        'details': task.details,
        'shared_bytes': shared_bytes,
        'resident_bytes': resident,
        'private_bytes': task.private_bytes,
        'overhead_bytes': overhead,
        'reserved_private_bytes': private,
        'observed_private_bytes': sum(r.measured if r.measured is not None else r.observed for r in claims),
        'private_probe': 'anonymous_private_lower_bound' if sys.platform == 'linux' else 'uss',
        'private_probe_definition': (
            'max(0, Anonymous + Private_Dirty - Rss)' if sys.platform == 'linux' else 'psutil USS'
        ),
        'credited_private_bytes': credit,
        'unconsumed_private_bytes': private - credit,
        'required_memory_gib': round(needed / 2**30, 3),
        'available_memory_gib': round(budget.memory_bytes / 2**30, 3),
        'required_memory_bytes': needed,
        'available_memory_bytes': budget.memory_bytes,
        'required_scratch_inodes': scratch_files,
        'available_scratch_inodes': scratch_inodes,
        'required_output_inodes': output_files,
        'available_output_inodes': output_inodes,
        'credited_scratch_bytes': disk_credit,
        'required_scratch_gib': round(scratch / 2**30, 3),
        'required_scratch_bytes': scratch,
        'available_scratch_bytes': budget.scratch_bytes,
        'required_output_bytes': output,
        'available_output_bytes': budget.output_bytes,
        'accelerator_device': task.details.get("device"),
        'required_accelerator_bytes': accelerator,
        'available_accelerator_bytes': budget.accelerator_bytes,
        'oversubscribed': requested_cpus > min(budget.cpus, budget.evidence.get("quota_cpus") or budget.cpus),
        'lane_cpus': cpus,
        'required_cpus': requested_cpus,
        'available_cpus': budget.cpus,
        'worker_limit': budget.max_workers,
        'active_peers': len(peers),
        'evidence': budget.evidence,
    }


def refusal(run_id: int, decision: dict) -> AdmissionError:
    """Render a short refusal retaining exact demand and available capacity."""
    reason = decision['reason']
    resource = reason.split()[0]
    if reason == 'unknown demand':
        return AdmissionError(
            f"Run {run_id} has no supported resource estimate for {decision['details'].get('classifier')}. "
            "Verify dimensions, estimator and phase before retrying."
        )
    if resource.endswith("_inodes"):
        detail = f"requires {decision[f'required_{resource}']} inodes, available {decision[f'available_{resource}']}"
    elif resource == 'CPU':
        detail = f"requires {decision['required_cpus']} CPUs, available {decision['available_cpus']}"
    else:
        required = decision[f'required_{resource}_bytes']
        available = decision[f'available_{resource}_bytes']
        detail = f'requires {required} bytes ({required / 2**30:.3f} GiB), available '
        detail += 'unknown' if available is None else f'{available} bytes ({available / 2**30:.3f} GiB)'
    details = decision['details']
    phase = details.get('phase') or details.get('classifier')
    context = f" ({phase}, {details.get('feature_set')}, ratio={details.get('augmentation_ratio')})" if phase else ''
    return AdmissionError(
        f'Run {run_id}{context} exceeds {reason}: {detail}. Check [RUN] resource evidence before retrying.'
    )
