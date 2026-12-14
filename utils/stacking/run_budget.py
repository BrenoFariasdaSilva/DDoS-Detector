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
    while not directory.exists():
        directory = directory.parent
    free = shutil.disk_usage(directory).free
    device = directory.stat().st_dev
    mount = directory
    while mount.parent != mount and mount.parent.stat().st_dev == device:
        mount = mount.parent
    return {'mount': str(mount), 'device': device, 'free_bytes': free, 'usable_bytes': free * 9 // 10}


def probe(config: dict, scratch_dir: str | Path, output_dir: str | Path | None = None) -> RunBudget:
    """Apply the watcher's pressure boundary to host and each visible cgroup v2 ancestor."""
    threshold = config.get('memory_watcher', {}).get('system_memory_threshold_percent')
    fraction = min(1.0, max(0.0, float(90 if threshold is None else threshold) / 100))
    memory = psutil.virtual_memory()
    available = memory.available - (memory.total - int(memory.total * fraction))
    cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    groups: list[dict] = []
    evidence = {
        'sampled_at': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'sampled_monotonic': time.monotonic(),
        'pressure_scope': 'host_and_visible_cgroups',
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
        if not any(fields.values()):
            continue
        current = _read(group / 'memory.current')
        for name in ('memory.max', 'memory.high'):
            limit = fields[name]
            if limit is not None and limit != 'max':
                if current is None:
                    raise AdmissionError(f'Cannot verify usage for finite cgroup {name}')
                available = min(available, int(int(limit) * fraction) - int(current))
        if cpu := fields['cpu.max']:
            quota, period = cpu.split()
            if quota != 'max':
                cpus = min(cpus, max(1, int(quota) // int(period)))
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
    output = _disk(output_dir) if output_dir is not None else scratch
    evidence.update(scratch=scratch, output=output, effective_memory_bytes=max(0, available))
    output_limit = None if output['device'] == scratch['device'] else output['usable_bytes']
    return RunBudget(max(0, available), scratch['usable_bytes'], cpus, evidence=evidence, output_bytes=output_limit)


def observed_private(pid: int) -> int:
    """Never credit shared RSS, child processes, swap or stale samples on a probe failure."""
    try:
        if sys.platform == 'linux':
            rollup = Path(f'/proc/{pid}/smaps_rollup').read_text()
            counts = {
                line.split(':')[0]: int(line.split()[1])
                for line in rollup.splitlines()
                if line.startswith(('Pss_Anon:', 'Private_Dirty:'))
            }
            return min(counts.get('Pss_Anon', 0), counts.get('Private_Dirty', 0)) * 1024
        return int(psutil.Process(pid).memory_full_info().uss)
    except (OSError, ValueError, psutil.Error, AttributeError):
        return 0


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
            return int(torch.cuda.mem_get_info(device)[0])
        if device == 'mps':
            return max(0, int(torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()))
    except (ImportError, RuntimeError, AssertionError, AttributeError, OSError, ValueError):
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
    resident = max(r.task.resident_bytes for r in claims)
    needed = private - credit + resident
    output = scratch = disk_credit = 0
    for r in claims:
        future_output = int(r.task.details.get('output_bytes', 0))
        if not 0 <= future_output <= r.task.scratch_bytes:
            raise ValueError('output reservation exceeds total future disk demand')
        output += future_output
        scratch += r.task.scratch_bytes - future_output
        disk_credit += min(r.scratch_used, r.task.scratch_bytes - future_output)
    scratch -= disk_credit
    if budget.output_bytes is None:
        scratch += output
    accelerator = sum(r.task.accelerator_bytes for r in claims)
    reason = ''
    if peers and (task.exclusive or any(r.task.exclusive for r in peers)):
        reason = task.exclusive or 'exclusive run in progress'
    elif budget.max_workers is not None and len(claims) > budget.max_workers:
        reason = 'worker limit'
    elif peers and len(claims) * cpus > budget.cpus:
        reason = 'CPU capacity'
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
        'private_probe': 'anonymous_private_bound' if sys.platform == 'linux' else 'uss',
        'private_probe_definition': 'min(Pss_Anon, Private_Dirty)' if sys.platform == 'linux' else 'psutil USS',
        'credited_private_bytes': credit,
        'unconsumed_private_bytes': private - credit,
        'required_memory_gib': round(needed / 2**30, 3),
        'available_memory_gib': round(budget.memory_bytes / 2**30, 3),
        'required_memory_bytes': needed,
        'available_memory_bytes': budget.memory_bytes,
        'credited_scratch_bytes': disk_credit,
        'required_scratch_gib': round(scratch / 2**30, 3),
        'required_scratch_bytes': scratch,
        'available_scratch_bytes': budget.scratch_bytes,
        'required_output_bytes': output,
        'available_output_bytes': budget.output_bytes,
        'required_accelerator_bytes': accelerator,
        'available_accelerator_bytes': budget.accelerator_bytes,
        'oversubscribed': cpus > budget.cpus,
        'lane_cpus': cpus,
        'required_cpus': len(claims) * cpus,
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
    if resource == 'CPU':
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
