"""Resource discovery and deterministic safe-boundary admission for HPO."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys

import joblib
import psutil

_MIB = 1024**2


@dataclass(frozen=True)
class Limits:
    """Total simultaneous compute slots, studies and estimated private MiB."""

    cpu: int
    workers: int
    memory_mb: int
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class Request:
    """Peak private MiB consists of a base cost and a cost for each leased slot."""

    threads: int
    cap: int
    private_mb: int
    per_slot_mb: int = 0
    exclusive: bool = False

    def __post_init__(self) -> None:
        """Keep all costs and useful slot counts in the admission domain."""
        if self.threads < -1 or self.threads == 0 or min(self.cap, self.private_mb) < 1 or self.per_slot_mb < 0:
            raise ValueError("Invalid HPO resource request")

    def memory(self, slots: int) -> int:
        """Return total incremental memory for an admitted study."""
        return self.private_mb + slots * self.per_slot_mb


@dataclass(frozen=True)
class Plan:
    """Ideal allocations after boundaries and immediately safe new grants only."""

    target: dict[str, int]
    grants: dict[str, int]
    waiting: dict[str, str]


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except (FileNotFoundError, NotADirectoryError):
        return ""


def _groups() -> list[Path]:
    """Resolve cgroup v1/v2 membership against visible mounts and include ancestors."""
    if sys.platform != "linux":
        return []
    root = Path("/sys/fs/cgroup")
    groups = {root}
    memberships = {}
    for line in _read(Path("/proc/self/cgroup")).splitlines():
        _, controllers, relative = line.split(":", 2)
        for controller in controllers.split(","):
            if controller in ("", "cpu", "cpuset", "memory"):
                memberships[controller] = Path(relative)
    mounts = [(controller, Path("/"), root / controller) for controller in memberships]
    for line in _read(Path("/proc/self/mountinfo")).splitlines():
        prefix, _, suffix = line.partition(" - ")
        fields = suffix.split()
        if fields and fields[0] in ("cgroup2", "cgroup"):
            base, mount = (Path(s.replace(r"\040", " ")) for s in prefix.split()[3:5])
            for controller in ([""] if fields[0] == "cgroup2" else fields[2].split(",")):
                if controller in memberships:
                    mounts.append((controller, base, mount))
    for controller, base, mount in mounts:
        relative = memberships[controller]
        groups.add(mount)
        if ".." in relative.parts:
            continue  # A namespace can expose only the mount root.
        leaf = mount / relative.relative_to(base if relative.is_relative_to(base) else Path("/"))
        groups.update(p for p in (leaf, *leaf.parents) if p.is_relative_to(mount))
    return sorted(groups)


def _cpuset(value: str) -> set[int]:
    ids: set[int] = set()
    for part in value.split(","):
        start, _, end = part.partition("-")
        ids.update(range(int(start), int(end or start) + 1))
    return ids


def _affinity() -> set[int] | None:
    try:
        if hasattr(os, "sched_getaffinity"):
            return set(os.sched_getaffinity(0))
        return set(getattr(psutil.Process(), "cpu_affinity")())
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        return None


def _capacity() -> tuple[int, int, list[str]]:
    host = os.cpu_count()
    cpu = min(host if host is not None else 1, joblib.cpu_count())
    available = psutil.virtual_memory().available
    reasons = [f"host={host}", f"joblib/host={cpu}", f"available={available // _MIB}MiB"]
    affinity = _affinity()
    for name in ("LOKY_MAX_CPU_COUNT", "SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE", "NSLOTS", "PBS_NP"):
        if name in os.environ:
            value = int(os.environ[name])
            cpu = min(cpu, value)
            reasons.append(f"{name}={value}")
    for group in _groups():
        mask = _read(group / "cpuset.cpus.effective") or _read(group / "cpuset.cpus")
        if mask:
            cpus = _cpuset(mask)
            affinity = cpus if affinity is None else affinity & cpus
        quota = _read(group / "cpu.max")
        if quota:
            numerator, period = quota.split()
        else:
            numerator = _read(group / "cpu.cfs_quota_us")
            period = _read(group / "cpu.cfs_period_us")
        if numerator not in ("", "max", "-1"):
            ticks, interval = int(numerator), int(period)
            if interval <= 0 or ticks < 0:
                raise ValueError("Invalid CPU quota")
            # A positive sub-slot quota still permits one OS-throttled serial task.
            slots = max(1, ticks // interval) if ticks else 0
            cpu = min(cpu, slots)
            reasons.append(f"quota={ticks}/{interval}->{slots}")
        for key, usage in (
            ("memory.max", "memory.current"),
            ("memory.high", "memory.current"),
            ("memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            limit = _read(group / key)
            if limit and limit != "max":
                headroom = max(0, int(limit) - int(_read(group / usage)))
                available = min(available, headroom)
                reasons.append(f"{key} headroom={headroom // _MIB}MiB")
    if affinity is not None:
        cpu = min(cpu, len(affinity))
        reasons.append(f"affinity/cpuset={len(affinity)}")
    return max(0, cpu), available // _MIB, reasons


def limits(
    controls: dict,
    *,
    shared_mb: int = 0,
    low_memory: bool = False,
    resident_mb: int = 0,
    staging_mb: int = 0,
    n_jobs: int = -2,
) -> Limits:
    """Sample headroom, counting resident private reservations and staged inputs once.

    Credit only measured private pages of live leases, capped by their reservations.
    Staged pages are already reflected in OS usage. Charge any unstaged pages via
    staging_mb and charge the whole shared input against the configured ceiling.
    """
    capacity, available, reasons = _capacity()
    requested = controls.get("classifier_cpu_budget")
    if requested is None:
        requested = n_jobs
        reasons.append(f"legacy n_jobs={n_jobs}")
    if requested == 0:
        raise ValueError("n_jobs cannot be zero")
    cpu = min(capacity, requested if requested > 0 else max(1, capacity + 1 + requested))
    reasons.append(f"C={capacity} request={requested} B={cpu}")
    if capacity == 1 and requested < -1:
        reasons.append("cannot reserve a CPU on one usable slot")
    workers = controls.get("classifier_workers", 1)
    reserve = max(128, (available * 15 + 99) // 100)
    usable = max(0, available - reserve - staging_mb)
    if low_memory:
        usable //= 2
        reasons.append("low_memory halves free headroom")
    memory = usable + resident_mb
    ceiling = controls.get("classifier_memory_budget_mb")
    if ceiling is not None:
        memory = min(memory, max(0, ceiling - shared_mb))
    reasons.append(f"reserve={reserve}MiB shared={shared_mb}MiB private={memory}MiB")
    return Limits(cpu, cpu if workers == -1 else min(cpu, workers), memory, tuple(reasons))


def _allocate(
    requests: dict[str, Request],
    maxima: dict[str, int],
    leased: dict[str, int],
    budget: Limits,
    waiting: dict[str, str],
    resident: set[str],
) -> dict[str, int]:
    cpu = budget.cpu - sum(leased.values())

    def incremental(key, slots):
        request = requests[key]
        return request.per_slot_mb * slots + (0 if key in resident else request.private_mb)

    memory = budget.memory_mb - sum(requests[key].private_mb for key in resident)
    memory -= sum(incremental(key, slots) for key, slots in leased.items())
    exclusive = any(requests[key].exclusive for key in leased)
    grants: dict[str, int] = {}
    blocked = ""
    for key, maximum in maxima.items():
        if key in leased:
            continue
        request = requests[key]
        slots = 1 if request.threads == -1 else maximum
        count = len(leased) + len(grants)
        if not blocked:
            if exclusive or (request.exclusive and count):
                blocked = "exclusive study"
            elif slots > cpu or not maximum:
                blocked = "CPU capacity"
            elif count >= budget.workers:
                blocked = "worker limit"
            elif incremental(key, slots) > memory:
                blocked = "memory pressure"
        if blocked:
            # Stop at the first unsatisfied minimum so smaller jobs cannot starve it.
            waiting[key] = blocked
            continue
        grants[key] = slots
        cpu -= slots
        memory -= incremental(key, slots)
        exclusive = request.exclusive

    while cpu > 0:
        scalable = [k for k, n in grants.items() if n < maxima[k] and requests[k].per_slot_mb <= memory]
        if not scalable:
            break
        # Distribute complete rounds up to the first cap. Giving a remainder
        # before removing saturated peers can reward the same classifier twice.
        share = min(cpu // len(scalable), min(maxima[k] - grants[k] for k in scalable))
        round_cost = sum(requests[k].per_slot_mb for k in scalable)
        if round_cost:
            share = min(share, memory // round_cost)
        for key in scalable:
            cost = requests[key].per_slot_mb
            if cpu and memory >= cost:
                extra = share or 1  # Final partial round follows stable order.
                grants[key] += extra
                cpu -= extra
                memory -= extra * cost
    return grants


def plan(
    requests: dict[str, Request], leased: dict[str, int], budget: Limits, *, resident: set[str] | None = None
) -> Plan:
    """Plan in stable priority order without changing or releasing any running lease.

    A boundary releases only after the coordinator confirms compute has stopped.
    Recompute grants against real reservations so a shrinking donor cannot lend
    unreturned slots, even after a quota reduction or an asynchronous failure.
    """
    if not leased.keys() <= requests.keys() or any(n < 1 for n in leased.values()):
        raise ValueError("Invalid HPO lease ledger")
    maxima = {
        key: min(request.cap, budget.cpu, request.threads if request.threads > 0 else budget.cpu)
        for key, request in requests.items()
    }
    waiting: dict[str, str] = {}
    # Paused workers retain their base footprint even when a quota drop
    # temporarily puts them outside the new target cohort.
    resident = resident or set()
    target = _allocate(requests, maxima, {}, budget, waiting, resident)
    grants = _allocate(requests, target, leased, budget, waiting, resident)
    if requests and not leased and not grants:
        raise RuntimeError(f"HPO cannot admit {next(iter(requests))}: {next(iter(waiting.values()))}")
    return Plan(target, grants, waiting)
