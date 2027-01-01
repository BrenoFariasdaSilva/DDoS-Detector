"""Bounded, read-only progress observations, separate from admission credits.

A sample is a short series of reads, not an atomic process/host/cgroup image.
Private_Clean can include a privately accounted read-only file mapping. No value
in this module is a measure of reclaimability, added demand or grant ownership.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
from typing import TYPE_CHECKING

if __name__ == "__main__" and any(
    token.partition("=")[0] in {"--h", "--he", "--hel", "--help"} or token.startswith("-h") for token in sys.argv[1:]
):
    _bytecode = sys.dont_write_bytecode
    _path = sys.path[:]
    try:
        sys.dont_write_bytecode = True
        if not __package__:
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from Scripts.help_memory import show_help

        show_help(sys.argv[1:])
    finally:
        sys.path[:] = _path
        sys.dont_write_bytecode = _bytecode

import psutil

_PROC = Path("/proc")
_CGROUP = Path("/sys/fs/cgroup")
_READ_LIMIT = 64 * 1024
_MAX_AGE = 30.0
_GIB = 1 << 30
_ROLLUP = {
    "Rss": "rss",
    "Pss": "pss",
    "Pss_Anon": "pss_anon",
    "Pss_File": "pss_file",
    "Pss_Shmem": "pss_shmem",
    "Private_Clean": "private_clean",
    "Private_Dirty": "private_dirty",
    "Shared_Clean": "shared_clean",
    "Shared_Dirty": "shared_dirty",
    "Anonymous": "anonymous",
    "Swap": "swap",
    "SwapPss": "swap_pss",
    "Shared_Hugetlb": "shared_hugetlb",
    "Private_Hugetlb": "private_hugetlb",
    "AnonHugePages": "anon_huge_pages",
}
_STATUS = {
    "VmRSS": "status_rss",
    "VmSize": "vms",
    "RssAnon": "rss_anon",
    "RssFile": "rss_file",
    "RssShmem": "rss_shmem",
}


def _read(path: Path) -> str | None:
    """Bound every pseudo-file read. Never fall back to a full smaps scan."""
    try:
        with path.open("rb") as stream:
            data = stream.read(_READ_LIMIT + 1)
        return data.decode(errors="replace").strip() if len(data) <= _READ_LIMIT else None
    except OSError:
        return None


def _number(text: str | None) -> int | None:
    return int(text) if text and len(text) <= 20 and text.isascii() and text.isdecimal() else None


def _kilobytes(text: str, fields: dict[str, str]) -> dict:
    values: dict[str, int | None] = {f"{value}_bytes": None for value in fields.values()}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        if name in fields:
            parts = value.split()
            count = _number(parts[0]) if len(parts) == 2 and parts[1] == "kB" else None
            values[f"{fields[name]}_bytes"] = count * 1024 if count is not None else None
    return values


def parse_rollup(text: str) -> dict:
    """Convert Linux KiB to bytes without adding overlapping categories."""
    values = _kilobytes(text, _ROLLUP)
    clean, dirty = values["private_clean_bytes"], values["private_dirty_bytes"]
    values["uss_bytes"] = clean + dirty if clean is not None and dirty is not None else None
    return values


def _leader(status: str) -> int | None:
    for line in status.splitlines():
        if line.startswith("Tgid:"):
            return _number(line.partition(":")[2].strip())
    return None


def _cgroups(tgid: int) -> list[dict]:
    """Sample the target's unified hierarchy. Do not expose group names or sum ancestors."""
    membership = _read(_PROC / str(tgid) / "cgroup") or ""
    path = next((line[3:] for line in membership.splitlines() if line.startswith("0::/")), None)
    if path is None:
        return []
    relative = Path(path.lstrip("/"))
    if ".." in relative.parts or len(relative.parts) > 64:
        return []
    groups = []
    group = _CGROUP
    for level in range(len(relative.parts) + 1):
        if level:
            group = group / relative.parts[level - 1]
        stats = {}
        for line in (_read(group / "memory.stat") or "").splitlines():
            fields = line.split()
            if len(fields) == 2:
                stats[fields[0]] = _number(fields[1])
        entry: dict = {"level": level, "current_bytes": _number(_read(group / "memory.current"))}
        for name in ("anon", "file", "shmem", "file_dirty", "file_writeback", "inactive_file"):
            entry[f"{name}_bytes"] = stats.get(name)
        for name in ("high", "max"):
            limit = _read(group / f"memory.{name}")
            entry[f"memory.{name}"] = limit if limit == "max" else _number(limit)
        groups.append(entry)
    return groups


def _host(report: dict, threshold_percent: float | None) -> None:
    """Reproduce pressure headroom before any outstanding commitments or grants."""
    try:
        host = psutil.virtual_memory()
    except (psutil.Error, OSError, AttributeError, ValueError, OverflowError):
        return
    report.update(
        host_total_bytes=host.total,
        host_available_bytes=host.available,
        host_used_bytes=host.total - host.available,
        host_percent=getattr(host, "percent", None),
    )
    if threshold_percent is None:
        return
    fraction = threshold_percent / 100
    headroom = host.available - (host.total - int(host.total * fraction))
    report["host_headroom_bytes"] = max(0, headroom)
    if sys.platform == "linux" and not report["cgroups"]:
        return
    for group in report["cgroups"]:
        # The host hierarchy root doesn't expose memory limits. A delegated
        # namespace root may. Do not infer "unlimited" from a missing reading.
        if group["level"] == 0 and group["memory.high"] is None and group["memory.max"] is None:
            if len(report["cgroups"]) == 1:
                return
            continue
        for field in ("memory.high", "memory.max"):
            limit = group[field]
            if limit == "max":
                continue
            if limit is None or group["current_bytes"] is None:
                return
            headroom = min(headroom, int(limit * fraction) - group["current_bytes"])
    report["effective_memory_bytes"] = max(0, headroom)


def creation_time(pid: int | None) -> float | None:
    """Pin the identity when the owner first acquires the process handle."""
    if not pid:
        return None
    try:
        return psutil.Process(pid).create_time()
    except (psutil.Error, OSError, AttributeError, ValueError, OverflowError):
        return None


def sample_process(
    pid: int, *, expected_start: float | None = None, threshold_percent: float | None = None, pressure: bool = True
) -> dict:
    """Resolve TIDs first and verify the leader's creation identity across reads."""
    # A malformed optional threshold must not prevent collecting observations.
    try:
        if threshold_percent is not None:
            threshold_percent = float(threshold_percent)
            if not 0 <= threshold_percent <= 100:
                threshold_percent = None
    except (TypeError, ValueError, OverflowError):
        threshold_percent = None
    report = dict(
        parse_rollup(""),
        **_kilobytes("", _STATUS),
        tgid=None,
        started=None,
        status="unavailable",
        sampled_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        sampled_monotonic=time.monotonic(),
        rss_source=None,
        cgroups=[],
        host_percent=None,
        host_total_bytes=None,
        host_available_bytes=None,
        host_used_bytes=None,
        host_headroom_bytes=None,
        effective_memory_bytes=None,
        threshold_percent=threshold_percent,
    )
    if type(pid) is not int or pid <= 0:
        return report
    try:
        linux = sys.platform == "linux"
        status = _read(_PROC / str(pid) / "status") if linux else None
        tgid = _leader(status or "") if linux else pid
        if not tgid or tgid < 1:
            return report
        process = psutil.Process(tgid)
        started = process.create_time()
        if expected_start is not None and started != expected_start:
            return report
        if linux:
            leader = _PROC / str(tgid)
            # The first task lookup identifies the leader. Read the leader's
            # counters only after acquiring the creation-time guard.
            status = _read(leader / "status")
            if _leader(status or "") != tgid:
                return report
            data = parse_rollup(_read(leader / "smaps_rollup") or "")
            data.update(_kilobytes(status or "", _STATUS))
            if data["rss_bytes"] is None:
                if data["status_rss_bytes"] is not None:
                    data.update(rss_bytes=data["status_rss_bytes"], rss_source="status")
            else:
                data["rss_source"] = "smaps_rollup"
            if pressure:
                data["cgroups"] = _cgroups(tgid)
            if tgid != pid and _leader(_read(_PROC / str(pid) / "status") or "") != tgid:
                return report
        else:
            memory = process.memory_info()
            data = dict(rss_bytes=memory.rss, vms_bytes=memory.vms, rss_source="psutil")
            if sys.platform in ("darwin", "win32"):
                try:
                    full = process.memory_full_info()
                    data.update(uss_bytes=getattr(full, "uss", None), swap_bytes=getattr(full, "swap", None))
                except (psutil.Error, OSError, AttributeError, NotImplementedError):
                    pass
        # psutil caches create_time on a Process instance. Reopen the PID.
        if psutil.Process(tgid).create_time() != started:
            return report
        report.update(data, tgid=tgid, started=started)
        report["status"] = "available" if report.get("pss_bytes") is not None else "partial"
    except (psutil.Error, OSError, AttributeError, ValueError, OverflowError):
        pass
    finally:
        # The host remains observable when a process disappears or access is denied.
        if pressure:
            _host(report, threshold_percent)
    return report


def _fresh(report: dict, now: float) -> bool:
    sampled = report.get("sampled_monotonic")
    return isinstance(sampled, (int, float)) and 0 <= now - sampled <= _MAX_AGE


def aggregate(samples: Iterable[dict]) -> dict:
    """Use the latest fresh sample per owned leader, never threads or stale/reused PIDs.

    This aggregates physical process identities only. Callers retain execution
    ownership and separate cgroup and run metadata from these observations.
    """
    now = time.monotonic()
    leaders: dict[int, dict] = {}
    incomplete = 0
    for report in samples:
        tgid = report.get("tgid")
        if not tgid or report.get("started") is None or not _fresh(report, now):
            incomplete += 1
            continue
        previous = leaders.get(tgid)
        if previous and previous["started"] != report["started"]:
            incomplete += 1
        if not previous or previous["sampled_monotonic"] < report["sampled_monotonic"]:
            leaders[tgid] = report

    def total(field: str) -> int | None:
        if incomplete or not leaders or any(row.get(field) is None for row in leaders.values()):
            return None
        return sum(row[field] for row in leaders.values())

    return dict(
        process_count=len(leaders),
        incomplete_count=incomplete,
        pss_bytes=total("pss_bytes"),
        rss_sum_bytes=total("rss_bytes"),
    )


def owned_snapshot(owners: Iterable[tuple[str, int | None, int | None, float | None]]) -> dict:
    """Observe only coordinator-owned process handles. Host pressure is reported by the ledger."""
    rows = []
    for role, run_id, pid, started in owners:
        report = sample_process(pid if pid and started is not None else 0, expected_start=started, pressure=False)
        # Host and cgroup readings have a separate sampling scope and clock.
        row = {
            k: v
            for k, v in report.items()
            if not k.startswith("host_") and k not in {"cgroups", "threshold_percent", "effective_memory_bytes"}
        }
        rows.append(dict(row, role=role, run_id=run_id))
    return {"scope": "coordinator_and_run_evaluators", "processes": rows, "aggregate": aggregate(rows)}


def is_fresh(report: dict) -> bool:
    """Only compare monotonic times on this host and during this execution."""
    return _fresh(report, time.monotonic())


def memory_suffix(report: dict) -> str:
    """Compact local/Telegram observation. Stale samples never look current."""
    if not is_fresh(report):
        return " | Process memory: unavailable (stale)"

    def display(field: str) -> str:
        value = report.get(field + "_bytes")
        return f"{value / _GIB:.3f} GiB" if value is not None else "unavailable"

    return (
        f" | Process RSS: {display('rss')} | PSS: {display('pss')} | USS: {display('uss')}"
        f" | Anonymous: {display('anonymous')} | File PSS: {display('pss_file')}"
        f" | Host used: {display('host_used')} | Host available: {display('host_available')}"
        f" | TGID: {report.get('tgid') or 'unavailable'} | Sample: {report.get('sampled_at') or 'unavailable'}"
    )


def main(argv: list[str] | None = None) -> None:
    """Print one read-only Linux report for an operator-verified process.

    Parse argv or the command line when omitted. Check identity around
    sampling, then try free -h with a three-second timeout. Print text
    or JSON to stdout. SystemExit signals help (0) or invalid input,
    platform or ownership (2). The caller retains process ownership.
    """
    import json
    import os
    import subprocess

    if TYPE_CHECKING or __package__:
        from .memory_cli import build_cli_parser
    else:
        from memory_cli import build_cli_parser

    parser = build_cli_parser()
    args = parser.parse_args(argv)
    if sys.platform != "linux":
        parser.error("The operator probe requires Linux procfs")
    if min(args.id, args.tgid) <= 0 or not 0 <= args.threshold_percent <= 100:
        parser.error("Expected positive process IDs and a threshold between 0 and 100")

    def verify() -> None:
        """Exit with status 2 on a missing task or a leader, UID or creation time mismatch."""
        if _leader(_read(_PROC / str(args.id) / "status") or "") != args.tgid:
            parser.error("The task is missing, unreadable or belongs to a different leader")
        try:
            leader = psutil.Process(args.tgid)
            users = leader.uids()
            if users.real == users.effective == os.getuid() and leader.create_time() == args.started:
                return
        except (OSError, psutil.Error, AttributeError, ValueError, OverflowError):
            pass
        parser.error("Cannot verify ownership and creation time of this process")

    verify()
    report = sample_process(args.id, expected_start=args.started, threshold_percent=args.threshold_percent)
    verify()
    if report["tgid"] != args.tgid:
        parser.error("Target changed or became unavailable while sampling")
    try:
        report["free_h"] = subprocess.run(
            ["/usr/bin/free", "-h"], capture_output=True, check=True, text=True, timeout=3
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        report["free_h"] = None
    if args.json:
        print(json.dumps(report, allow_nan=False))
        return

    def gib(value) -> str:
        """Render bytes in GiB, preserving missing and unlimited readings as distinct labels."""
        if value == "max":
            return "unlimited"
        return "unavailable" if value is None else f"{value / _GIB:.3f} GiB"

    print(memory_suffix(report).removeprefix(" | "))
    for fields in (
        ("pss_anon", "pss_shmem", "swap"),
        ("private_clean", "private_dirty", "shared_clean", "shared_dirty"),
        ("rss_anon", "rss_file", "rss_shmem"),
        ("host_total", "host_headroom", "effective_memory"),
    ):
        print(" | ".join(f"{key}: {gib(report[key + '_bytes'])}" for key in fields))
    for group in report["cgroups"]:
        print(
            f"cgroup level {group['level']} | "
            + " | ".join(
                f"{key.removesuffix('_bytes')}: {gib(value)}" for key, value in group.items() if key != "level"
            )
        )
    if not report["cgroups"]:
        print("cgroup v2 unavailable")
    print(f"Pressure threshold {args.threshold_percent:g}% before commitments. Samples are sequential.")
    print(report["free_h"] or "free -h unavailable")


if __name__ == "__main__":
    main()
