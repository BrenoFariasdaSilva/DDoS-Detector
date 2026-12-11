"""Collect OOM evidence and schedule a detached process restart."""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass


import json
import math
import os
import re
import signal
import sys
import time
import subprocess  # Launch the detached restart process.
from threading import Thread
from pathlib import Path  # Normalize repository and cgroup paths.
from typing import Optional

RESTART_PAYLOAD_ENV = "DDOS_DETECTOR_OOM_RESTART_PAYLOAD"
AUTO_RESTART_ATTEMPT_ENV = "DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"  # Private env var carrying restart attempt count.


def next_restart_attempt(previous: str | None, maximum: int) -> int | None:
    """Return the next attempt or None when the validated limit is exhausted."""
    if type(maximum) is not int or maximum < 0:
        raise ValueError("maximum OOM restart attempts must be a nonnegative integer")
    if previous is None:
        completed = 0
    elif previous.isdecimal():
        completed = int(previous)
    else:
        raise ValueError("invalid persisted OOM restart attempt")
    return completed + 1 if completed < maximum else None


def capture_execution_context(script_path: str) -> dict:
    """Capture the current Python invocation without reconstructing shell text."""
    if Path(sys.argv[0]).resolve() != Path(script_path).resolve():
        return {"ok": False, "reason": "current process does not run the expected script"}
    return {
        "ok": True,
        "source": "process",
        "argv": [sys.executable, *sys.orig_argv[1:]],
        "cwd": os.getcwd(),
    }


def read_cgroup_paths() -> list[Path]:  # Resolve current cgroup v2 paths.
    """
    Resolve current cgroup v2 paths.

    :return: Candidate cgroup directories.
    """

    paths = []  # Accumulate cgroup directories.
    try:  # Read current process cgroup membership.
        for line in (
            Path("/proc/self/cgroup").read_text(encoding="utf-8", errors="replace").splitlines()
        ):  # Parse membership rows.
            fields = line.strip().split(":", 2)
            if len(fields) != 3 or fields[:2] != ["0", ""]:
                continue  # Only unified cgroup v2 membership has memory.events.local.
            relative_path = fields[2].lstrip("/")  # Extract cgroup-relative path.
            paths.append(
                Path("/sys/fs/cgroup") / relative_path if relative_path else Path("/sys/fs/cgroup")
            )  # Store resolved path.
    except Exception:  # Keep missing proc data harmless.
        pass  # Without membership, no cgroup counter can identify this process.
    return list(dict.fromkeys(paths))  # Return unique cgroup paths.


def read_oom_kill_count(path: Path) -> Optional[int]:  # Read one cgroup oom_kill counter.
    """
    Read one cgroup oom_kill counter.

    :param path: Cgroup directory.
    :return: oom_kill counter, or None.
    """

    events_path = path / "memory.events.local"  # Hierarchical events can count unrelated descendant cgroups.
    try:  # Keep absent cgroups harmless.
        for line in events_path.read_text(encoding="utf-8", errors="replace").splitlines():  # Parse memory event rows.
            name, value = line.split(maxsplit=1)  # Split event name and counter.
            if name == "oom_kill":  # Locate OOM kill counter.
                return int(value)  # Return numeric counter.
    except Exception:  # Treat unreadable counters as absent.
        return None  # Return missing counter.
    return None  # Return missing counter.


def capture_oom_baseline() -> dict:  # Capture current cgroup oom_kill counters.
    """
    Capture current cgroup oom_kill counters.

    :return: Mapping of cgroup path to oom_kill count.
    """

    return {
        str(path): value for path in read_cgroup_paths() for value in [read_oom_kill_count(path)] if value is not None
    }  # Return visible counters.


def oom_kill_delta(baseline: Optional[dict], current: Optional[dict] = None) -> dict:  # Compare cgroup OOM counters.
    """
    Compare cgroup OOM counters.

    :param baseline: Baseline counter mapping.
    :param current: Current counter mapping.
    :return: Delta summary.
    """

    baseline_counts = baseline if isinstance(baseline, dict) else {}  # Normalize baseline.
    current_counts = (
        current if isinstance(current, dict) else capture_oom_baseline()
    )  # Read current counters only when not supplied.
    increases = {
        path: int(value) - int(baseline_counts.get(path, value))
        for path, value in current_counts.items()
        if int(value) > int(baseline_counts.get(path, value))
    }  # Keep positive deltas only.
    return {
        "confirmed": bool(increases),
        "baseline": baseline_counts,
        "current": current_counts,
        "increases": increases,
    }  # Return confirmation summary.


def confirm_primary_oom(baseline: Optional[dict], pid: int, started_monotonic: float) -> dict:
    """Require fresh cgroup counters and a kernel record naming the killed child.

    This evidence provider supports native Linux hosts where the supervisor and
    system journal share the host PID namespace. Detectable nested namespaces
    fail closed; a container with remounted procfs cannot establish that host
    contract and is unsupported. Journal receive timestamps alone are not proof
    of freshness: queued messages can describe an earlier use of the same PID.
    The caller must retain the unreaped direct child until this check finishes
    so its PID cannot be reused during evidence collection.
    """
    result: dict[str, object] = {'confirmed': False, 'reason': 'attributable Linux OOM evidence unavailable'}
    if sys.platform != 'linux':
        return result
    if (
        type(pid) is not int
        or pid < 1
        or isinstance(started_monotonic, bool)
        or not isinstance(started_monotonic, (int, float))
        or not math.isfinite(started_monotonic)
        or started_monotonic < 0
    ):
        return result
    delta = oom_kill_delta(baseline)
    result['cgroup'] = delta
    if not delta.get('confirmed'):
        result['reason'] = 'no fresh cgroup oom_kill delta'
        return result
    try:
        status = Path('/proc/self/status').read_text(encoding='ascii')
        namespaces = next(line.split()[1:] for line in status.splitlines() if line.startswith('NSpid:'))
        if len(namespaces) != 1 or namespaces[0] != str(os.getpid()):
            result['reason'] = 'kernel victim evidence requires the native host PID namespace'
            return result
        boot = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip().replace('-', '')
        if not re.fullmatch(r'[0-9a-f]{32}', boot):
            return result
        # The source clock includes suspend. Mapping with the current offset
        # after a suspend can reject a valid old event, but cannot admit one.
        now_monotonic = time.monotonic()
        now_boot = time.clock_gettime(time.CLOCK_BOOTTIME)
        if started_monotonic > now_monotonic:
            return result
        earliest = started_monotonic + max(0.0, now_boot - now_monotonic)
        # Filter before the record cap; an ordinary boot already has hundreds
        # of unrelated kernel entries. Keep the exact PID boundary in the query.
        victim_filter = rf'^(?:Out of memory|Memory cgroup out of memory): Killed process {pid} \('
        completed = subprocess.run(
            [
                '/usr/bin/journalctl',
                '--dmesg',
                f'--boot={boot}',
                '--output=json',
                '--no-pager',
                '--quiet',
                f'--grep={victim_filter}',
                '--case-sensitive=yes',
                '--lines=256',
                '--output-fields=_BOOT_ID,_TRANSPORT,_SOURCE_BOOTTIME_TIMESTAMP,_SOURCE_MONOTONIC_TIMESTAMP,MESSAGE',
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=2,
            check=False,
        )
        if completed.returncode != 0 or len(completed.stdout) > 1024 * 1024:
            return result
        rows = completed.stdout.decode('utf-8', errors='strict').splitlines()
        if len(rows) >= 256:
            result['reason'] = 'kernel evidence query reached its bounded record limit'
            return result
        victim = re.compile(r'^(?:Out of memory|Memory cgroup out of memory): Killed process ([1-9][0-9]*) \(')
        records = [json.loads(line) for line in rows]
        if not all(isinstance(record, dict) for record in records):
            return result
        for record in records:
            if record.get('_BOOT_ID') != boot or record.get('_TRANSPORT') != 'kernel':
                continue
            source = record.get('_SOURCE_BOOTTIME_TIMESTAMP', record.get('_SOURCE_MONOTONIC_TIMESTAMP'))
            if not isinstance(source, str) or not source.isdecimal():
                continue
            source_time = int(source) / 1_000_000
            if not earliest <= source_time <= now_boot:
                continue
            message = record.get('MESSAGE')
            match = victim.match(message) if isinstance(message, str) else None
            if match and int(match.group(1)) == pid:
                result.update(confirmed=True, reason='fresh kernel OOM victim record', victim_pid=pid)
                return result
    except (OSError, ValueError, StopIteration, AttributeError, subprocess.SubprocessError):
        return result
    result['reason'] = 'no fresh trusted kernel OOM record naming the child'
    return result


def capture_unreaped_oom(pid: int, baseline: Optional[dict], started_monotonic: float) -> dict | None:
    """Observe a direct child's OOM evidence before any API can reap its PID.

    Return None while the child is running. Every terminal or unsupported result
    is a diagnostic mapping; only an unreaped SIGKILL victim may be confirmed.
    The caller must invoke this before multiprocessing exitcode/is_alive/join or
    subprocess poll/wait, and record its launch bound after start/Popen returns.
    """
    unsupported = {'confirmed': False, 'reason': 'unreaped Linux child evidence unavailable'}
    if sys.platform != 'linux' or type(pid) is not int or pid < 1:
        return unsupported
    try:
        observed = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    except (OSError, AttributeError, NotImplementedError, OverflowError):
        return unsupported
    if observed is None:
        return None
    if observed.si_pid != pid or observed.si_code != os.CLD_KILLED or observed.si_status != signal.SIGKILL:
        return {'confirmed': False, 'reason': 'child did not terminate through SIGKILL'}
    return confirm_primary_oom(baseline, pid, started_monotonic)


def schedule_detached_restart(argv: list[str], cwd: str, attempt: int, delay_seconds: float = 0) -> dict:
    """Start a lightweight waiter that replays an exact argument vector."""
    if not argv or not Path(cwd).is_dir() or attempt < 1 or not math.isfinite(delay_seconds) or delay_seconds < 0:
        raise ValueError("invalid restart context")
    from utils.oom_supervisor import schedule_supervised_restart

    supervised = schedule_supervised_restart(argv, cwd, attempt, delay_seconds)
    if supervised is not None:
        return supervised
    from utils.boot_recovery import schedule_owned_restart

    owned = schedule_owned_restart(argv, cwd, attempt, delay_seconds)
    if owned is not None:
        return owned
    env = os.environ.copy()
    from utils.oom_notifications import CONTEXT_ENV, START_REASON_ENV

    env['PYTHONPATH'] = str(Path(__file__).resolve().parents[1]) + os.pathsep + env.get('PYTHONPATH', '')
    env[AUTO_RESTART_ATTEMPT_ENV] = str(attempt)
    env[START_REASON_ENV] = 'oom'
    try:
        context = json.loads(env.get(CONTEXT_ENV, '{}'))
        if isinstance(context, dict):
            context.update(attempt=attempt, oom_attempt=attempt, previous_pid=os.getpid())
            env[CONTEXT_ENV] = json.dumps(context, sort_keys=True)
    except (TypeError, ValueError):
        print('[OOM RECOVERY] Notification context unavailable', file=sys.stderr, flush=True)
    env[RESTART_PAYLOAD_ENV] = json.dumps({"argv": argv, "parent_pid": os.getpid(), "delay_seconds": delay_seconds})
    process = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve())],
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        Thread(target=process.wait, daemon=True, name="oom-restart-waiter").start()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    return {"scheduled": True, "pid": process.pid, "attempt": attempt}


def _run_waiter() -> None:
    """Wait until the coordinator exits, then replace this process directly."""
    payload = json.loads(os.environ.pop(RESTART_PAYLOAD_ENV))
    argv = payload["argv"]
    parent_pid = payload["parent_pid"]
    if not isinstance(argv, list) or not argv or not all(isinstance(value, str) for value in argv):
        raise ValueError("invalid restart argument vector")
    if not isinstance(parent_pid, int) or parent_pid < 1:
        raise ValueError("invalid coordinator PID")
    while os.getppid() == parent_pid:
        time.sleep(0.2)
    time.sleep(payload["delay_seconds"])
    try:
        os.execvpe(argv[0], argv, os.environ)
    except OSError:
        try:
            from utils.oom_notifications import emit_recovery_event

            emit_recovery_event('restart_failed', reason='detached restart executable could not be launched')
        except Exception:
            print('[OOM RECOVERY] Telegram notification failed', file=sys.stderr, flush=True)
        raise


if __name__ == "__main__":
    _run_waiter()
