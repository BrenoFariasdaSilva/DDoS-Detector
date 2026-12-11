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


def schedule_detached_restart(argv: list[str], cwd: str, attempt: int, delay_seconds: float = 0) -> dict:
    """Start a lightweight waiter that replays an exact argument vector."""
    if not argv or not Path(cwd).is_dir() or attempt < 1 or not math.isfinite(delay_seconds) or delay_seconds < 0:
        raise ValueError("invalid restart context")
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
