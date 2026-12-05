"""Collect OOM evidence and schedule a detached process restart."""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass


import os  # Read process, environment, history, and cgroup paths.
import subprocess  # Launch the detached restart process.
from threading import Thread
from pathlib import Path  # Normalize repository and cgroup paths.
from typing import Optional

AUTO_RESTART_COMMAND_ENV = (  # Private env var carrying the exact transformed command.
    "DDOS_DETECTOR_AUTO_RESTART_COMMAND"
)
AUTO_RESTART_ATTEMPT_ENV = "DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"  # Private env var carrying restart attempt count.


def canonical_path_text(path: str) -> str:  # Normalize a path for command validation.
    """
    Normalize a path for command validation.

    :param path: Raw path text.
    :return: Resolved path text.
    """

    return str(Path(path).resolve())  # Return canonical filesystem text.


def command_targets_repository(
    command: str, repository_root: str, script_name: str, make_target: str
) -> bool:  # Validate that a command targets this repository.
    """
    Validate that a command targets the requested repository and entry point.

    :param command: Candidate shell command.
    :param repository_root: Current repository root.
    :param script_name: Expected script basename.
    :param make_target: Expected Makefile target.
    :return: True when the command targets the requested entry point.
    """

    root_text = canonical_path_text(repository_root)  # Resolve current repository root.
    normalized_command = command.replace("\\\\ ", " ")  # Normalize escaped spaces enough for path matching.
    targets_repo = (
        root_text in normalized_command
        or str(Path(root_text).name) in normalized_command
        and "DDoS-Detector" in normalized_command
    )  # Require visible repository identity.
    targets_entrypoint = (
        script_name in normalized_command or make_target in normalized_command
    )  # Require the requested execution identity.
    return bool(targets_repo and targets_entrypoint)  # Return strict validation result.


def read_proc_cmdline(pid: int) -> str:  # Read one Linux process command line.
    """
    Read one Linux process command line.

    :param pid: Process ID.
    :return: Space-joined command line, or empty text.
    """

    try:  # Keep process disappearance harmless.
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()  # Read null-delimited cmdline.
        return raw.replace(b"\0", b" ").decode("utf-8", errors="replace").strip()  # Return readable cmdline.
    except Exception:  # Treat inaccessible process metadata as absent.
        return ""  # Return empty command.


def read_proc_parent_pid(pid: int) -> Optional[int]:  # Read one Linux parent process ID.
    """
    Read one Linux parent process ID.

    :param pid: Process ID.
    :return: Parent PID, or None.
    """

    try:  # Keep process disappearance harmless.
        for line in (
            Path(f"/proc/{pid}/status").read_text(encoding="utf-8", errors="replace").splitlines()
        ):  # Scan small status file.
            if line.startswith("PPid:"):  # Locate parent PID field.
                return int(line.split(":", 1)[1].strip())  # Return parent PID.
    except Exception:  # Treat inaccessible process metadata as absent.
        return None  # Return missing parent.
    return None  # Return missing parent.


def recover_command_from_environment(
    repository_root: str, script_name: str, make_target: str
) -> Optional[dict]:  # Recover command from private env var.
    """
    Recover command from the private restart environment variable.

    :param repository_root: Current repository root.
    :return: Recovery mapping, or None.
    """

    command = os.environ.get(AUTO_RESTART_COMMAND_ENV, "").strip()  # Read private restart command.
    if command and command_targets_repository(
        command, repository_root, script_name, make_target
    ):  # Accept only validated commands.
        return {"source": "environment", "command": command}  # Return recovered command.
    return None  # Report no valid env command.


def recover_command_from_proc(
    repository_root: str, script_name: str, make_target: str
) -> Optional[dict]:  # Recover command from Linux ancestors.
    """
    Recover command from Linux ancestor process metadata.

    :param repository_root: Current repository root.
    :return: Recovery mapping, or None.
    """

    if not Path("/proc").is_dir():  # Limit proc recovery to Linux procfs.
        return None  # Report no proc recovery.
    pid = os.getpid()  # Start at current process.
    seen = set()  # Avoid parent loops from corrupt proc metadata.
    for _ in range(24):  # Bound ancestor traversal.
        if pid in seen or pid <= 1:  # Stop at root or cycles.
            break  # Leave traversal.
        seen.add(pid)  # Record visited PID.
        command = read_proc_cmdline(pid)  # Read this process command line.
        if command_targets_repository(
            command, repository_root, script_name, make_target
        ):  # Accept newest matching ancestor.
            return {"source": "proc", "command": command}  # Return proc command.
        parent_pid = read_proc_parent_pid(pid)  # Read parent PID.
        if parent_pid is None:  # Stop when parent is unavailable.
            break  # Leave traversal.
        pid = parent_pid  # Move to parent process.
    return None  # Report no proc command.


def history_paths() -> list[Path]:  # Resolve shell history paths.
    """
    Resolve shell history paths.

    :return: Candidate history paths.
    """

    paths = []  # Accumulate candidate history files.
    histfile = os.environ.get("HISTFILE")  # Read explicit history path.
    if histfile:  # Prefer configured history file.
        paths.append(Path(histfile).expanduser())  # Add configured history file.
    paths.append(Path("~/.bash_history").expanduser())  # Add default Bash history.
    return list(dict.fromkeys(paths))  # Return unique paths in priority order.


def recover_command_from_history(
    repository_root: str, script_name: str, make_target: str
) -> Optional[dict]:  # Recover command from shell history files.
    """
    Recover command from shell history files.

    :param repository_root: Current repository root.
    :return: Recovery mapping, or None.
    """

    for path in history_paths():  # Scan configured history files.
        try:  # Keep missing history harmless.
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()  # Read history lines.
        except Exception:  # Ignore inaccessible history files.
            continue  # Try next history path.
        for line in reversed(lines):  # Use newest valid matching entry.
            command = line.strip()  # Normalize history line.
            if command_targets_repository(
                command, repository_root, script_name, make_target
            ):  # Accept only matching repository entry points.
                return {"source": f"history:{path}", "command": command}  # Return recovered history command.
    return None  # Report no history command.


def recover_launch_command(
    repository_root: str, script_name: str, make_target: str
) -> dict:  # Recover exact launch command by priority.
    """
    Recover exact launch command by configured priority.

    :param repository_root: Current repository root.
    :return: Recovery result mapping.
    """

    for recover in (
        recover_command_from_environment,
        recover_command_from_proc,
        recover_command_from_history,
    ):  # Try sources in required order.
        result = recover(repository_root, script_name, make_target)  # Attempt one recovery source.
        if result is not None:  # Use first safe match.
            return {**result, "ok": True, "reason": None}  # Return successful recovery.
    return {
        "ok": False,
        "source": None,
        "command": None,
        "reason": "exact launch command unavailable",
    }  # Return failure reason.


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
            relative_path = line.strip().split(":")[-1].lstrip("/")  # Extract cgroup-relative path.
            paths.append(
                Path("/sys/fs/cgroup") / relative_path if relative_path else Path("/sys/fs/cgroup")
            )  # Store resolved path.
    except Exception:  # Keep missing proc data harmless.
        pass  # Continue with root fallback.
    if Path("/sys/fs/cgroup").is_dir():  # Include root cgroup when visible.
        paths.append(Path("/sys/fs/cgroup"))  # Add root cgroup.
    return list(dict.fromkeys(paths))  # Return unique cgroup paths.


def read_oom_kill_count(path: Path) -> Optional[int]:  # Read one cgroup oom_kill counter.
    """
    Read one cgroup oom_kill counter.

    :param path: Cgroup directory.
    :return: oom_kill counter, or None.
    """

    events_path = path / "memory.events"  # Resolve cgroup v2 memory events file.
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


def schedule_detached_restart(
    updated_command: str, repository_root: str, attempt: int
) -> dict:  # Schedule detached restart after current process exits.
    """
    Schedule detached restart after current process exits.

    :param updated_command: Updated shell command.
    :param repository_root: Repository root for restart cwd.
    :param attempt: Restart attempt number.
    :return: Scheduling result.
    """

    env = os.environ.copy()  # Copy current environment for restart.
    env[AUTO_RESTART_COMMAND_ENV] = updated_command  # Store exact command for future recovery.
    env[AUTO_RESTART_ATTEMPT_ENV] = str(attempt)  # Store attempt count.
    parent_pid = os.getpid()  # Capture current coordinator PID.
    launcher = (  # Wait for failed coordinator before relaunch.
        f"while kill -0 {parent_pid} 2>/dev/null; do sleep 1; done; exec /bin/bash -lc"
        " \"$DDOS_DETECTOR_AUTO_RESTART_COMMAND\""
    )
    process = subprocess.Popen(
        ["/bin/bash", "-lc", launcher],
        cwd=repository_root,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )  # Launch detached waiter without shell=True.
    try:
        # Retain/reap the child without keeping a failed coordinator alive.
        Thread(target=process.wait, daemon=True, name="oom-restart-waiter").start()
    except BaseException:
        process.terminate()
        process.wait()
        raise
    return {"scheduled": True, "pid": process.pid, "attempt": attempt}  # Return detached launcher metadata.
