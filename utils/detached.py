"""POSIX Make handoff. The session leader becomes the script, without a waiting wrapper."""

import os
import signal
import socket
import stat
import subprocess
import sys

STARTUP_TIMEOUT = 30
EARLY_EXIT_WINDOW = 2.0


def _worker(fd: int, arguments: list[str]) -> int:
    """Abort on caller loss before authorization. Successful exec closes the socket."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    with socket.socket(fileno=fd) as channel:
        channel.set_inheritable(False)
        channel.settimeout(STARTUP_TIMEOUT)
        if os.getsid(0) != os.getpid() or os.getpgrp() != os.getpid():
            raise RuntimeError("detached session was not established")

        from utils.service_setup import run_experiment

        def authorize() -> None:
            channel.sendall(b"R")
            if channel.recv(1) != b"G":
                raise RuntimeError("caller left before launch")

        return run_experiment(arguments, before_exec=authorize)


def _handoff(child: subprocess.Popen, channel: socket.socket) -> int | None:
    """Require launcher readiness before releasing it, then check exec and early exits."""
    channel.settimeout(STARTUP_TIMEOUT)
    try:
        if channel.recv(1) != b"R":
            raise RuntimeError("launcher exited before handoff")
    except BaseException:
        # No authorization sent. The child cannot have started the experiment.
        child.kill()
        child.wait(timeout=5)
        raise
    channel.sendall(b"G")
    if channel.recv(1):
        raise RuntimeError("unexpected launcher response")
    try:
        status = child.wait(timeout=EARLY_EXIT_WINDOW)
    except subprocess.TimeoutExpired:
        return None
    return status if status >= 0 else 128 - status


def _open_log(path: str, flags: int) -> int:
    """Reject terminal and pipe destinations without waiting for a FIFO reader."""
    fd = os.open(path, flags | os.O_NONBLOCK | os.O_NOCTTY, 0o666)
    try:
        mode = os.fstat(fd).st_mode
        if stat.S_ISFIFO(mode) or os.isatty(fd):
            raise ValueError("detached output requires a non-terminal log file")
        return fd
    except BaseException:
        os.close(fd)
        raise


def launch(log: str, arguments: list[str]) -> int | subprocess.Popen:
    """Open the append log in the caller and pass only stdio and one private socket."""
    parent, worker = socket.socketpair()
    with parent, worker, open(log, "ab", opener=_open_log) as output:
        child = subprocess.Popen(
            [sys.executable, "-m", "utils.detached", "worker", str(worker.fileno()), *arguments],
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            pass_fds=(worker.fileno(),),
        )
        worker.close()
        status = _handoff(child, parent)
        return child if status is None else status


if __name__ == "__main__":
    mode, value, *args = sys.argv[1:]
    if mode == "worker":
        sys.exit(_worker(int(value), args))
    try:
        result = launch(value, args)
        if isinstance(result, subprocess.Popen):
            # All caller descriptors are closed. Transfer reaping to init without
            # destroying a live Popen handle or waiting for the workload.
            os._exit(0)
        sys.exit(result)
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        sys.exit(f"Detached launch failed ({value}): {error}")
