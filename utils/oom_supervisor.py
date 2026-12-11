"""Lightweight parent process for restarting a computation after OOM."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Callable
from typing import Any

import yaml

from utils.oom_policy import RestartPolicy, add_oom_recovery_arguments, resolve_restart_policy
from utils.oom_restart import (
    AUTO_RESTART_ATTEMPT_ENV,
    capture_execution_context,
    capture_oom_baseline,
    next_restart_attempt,
    oom_kill_delta,
)

SUPERVISED_ENV = 'DDOS_DETECTOR_OOM_SUPERVISED'
EXECUTION_ID_ENV = 'DDOS_DETECTOR_OOM_EXECUTION_ID'
MEMORY_ERROR_EXIT = 86
OOM_MARKER_ENV = 'DDOS_DETECTOR_OOM_MARKER'


class _Cancelled(Exception):
    """Signal an operator cancellation to the supervisor loop."""


def is_memory_exhaustion(exc: BaseException) -> bool:
    """Recognize typed Python and PyTorch allocation failures only."""
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get('torch')
    torch_oom = getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None)
    return isinstance(torch_oom, type) and isinstance(exc, torch_oom)


def run_with_oom_status(work: Callable[[], object]) -> object:
    """Return a distinct status for an allocation failure in a supervised child."""
    try:
        return work()
    except Exception as exc:
        exit_if_memory_exhaustion(exc)
        raise


def exit_if_memory_exhaustion(exc: BaseException) -> None:
    """Mark a typed allocation failure after a script's own error reporting."""
    marker = os.environ.get(OOM_MARKER_ENV)
    if not is_memory_exhaustion(exc) or not marker or os.environ.get(SUPERVISED_ENV) != '1':
        return
    Path(marker).write_bytes(b'oom')
    print('[OOM RECOVERY] Memory allocation failed', file=sys.stderr, flush=True)
    raise SystemExit(MEMORY_ERROR_EXIT) from exc


def _print_descriptor_help(script_path: str) -> None:
    """Render native literal declarations without importing the workload.

    The descriptor ignores unknown help flags. Reading its declarations keeps
    help inert without changing source bytes used by native artifact identities.
    Dynamic declarations fail closed rather than falling through to training.
    """
    tree = ast.parse(Path(script_path).read_bytes())
    declaration = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'parse_cli_args'), None
    )
    if declaration is None:
        raise ValueError('descriptor CLI declarations are unavailable; no workload was started')
    parser = argparse.ArgumentParser(prog=Path(script_path).name, description='Dataset descriptor options')
    builtins = {'int': int, 'float': float, 'str': str}
    count = 0
    for node in ast.walk(declaration):
        if (
            not isinstance(node, ast.Call)
            or not isinstance(node.func, ast.Attribute)
            or node.func.attr != 'add_argument'
        ):
            continue
        try:
            options = [ast.literal_eval(value) for value in node.args]
            if not options or not all(isinstance(value, str) and value.startswith('-') for value in options):
                raise ValueError('non-literal option')
            keywords: dict[str, Any] = {}
            for keyword in node.keywords:
                if keyword.arg is None:
                    raise ValueError('dynamic keyword expansion')
                if keyword.arg == 'type' and isinstance(keyword.value, ast.Name):
                    keywords[keyword.arg] = builtins[keyword.value.id]
                else:
                    keywords[keyword.arg] = ast.literal_eval(keyword.value)
            parser.add_argument(*options, **keywords)
            count += 1
        except (ValueError, TypeError, KeyError) as error:
            raise ValueError('descriptor help requires literal CLI declarations; no workload was started') from error
    if not count:
        raise ValueError('descriptor CLI inventory is empty; no workload was started')
    add_oom_recovery_arguments(parser)
    parser.print_help()


def maybe_supervise(
    script_path: str,
    script_name: str,
    recovery_allowed: Callable[[dict, list[str]], bool] | None = None,
    default_config_paths: tuple[str, ...] = ('config.yaml',),
) -> None:
    """Start a supervisor before computational imports for a direct script run."""
    if script_name == 'dataset_descriptor' and any(arg in {'-h', '--help'} for arg in sys.argv[1:]):
        _print_descriptor_help(script_path)
        raise SystemExit(0)
    if script_name == 'dataset_descriptor':
        unsupported = next(
            (arg for arg in sys.argv[1:] if arg.split('=', 1)[0] in {'--version', '-V', '--dry-run', '--dry_run'}), None
        )
        if unsupported is not None:
            print(
                f'{script_name}: {unsupported.split("=", 1)[0]} is not supported; no workload was started. Use --help.',
                file=sys.stderr,
            )
            raise SystemExit(2)
    from utils.boot_recovery import child_handshake, maybe_boot_launch
    from utils.oom_notifications import notify_entry_started, prepare_launch_notifications

    child_handshake()
    if any(arg in {'-h', '--help'} for arg in sys.argv[1:]):
        return
    if os.environ.get(SUPERVISED_ENV) == '1':
        notify_entry_started()
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config')
    add_oom_recovery_arguments(parser)
    cli, _ = parser.parse_known_args(sys.argv[1:])

    def selected_config_path() -> Path:
        return (
            Path(cli.config)
            if cli.config
            else next(
                (Path(path) for path in default_config_paths if Path(path).is_file()), Path(default_config_paths[0])
            )
        )

    def config_snapshot() -> tuple[str, str | None] | None:
        try:
            path = selected_config_path()
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            return str(path), digest
        except OSError:
            return None

    config_path = selected_config_path()
    original_snapshot = config_snapshot()
    try:
        script_digest = hashlib.sha256(Path(script_path).read_bytes()).hexdigest()
    except OSError as error:
        raise ValueError(f'Cannot inspect supervised script: {script_path}') from error

    def launch_allowed() -> bool:
        try:
            return (
                config_snapshot() == original_snapshot
                and hashlib.sha256(Path(script_path).read_bytes()).hexdigest() == script_digest
            )
        except OSError:
            return False

    if config_path.is_file() and config_path.suffix.lower() not in {'.yaml', '.yml'}:
        policy = resolve_restart_policy({}, script_name, cli)
        prepare_launch_notifications({}, script_name, cli=cli)
        maybe_boot_launch(script_path, script_name, config_path, {}, cli, policy)
        notify_entry_started()
        print('[OOM RECOVERY] Unsupported config format; running without supervision', file=sys.stderr)
        return
    config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError('OOM configuration must be a mapping')
    policy = resolve_restart_policy(config, script_name, cli)
    prepare_launch_notifications(config, script_name, cli=cli)
    maybe_boot_launch(script_path, script_name, config_path, config, cli, policy)
    if not policy.enabled or (recovery_allowed is not None and not recovery_allowed(config, sys.argv[1:])):
        notify_entry_started()
        return
    if os.name == 'nt':
        print('[OOM RECOVERY] Primary-process supervision requires POSIX; running directly', file=sys.stderr)
        notify_entry_started()
        return
    context = capture_execution_context(script_path)
    if not context.get('ok'):
        raise ValueError(str(context.get('reason')))
    from utils.oom_notifications import build_oom_notification_callback

    raise SystemExit(
        supervise(
            context['argv'],
            context['cwd'],
            policy,
            launch_allowed=launch_allowed,
            script_name=script_name,
            notification_callback=build_oom_notification_callback(config, script_name),
        )
    )


def _terminate_child_group(child: subprocess.Popen) -> None:
    """Release a failed child and any surviving workers before retrying."""
    if os.name != 'nt':
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            return
        try:
            child.wait(timeout=2)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            try:
                os.killpg(child.pid, 0)
            except ProcessLookupError:
                return
            except PermissionError:
                return  # The direct child is reaped; this host denies group probes.
            time.sleep(0.05)
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        return
    if child.poll() is not None:
        return
    child.terminate()
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def _memory_diagnostics(paths: object) -> dict[str, object]:
    """Capture bounded Linux memory counters without retaining process secrets."""
    result: dict[str, object] = {}
    try:
        values = {}
        for line in Path('/proc/meminfo').read_text(encoding='ascii').splitlines():
            name, _, value = line.partition(':')
            if name in {'MemAvailable', 'SwapFree', 'SwapTotal'}:
                values[name] = value.strip()
        if values:
            result['host'] = values
    except OSError:
        pass
    if isinstance(paths, dict):
        cgroups = {}
        for directory in paths:
            values = {}
            for name in ('memory.current', 'memory.max', 'memory.swap.current', 'memory.swap.max'):
                try:
                    values[name] = (Path(directory) / name).read_text(encoding='ascii').strip()
                except OSError:
                    continue
            if values:
                cgroups[directory] = values
        if cgroups:
            result['cgroup'] = cgroups
    return result


def supervise(
    argv: list[str],
    cwd: str,
    policy: RestartPolicy,
    launch_allowed: Callable[[], bool] | None = None,
    script_name: str | None = None,
    notification_callback: Callable[[dict[str, object]], object] | None = None,
) -> int:
    """Run one lightweight supervisor with bounded retries and exact argv replay."""
    if not argv or not os.path.isdir(cwd):
        raise ValueError('invalid supervised execution context')
    if not policy.enabled or os.environ.get(SUPERVISED_ENV) == '1':
        raise ValueError('OOM supervision is disabled or already active')
    if os.name == 'nt':
        raise RuntimeError('primary-process supervision requires POSIX process-group cleanup')
    from utils.boot_recovery import REPLAY_ENV, RUN_ENV, child_descriptors, persist_oom_attempt

    from utils.oom_notifications import (
        CONTEXT_ENV,
        PROGRESS_ENV,
        START_REASON_ENV,
        prepare_attempt,
        read_native_progress,
    )

    execution_id = os.environ.get(EXECUTION_ID_ENV) or os.environ.get(RUN_ENV) or uuid.uuid4().hex
    attempts = int(os.environ.get(AUTO_RESTART_ATTEMPT_ENV, '0')) if RUN_ENV in os.environ else 0
    child: subprocess.Popen | None = None
    cancel_status = 0
    critical = False
    marker_directory = tempfile.TemporaryDirectory(prefix='ddos-oom-')
    marker = Path(marker_directory.name) / 'confirmed'
    previous_sigterm = signal.getsignal(signal.SIGTERM)
    previous_sigint = signal.getsignal(signal.SIGINT)
    script = script_name or Path(argv[1] if len(argv) > 1 else argv[0]).stem
    first_launch = True
    previous_pid: int | None = None
    original_notice_context = os.environ.get(CONTEXT_ENV)
    original_start_reason = os.environ.get(START_REASON_ENV)

    def report(event: str, **fields: object) -> None:
        payload = {
            'event': event,
            'script': script,
            'execution_id': execution_id,
            'attempt': attempts,
            'max_attempts': policy.max_restart_attempts,
            **({'previous_pid': previous_pid} if previous_pid is not None else {}),
            **fields,
        }
        print('[OOM RECOVERY] ' + json.dumps(payload, sort_keys=True, default=str), file=sys.stderr, flush=True)
        owner_completes = event in {'completed', 'recovered'} and RUN_ENV in os.environ
        if notification_callback is not None and event not in {'started', 'restart_started'} and not owner_completes:
            try:
                notification_callback(payload)
            except _Cancelled:
                raise
            except Exception:
                print('[OOM RECOVERY] Telegram notification failed', file=sys.stderr, flush=True)

    def cancel(signum: int, _frame: object) -> None:
        nonlocal cancel_status
        cancel_status = 128 + signum
        if not critical:
            raise _Cancelled

    def release_child() -> None:
        nonlocal child, critical
        critical = True
        try:
            finished, child = child, None
            if finished is not None:
                _terminate_child_group(finished)
        finally:
            critical = False

    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    try:
        while True:
            if cancel_status:
                raise _Cancelled
            if launch_allowed is not None and not launch_allowed():
                report('launch_refused', reason='configuration_or_script_changed')
                return 78
            marker.unlink(missing_ok=True)
            progress_path = Path(marker_directory.name) / f'native-progress-{attempts}.json'
            try:
                progress_path.unlink(missing_ok=True)
            except OSError:
                print('[OOM RECOVERY] Notification progress unavailable', file=sys.stderr, flush=True)
            baseline = capture_oom_baseline()
            reason = (
                os.environ.get(START_REASON_ENV, 'boot' if os.environ.get(REPLAY_ENV) == '1' else 'normal')
                if first_launch
                else 'oom'
            )
            if not (first_launch and reason == 'boot'):
                prepare_attempt(reason, attempts, policy.max_restart_attempts, previous_pid=previous_pid)
            env = os.environ.copy()
            env[SUPERVISED_ENV] = '1'
            env[EXECUTION_ID_ENV] = execution_id
            env[AUTO_RESTART_ATTEMPT_ENV] = str(max(attempts, int(os.environ.get(REPLAY_ENV) == '1')))
            env[OOM_MARKER_ENV] = str(marker)
            env[PROGRESS_ENV] = str(progress_path)
            child = None  # Defer cancellation until a just-launched process has a handle.
            critical = True
            try:
                child = subprocess.Popen(
                    argv, cwd=cwd, env=env, start_new_session=os.name != 'nt', pass_fds=child_descriptors()
                )
            except OSError as error:
                report('restart_failed' if attempts else 'launch_failed', reason=str(error))
                raise
            finally:
                critical = False
            report('started' if attempts == 0 else 'restart_started', child_pid=child.pid, entry_ack=False)
            first_launch = False
            if cancel_status:
                raise _Cancelled
            status = child.wait()
            if status == 0:
                completed_pid = child.pid
                release_child()
                if cancel_status:
                    report('cancelled', exit_status=cancel_status)
                    return cancel_status
                report(
                    'completed' if attempts == 0 else 'recovered',
                    child_pid=completed_pid,
                    **read_native_progress(progress_path),
                )
                if cancel_status:
                    report('cancelled', exit_status=cancel_status)
                return cancel_status or 0
            memory_oom = status == MEMORY_ERROR_EXIT and marker.exists() and marker.read_bytes() == b'oom'
            cgroup_evidence = oom_kill_delta(baseline) if status == -signal.SIGKILL else {}
            confirmed = memory_oom or bool(cgroup_evidence.get('confirmed'))
            evidence = 'typed_allocation_failure' if memory_oom else 'cgroup_oom_kill' if confirmed else 'none'
            failed_pid = child.pid
            previous_pid = failed_pid
            release_child()  # Release workers before network-backed notification delivery.
            if cancel_status:
                report('cancelled', exit_status=cancel_status)
                return cancel_status
            report(
                'confirmed_oom' if confirmed else 'unrecoverable_failure',
                child_pid=failed_pid,
                exit_status=status,
                termination_signal=-status if status < 0 else None,
                evidence=evidence,
                cgroup_oom=cgroup_evidence,
                memory=_memory_diagnostics(baseline),
            )
            if cancel_status:
                raise _Cancelled
            if not confirmed:
                return cancel_status or (status if status > 0 else 128 - status)
            if cancel_status:
                raise _Cancelled
            attempt = next_restart_attempt(str(attempts), policy.max_restart_attempts)
            if attempt is None:
                report('retry_exhausted', exit_status=status)
                return status if status > 0 else 128 - status
            delay = policy.delay_for(attempt)
            report('restart_scheduled', next_attempt=attempt, delay_seconds=delay)
            if cancel_status:
                raise _Cancelled
            time.sleep(delay)
            attempts = attempt
            persist_oom_attempt(attempts)
    except (KeyboardInterrupt, _Cancelled) as exc:
        release_child()
        report('cancelled', exit_status=cancel_status or 130)
        return cancel_status or (130 if isinstance(exc, KeyboardInterrupt) else 143)
    finally:
        close_notification = getattr(notification_callback, 'close', None)
        if callable(close_notification):
            try:
                close_notification()
            except Exception:
                print('[OOM RECOVERY] Telegram notification cleanup failed', file=sys.stderr, flush=True)
        signal.signal(signal.SIGTERM, previous_sigterm)
        signal.signal(signal.SIGINT, previous_sigint)
        for key, value in ((CONTEXT_ENV, original_notice_context), (START_REASON_ENV, original_start_reason)):
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        marker_directory.cleanup()
