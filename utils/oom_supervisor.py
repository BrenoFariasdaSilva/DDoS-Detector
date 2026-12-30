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
import threading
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
    confirm_primary_oom,
    next_restart_attempt,
)

SUPERVISED_ENV = 'DDOS_DETECTOR_OOM_SUPERVISED'
EXECUTION_ID_ENV = 'DDOS_DETECTOR_OOM_EXECUTION_ID'
MEMORY_ERROR_EXIT = 86
OOM_MARKER_ENV = 'DDOS_DETECTOR_OOM_MARKER'
HANDOFF_ENV = 'DDOS_DETECTOR_OOM_HANDOFF'
COORDINATOR_PID_ENV = 'DDOS_DETECTOR_STACKING_COORDINATOR_PID'


def exit_if_coordinator_memory_exhaustion(exc: BaseException | None = None) -> None:
    """Escape native fallbacks only in the supervised Stacking coordinator."""
    if (
        os.environ.get(COORDINATOR_PID_ENV) != str(os.getpid())
        or threading.current_thread() is not threading.main_thread()
    ):
        return
    error = sys.exc_info()[1] if exc is None else exc
    if error is not None:
        exit_if_memory_exhaustion(error)


def _write_allocation_marker(marker: str) -> None:
    payload = json.dumps({'oom': True, 'pid': os.getpid()}).encode() if os.environ.get(HANDOFF_ENV) else b'oom'
    Path(marker).write_bytes(payload)


def _install_allocation_hook() -> None:
    """Mark unhandled startup failures without importing scientific dependencies."""
    os.environ[COORDINATOR_PID_ENV] = str(os.getpid())
    previous = sys.excepthook

    def allocation_hook(kind, error, traceback):
        if is_memory_exhaustion(error):
            marker = os.environ.get(OOM_MARKER_ENV)
            if marker:
                _write_allocation_marker(marker)
        previous(kind, error, traceback)

    sys.excepthook = allocation_hook


def validate_stacking_handoff(payload: dict, argv: list[str], cwd: str, attempt: int, maximum: int) -> None:
    """Accept only the next bounded native attempt with appended skip arguments."""
    if not isinstance(payload, dict):
        raise ValueError('invalid native OOM handoff')
    updated = payload.get('argv')
    delay = payload.get('delay')
    import math

    if (
        payload.get('cwd') != cwd
        or type(payload.get('attempt')) is not int
        or payload['attempt'] != attempt + 1
        or payload['attempt'] > maximum
        or not isinstance(updated, list)
        or updated[: len(argv)] != argv
        or not all(isinstance(value, str) for value in updated)
        or isinstance(delay, bool)
        or not isinstance(delay, (int, float))
        or not math.isfinite(delay)
        or delay < 0
    ):
        raise ValueError('invalid native OOM handoff')
    added = updated[len(argv) :]
    if (
        not added
        or len(added) % 2
        or any(added[index] not in ('--skip-combinations', '--skip-combination') for index in range(0, len(added), 2))
    ):
        raise ValueError('native OOM handoff may only append skip rules')
    exact = added[-1].split('&')
    if (
        len(exact) != 4
        or any(not value.strip() or '|' in value or '*' in value for value in exact)
        or not exact[-1].isdecimal()
    ):
        raise ValueError('native OOM handoff requires an exact four-dimensional skip rule')


def schedule_supervised_restart(argv: list[str], cwd: str, attempt: int, delay: float) -> dict | None:
    """Transfer native worker recovery to the surviving shared supervisor."""
    path = os.environ.get(HANDOFF_ENV)
    if os.environ.get(SUPERVISED_ENV) != '1' or not path:
        return None
    from utils.boot_recovery import schedule_owned_restart

    payload = {'argv': argv, 'cwd': cwd, 'attempt': attempt, 'delay': delay, 'pid': os.getpid()}
    owned = schedule_owned_restart(argv, cwd, attempt, delay)
    if owned is not None:
        return {'scheduled': True, 'pid': os.getppid(), 'attempt': attempt}
    target = Path(path)
    staged = target.with_suffix('.tmp')
    staged.write_text(json.dumps(payload))
    staged.replace(target)
    return {'scheduled': True, 'pid': os.getppid(), 'attempt': attempt}


class _Cancelled(Exception):
    """Signal an operator cancellation to the supervisor loop."""


def is_memory_exhaustion(exc: BaseException | None) -> bool:
    """Recognize typed Python and PyTorch allocation failures only."""
    if isinstance(exc, MemoryError):
        return True
    torch = sys.modules.get('torch')
    kinds = (getattr(torch, 'OutOfMemoryError', None), getattr(getattr(torch, 'cuda', None), 'OutOfMemoryError', None))
    return any(isinstance(kind, type) and isinstance(exc, kind) for kind in kinds)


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
    _write_allocation_marker(marker)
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

    def start_worker() -> None:
        from utils.provenance import begin_cli

        begin_cli(script_path, script_name)
        notify_entry_started()

    child_handshake()
    if any(arg in {'-h', '--help'} for arg in sys.argv[1:]):
        return
    if os.environ.get(SUPERVISED_ENV) == '1':
        if script_name == 'stacking' and os.environ.get(OOM_MARKER_ENV):
            _install_allocation_hook()
        start_worker()
        return
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config')
    if script_name in {'stacking', 'hyperparameters_optimization'}:
        parser.add_argument('--process-name')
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

    if script_name != 'stacking' and config_path.is_file() and config_path.suffix.lower() not in {'.yaml', '.yml'}:
        policy = resolve_restart_policy({}, script_name, cli)
        prepare_launch_notifications({}, script_name, cli=cli)
        maybe_boot_launch(script_path, script_name, config_path, {}, cli, policy)
        start_worker()
        print('[OOM RECOVERY] Unsupported config format; running without supervision', file=sys.stderr)
        return
    config = yaml.safe_load(config_path.read_text()) if config_path.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError('OOM configuration must be a mapping')
    policy = resolve_restart_policy(config, script_name, cli)
    prepare_launch_notifications(config, script_name, cli=cli)
    maybe_boot_launch(script_path, script_name, config_path, config, cli, policy)
    if not policy.enabled or (recovery_allowed is not None and not recovery_allowed(config, sys.argv[1:])):
        start_worker()
        return
    if os.name == 'nt':
        print('[OOM RECOVERY] Primary-process supervision requires POSIX; running directly', file=sys.stderr)
        start_worker()
        return
    context = capture_execution_context(script_path)
    if not context.get('ok'):
        raise ValueError(str(context.get('reason')))
    if script_name == 'stacking':
        from utils.boot_context import capture_context, validate_context
        from utils.boot_recovery import inherited_registry

        repo = Path(__file__).resolve().parents[1]
        replay_context = None
        replay_error = None
        try:
            inherited = inherited_registry()
            replay_context = (
                inherited[0].read(inherited[1])['context']
                if inherited is not None
                else capture_context(
                    repo, Path(script_path), script_name, config_path, config, context['argv'], Path(context['cwd'])
                )
            )
        except (OSError, ValueError) as error:
            replay_error = str(error)
        original_allowed = launch_allowed
        initial = True

        def stacking_launch_allowed() -> bool:
            nonlocal initial
            if not original_allowed():
                return False
            if initial:
                initial = False
                return True
            try:
                if replay_context is None:
                    raise ValueError(replay_error or 'immutable Stacking replay context unavailable')
                validate_context(replay_context, repo)
                return True
            except (OSError, ValueError) as error:
                print(f'[OOM RECOVERY] Unsafe Stacking replay: {error}', file=sys.stderr, flush=True)
                return False

        launch_allowed = stacking_launch_allowed
    from utils.oom_notifications import build_oom_notification_callback

    from utils.stacking.process_titles import supervisor_title

    with supervisor_title(script_name, 'OOM Supervisor', config, getattr(cli, 'process_name', None)):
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
    if sys.platform == 'linux':
        from utils.boot_recovery import group_active

        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            child.wait()
            return
        for sig in (None, signal.SIGKILL):
            if sig is not None and group_active(child.pid):
                os.killpg(child.pid, sig)
            deadline = time.monotonic() + 2
            while group_active(child.pid) and time.monotonic() < deadline:
                time.sleep(0.05)
            if not group_active(child.pid):
                child.wait(timeout=2)
                return
        raise RuntimeError('owned process-group cleanup could not be verified')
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
                from utils.boot_recovery import group_active

                if not group_active(child.pid):
                    return
                raise RuntimeError('owned process-group cleanup could not be verified') from None
            time.sleep(0.05)
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        from utils.boot_recovery import group_active

        deadline = time.monotonic() + 2
        while group_active(child.pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        if group_active(child.pid):
            raise RuntimeError('owned process-group cleanup could not be verified')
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
    from utils.boot_recovery import REPLAY_ENV, RUN_ENV, child_descriptors, inherited_registry, persist_oom_attempt

    from utils.oom_notifications import (
        CONTEXT_ENV,
        PROGRESS_ENV,
        START_REASON_ENV,
        prepare_attempt,
        read_native_progress,
    )

    execution_id = os.environ.get(EXECUTION_ID_ENV) or os.environ.get(RUN_ENV) or uuid.uuid4().hex
    raw_attempt = os.environ.get(AUTO_RESTART_ATTEMPT_ENV, '0')
    if not raw_attempt.isdecimal():
        raise ValueError('invalid persisted OOM restart attempt')
    attempts = int(raw_attempt)
    if attempts > policy.max_restart_attempts:
        raise ValueError('persisted OOM restart attempt exceeds policy budget')
    child: subprocess.Popen | None = None
    cancel_status = 0
    critical = False
    marker_directory = tempfile.TemporaryDirectory(prefix='ddos-oom-')
    marker = Path(marker_directory.name) / 'confirmed'
    handoff_path = Path(marker_directory.name) / 'handoff.json'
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
            **({'process_role': 'Stacking coordinator'} if script == 'stacking' else {}),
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
                return 79 if script == 'genetic_algorithm' else 78
            marker.unlink(missing_ok=True)
            handoff_path.unlink(missing_ok=True)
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
            env[AUTO_RESTART_ATTEMPT_ENV] = str(
                attempts if script == 'stacking' else max(attempts, int(os.environ.get(REPLAY_ENV) == '1'))
            )
            env[OOM_MARKER_ENV] = str(marker)
            if script == 'stacking':
                env[HANDOFF_ENV] = str(handoff_path)
            else:
                env.pop(HANDOFF_ENV, None)
            env[PROGRESS_ENV] = str(progress_path)
            child = None  # Defer cancellation until a just-launched process has a handle.
            critical = True
            try:
                child = subprocess.Popen(
                    argv, cwd=cwd, env=env, start_new_session=os.name != 'nt', pass_fds=child_descriptors()
                )
                started_monotonic = time.monotonic()
            except OSError as error:
                report('restart_failed' if attempts else 'launch_failed', reason=str(error))
                raise
            finally:
                critical = False
            report('started' if attempts == 0 else 'restart_started', child_pid=child.pid, entry_ack=False)
            first_launch = False
            if cancel_status:
                raise _Cancelled
            cgroup_evidence: dict[str, Any] = {}
            if sys.platform == 'linux' and hasattr(os, 'WNOWAIT'):
                # Keep the PID reserved while matching a kernel victim record.
                terminated = os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)
                if terminated.si_code == os.CLD_KILLED and terminated.si_status == signal.SIGKILL:
                    cgroup_evidence = confirm_primary_oom(baseline, child.pid, started_monotonic)
                status = terminated.si_status if terminated.si_code == os.CLD_EXITED else -terminated.si_status
            else:
                status = child.wait()
            handoff = None
            if script == 'stacking' and status not in {-signal.SIGINT, 130, -signal.SIGTERM, 143}:
                try:
                    inherited = inherited_registry()
                    if inherited is not None:
                        handoff = inherited[0].read(inherited[1]).get('handoff')
                        if handoff is not None and handoff.get('owner') != 'shared':
                            raise ValueError('native OOM handoff has a conflicting restart owner')
                    elif handoff_path.exists():
                        handoff = json.loads(handoff_path.read_text())
                    if handoff is not None:
                        validate_stacking_handoff(handoff, argv, cwd, attempts, policy.max_restart_attempts)
                        if handoff.get('pid') != child.pid:
                            raise ValueError('native OOM handoff was not published by the coordinator')
                except (OSError, ValueError) as error:
                    release_child()
                    report('launch_refused', reason=str(error))
                    return 78
            if handoff is not None:
                previous_pid = child.pid
                release_child()
                if cancel_status:
                    raise _Cancelled
                attempts = handoff['attempt']
                argv = handoff['argv']
                persist_oom_attempt(attempts, argv=argv)
                time.sleep(handoff['delay'])
                continue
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
            if script == 'genetic_algorithm' and status in {75, 78}:
                refused_pid = child.pid
                release_child()
                reason = 'GA output lock is busy' if status == 75 else 'GA output lock is unavailable'
                report('launch_refused', child_pid=refused_pid, exit_status=status, reason=reason)
                return cancel_status or status
            marker_payload = marker.read_bytes() if marker.exists() else b''
            if script == 'stacking':
                try:
                    typed_marker = json.loads(marker_payload)
                except (ValueError, UnicodeError):
                    typed_marker = None
                marked = typed_marker == {'oom': True, 'pid': child.pid}
            else:
                marked = marker_payload == b'oom'
            memory_oom = status in {1, MEMORY_ERROR_EXIT} and marked
            confirmed = memory_oom or bool(cgroup_evidence.get('confirmed'))
            evidence = 'typed_allocation_failure' if memory_oom else 'kernel_oom_victim' if confirmed else 'none'
            failed_pid = child.pid
            previous_pid = failed_pid
            release_child()  # Release workers before network-backed notification delivery.
            if cancel_status:
                report('cancelled', exit_status=cancel_status)
                return cancel_status
            if script == 'stacking' and status == 3 and not confirmed:
                # The coordinator already reported per-run incomplete counts.
                report('partial', child_pid=failed_pid, exit_status=status, reason='Unresolved Stacking work')
                return cancel_status or status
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
            attempts = attempt
            persist_oom_attempt(attempts)
            time.sleep(delay)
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
