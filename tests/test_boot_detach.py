"""Exercise detached Make launches with real Linux terminals and recovery owners."""

import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO = Path(__file__).resolve().parents[1]
HOST = 'detached-fixture'


def identity(pid):
    """Read identity despite title changes, returning None for vanished processes and zombies."""
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    if fields[0] == 'Z':
        return None
    return dict(
        pid=pid,
        ppid=int(fields[1]),
        pgid=int(fields[2]),
        sid=int(fields[3]),
        tty=int(fields[4]),
        tpgid=int(fields[5]),
        start=fields[19],
    )


def fixture_entry():
    """Run inside the temporary fixture only. Keep real enrollment, owners and child handshakes."""
    from utils import boot_context, boot_recovery as recovery, boot_registry
    from utils.oom_supervisor import maybe_supervise, run_with_oom_status

    root = Path.cwd()
    assert root == Path(os.environ['FIXTURE_ROOT']) and root != REPO
    state = root / 'private' / boot_registry.scope_identity(REPO, HOST)

    def private(path):
        assert Path(path).resolve().is_relative_to(root)

    def capture(repo, script, name, config_path, config, argv, cwd):
        assert cwd == root and script.resolve().parent == root
        return dict(
            argv=argv,
            cwd=str(root),
            entry=str(repo / script.name),
            environment=dict(os.environ),
            output_claims=[str(root / name)],
            unsafe_reason=None,
        )

    boot_registry.require_local_storage = recovery.require_local_storage = private
    boot_registry.host_identity = recovery.host_identity = lambda: HOST
    recovery.state_path = lambda *_: state
    recovery.bind_state_root = lambda *a, **kw: None
    recovery._backend = lambda *_: SimpleNamespace(ensure=lambda _: {'operational': True, 'backend': 'fixture'})
    boot_context.capture_context = capture
    boot_context.validate_context = lambda *_: None
    if sys.argv[1:3] == ['-m', 'utils.boot_recovery']:
        assert sys.argv[3:] == ['stop-experiments', '--', 'pca.py']
        raise SystemExit(recovery.management(sys.argv[3:]))

    script = Path(sys.argv[0]).resolve()
    name = script.stem
    assert script.parent == root and name in {'pca', 'rfe'}
    with Path(f'{name}.starts').open('a') as stream:
        print(json.dumps(identity(os.getpid())), file=stream)
    maybe_supervise(str(script), name)
    if name == 'pca' and Path('retry').exists() and os.environ.get('DDOS_DETECTOR_AUTO_RESTART_ATTEMPT') == '0':
        run_with_oom_status(lambda: (_ for _ in ()).throw(MemoryError('synthetic allocation failure')))
    for _ in range(600):
        if Path('finish').exists():
            return
        print(f'beat {os.getpid()}', flush=True)
        time.sleep(0.05)
    raise RuntimeError('heartbeat deadline exceeded')


def wait_for(condition, log):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.03)
    pytest.fail(log.read_text()[-3000:] if log.exists() else f'missing {log.name}')


def starts(root, name='pca'):
    return [json.loads(line) for line in (root / f'{name}.starts').read_text().splitlines() if line.endswith('}')]


def alive(row):
    current = identity(row['pid'])
    return current is not None and current['start'] == row['start']


def deliver(row, sig):
    """Pin the actual task before verifying start identity, avoiding a PID reuse race."""
    if sys.platform != 'linux':
        raise RuntimeError('requires Linux pidfds')
    fd = os.pidfd_open(row['pid'])
    try:
        assert alive(row)
        signal.pidfd_send_signal(fd, sig)
    finally:
        os.close(fd)


@pytest.fixture
def sandbox(tmp_path):
    """Supply isolated Linux launch settings and a registry, then release and await fixture workers."""
    if sys.platform != 'linux':
        pytest.skip('Linux controlling PTY and /proc start identity')
    from utils.boot_registry import Registry, scope_identity

    for name in ['pca', 'rfe']:
        (tmp_path / f'{name}.py').write_text('from test_boot_detach import fixture_entry\nfixture_entry()\n')
    runner = tmp_path / 'runner'
    runner.write_text('''#!/bin/sh
case "$2" in
  pip|utils.table_images) exit 0 ;;
  utils.service_setup) if [ "$3" = prepare-experiment ]; then exit 0; fi ;;
  utils.boot_recovery) exec "$REAL_PYTHON" -c "from test_boot_detach import fixture_entry; fixture_entry()" "$@" ;;
esac
exec "$REAL_PYTHON" "$@"
''')
    runner.chmod(0o700)
    env = dict(
        HOME=str(tmp_path),
        PATH=os.environ['PATH'],
        REAL_PYTHON=sys.executable,
        PYTHONDONTWRITEBYTECODE='1',
        PYTHONPATH=os.pathsep.join((str(REPO), str(REPO / 'tests'))),
        FIXTURE_ROOT=str(tmp_path),
        DDOS_NOTIFICATIONS_DISABLED='1',
        XDG_STATE_HOME=str(tmp_path / 'state'),
    )
    registry = Registry(tmp_path / 'private' / scope_identity(REPO, HOST), REPO, HOST, check_storage=False)
    try:
        yield dict(cwd=tmp_path, env=env), registry
    finally:
        (tmp_path / 'finish').touch()
        for path in tmp_path.glob('*.starts'):
            wait_for(lambda: not any(map(alive, starts(tmp_path, path.stem))), path)


def make(target, *args):
    return [
        'make',
        '-s',
        '-f',
        str(REPO / 'Makefile'),
        'PYTHON=./runner',
        'VENV=.',
        'CLEAR_CMD=true',
        'DETACH=True',
        target,
        *args,
    ]


def ready(root, name='pca'):
    log = root / 'Logs' / f'{name}.log'
    wait_for(lambda: log.exists() and 'beat ' in log.read_text(), log)
    rows = starts(root, name)
    assert f"beat {rows[-1]['pid']}" in log.read_text()
    return rows


def continues(root, rows, name='pca'):
    log = root / 'Logs' / f'{name}.log'
    before = log.stat().st_size
    beat = f"beat {rows[-1]['pid']}"
    wait_for(lambda: beat in log.read_text()[before:], log)
    assert starts(root, name) == rows
    assert all(map(alive, rows))
    assert beat in subprocess.check_output(['tail', '-n', '2', log], text=True, timeout=3)


def configure(root, mode):
    (root / 'config.yaml').write_text(
        'telegram: {enabled: false}\nexecution:\n'
        f'  boot_recovery: {{policy: {"disabled" if mode == "off" else "enabled"}}}\n'
        f'  oom_recovery: {{enabled: {str(mode == "nested").lower()}, restart_delay_seconds: 0}}\n'
    )


@pytest.mark.parametrize('event', ['interrupt', 'hangup', 'shell', 'attached'])
def test_real_terminal(tmp_path, sandbox, event):
    import pty
    import termios

    kwargs, registry = sandbox
    configure(tmp_path, 'nested')
    master, slave = pty.openpty()
    launcher = (
        'import os, sys, fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); '
        'os.tcsetpgrp(0, os.getpgrp()); os.execvp("bash", ["bash", "--noprofile", "--norc", "-lc", sys.argv[1]])'
    )
    viewer = 'exec tail -F Logs/pca.log' if event != 'shell' else 'while :; do read -r line; done'
    command = 'set +m; ' + shlex.join(make('pca')) + ' && touch accepted && ' + viewer
    if event == 'attached':
        configure(tmp_path, 'off')
        command = 'set +m; exec ' + shlex.join(make('pca', 'DETACH='))
    try:
        attrs = termios.tcgetattr(slave)
        attrs[3] |= termios.ISIG
        attrs[6][termios.VINTR] = b'\x03'
        termios.tcsetattr(slave, termios.TCSANOW, attrs)
        with subprocess.Popen(
            [sys.executable, '-c', launcher, command],
            stdin=slave,
            stdout=slave,
            stderr=slave,
            start_new_session=True,
            **kwargs,
        ) as terminal:
            try:
                log = tmp_path / 'Logs/pca.log'
                if event == 'attached':
                    import select

                    output = b''
                    deadline = time.monotonic() + 8
                    while b'beat ' not in output:
                        assert time.monotonic() < deadline
                        if select.select([master], [], [], 0.25)[0]:
                            output += os.read(master, 4096)
                    (worker,) = starts(tmp_path)
                    assert worker['tpgid'] == worker['pgid'] == terminal.pid
                    os.write(master, b'\x03')
                    assert terminal.wait(timeout=4) != 0
                    wait_for(lambda: not alive(worker), tmp_path / 'pca.starts')
                    assert not log.exists()
                    return
                wait_for(lambda: (tmp_path / 'accepted').exists(), log)
                if event != 'shell':
                    wait_for(lambda: Path(f'/proc/{terminal.pid}/comm').read_text().strip() == 'tail', log)
                rows = ready(tmp_path)
                original = identity(terminal.pid)
                assert original['tty'] and original['tpgid'] == original['pgid'] == original['sid'] == terminal.pid
                assert len(rows) == 3
                print(event, original, rows)
                for row in rows:
                    assert row['sid'] == row['pgid'] == row['pid'] != terminal.pid
                    assert row['tty'] == 0 and row['tpgid'] == -1
                if event == 'interrupt':
                    os.write(master, b'\x03')
                    assert terminal.wait(timeout=4) == -signal.SIGINT
                elif event == 'hangup':
                    os.close(master)
                    master = -1
                    assert terminal.wait(timeout=4) == -signal.SIGHUP
                else:
                    terminal.kill()
                    terminal.wait(timeout=4)
                continues(tmp_path, rows)
                (record,) = registry.records()
                assert record['state'] == 'running' and record['owner_pid'] == rows[0]['pid']
                assert record['attempts'] == record['oom_attempt'] == 0
                deliver(rows[0], signal.SIGINT)
                wait_for(lambda: not any(map(alive, rows)), log)
                assert registry.read(record['run_id'])['state'] == 'cancelled'
                assert not registry.claim_held(record['run_id'])
            finally:
                if terminal.poll() is None:
                    terminal.kill()
                    terminal.wait(timeout=4)
    finally:
        os.close(slave)
        if master >= 0:
            os.close(master)


@pytest.mark.parametrize('mode', ['off', 'boot', 'nested'])
def test_pipe_disconnect(tmp_path, sandbox, mode):
    kwargs, registry = sandbox
    configure(tmp_path, mode)
    if mode == 'nested':
        (tmp_path / 'retry').touch()
    started = time.monotonic()
    result = subprocess.run(make('pca'), **kwargs, input='', capture_output=True, text=True, timeout=8, check=True)
    assert 'beat ' not in result.stdout + result.stderr
    rows = ready(tmp_path)
    print(mode, 'pipe EOF and heartbeat after', time.monotonic() - started, rows)
    assert len(rows) == {'off': 1, 'boot': 2, 'nested': 4}[mode]
    assert rows[0]['pid'] == rows[0]['sid'] == rows[0]['pgid']
    active = [row for row in rows if alive(row)]
    assert len(active) == min(3, len(rows))
    log = tmp_path / 'Logs/pca.log'
    before = log.stat().st_size
    wait_for(lambda: f"beat {rows[-1]['pid']}" in log.read_text()[before:], log)
    assert all(map(alive, active))
    assert starts(tmp_path) == rows
    if mode == 'nested':
        (record,) = registry.records()
        assert record['oom_attempt'] == 1 and record['attempts'] == 0
        subprocess.run(make('rfe'), **kwargs, capture_output=True, timeout=8, check=True)
        sibling = ready(tmp_path, 'rfe')
        subprocess.run(make('stop-experiments', 'ARGS=pca.py'), **kwargs, capture_output=True, timeout=15, check=True)
        continues(tmp_path, sibling, 'rfe')
        assert registry.read(record['run_id'])['state'] == 'cancelled'
        assert not registry.claim_held(record['run_id'])
    else:
        deliver(rows[0], signal.SIGTERM)
    wait_for(lambda: not any(map(alive, rows)), log)
    if mode == 'boot':
        (record,) = registry.records()
        assert record['state'] == 'interrupted' and not registry.claim_held(record['run_id'])
    elif mode == 'off':
        assert not registry.records()


@pytest.mark.parametrize('error', [FileNotFoundError, ProcessLookupError])
def test_identity_disappearance(error):
    """Treat a missing stat file or an exit during its read as a vanished process."""
    with patch.object(Path, 'read_text', side_effect=error):
        assert identity(42) is None
        assert not alive({'pid': 42, 'start': '123'})


@pytest.mark.parametrize('error', [PermissionError, OSError])
def test_identity_read_failure(error):
    """Keep access and unrelated I/O failures visible during liveness polling."""
    with patch.object(Path, 'read_text', side_effect=error), pytest.raises(error):
        alive({'pid': 42, 'start': '123'})


def test_identity_malformed():
    """Reject a truncated stat record instead of treating its owner as gone."""
    with patch.object(Path, 'read_text', return_value='42 (worker) R 1'), pytest.raises(IndexError):
        identity(42)


@pytest.mark.parametrize('state,start,expected', [('Z', '123', False), ('R', '123', True), ('R', '456', False)])
def test_identity_owner(state, start, expected):
    """Only a non-zombie with the original start time represents the same worker."""
    stat = f'42 (worker) title) {state} 1 42 42 0 -1 ' + '0 ' * 13 + start
    with patch.object(Path, 'read_text', return_value=stat):
        assert alive({'pid': 42, 'start': '123'}) is expected
