"""Private, authenticated, crash-durable records for one host and installation.

The supported storage contract is a local persistent Linux filesystem with flock,
atomic rename and fsync. Shared/network and volatile state storage fail closed.
Records are data, never executable shell text. The account owning the registry is
the trust boundary; a compromised owning account can also modify Python itself.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import hashlib
import hmac
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any
from collections.abc import Iterator

SCHEMA = 1
RUN_ID = re.compile(r'[0-9a-f]{32}\Z')
STATES = {
    'registered',
    'starting',
    'running',
    'interrupted',
    'deferred',
    'blocked',
    'completed',
    'cancelled',
    'failed',
    'exhausted',
}
TERMINAL = {'completed', 'cancelled', 'failed'}


def digest(path: Path) -> str:
    """Hash a regular file without following a final symlink."""
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    with os.fdopen(os.open(path, flags), 'rb') as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError(f'not a regular file: {path}')
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def host_identity() -> str:
    """Use persistent machine identity, never hostname, username or boot ID."""
    machine = Path('/etc/machine-id').read_text(encoding='ascii').strip()
    if not re.fullmatch(r'[0-9a-fA-F]{32}', machine) or machine == '0' * 32:
        raise ValueError('valid persistent /etc/machine-id is required')
    return hashlib.sha256(machine.encode('ascii')).hexdigest()


def boot_identity() -> str:
    """Read the kernel boot UUID; missing evidence is not a new boot."""
    value = Path('/proc/sys/kernel/random/boot_id').read_text(encoding='ascii').strip()
    if not re.fullmatch(r'[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}', value):
        raise ValueError('valid kernel boot_id is required')
    return value


def scope_identity(repo: Path, host: str, uid: int | None = None) -> str:
    """Separate hosts, accounts and checkouts even on a shared home directory."""
    identity = f'{host}\0{os.getuid() if uid is None else uid}\0{repo.resolve()}'
    return hashlib.sha256(identity.encode()).hexdigest()[:32]


def state_path(repo: Path, host: str) -> Path:
    """Resolve durable XDG state without depending on a login environment."""
    base = Path(os.environ.get('XDG_STATE_HOME', str(Path.home() / '.local/state')))
    if not base.is_absolute():
        raise ValueError('XDG_STATE_HOME must be absolute')
    return base / 'ddos-detector' / host / scope_identity(repo, host)


def require_local_storage(path: Path) -> None:
    """Reject storage whose persistence/locking semantics are not supported."""
    target = path.resolve()
    mounts = []
    for line in Path('/proc/self/mountinfo').read_text(encoding='utf-8').splitlines():
        left, _, right = line.partition(' - ')
        fields = left.split()
        if len(fields) < 5 or not right:
            continue
        mount = Path(re.sub(r'\\([0-7]{3})', lambda match: chr(int(match[1], 8)), fields[4]))
        if target == mount or mount in target.parents:
            mounts.append((len(str(mount)), right.split()[0]))
    filesystem = max(mounts)[1] if mounts else None
    if filesystem not in {'ext2', 'ext3', 'ext4', 'xfs', 'btrfs', 'zfs', 'f2fs'}:
        raise ValueError(f'unsupported recovery state filesystem: {filesystem}; use persistent local XDG_STATE_HOME')


def private_directory(path: Path) -> None:
    """Never repair permissive or foreign pre-existing recovery state silently."""
    if not path.exists():
        missing = []
        ancestor = path
        while not ancestor.exists():
            missing.append(ancestor)
            ancestor = ancestor.parent
        for directory in reversed(missing):
            directory.mkdir(mode=0o700, exist_ok=True)
            parent_fd = os.open(directory.parent, os.O_RDONLY)
            try:
                os.fsync(parent_fd)
            finally:
                os.close(parent_fd)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError(f'recovery directory must be owned by this account and mode 0700: {path}')


def private_open(path: Path, flags: int) -> int:
    """Open only an owned private regular file, rejecting symlink replacement."""
    descriptor = os.open(path, flags | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    info = os.fstat(descriptor)
    if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        os.close(descriptor)
        raise ValueError(f'recovery file must be owned by this account and mode 0600: {path}')
    return descriptor


def bind_state_root(state: Path, host: str, *, create: bool, home: Path | None = None) -> None:
    """Keep every checkout on one host/account ownership catalogue.

    Changing XDG_STATE_HOME must not hide pending jobs or active output claims.
    This small binding lives in the account's canonical home, independently of
    XDG and the inherited HOME environment. Migration is deliberately explicit.
    """
    if not state.is_absolute():
        raise ValueError('recovery state must be an absolute path')
    if home is None:
        import pwd

        home = Path(pwd.getpwuid(os.getuid()).pw_dir)
    directory = home / '.config' / 'ddos-detector' / 'hosts'
    marker = directory / (hashlib.sha256(host.encode()).hexdigest() + '.json')
    expected = {'schema': SCHEMA, 'host': host, 'uid': os.getuid(), 'root': str(state.parent.resolve())}
    if not marker.exists() and not create:
        return
    if create:
        import fcntl

        private_directory(directory)
        with os.fdopen(private_open(marker.with_suffix('.lock'), os.O_CREAT | os.O_RDWR), 'a+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            if not marker.exists():
                durable_write(marker, json.dumps(expected, sort_keys=True).encode())
    with os.fdopen(private_open(marker, os.O_RDONLY)) as stream:
        if json.load(stream) != expected:
            raise ValueError(
                'recovery state root changed; restore original XDG_STATE_HOME before launching or managing jobs'
            )


def durable_write(path: Path, value: bytes) -> None:
    """Publish complete bytes, then synchronize both the file and directory."""
    fd, staged_name = tempfile.mkstemp(prefix=f'.{path.name}.', dir=path.parent)
    staged = Path(staged_name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        staged.unlink(missing_ok=True)


class Registry:
    """Serialize transitions; claims are separate locks held through execution."""

    def __init__(self, path: Path, repo: Path, host: str, *, check_storage: bool = True, create: bool = True):
        self.path = path
        self.repo = repo.resolve()
        self.host = host
        self.scope = scope_identity(repo, host)
        if check_storage:
            require_local_storage(path)
        if not create and not (path / 'authentication.key').is_file():
            raise ValueError('recovery registry is not initialized; diagnostics did not create it')
        private_directory(path.parent)
        private_directory(path)
        with self.lock('registry') if create else nullcontext():
            key_path = path / 'authentication.key'
            if not key_path.exists() and create:
                durable_write(key_path, os.urandom(32))
            with os.fdopen(private_open(key_path, os.O_RDONLY), 'rb') as stream:
                self.key = stream.read()
            if len(self.key) != 32:
                raise ValueError('invalid registry authentication key')

    @contextmanager
    def lock(self, name: str, *, blocking: bool = True) -> Iterator[int]:
        """Acquire an owned flock; callers may explicitly pass its FD to children."""
        if not re.fullmatch(r'[a-zA-Z0-9_-]+', name):
            raise ValueError('invalid lock name')
        import fcntl

        directory = self.path.parent if name == 'admission' else self.path
        descriptor = private_open(directory / f'{name}.lock', os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            yield descriptor
        finally:
            # Do not LOCK_UN: inherited descriptors must retain ownership if a
            # controller dies while its child is still computing.
            os.close(descriptor)

    def _path(self, name: str) -> Path:
        if name != 'control' and not RUN_ID.fullmatch(name):
            raise ValueError('invalid run ID')
        return self.path / f'{name}.json'

    def read(self, name: str) -> dict[str, Any]:
        """Reject corrupt, foreign, unknown-version or edited execution records."""
        with os.fdopen(private_open(self._path(name), os.O_RDONLY), 'rb') as stream:
            envelope = json.load(stream)
        record = envelope['record']
        payload = json.dumps(record, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
        expected = hmac.new(self.key, payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, envelope['signature']):
            raise ValueError('recovery record authentication failed')
        if (
            record.get('schema') != SCHEMA
            or record.get('host') != self.host
            or record.get('uid') != os.getuid()
            or record.get('repo') != str(self.repo)
            or record.get('scope') != self.scope
        ):
            raise ValueError('recovery schema, host, account or installation mismatch')
        if name != 'control' and (record.get('run_id') != name or record.get('state') not in STATES):
            raise ValueError('invalid recovery lifecycle record')
        return record

    def write(self, name: str, record: dict[str, Any]) -> None:
        """Require caller ownership of registry.lock for read-modify-write."""
        value = dict(record)
        value.update(schema=SCHEMA, host=self.host, uid=os.getuid(), repo=str(self.repo), scope=self.scope)
        if name != 'control' and (value.get('run_id') != name or value.get('state') not in STATES):
            raise ValueError('invalid recovery transition')
        payload = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
        envelope = {'record': value, 'signature': hmac.new(self.key, payload, hashlib.sha256).hexdigest()}
        durable_write(self._path(name), json.dumps(envelope, sort_keys=True).encode() + b'\n')

    def control(self) -> dict[str, Any]:
        """A fresh installation automatically activates; absence is not a pause."""
        try:
            return self.read('control')
        except FileNotFoundError:
            return {'maintenance': None}

    def records(self) -> list[dict[str, Any]]:
        """Report invalid records rather than overwriting or executing them."""
        records = []
        for path in sorted(self.path.glob('*.json')):
            if path.stem in {'control', 'backend'}:
                continue
            if not RUN_ID.fullmatch(path.stem):
                raise ValueError(f'unknown registry record name: {path.name}')
            records.append(self.read(path.stem))
        return records

    def update(self, run_id: str, **fields: Any) -> dict[str, Any]:
        """Atomically change one run while preserving terminal tombstones."""
        with self.lock('registry'):
            record = self.read(run_id)
            if record['state'] in TERMINAL and fields.get('state', record['state']) != record['state']:
                raise ValueError('terminal recovery records cannot be resurrected')
            record.update(fields)
            self.write(run_id, record)
            return record

    def transition(self, run_id: str, **fields: Any) -> dict[str, Any]:
        """Let operator terminal intent win races against automatic status writes."""
        with self.lock('registry'):
            record = self.read(run_id)
            if record['state'] in TERMINAL and fields.get('state', record['state']) != record['state']:
                return record
            record.update(fields)
            self.write(run_id, record)
            return record

    def claim_held(self, run_id: str) -> bool:
        """Probe existing ownership without creating files during diagnostics."""
        if not RUN_ID.fullmatch(run_id):
            raise ValueError('invalid run ID')
        import fcntl

        try:
            descriptor = private_open(self.path / f'run-{run_id}.lock', os.O_RDWR)
        except FileNotFoundError:
            return False
        try:
            try:
                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            return False
        finally:
            os.close(descriptor)
