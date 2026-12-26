"""Prepare a new private registration host once, or resume the exact previous installation."""

from __future__ import annotations

from contextlib import closing, contextmanager
import hashlib
import json
import os
from pathlib import Path
import ssl
import stat
from typing import Iterator

from utils import telegram_checkout, telegram_election as election, telegram_handoff as handoff
from utils import telegram_queue, telegram_setup as setup
from utils.telegram_diagnostics import SetupProblem, OWNERSHIP, ROUTING

_FOREIGN = (
    'This checkout already names a registry. On the original unused host run make telegram-registry'
    ' TARGET=user@private-ip. On clients use make services-setup after enrollment settings match. Never prepare a'
    ' second registry.'
)
_DAMAGED = (
    'Restore the original relay.crt, relay.key and registry.sqlite3 together. Do not prepare again or remove ownership'
    ' state.'
)


@contextmanager
def exclusive(directory: Path) -> Iterator[None]:
    """Serialize setup, serving and handoff across checkouts of this account."""
    if directory.resolve() != directory:
        raise SetupProblem('noncanonical registry path', _DAMAGED)
    directory.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock = directory.with_suffix('.lock')
    with telegram_queue.locked(str(lock), blocking=False) as lease:
        if lease is None:
            raise SetupProblem(
                'registry is already running or being prepared',
                'Reuse the existing listener. For a handoff, stop it with Ctrl-C first.',
            )
        yield


def unused(*, allow_candidate: bool = False) -> None:
    """A failed lookup leaves setup.lock. Any other role or election evidence needs review."""
    home = Path.home()
    configs = {home / '.config', Path(os.environ.get('XDG_CONFIG_HOME', str(home / '.config')))}
    if os.path.lexists(home / '.local/state/ddos-telegram-authority'):
        raise SetupProblem('existing relay authority state', OWNERSHIP)
    for config in configs:
        folder = config / 'ddos-telegram'
        if folder.resolve() != folder or any(
            os.path.lexists(folder / name) for name in ('authority.env', 'producer.env', 'local.env')
        ):
            raise SetupProblem('existing or redirected Telegram roles', OWNERSHIP)
        elections = folder / 'election'
        if elections.is_symlink():
            raise SetupProblem('redirected election state', OWNERSHIP)
        if elections.exists():
            for account in elections.iterdir():
                if (
                    account.is_symlink()
                    or not account.is_dir()
                    or any(
                        p.is_symlink()
                        or not (
                            (p.name == 'setup.lock' and p.is_file())
                            or (allow_candidate and p.name == 'candidate' and p.is_dir())
                        )
                        for p in account.iterdir()
                    )
                ):
                    raise SetupProblem('existing candidate, pin or producer state', OWNERSHIP)


def validate(directory: Path, values: dict[str, str], *, empty: bool = False, moving: bool = False) -> None:
    """Never replace partial, retired or inconsistent state, even after an interrupted startup."""
    from utils.telegram_registry import _database

    for name in ('', 'relay.crt', 'relay.key', 'registry.sqlite3'):
        item = directory / name
        if not item.exists():
            raise SetupProblem('incomplete registry state: missing ' + (name or 'directory'), _DAMAGED)
        info = item.lstat()
        if (
            info.st_uid != os.getuid()
            or (not name and not stat.S_ISDIR(info.st_mode))
            or (name and (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1))
            or (name != 'relay.crt' and info.st_mode & 0o077)
        ):
            raise SetupProblem('unsafe registry state', _DAMAGED)
    cert = (directory / 'relay.crt').read_text()
    if ssl.PEM_cert_to_DER_cert(cert) != election.registry_certificate(values):
        raise SetupProblem('checkout certificate differs from the prepared registry', _DAMAGED)
    ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER).load_cert_chain(
        directory / 'relay.crt', directory / 'relay.key', password=lambda: ''
    )
    with closing(_database(directory)) as db:
        if handoff.retired(db) and not moving:
            raise SetupProblem(
                'this registry has been retired',
                'Run make telegram-registry on the destination. Retry interrupted handoff only with the original'
                ' TARGET.',
            )
        if db.execute('PRAGMA quick_check').fetchone() != ('ok',):
            raise SetupProblem('registry integrity check failed', _DAMAGED)
        row = db.execute('SELECT record FROM owner').fetchone()
        if row:
            if empty:
                raise SetupProblem('an owner already exists', OWNERSHIP)
            election._decode(values, row[0])
        elif not empty:
            unused(allow_candidate=True)


def _intent(old: dict[str, str], new: dict[str, str]) -> str:
    from utils.service_setup import telegram_settings

    return hashlib.sha256(json.dumps([telegram_settings(old), new], sort_keys=True).encode()).hexdigest()


def check_seed(values: dict[str, str]) -> None:
    """Require a fresh shared configuration, including for optional offline preparation."""
    from utils.service_setup import telegram_settings

    prior = telegram_settings(values)
    if (
        set(prior) - set(setup.seed(prior)) - {election.USERS}
        or prior.get('DDOS_TELEGRAM_CONTROL_MODE', 'shared') != 'shared'
    ):
        raise SetupProblem('unexpected registration settings', ROUTING)


def bootstrap(directory: Path, checkout: Path, *, receiving: bool = False) -> None:
    """Stage privately and commit permission before publishing the checkout or serving."""
    from utils.service_setup import _provider, _private_text, telegram_settings
    from utils.telegram_registry import prepare

    telegram_checkout._revision(checkout)
    initial = _provider(checkout)
    prior = telegram_settings(initial)
    pending = directory.with_suffix('.pending')
    if os.path.lexists(directory):
        if os.path.lexists(pending):
            raise SetupProblem('both staged and active registry state exist', _DAMAGED)
        if receiving:
            raise SetupProblem(
                'the destination already has registry state',
                'Run make telegram-registry directly on the destination to verify and serve it.',
            )
        if not (directory / 'relay.crt').is_file():
            raise SetupProblem('incomplete registry state: missing relay.crt', _DAMAGED)
        if not {election.CERT, election.ACCESS, election.REGISTRY}.intersection(prior):
            check_seed(prior)
            unused()
            prepared = _provider(directory / '.env')
            if (
                setup.seed(prior) != setup.seed(prepared)
                or prior.get(election.USERS, prepared[election.USERS]) != prepared[election.USERS]
                or (directory / 'activation').exists()
            ):
                raise SetupProblem('checkout does not match the prepared registry', OWNERSHIP)
            validate(directory, election.registration_settings(prepared), empty=True)
            telegram_checkout.install(checkout, initial, prepared)
            print('Activated the previously prepared registry in the checkout .env.', flush=True)
        else:
            validate(directory, election.registration_settings(initial))
        return

    unused()
    staged = os.path.lexists(pending)
    if pending.resolve() != pending:
        raise SetupProblem('unsafe staged registry path', _DAMAGED)
    foreign = bool({election.REGISTRY, election.ACCESS, election.CERT}.intersection(prior))
    if foreign:
        election.registration_settings(prior)
        if not receiving and not staged:
            raise SetupProblem('no registry state here for the configured group', _FOREIGN)
    elif receiving:
        raise SetupProblem('missing previous registration settings', ROUTING)
    else:
        check_seed(prior)
    if not staged:
        users = prior[election.USERS].split(',') if election.USERS in prior else []
        prepare(pending, prior, users, staging=True)
    new = _provider(pending / '.env')
    if (
        election.registration_settings(new) != new
        or setup.seed(prior) != setup.seed(new)
        or prior.get(election.USERS, prior['CHAT_ID']) != new[election.USERS]
    ):
        raise SetupProblem('staged registry belongs to another group', OWNERSHIP)
    validate(pending, new, empty=True)
    if not set(setup.private_addresses()).intersection(h for h, _ in election.registry_addresses(new)):
        raise SetupProblem(
            'staged interfaces unavailable', 'Restore the private interface and retry the same registry.'
        )
    intent = pending / 'activation'
    if intent.exists():
        if receiving:
            raise SetupProblem(
                'destination already authorized',
                'Run make telegram-registry directly on the destination to finish activation.',
            )
        original = _private_text(pending / 'origin')
        if _private_text(intent) != original or (prior != new and original != _intent(initial, new)):
            raise SetupProblem('checkout changed during registry activation', OWNERSHIP)
    else:
        if _private_text(pending / 'origin') != _intent(initial, new):
            raise SetupProblem('checkout changed since staging began', OWNERSHIP)
        if foreign:
            if not receiving:
                raise SetupProblem('handoff requires the original registry', _FOREIGN)
            telegram_checkout.install(checkout, initial, new, preview=True)
            handoff.receive(prior, new)
        election._publish(intent, _intent(initial, new))
    unused()
    telegram_checkout.install(checkout, initial, new)
    if os.path.lexists(directory):
        raise SetupProblem('registry appeared during activation', _DAMAGED)
    pending.rename(directory)
    telegram_queue._sync_directory(directory)
    print('Registry prepared. Updated only Telegram registration settings in the checkout .env.', flush=True)
