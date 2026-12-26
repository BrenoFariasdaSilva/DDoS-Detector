"""Private checkout publication under an isolated HOME-independent fixture."""

import os
import stat

import pytest

from utils import service_setup, telegram_checkout, telegram_election as election
from utils.telegram_diagnostics import SetupProblem

REGISTRATION = {
    'TELEGRAM_API_KEY': '123:synthetic-test',
    'CHAT_ID': '123',
    'DDOS_TELEGRAM_CONTROL_MODE': 'shared',
    election.REGISTRY: 'https://127.0.0.1:42881/owner',
    election.CERT: 'Y2VydA==',
    election.ACCESS: 'a' * 64,
    election.USERS: '123',
}


@pytest.fixture
def checkout(tmp_path):
    path = tmp_path.resolve() / '.env'
    content = (
        "# private settings café\r\n"
        "export TELEGRAM_API_KEY='123:synthetic-test' # unchanged\r\n"
        "CHAT_ID=123\r\n\r\n"
        "ZENODO_ACCESS_TOKEN=\"secret=abc#def\"\r\n"
        "IGNORE='multiline\r\nCHAT_ID=999'\r\n"
        "  export 'DDOS_TELEGRAM_REGISTRY' = \"old-url\"  # keep this \"comment\"\r\n"
        "DDOS_TELEGRAM_REGISTRY_CERT=old-cert  # keep\r\n"
        "DDOS_TELEGRAM_REGISTRY_BEARER='old-bearer' # keep\r\n"
        "OTHER=unchanged"
    )
    path.write_bytes(content.encode())
    path.chmod(0o600)
    return path


def test_checkout_preserves_format_and_other_settings(checkout):
    original = checkout.read_bytes().decode()
    before = service_setup._provider(checkout)
    telegram_checkout.install(checkout, before, REGISTRATION)
    after = service_setup._provider(checkout)
    expected = (
        original.replace('old-url', REGISTRATION[election.REGISTRY])
        .replace('old-cert', REGISTRATION[election.CERT])
        .replace('old-bearer', REGISTRATION[election.ACCESS])
    )
    assert (
        checkout.read_bytes()
        == (expected + '\r\nDDOS_TELEGRAM_CONTROL_MODE=shared\r\nDDOS_TELEGRAM_AUTHORIZED_USERS=123\r\n').encode()
    )
    assert stat.S_IMODE(checkout.stat().st_mode) == 0o600
    assert after == {**before, **REGISTRATION}
    inode = checkout.stat().st_ino
    telegram_checkout.install(checkout, after, REGISTRATION)
    assert checkout.stat().st_ino == inode


@pytest.mark.parametrize('unsafe', ['symlink', 'hardlink', 'permissions', 'duplicate', 'conflict', 'modified', 'extra'])
def test_unsafe_checkout_never_replaced(checkout, unsafe):
    settings = REGISTRATION.copy()
    path = checkout
    before = service_setup._provider(checkout)
    if unsafe == 'symlink':
        path = checkout.with_name('link')
        path.symlink_to(checkout)
    elif unsafe == 'hardlink':
        os.link(checkout, checkout.with_name('link'))
    elif unsafe == 'permissions':
        checkout.chmod(0o640)
    elif unsafe == 'duplicate':
        checkout.write_bytes(checkout.read_bytes() + b"\nexport 'CHAT_ID'=123\n")
    elif unsafe == 'conflict':
        checkout.write_bytes(checkout.read_bytes() + b'\nTELEGRAM_OTHER=secret\n')
        before = service_setup._provider(checkout)
    elif unsafe == 'modified':
        checkout.write_bytes(checkout.read_bytes() + b'\nNEW=secret\n')
    else:
        settings.update(ZENODO_ACCESS_TOKEN='bad')
    original = checkout.read_bytes()
    with pytest.raises(SetupProblem) as caught:
        telegram_checkout.install(path, before, settings)
    assert 'secret' not in str(caught.value)
    assert original == checkout.read_bytes()


@pytest.mark.parametrize('failure', ['concurrent', 'fsync', 'replace'])
def test_checkout_publication_failure_keeps_current_file(checkout, monkeypatch, failure):
    original = checkout.read_bytes()
    before = service_setup._provider(checkout)

    def fail(*_):
        raise OSError('simulated failure')

    if failure == 'concurrent':
        new = original + b'\n# concurrent edit\n'
        monkeypatch.setattr(os, 'fsync', lambda _: checkout.write_bytes(new))
    else:
        new = original
        monkeypatch.setattr(os, failure, fail)
    with pytest.raises((SetupProblem, OSError)):
        telegram_checkout.install(checkout, before, REGISTRATION)
    assert checkout.read_bytes() == new
    assert list(checkout.parent.iterdir()) == [checkout]
