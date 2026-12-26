"""Operator guidance for registration and service setup. Never render private inputs."""

from __future__ import annotations

import errno
import http.client
import socket
import sqlite3
import ssl
import subprocess
from typing import Any

from utils.boot_backend import BackendError

ENDPOINTS = 'Check DDOS_TELEGRAM_REGISTRY for one to eight HTTPS URLs with an explicit port and /owner path.'
REGISTRY_CREDENTIALS = (
    'Match DDOS_TELEGRAM_REGISTRY_BEARER and DDOS_TELEGRAM_REGISTRY_CERT to the same prepared registry.'
)
OWNERSHIP = (
    'Restore the matching bot, chat, authorized users, certificate and original ownership state. Do not start a second'
    ' registry.'
)
ROUTING = (
    'Check for conflicting Telegram routing or explicit role files. Preserve existing ownership and unrelated .env'
    ' settings.'
)
CREDENTIALS = 'Check TELEGRAM_API_KEY and the numeric CHAT_ID in the private provider.'
SENDERS = 'Check DDOS_TELEGRAM_AUTHORIZED_USERS for comma-separated positive numeric sender IDs.'
PROVIDER = 'Check the private provider for valid KEY=value assignments, canonical paths and file size.'
IDENTITY = (
    'Verify the original producer identity directory is owned by this account, mode 0700 and free of symlinks. Preserve'
    ' its identity file.'
)
CONFIG = 'Check config.yaml syntax, telegram.enabled and recovery backend choices.'
ROLE = 'Review docs/telegram-delivery.md and the existing private role settings before retrying.'


class SetupProblem(ValueError):
    """Use only fixed, public descriptions and actions at the point of failure."""

    def __init__(self, detail: str, action: str):
        super().__init__(detail)
        self.detail = detail
        self.action = action


def transport_failure(error: Exception) -> str:
    """Classify an attempt without retaining exceptions, addresses or HTTP content."""
    if isinstance(error, ssl.SSLCertVerificationError):
        return 'certificate verification failed'
    if isinstance(error, ssl.SSLError):
        return 'TLS handshake or transport failed'
    if isinstance(error, socket.gaierror):
        return 'name resolution failed'
    if isinstance(error, TimeoutError):
        return 'timeout'
    if isinstance(error, ConnectionRefusedError):
        return 'connection refused'
    if isinstance(error, PermissionError):
        return 'connection denied locally'
    if isinstance(error, OSError) and error.errno in (errno.ENETUNREACH, errno.EHOSTUNREACH):
        return 'no route to host'
    if isinstance(error, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
        return 'connection interrupted'
    if isinstance(error, http.client.HTTPException):
        return 'invalid HTTP response'
    return 'network error'


_TLS_FAILURES = {'certificate verification failed', 'TLS handshake or transport failed'}


class RegistryUnavailable(ConnectionError):
    """All configured endpoints failed. Preserve the existing ConnectionError contract."""

    def __init__(self, writing: bool, failures: list[str]):
        super().__init__('first enrollment requires the trusted registration host')
        self.operation = 'claim owner' if writing else 'read owner'
        self.failures = failures


def rejected(status: int) -> SetupProblem:
    if status in (401, 403):
        return SetupProblem(
            f'registry refused authentication (HTTP {status})',
            'Compare DDOS_TELEGRAM_REGISTRY_BEARER with the prepared registry on both hosts. Retry make'
            ' services-setup on the joining host.',
        )
    if status == 400:
        return SetupProblem(
            'registry refused the ownership claim (HTTP 400)',
            'Verify the bot, chat, authorized users and certificate match the prepared group. Preserve the candidate.',
        )
    if status == 503:
        return SetupProblem(
            'registry refused the request because storage is unavailable (HTTP 503)',
            'Check registry.sqlite3 access, locks and disk space on the registration host. Preserve the database.',
        )
    return SetupProblem(
        f'registry refused the operation with an unexpected HTTP response (HTTP {status})',
        'Verify DDOS_TELEGRAM_REGISTRY points to the prepared HTTPS /owner endpoint. Check the registry terminal.',
    )


def _connection_report(error: RegistryUnavailable) -> dict[str, Any]:
    failures = error.failures
    steps = []
    if error.operation == 'claim owner':
        steps.append('The claim may already have committed. Do not create another registry or elect a replacement.')
    if _TLS_FAILURES.intersection(failures):
        steps.append('Verify DDOS_TELEGRAM_REGISTRY_CERT, endpoint names, certificate expiry and clocks on both hosts.')
    if set(failures) - _TLS_FAILURES:
        steps.append(
            'On the prepared registration host, run make telegram-registry if stopped and keep it running during'
            ' enrollment.'
        )
        steps.append(
            'If already running, check DDOS_TELEGRAM_REGISTRY in .env, routing, VPN and firewall access to the'
            ' configured port.'
        )
    steps.append('Keep the same registry and candidate state. Retry make services-setup on this host.')
    return {
        'stage': 'telegram registration',
        'reason': 'ConnectionError',
        'operation': error.operation,
        'detail': 'No configured registry endpoint completed the request.',
        'attempts': [{'endpoint': i, 'failure': failure} for i, failure in enumerate(failures, 1)],
        'action': ' '.join(steps),
    }


def blocked(stage: str, error: Exception) -> dict[str, Any]:
    """Keep the JSON contract and show the failed stage even for unexpected exceptions."""
    report: dict[str, Any] = {'status': 'BLOCKED', 'stage': stage, 'reason': type(error).__name__}
    if isinstance(error, RegistryUnavailable):
        return {**report, **_connection_report(error)}
    if isinstance(error, SetupProblem):
        return {**report, 'reason': 'ValueError', 'detail': error.detail, 'action': error.action}
    if isinstance(error, BackendError):
        report['reason'] = str(error)
        action = 'Check systemctl --user is-system-running, loginctl show-user "$USER" -p Linger and the user journal.'
    elif isinstance(error, sqlite3.Error):
        action = 'Check the existing database, ownership, free space and locks. Do not replace or reset the database.'
    elif (
        isinstance(error, (subprocess.CalledProcessError, subprocess.TimeoutExpired))
        and error.cmd
        and error.cmd[0] == 'openssl'
    ) or (isinstance(error, FileNotFoundError) and error.filename == 'openssl'):
        action = 'Check OpenSSL availability, support for req -addext and private storage permissions.'
    elif isinstance(error, FileNotFoundError) and stage.startswith('registry'):
        if error.filename and str(error.filename).endswith('/.env'):
            action = 'Restore the repository .env with the matching Telegram settings and mode 0600.'
        else:
            action = (
                'Check relay.crt, relay.key and registry.sqlite3 on the prepared host. Restore matching state. Do not'
                ' recreate an existing registry.'
            )
    elif isinstance(error, PermissionError):
        action = 'Check ownership and access to the checkout .env and private service state under this account.'
    elif isinstance(error, OSError) and error.errno == errno.EADDRINUSE:
        if stage == 'registry serve':
            action = (
                'The registry port is busy. Check for an existing listener with lsof -iTCP -sTCP:LISTEN. Reuse the same'
                ' prepared registry.'
            )
        else:
            action = (
                'The saved relay port is busy. Inspect ss -ltn and restore availability before retrying make'
                ' services-setup. Keep the candidate state.'
            )
    elif isinstance(error, OSError) and error.errno == errno.EADDRNOTAVAIL:
        action = 'Restore the saved private address on this host. Check the active network or VPN before retrying.'
    elif isinstance(error, ssl.SSLError):
        action = 'Check the TLS certificate and matching private key, file permissions and validity dates.'
    elif stage == 'configuration':
        action = 'Check config.yaml syntax, telegram.enabled, recovery backend choices and absolute XDG_CONFIG_HOME.'
    elif stage.startswith('registry'):
        action = (
            'Check the private checkout .env, registration settings, prepared TLS files and active private interfaces.'
        )
    elif stage.startswith('boot'):
        action = 'Check make boot-recovery-status and the configured user service backend. Preserve recovery state.'
    else:
        action = (
            'Check the checkout .env and private Telegram role files for conflicting settings or changed state. See'
            ' docs/telegram-delivery.md.'
        )
    return {**report, 'action': action}
