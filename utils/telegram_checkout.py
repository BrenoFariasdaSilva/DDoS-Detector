"""Atomically install Telegram registration settings in a private checkout."""

from __future__ import annotations

from io import StringIO
import os
from pathlib import Path
import re
import stat
import tempfile

from dotenv.parser import parse_stream

from utils import telegram_diagnostics as diagnostics
from utils import telegram_election, telegram_queue, telegram_setup

_CHANGED = 'The checkout .env changed during preparation. Inspect the edits and retry with the same registry.'


def _revision(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    if (
        not path.is_absolute()
        or path.resolve() != path
        or not stat.S_ISREG(info.st_mode)
        or stat.S_IMODE(info.st_mode) != 0o600
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
    ):
        raise diagnostics.SetupProblem(
            'unsafe checkout .env',
            'Use an owned, mode 0600 regular file without symbolic or hard links.',
        )
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _replace_value(binding: str, value: str) -> str:
    """Keep the export prefix, indentation, quoting, inline comment and original line ending."""
    assignment, _, raw = binding.partition('=')
    padding = raw[: len(raw) - len(raw.lstrip(' \t'))]
    raw = raw[len(padding) :]
    if raw.startswith(("'", '"')):
        quote = raw[0]
        end = re.search(r'(?<!\\)' + quote, raw[1:])
        if not end:
            raise diagnostics.SetupProblem('ambiguous quoted registration setting', diagnostics.PROVIDER)
        return assignment + '=' + padding + quote + value + raw[1 + end.start() :]
    previous = re.split(r'\s+#', raw, maxsplit=1)[0].rstrip()
    return assignment + '=' + padding + value + raw[len(previous) :]


def _rewrite(text: str, registration: dict[str, str]) -> str:
    newline = re.search(r'\r\n|\r|\n', text)
    ending = newline.group() if newline else '\n'
    remaining = registration.copy()
    parts = []
    for entry in parse_stream(StringIO(text)):
        original = entry.original.string
        if entry.key in registration:
            if entry.key not in remaining:
                raise diagnostics.SetupProblem(
                    'duplicate Telegram setting in checkout .env',
                    'Keep one assignment per Telegram setting and retry with the same registry.',
                )
            replacement = remaining.pop(entry.key)
            if entry.value != replacement:
                original = _replace_value(original, replacement)
        parts.append(original)
    if remaining:
        if text and not text.endswith(('\r', '\n')):
            parts.append(ending)
        parts.extend(f'{key}={value}{ending}' for key, value in remaining.items())
    return ''.join(parts)


def install(path: Path, expected: dict[str, str], registration: dict[str, str], *, preview: bool = False) -> None:
    """Publish a verified replacement under the caller's registry lock, or leave the checkout untouched."""
    from utils.service_setup import _provider

    revision = _revision(path)
    if _provider(path) != expected:
        raise diagnostics.SetupProblem('checkout settings changed', _CHANGED)
    if telegram_election.registration_settings({**expected, **registration}) != registration:
        raise diagnostics.SetupProblem('unexpected transfer fields', diagnostics.ROUTING)
    telegram_setup._environment(registration)
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), 'rb') as source:
        original = source.read().decode('utf-8')
    updated = _rewrite(original, registration)
    if _revision(path) != revision:
        raise diagnostics.SetupProblem('checkout modified during read', _CHANGED)
    if updated == original:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.env.registry-', delete=False) as output:
        pending = Path(output.name)
        try:
            os.fchmod(output.fileno(), 0o600)
            output.write(updated.encode('utf-8'))
            output.flush()
            os.fsync(output.fileno())
            values = _provider(pending)
            if values != {**expected, **registration}:
                raise diagnostics.SetupProblem('checkout update did not validate', diagnostics.ROUTING)
            if _revision(path) != revision:
                raise diagnostics.SetupProblem('checkout modified during write', _CHANGED)
            if preview:
                return
            os.replace(pending, path)
            telegram_queue._sync_directory(path)
        finally:
            pending.unlink(missing_ok=True)
