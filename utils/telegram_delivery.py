"""Inspect and run durable Telegram delivery without starting an experiment.

Status, logs and legacy-audit never send messages. Retry schedules retained work;
serve is the explicit long-lived local sender or remote-producer transfer service.
"""

from __future__ import annotations

import argparse
import base64
from collections import Counter
import json
import os
from pathlib import Path
import signal
import threading
import time
import uuid
from typing import Any

from utils import telegram_diagnostics as diagnostics
from utils import telegram_queue


def _credentials() -> tuple[str, str]:
    token, chat = os.environ.get('TELEGRAM_API_KEY'), os.environ.get('CHAT_ID')
    if not token or not chat:
        raise ValueError('TELEGRAM_API_KEY and CHAT_ID are required; provide environment or explicit --env-file')
    return token, chat


def _owned_process(lock_path: str) -> bool:
    if not Path(lock_path).exists():
        return False
    with telegram_queue.locked(lock_path, blocking=False) as lease:
        return lease is None


def queue_status(token: str, chat_id: str) -> dict[str, Any]:
    """Read redacted event/part summaries; no payloads, bot credentials or API calls."""
    from utils.telegram_relay import relay_configured

    path, lock_path = telegram_queue.queue_paths(token, chat_id)
    with telegram_queue.locked(lock_path):
        records = telegram_queue.read_queue(path)
    now = time.time()
    events = []
    counts: Counter[str] = Counter()
    by_origin: Counter[str] = Counter()
    pending_ages = []
    for record in records:
        status = record.get('status', 'pending')
        counts[status] += 1
        if status == 'cooldown':
            continue
        context = record.get('context') or {}
        origin = str(context.get('producer', record.get('host', 'unknown')))
        run = str(context.get('execution_id') or record.get('stream_id') or 'unknown')
        by_origin[f'{origin}/{run}/{status}'] += 1
        if status not in {'delivered', 'relay_accepted'}:
            pending_ages.append(max(0.0, now - float(record.get('created_at', now))))
        events.append(
            {
                'item_id': record.get('item_id'),
                'event_id': record.get('event_id'),
                'status': status,
                'origin': origin,
                'run': run,
                'created_at': record.get('created_at'),
                'attempts': record.get('attempts', 0),
                'next_attempt_at': record.get('next_attempt_at'),
                'last_error': record.get('last_error'),
                'ambiguous_attempts': record.get('ambiguous_attempts', 0),
                'relay_receipt': record.get('relay_receipt'),
                'parts': [
                    {'index': index, 'status': part.get('status'), 'acknowledgement': part.get('acknowledgement')}
                    for index, part in enumerate(record.get('parts', []))
                ],
            }
        )
    from utils import telegram_peers

    peer_status = {}
    settings = telegram_queue.environment()
    if telegram_peers.PEER in settings:
        try:
            telegram_peers.resolve(settings)
            peer_status = {'peer_route': 'pinned'}
        except ConnectionError:
            peer_status = {'peer_route': 'waiting', 'action': telegram_peers.WAITING}
    authority_path, _ = telegram_queue.authority_paths(token, chat_id)
    controls = telegram_queue.read_queue(authority_path)
    control = controls[0] if controls else {}
    return {
        **peer_status,
        'bot_not_before': control.get('bot_not_before', 0),
        'chat_not_before': control.get('chats', {}),
        'credential_blocked': bool(control.get('credential_blocked')),
        'role': 'producer' if relay_configured() else 'local',
        'counts': dict(counts),
        'by_origin_run_status': dict(by_origin),
        'oldest_pending_age_seconds': max(pending_ages, default=None),
        'service_running': _owned_process(path + '.service.lock'),
        'worker_running': _owned_process(path + '.worker.lock'),
        'events': events,
        'delivery_semantics': 'relay_accepted is durable handoff; delivered requires Telegram confirmation',
    }


def retry_queued(token: str, chat_id: str, identity: str, *, credentials_repaired: bool = False) -> int:
    """Retry only one existing event, preserving every confirmed part acknowledgement."""
    path, lock_path = telegram_queue.queue_paths(token, chat_id)
    authority, permit = telegram_queue.authority_paths(token, chat_id)
    changed = 0
    with telegram_queue.locked(permit, blocking=False) as owner:
        if owner is None:
            raise ValueError('outbound request active; retry after it completes')
        with telegram_queue.locked(lock_path):
            records = telegram_queue.read_queue(path)
            for record in records:
                if identity not in (record.get('item_id'), record.get('event_id')):
                    continue
                if record.get('status') in {'delivered', 'relay_accepted', 'sending'}:
                    raise ValueError('confirmed, sending or relay-accepted event cannot be locally replayed')
                record.update(
                    status='pending', next_attempt_at=0, manual_retry_count=int(record.get('manual_retry_count', 0)) + 1
                )
                changed += 1
            if not changed:
                raise ValueError('event identity not found')
            telegram_queue.write_queue(path, records)
        if credentials_repaired:
            controls = telegram_queue.read_queue(authority)
            for control in controls:
                control.pop('credential_blocked', None)
            telegram_queue.write_queue(authority, controls)
    return changed


def quarantine_corruption(token: str, chat_id: str) -> dict[str, Any]:
    """Archive exact bytes and explicitly quarantine bad lines; preserve valid record order."""
    path, lock_path = telegram_queue.queue_paths(token, chat_id)
    _, permit = telegram_queue.authority_paths(token, chat_id)
    with telegram_queue.locked(permit, blocking=False) as owner:
        if owner is None:
            raise ValueError('outbound request active; repair after it completes')
        with telegram_queue.locked(lock_path):
            descriptor = telegram_queue._open_private(path, os.O_RDONLY)
            with os.fdopen(descriptor, 'rb') as source:
                original = source.read()
            valid = []
            quarantined = []
            for index, line in enumerate(original.splitlines(keepends=True), start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        raise ValueError('record must be an object')
                    import math

                    if not math.isfinite(float(record.get('next_attempt_at', 0) or 0)):
                        raise ValueError('invalid retry timestamp')
                    telegram_queue.validate_pending_record(record)
                    valid.append(record)
                except (ValueError, UnicodeError, TypeError) as error:
                    quarantined.append(
                        {
                            'line': index,
                            'reason': type(error).__name__,
                            'original_base64': base64.b64encode(line).decode('ascii'),
                        }
                    )
            if not quarantined:
                return {'valid_records': len(valid), 'quarantined_records': 0, 'changed': False}
            suffix = uuid.uuid4().hex
            archive = path + '.corrupt-' + suffix + '.original'
            descriptor = telegram_queue._open_private(archive, os.O_WRONLY | os.O_CREAT | os.O_EXCL)
            with os.fdopen(descriptor, 'wb') as destination:
                destination.write(original)
                destination.flush()
                os.fsync(destination.fileno())
            telegram_queue._sync_directory(archive)
            evidence = path + '.quarantine-' + suffix + '.jsonl'
            telegram_queue.write_queue(evidence, quarantined)
            telegram_queue.write_queue(path, valid)
            return {
                'valid_records': len(valid),
                'quarantined_records': len(quarantined),
                'changed': True,
                'archive': archive,
                'quarantine': evidence,
            }


def _relay_retry(identity: str) -> dict[str, Any]:
    from urllib.parse import quote
    from urllib.request import Request
    from utils.telegram_relay import _client_settings, _open_request

    url, producer, secret, context = _client_settings()
    request = Request(
        url + '/v1/events/' + quote(identity, safe='') + '/retry',
        data=b'',
        method='POST',
        headers={'Authorization': 'Bearer ' + secret, 'X-Producer-ID': producer},
    )
    with _open_request(request, context) as response:
        return json.loads(response.read(8192))


def serve(token: str, chat_id: str, role: str) -> int:
    """Reconcile durable work after worker/producer exit, with interruptible bounded waits."""
    from telegram_bot import TelegramBot, drain_telegram_queue
    from utils.telegram_relay import relay_configured

    if relay_configured() != (role == 'producer'):
        raise ValueError('service role conflicts with relay configuration')
    path, _ = telegram_queue.queue_paths(token, chat_id)
    stop = threading.Event()
    previous = {signum: signal.signal(signum, lambda *_: stop.set()) for signum in (signal.SIGTERM, signal.SIGINT)}
    try:
        with telegram_queue.locked(path + '.service.lock', blocking=False) as owner:
            if owner is None:
                raise ValueError('this queue already has an active delivery service')
            bot = TelegramBot(env_file=os.devnull)
            while not stop.is_set():
                try:
                    acquired = drain_telegram_queue(bot)
                    deadline = telegram_queue.next_due(token, chat_id)
                    delay = 5.0 if deadline is None else max(0.05, min(5.0, deadline - time.time()))
                    if acquired is False:
                        delay = max(0.5, delay)
                except (OSError, ValueError, RuntimeError) as error:
                    print(
                        f'Telegram delivery service deferred ({type(error).__name__}); durable records retained',
                        flush=True,
                    )
                    delay = 5.0
                stop.wait(delay)
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', help='explicit private dotenv file; existing environment takes precedence')
    subparsers = parser.add_subparsers(dest='command', required=True)
    subparsers.add_parser('status', help='read redacted queue and process health')
    subparsers.add_parser('logs', help='read retained per-event state and errors; no Telegram sends')
    subparsers.add_parser('quarantine', help='explicitly archive corrupt queue and preserve malformed-line evidence')
    subparsers.add_parser('legacy-audit', help='read surviving legacy queue; never migrate or replay it')
    retry = subparsers.add_parser('retry', help='schedule one retained event; does not send by itself')
    retry.add_argument('identity', help='local item/event ID; original item ID when using --relay')
    retry.add_argument('--relay', action='store_true', help='request retry from the configured relay')
    retry.add_argument('--credentials-repaired', action='store_true', help='clear explicit local credential block')
    service = subparsers.add_parser('serve', help='run a persistent delivery process')
    service.add_argument('--role', choices=('local', 'producer'), required=True)
    args = parser.parse_args(argv)
    try:
        if args.env_file:
            from dotenv import load_dotenv
            from utils import service_setup, telegram_election, telegram_peers
            from utils.telegram_relay import _private_text

            _private_text(args.env_file)
            source = Path(args.env_file).absolute()
            settings = service_setup._provider(source)
            if telegram_election.MARKERS.intersection(settings) or telegram_peers.is_seed(settings):
                if source.name != '.env' or any(
                    name == 'CHAT_ID' or name.startswith(('TELEGRAM_', 'DDOS_TELEGRAM_')) for name in os.environ
                ):
                    raise ValueError('select the enrolled checkout without conflicting shell credentials')
                config = Path(os.environ.get('XDG_CONFIG_HOME', str(Path.home() / '.config')))
                source = dict(service_setup.configured_services(source.parent, config))['producer']
            load_dotenv(source, override=False)
        token, chat = _credentials()
        if args.command in ('status', 'logs'):
            print(json.dumps(queue_status(token, chat), ensure_ascii=True, sort_keys=True, indent=2))
        elif args.command == 'quarantine':
            print(json.dumps(quarantine_corruption(token, chat)))
        elif args.command == 'legacy-audit':
            path, _ = telegram_queue._legacy_paths(token, chat)
            records = telegram_queue.read_queue(path)
            print(
                json.dumps(
                    {
                        'records': len(records),
                        'pending_payloads': sum(bool(r.get('messages')) for r in records),
                        'action': 'read-only audit; coordinate old-producer shutdown before migration',
                    }
                )
            )
        elif args.command == 'retry':
            if args.relay:
                if args.credentials_repaired:
                    raise ValueError('repair authority credentials on the authority host')
                print(json.dumps(_relay_retry(args.identity)))
            else:
                print(
                    json.dumps(
                        {
                            'retried': retry_queued(
                                token, chat, args.identity, credentials_repaired=args.credentials_repaired
                            )
                        }
                    )
                )
        else:
            return serve(token, chat, args.role)
    except diagnostics.SetupProblem as error:
        parser.exit(1, json.dumps(diagnostics.blocked('telegram ' + args.command, error)) + '\n')
    except (OSError, ValueError, KeyError) as error:
        parser.exit(
            1, f'Telegram delivery command failed ({type(error).__name__}); inspect configuration and retained state\n'
        )
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
