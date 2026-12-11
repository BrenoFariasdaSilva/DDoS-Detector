"""Delivery management is read-only by default and retries preserve confirmed parts."""

import json
import os
import subprocess
import sys

import pytest

from utils import telegram_delivery as delivery
from utils import telegram_queue


@pytest.fixture
def isolated_queue(tmp_path, monkeypatch):
    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setenv('TELEGRAM_API_KEY', 'fixture-token')
    monkeypatch.setenv('CHAT_ID', '1')
    monkeypatch.delenv('DDOS_TELEGRAM_RELAY_URL', raising=False)
    telegram_queue.enqueue('fixture-token', '1', ['first', 'second'], event_id='event-one')
    return telegram_queue.queue_paths('fixture-token', '1')[0]


def test_status_has_redacted_health_and_does_not_mutate_records(isolated_queue, capsys):
    before = telegram_queue.read_queue(isolated_queue)
    assert delivery.main(['status']) == 0
    status = json.loads(capsys.readouterr().out)
    assert status['counts'] == {'pending': 1}
    assert status['role'] == 'local'
    assert status['service_running'] is False
    assert status['worker_running'] is False
    assert status['oldest_pending_age_seconds'] >= 0
    assert 'fixture-token' not in json.dumps(status)
    assert 'first' not in json.dumps(status)
    assert telegram_queue.read_queue(isolated_queue) == before


def test_targeted_retry_preserves_confirmed_parts_and_other_events(isolated_queue):
    records = telegram_queue.read_queue(isolated_queue)
    records[0]['parts'] = [
        {'text': 'first', 'status': 'confirmed', 'acknowledgement': {'message_id': 10}},
        {'text': 'second', 'status': 'pending'},
    ]
    records[0].update(status='rejected', next_attempt_at=9999999999)
    telegram_queue.write_queue(isolated_queue, records)
    telegram_queue.enqueue('fixture-token', '1', ['unrelated'], event_id='other')
    unrelated = telegram_queue.read_queue(isolated_queue)[1]
    assert delivery.retry_queued('fixture-token', '1', 'event-one') == 1
    retried = telegram_queue.read_queue(isolated_queue)
    assert retried[0]['status'] == 'pending' and retried[0]['next_attempt_at'] == 0
    assert retried[0]['parts'][0] == records[0]['parts'][0]
    assert retried[1] == unrelated
    with pytest.raises(ValueError, match='not found'):
        delivery.retry_queued('fixture-token', '1', 'missing')


@pytest.mark.parametrize('state', ['delivered', 'relay_accepted'])
def test_retry_cannot_replay_confirmed_or_handed_off_event(isolated_queue, state):
    records = telegram_queue.read_queue(isolated_queue)
    records[0]['status'] = state
    telegram_queue.write_queue(isolated_queue, records)
    with pytest.raises(ValueError, match='cannot be locally replayed'):
        delivery.retry_queued('fixture-token', '1', 'event-one')
    assert telegram_queue.read_queue(isolated_queue) == records


def test_help_and_missing_credentials_have_no_network_or_state_side_effects(tmp_path):
    environment = os.environ.copy()
    environment['XDG_STATE_HOME'] = str(tmp_path / 'absent-state')
    environment.pop('TELEGRAM_API_KEY', None)
    environment.pop('CHAT_ID', None)
    for module in ('utils.telegram_delivery', 'utils.telegram_relay'):
        result = subprocess.run(
            [sys.executable, '-W', 'error', '-m', module, '--help'],
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert result.returncode == 0 and result.stderr == ''
    result = subprocess.run(
        [sys.executable, '-W', 'error', '-m', 'utils.telegram_delivery', 'status'],
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 1
    assert 'ValueError' in result.stderr
    assert not (tmp_path / 'absent-state').exists()


def test_service_refuses_remote_producer_without_relay_before_network(isolated_queue):
    with pytest.raises(ValueError, match='role conflicts'):
        delivery.serve('fixture-token', '1', 'producer')


def test_retry_rejects_active_request_and_inflight_event_without_mutation(isolated_queue):
    _, permit = telegram_queue.authority_paths('fixture-token', '1')
    before = telegram_queue.read_queue(isolated_queue)
    with telegram_queue.locked(permit):
        with pytest.raises(ValueError, match='request active'):
            delivery.retry_queued('fixture-token', '1', 'event-one')
    assert telegram_queue.read_queue(isolated_queue) == before
    before[0]['status'] = 'sending'
    telegram_queue.write_queue(isolated_queue, before)
    with pytest.raises(ValueError, match='sending'):
        delivery.retry_queued('fixture-token', '1', 'event-one')
    assert telegram_queue.read_queue(isolated_queue) == before


def test_credentials_repair_keeps_provider_cooldown(isolated_queue):
    authority, _ = telegram_queue.authority_paths('fixture-token', '1')
    telegram_queue.write_queue(
        authority, [{'bot_not_before': 9999999999, 'chats': {'1': 9999999998}, 'credential_blocked': True}]
    )
    assert delivery.retry_queued('fixture-token', '1', 'event-one', credentials_repaired=True) == 1
    state = telegram_queue.read_queue(authority)[0]
    assert 'credential_blocked' not in state
    assert state['bot_not_before'] == 9999999999 and state['chats']['1'] == 9999999998
    status = delivery.queue_status('fixture-token', '1')
    assert status['bot_not_before'] == 9999999999
    assert status['chat_not_before'] == {'1': 9999999998}


def test_explicit_quarantine_preserves_exact_original_and_valid_duplicate_order(isolated_queue):
    from pathlib import Path
    import base64

    valid = telegram_queue.read_queue(isolated_queue)[0]
    original = json.dumps(valid).encode() + b'\n{bad-json\n' + json.dumps(valid).encode() + b'\n' + b'{"partial":\xff'
    Path(isolated_queue).write_bytes(original)
    with pytest.raises(ValueError, match='corrupt'):
        telegram_queue.read_queue(isolated_queue)
    result = delivery.quarantine_corruption('fixture-token', '1')
    assert result['valid_records'] == 2 and result['quarantined_records'] == 2
    assert Path(result['archive']).read_bytes() == original
    assert telegram_queue.read_queue(isolated_queue) == [valid, valid]
    evidence = telegram_queue.read_queue(result['quarantine'])
    assert [entry['line'] for entry in evidence] == [2, 4]
    assert base64.b64decode(evidence[1]['original_base64']) == b'{"partial":\xff'
    assert Path(result['archive']).stat().st_mode & 0o777 == 0o600


def test_quarantine_write_failure_keeps_corrupt_original(isolated_queue, monkeypatch):
    from pathlib import Path

    original = b'{"partial":'
    Path(isolated_queue).write_bytes(original)
    write = telegram_queue.write_queue

    def full_disk(path, records):
        if path == isolated_queue:
            raise OSError('simulated full disk before atomic replacement')
        write(path, records)

    monkeypatch.setattr(telegram_queue, 'write_queue', full_disk)
    with pytest.raises(OSError, match='full disk'):
        delivery.quarantine_corruption('fixture-token', '1')
    assert Path(isolated_queue).read_bytes() == original
    assert len(list(Path(isolated_queue).parent.glob('*.original'))) == 1


def test_idle_service_owns_one_role_and_stops_on_sigterm_without_network(tmp_path):
    from pathlib import Path
    import time

    environment = os.environ.copy()
    environment['XDG_STATE_HOME'] = str(tmp_path / 'service-state')
    environment['TELEGRAM_API_KEY'] = '100000:fixture-not-a-real-token'
    environment['CHAT_ID'] = '1'
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    environment['PTB_TIMEDELTA'] = 'true'
    environment.pop('DDOS_TELEGRAM_RELAY_URL', None)
    service = subprocess.Popen(
        [sys.executable, '-W', 'error', '-m', 'utils.telegram_delivery', 'serve', '--role', 'local'],
        cwd=tmp_path,
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 10
        observed = None
        while time.monotonic() < deadline:
            result = subprocess.run(
                [sys.executable, '-W', 'error', '-m', 'utils.telegram_delivery', 'status'],
                cwd=tmp_path,
                env=environment,
                capture_output=True,
                text=True,
                timeout=10,
            )
            assert result.returncode == 0 and result.stderr == ''
            observed = json.loads(result.stdout)
            if observed['service_running']:
                break
            time.sleep(0.05)
        assert observed is not None and observed['service_running']
        contender = subprocess.run(
            [sys.executable, '-W', 'error', '-m', 'utils.telegram_delivery', 'serve', '--role', 'local'],
            cwd=tmp_path,
            env=environment,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert contender.returncode == 1
    finally:
        service.terminate()
        stdout, stderr = service.communicate(timeout=10)
    assert service.returncode == 0, stdout + stderr
    assert stdout == '' and stderr == ''
    result = subprocess.run(
        [sys.executable, '-W', 'error', '-m', 'utils.telegram_delivery', 'status'],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0 and result.stderr == ''
    assert json.loads(result.stdout)['service_running'] is False


def test_status_groups_relay_records_by_retained_stream_when_execution_context_is_empty(isolated_queue):
    telegram_queue.enqueue(
        'fixture-token',
        '1',
        ['relay event'],
        event_id='relay-event',
        stream_id='host-b:stacking:run-7',
        context={'producer': 'host-b', 'execution_id': None},
    )
    status = delivery.queue_status('fixture-token', '1')
    assert status['by_origin_run_status']['host-b/host-b:stacking:run-7/pending'] == 1
    event = next(record for record in status['events'] if record['event_id'] == 'relay-event')
    assert event['run'] == 'host-b:stacking:run-7'
