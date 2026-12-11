"""Telegram milestone policy is independent from GA terminal output."""

from typing import Any

import genetic_algorithm as ga


def test_hidden_progress_keeps_remote_milestones():
    assert ga.evaluate_telegram_progress_milestone(20, 200, True, False, 10, 0) == (True, 1)
    assert ga.evaluate_telegram_progress_milestone(19, 200, True, False, 10, 0) == (False, 0)
    assert ga.evaluate_telegram_progress_milestone(20, 200, False, False, 10, 0) == (False, 0)
    assert ga.evaluate_telegram_progress_milestone(20, 200, True, False, 0, 0) == (False, 0)


def test_failed_acceptance_does_not_advance_generation_milestone(monkeypatch):
    monkeypatch.setattr(ga, "accept_telegram_message", lambda *a, **kw: False)
    monkeypatch.setattr(ga, "update_global_generation_count", lambda gen: gen)
    args: list[Any] = [20, 200, 19, 0, 0.9, 0.9, 2, True, True, 10, 20, None, "fixture", [], None]
    args.extend([[] for _ in range(7)])
    assert ga.finalize_generation_and_notify(*args) == (20, 0)
    monkeypatch.setattr(ga, "accept_telegram_message", lambda *a, **kw: True)
    assert ga.finalize_generation_and_notify(*args) == (20, 1)


def test_resumable_generation_uses_stable_event_identity(monkeypatch):
    accepted = []

    def accept(*args, **kwargs):
        accepted.append(kwargs)
        return True

    monkeypatch.setattr(ga, "accept_telegram_message", accept)
    monkeypatch.setattr(ga, "update_global_generation_count", lambda gen: gen)
    monkeypatch.setattr(ga, "CONFIG", {"execution": {"resume_progress": True}})
    args: list[Any] = [20, 200, 19, 0, 0.9, 0.9, 2, True, False, 10, 20, None, "fixture", [], None]
    args.extend([[] for _ in range(7)])
    ga.finalize_generation_and_notify(*args)
    ga.finalize_generation_and_notify(*args)
    assert accepted[0] == accepted[1] == {"event_id": "ga-milestone:fixture:10:1", "stream_id": "ga-generation:fixture"}
    monkeypatch.setattr(ga, "CONFIG", {"execution": {"resume_progress": False}})
    ga.finalize_generation_and_notify(*args)
    assert accepted[-1]["event_id"] is None


def test_resumed_block_reuses_durable_acceptance_without_replacing_original_payload(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import telegram_bot
    from utils import oom_notifications, telegram_queue

    monkeypatch.setenv('XDG_STATE_HOME', str(tmp_path / 'state'))
    monkeypatch.setattr(
        telegram_queue, '_legacy_paths', lambda *args: (str(tmp_path / 'legacy.jsonl'), str(tmp_path / 'legacy.lock'))
    )
    monkeypatch.setattr(oom_notifications, '_kick_drainer', lambda *args: None)
    bot = SimpleNamespace(TELEGRAM_BOT_TOKEN='123456:fixture-milestone-token', CHAT_ID='123')
    monkeypatch.setattr(ga, 'TELEGRAM_BOT', bot)
    monkeypatch.setattr(ga, 'CONFIG', {'execution': {'resume_progress': True}})
    monkeypatch.setattr(ga, 'GA_GENERATIONS_COMPLETED', 0)
    for name, value in [
        ('RUNNING_CODE', 'genetic_algorithm.py'),
        ('EXECUTION_ID', 'fixture'),
        ('TELEGRAM_DEVICE_INFO', 'fixture-host'),
    ]:
        monkeypatch.setattr(telegram_bot, name, value)
    args: list[Any] = [20, 200, 19, 0, 0.9, 0.9, 2, True, False, 10, 20, None, 'fixture', [], None]
    args.extend([[] for _ in range(7)])
    assert ga.finalize_generation_and_notify(*args) == (20, 1)
    path, _ = telegram_queue.queue_paths(bot.TELEGRAM_BOT_TOKEN, bot.CHAT_ID)
    original = telegram_queue.read_queue(path)
    assert len(original) == 1
    args[0], args[2], args[3], args[4] = 23, 22, -1, 0.95
    assert ga.finalize_generation_and_notify(*args) == (23, 1)
    assert telegram_queue.read_queue(path) == original
    assert original[0]['event_id'] == 'ga-milestone:fixture:10:1'
    assert 'Generation 20/200' in original[0]['messages'][0]
    args[0], args[2], args[3] = 40, 39, 1
    assert ga.finalize_generation_and_notify(*args) == (40, 2)
    records = telegram_queue.read_queue(path)
    assert [record['event_id'] for record in records] == ['ga-milestone:fixture:10:1', 'ga-milestone:fixture:10:2']
    args[9], args[3] = 5, 0
    assert ga.finalize_generation_and_notify(*args) == (40, 4)
    assert telegram_queue.read_queue(path)[-1]['event_id'] == 'ga-milestone:fixture:5:4'
