"""Real Stacking progress, stream and durable outbox boundaries without delivery."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import sys
import threading
from types import SimpleNamespace

import pytest

import telegram_bot
from Logger import Logger, SAO_PAULO_TIMEZONE_NAME
from training_progress import TrainingProgress
from utils import oom_notifications, resource_reporting, telegram_queue
from utils.stacking import notification_coordinator as notifications
from utils.stacking.run_context import current, encode, scope
from utils.stacking.run_sinks import contextual_streams, owned_thread

IDENTITY = encode(("combined_files", "Original", "original_only", "0.0", "None", "default", "GA Features", "KNN"))


def get_scope():
    """Require the active context in a callback."""
    value = current()
    assert value is not None
    return value


@pytest.fixture
def outbox(tmp_path, monkeypatch):
    """Use a private per-test queue with no Telegram client or dispatcher."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(oom_notifications, "_kick_drainer", lambda *_: None)
    monkeypatch.setattr(telegram_bot, "EXECUTION_ID", "exec-42")
    monkeypatch.setattr(telegram_bot, "RUNNING_CODE", "stacking.py")
    bot = telegram_bot.TelegramBot.__new__(telegram_bot.TelegramBot)
    bot.TELEGRAM_BOT_TOKEN = "123:fixture"
    bot.CHAT_ID = "567"
    path, _ = telegram_bot.resolve_telegram_queue_paths(bot)
    return bot, lambda: telegram_queue.read_queue(path)


def test_pending_plan_notifications_are_run_scoped_and_idempotent(outbox):
    """Deduplicate planning messages within each run and attempt."""
    bot, read = outbox
    body = "Planning combined files evaluation | Dataset: CICDDoS2019 | Attack types: 13"
    with scope(execution_id="exec-42"):
        telegram_bot.send_telegram_message(bot, "Dataset: CICDDoS2019\nExecution ID: exec-42\nExperiment runs: 2, 6")
        for run in (2, 6):
            with scope(run_id=run, phase="planning"):
                for _ in range(2):
                    assert telegram_bot.accept_telegram_message(bot, body, event_id="planning")
        with scope(run_id=6, phase="planning", attempt=2):
            assert telegram_bot.accept_telegram_message(bot, body, event_id="planning")
    records = read()
    assert [record["context"]["run_id"] for record in records] == [0, 2, 6, 6]
    for record, run in zip(records, (0, 2, 6, 6), strict=True):
        text = record["parts"][0]["text"]
        assert text.count("Execution ID:") == 1
        assert "123:fixture" not in text
        if run:
            assert f"Experiment Run: {run}" in text and "PLANNING" in text
        else:
            assert "COORDINATOR" in text and "Experiment Run:" not in text


def test_async_multipart_relay_header_and_retry_identity(outbox):
    """Preserve the escaped header across multipart relay delivery."""
    bot, read = outbox
    body = telegram_bot.escape_markdown_v2("🛰_!." * 2000)
    with scope(execution_id="exec-42", run_id=6, phase="training", identity=IDENTITY, dataset="α_" * 2048):
        asyncio.run(bot.send_long_message(body, chat_id="12345"))
    (record,) = read()
    assert record["chat_id"] == "12345" and len(record["parts"]) > 1
    header = record["messages"][0][: record["context"]["stacking_header_chars"]]
    assert "Experiment Run: 6" in header and "Attempt 1" in header and "KNN" in header
    assert header.count("Dataset:") == 1 and "…" in header and len(header) <= 1024
    texts = [part["text"] for part in record["parts"]]
    assert all(text.startswith(header) and len(text.encode("utf-16-le")) <= 8192 for text in texts)
    assert "".join(text.removeprefix(header) for text in texts) == body
    # Relay authority reconstructs parts only from immutable producer data.
    telegram_queue.enqueue(
        bot.TELEGRAM_BOT_TOKEN,
        bot.CHAT_ID,
        record["messages"],
        context={"authority_handoff": True, "original": record["context"]},
    )
    assert read()[1]["parts"] == record["parts"]


def test_real_logger_interleaves_threads_without_fragment_or_scope_leaks(tmp_path):
    """Keep concurrent log fragments in their originating scopes."""
    barrier = threading.Barrier(2)
    path = tmp_path / "stacking.log"
    logger = Logger(path, timestamp_timezone=SAO_PAULO_TIMEZONE_NAME)

    def write(run):
        with scope(run_id=run, phase="training", identity=IDENTITY):
            sys.stdout.write(f"first-{run}")
            barrier.wait(timeout=5)
            print(f" last-{run}")
            print("line A\nline B", file=sys.stderr)
            assert get_scope().run_id == run

    try:
        with redirect_stdout(logger), redirect_stderr(logger), contextual_streams(), scope(execution_id="exec-42"):
            print("Shared staging")
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(write, (2, 6)))
            with pytest.raises(ValueError), scope(run_id=6), contextual_streams():
                print("cancelled")
                raise ValueError("fixture")
            print("Coordinator restored")
            print('[RUN] {"run_id": 6}')
    finally:
        logger.close()
    assert current() is None
    rows = path.read_text().splitlines()
    assert "COORDINATOR" in rows[0] and "COORDINATOR" in rows[-2]
    for run in (2, 6):
        owned = [line for line in rows if f"[RUN {run}]" in line]
        assert sum("line " in line for line in owned) == 2
        assert any(f"first-{run} last-{run}" in line for line in owned)
    assert json.loads(rows[-1].split("[RUN] ")[1]) == {"run_id": 6}


def test_progress_callbacks_preserve_the_original_fit_across_foreign_threads(outbox):
    """Retain the original fit context in progress callbacks."""
    bot, read = outbox
    stream = StringIO()
    seen = []

    def notify(label, seconds):
        seen.append(get_scope())
        telegram_bot.send_telegram_message(bot, f"ETA: {label}")

    with redirect_stdout(stream), contextual_streams(), ThreadPoolExecutor(max_workers=2) as pool:

        def progress(run):
            with scope(execution_id="exec-42", run_id=run, identity=IDENTITY, phase="training"):
                with TrainingProgress(
                    "GA Features",
                    "KNN",
                    str,
                    total_units=4,
                    unit_label="Stage",
                    local_combination_index=1,
                    local_combination_total=317,
                    report_interval_seconds=1,
                    eta_callback=notify,
                ) as reporter:
                    assert reporter.last_report_time is not None
                    reporter.last_report_time -= 5
                    pool.submit(reporter.report_unit, 1).result(timeout=10)
                    pool.submit(reporter.report_unit, 2).result(timeout=10)

        for run in (2, 6):
            progress(run)
    assert [value.run_id for value in seen] == [2, 6]
    assert [event["context"]["run_id"] for event in read()] == [2, 6]
    for run, row in zip((2, 6), stream.getvalue().splitlines(), strict=True):
        assert f"[RUN {run}]" in row and "[1/317][TRAINING]" in row
        assert "Completed Stages: 1/4" in row and "ETA scope: active fit" in row


def test_owned_threads_capture_run_but_shared_listener_is_independent():
    """Isolate the shared listener from run-specific threads."""
    event = threading.Event()
    observations = {}

    def observe(key):
        observations[key] = (threading.current_thread().name, get_scope().run_id)
        event.set()

    with scope(execution_id="exec-42", run_id=6):
        with TrainingProgress(
            "GA Features",
            "KNN",
            str,
            output_stream=StringIO(),
            report_interval_seconds=0.01,
            heartbeat=True,
            estimated_total_seconds=100,
            eta_callback=lambda *_: observe("progress"),
        ):
            assert event.wait(5)
        monitor = resource_reporting.start_ram_monitor(0.1, lambda: 1.0, lambda *_: observe("ram"))
        resource_reporting.stop_ram_monitor(monitor, lambda: 1.0, 0.1)

        def shared_listener() -> None:
            observe("listener")

        listener = threading.Thread(target=owned_thread(shared_listener, "Telegram", shared=True))
        listener.start()
        listener.join(timeout=5)
    assert observations["progress"][1] == observations["ram"][1] == 6
    assert "R6" in observations["progress"][0] and "R6" in observations["ram"][0]
    assert observations["listener"][1] == 0 and "R6" not in observations["listener"][0]


def test_nested_result_uses_canonical_id_even_when_filtered(outbox):
    """Use the canonical result position after plan filtering."""
    bot, read = outbox
    task = dict(
        global_id=550,
        canonical_total=550,
        total_combinations=495,
        feature_set="GA Features",
        classifier_name="KNN",
        execution_mode="combined_files",
        data_source_label="Original",
        experiment_mode="original_only",
        experiment_run=6,
        augmentation_ratio=None,
        hyperparameters_enabled=False,
        attack_types_combined=["fixture"],
    )
    row = dict(task, model_name="KNN", hyperparameter_mode="Default Hyperparameters")

    def key(*args):
        assert args[4] == ["fixture"]
        return tuple(json.loads(IDENTITY))

    runtime = SimpleNamespace(
        build_resume_cache_key=key,
        resolve_persisted_augmentation_ratio=lambda *a: 0.0,
        build_telegram_combination_header=lambda *a, **k: "KNN",
        resolve_result_metric_float=lambda *a: 0.7,
        calculate_execution_time=lambda *a: "10s",
        TELEGRAM_BOT=bot,
        accept_telegram_message=telegram_bot.accept_telegram_message,
        notify_new_best_result_if_applicable=lambda *a: False,
    )
    delivered: set[int] = set()
    with scope(execution_id="exec-42"):
        assert notifications.send_feature_process_result_notification(
            task, row, "computed", 495, delivered, None, _runtime=runtime
        )
        assert get_scope().run_id == 0
    assert delivered == {550}
    msg = read()[0]["messages"][0]
    assert "Experiment Run: 6" in msg and "550/550" in msg and "495 eligible" in msg and "550/495" not in msg


def test_dataset_header_preserves_training_telemetry(outbox, monkeypatch):
    """Only the dataset field changes in the durable training message."""
    from utils.stacking.run_context import local_message

    bot, read = outbox
    monkeypatch.setattr(telegram_bot, "TELEGRAM_DEVICE_INFO", "host-01")
    body = (
        "[TRAINING START] Started KNN classifier training | Run 6 - GA Features - Default Hyperparameters -"
        " Original Training Data | Local combination: 1/10 | Global combination: 11/100 | Initial ETA: 1m"
        " | Previous Run Duration: 58s | ETA Pending Run Experiments: 12m | Elapsed: 0s"
        " | Estimated Finish Time: 2026-01-02 12:01:00 | ETA scope: remaining experiment | ETA Source: history"
        " | Worker CPU: unavailable | System CPU: 42% | Worker RAM: 1.5 GiB | System RAM: 8/16 GiB (50%)"
        " | Worker CPU Unit: one logical CPU | Worker RAM Unit: RSS"
    )
    prefix = "Execution ID: exec-42 | Experiment Run: 6 | [EVALUATION] | "
    description = "combined_files | GA Features | KNN | default | 0% | Attempt 1 | "
    suffix = description + "host-01 - stacking.py: " + body
    field = "Dataset: Réseau (α)_1 | "
    with scope(execution_id="exec-42", run_id=6, phase="evaluation", dataset="Réseau (α)_1", identity=IDENTITY):
        assert local_message(body) == "[RUN 6][EVALUATION] " + description + body
        assert telegram_bot.accept_telegram_message(bot, body)
    text = read()[0]["parts"][0]["text"]
    escape = telegram_bot.escape_markdown_v2
    assert text.replace(escape(field), "") == escape(prefix + suffix)
    assert text == escape(prefix + field + suffix)


def test_delayed_dataset_headers_restore_nested_scopes(outbox):
    """Interleave equal runs and deliver from captured contexts after exception cleanup."""
    from contextvars import copy_context

    from utils.stacking.run_context import telegram_message

    bot, read = outbox
    assert telegram_message("plain") == "plain"
    with scope(run_id=2, phase="training", dataset="outer"):
        assert telegram_message("plain") == "Experiment Run: 2 | [TRAINING] | plain"
        with scope(identity=IDENTITY):
            first = copy_context()
            with pytest.raises(RuntimeError), scope(dataset="inner|α\nβ\x00γ", attempt=2):
                second = copy_context()
                raise RuntimeError("retry")
            assert get_scope().dataset == "outer"
    for context in (second, first, second):
        assert context.run(telegram_bot.accept_telegram_message, bot, "progress")
    for record, label in zip(read(), ["inner α β γ", "outer", "inner α β γ"], strict=True):
        text = record["parts"][0]["text"]
        assert text.count("Dataset:") == 1
        assert telegram_bot.escape_markdown_v2(f" | Dataset: {label} | combined_files | ") in text
    assert current() is None


@pytest.mark.parametrize("name", ["", "Converted", "attack.csv", "/private/run", r"C:\private\run", None])
def test_unavailable_dataset_never_prints_paths(name):
    """Reject legacy storage references without consulting global configuration."""
    from utils.stacking.run_context import telegram_message

    with scope(run_id=2, dataset=name, identity=IDENTITY):
        assert (
            telegram_message("")
            == "Experiment Run: 2 | Dataset: unavailable | combined_files | GA Features | KNN | default | 0% | Attempt"
            " 1 | "
        )
