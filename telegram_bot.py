"""
================================================================================
Telegram Bot Notification Module (telegram_bot.py)
================================================================================
Author      : Breno Farias da Silva
Created     : 2025-11-25
Description :
    This module provides a TelegramBot class for sending notifications via a
    Telegram bot. It loads configuration from a .env file, including the bot
    token and chat ID. It supports sending multiple messages and handles long
    messages by splitting them into parts to comply with Telegram's 4096
    character limit.

    Key features include:
        - Loading configuration from .env file
        - Sending messages to a specified Telegram chat
        - Durable local acceptance and authenticated cross-host relay handoff
        - Handling long messages with persisted per-part acknowledgements
        - Error handling for message sending failures
        - Integration with sound notification system (optional)

Usage:
    As a module:
        from telegram_bot import TelegramBot
        bot = TelegramBot()
        asyncio.run(bot.send_messages(["Hello", "World"]))

    Standalone:
        1. Create a .env file in the project root with TELEGRAM_API_KEY and CHAT_ID.
        2. Install dependencies: pip install python-telegram-bot python-dotenv
        3. Explicitly queue a test: $ python telegram_bot.py --send-test
        4. Outputs are sent to the Telegram chat specified in .env.

Outputs:
    - Private durable outbox records and independently dispatched Telegram messages

TODOs:
    - Add support for sending images or files

Dependencies:
    - Python >= 3.8
    - python-telegram-bot
    - python-dotenv
    - colorama

Assumptions & Notes:
    - .env file must be present with TELEGRAM_API_KEY and CHAT_ID
    - Bot must be added to the chat and have send message permissions
    - Sound notification is optional and follows project conventions
"""

if __name__ in {"__main__", "__mp_main__"}:
    try:
        from setproctitle import setproctitle

        setproctitle(f"DDoS-{__file__.rsplit('/', 1)[-1].rsplit('.', 1)[0]}")
    except ImportError:
        pass


from utils import notification_context, runtime_logging, telegram_queue
from utils.stacking import run_context, run_sinks
from utils.telegram_control_client import SharedControl
import atexit  # For playing a sound when the program finishes
import argparse
import asyncio  # For asynchronous operations
import hashlib  # For non-secret local Telegram lock and bus names
import json  # For process-local inbound message fan-out
import logging
import math  # Validate provider retry deadlines before persisting them.
import os  # For environment variables and file operations
import platform  # For getting the operating system name
import random  # Retry jitter is independent of scientific random generators.
import re
import queue  # For thread-safe inbound Telegram message delivery
import socket  # For getting the local IP address
import sys  # For system-level hooks and excepthook manipulation
import tempfile  # For per-machine Telegram polling lock and message bus paths
import threading  # For non-blocking inbound Telegram polling
import time  # For bounded local polling-lock takeover retries
import traceback  # For formatting and printing exception tracebacks
import uuid  # Stable queue identities survive concurrent producer appends.
from typing import Any  # For narrow queue item annotations
from colorama import Style  # For coloring the terminal
from dotenv import load_dotenv  # For loading .env file
from telegram import Bot  # For Telegram bot operations
from telegram.error import BadRequest, Forbidden, InvalidToken, RetryAfter  # For handling Telegram errors

# Telegram Configuration:
TELEGRAM_DEVICE_INFO = ""  # Device info for Telegram messages, set by calling script
RUNNING_CODE = ""  # Name of the running script, set by calling script
EXECUTION_ID = ""  # Stable top-level execution ID, set by calling script when available
TELEGRAM_BOT: "TelegramBot | None" = None  # Optional module-level TelegramBot instance usable by the global handler
TELEGRAM_QUEUE_RETRY_BASE_SECONDS = 5.0  # Base delay for retryable Telegram delivery failures
TELEGRAM_QUEUE_RETRY_MAX_SECONDS = 300.0  # Maximum retry delay for retryable Telegram delivery failures
TELEGRAM_QUEUE_RATE_LIMIT_MAX_SLEEP_SECONDS = 60.0  # Maximum in-lock sleep for Telegram RetryAfter handling
TELEGRAM_QUEUE_RATE_LIMIT_ATTEMPTS = 3  # Immediate RetryAfter retries before returning work to the queue


class _TransportLogFilter(logging.Filter):
    """Remove credential-bearing URLs before dependency records reach any handler."""

    def filter(self, record):
        message = record.getMessage()
        message = re.sub(r"(/bot)[^/\s\"']+", r"\1[redacted]", message)
        record.msg, record.args = message, ()
        return True


def _redact_transport_logs() -> None:
    for name in ('httpx', 'httpcore.connection', 'httpcore.http11', 'httpcore.http2', 'telegram._bot'):
        logger = logging.getLogger(name)
        if not any(isinstance(item, _TransportLogFilter) for item in logger.filters):
            logger.addFilter(_TransportLogFilter())


# Macros:
class BackgroundColors:  # Colors for the terminal
    CYAN = "\033[96m"  # Cyan
    GREEN = "\033[92m"  # Green
    YELLOW = "\033[93m"  # Yellow
    RED = "\033[91m"  # Red
    BOLD = "\033[1m"  # Bold
    UNDERLINE = "\033[4m"  # Underline
    CLEAR_TERMINAL = "\033[H\033[J"  # Clear the terminal


# Execution Constants:
VERBOSE = False  # Set to True to output verbose messages

# Sound Constants:
SOUND_COMMANDS = {
    "Darwin": "afplay",
    "Linux": "aplay",
    "Windows": "start",
}  # The commands to play a sound for each operating system
SOUND_FILE = "./.assets/Sounds/NotificationSound.wav"  # The path to the sound file

# RUN_FUNCTIONS:
RUN_FUNCTIONS = {
    "Play Sound": True,  # Set to True to play a sound when the program finishes
}


class TelegramBot:
    """
    A class for sending notifications via Telegram bot.
    """

    def __init__(self, env_file=None):
        """
        Initialize the TelegramBot.

        :param env_file: Path to the .env file (optional, defaults to .env in current directory)
        """

        env_path = env_file if env_file else ".env"  # Determine the .env file path
        self.TELEGRAM_BOT_TOKEN = None  # Default token state when configuration is missing
        self.CHAT_ID = None  # Default chat state when configuration is missing
        self.bot = None  # Default bot state before successful initialization
        self.inbound_messages: queue.Queue[Any] = (
            queue.Queue()
        )  # Store validated inbound messages for application-owned consumers
        self._shared_control: SharedControl | None = None
        self._control_mode = 'blocked'
        self._inbound_listener_thread = None  # Holds the single listener thread owned by this bot instance
        self._inbound_listener_stop_event = threading.Event()  # Signals the listener loop to stop
        self._inbound_listener_lock = threading.Lock()  # Prevents duplicate listener startup in one process
        self._inbound_listener_callback = None  # Optional application callback for validated inbound messages
        self._inbound_listener_owner_pid = None  # Tracks the process that owns the active listener
        self._last_inbound_update_id = None  # Deduplicates repeated Telegram API responses
        self._inbound_lock_file = None  # Holds the per-machine getUpdates ownership lock.
        self._inbound_lock_path = None  # Path to the per-machine getUpdates ownership lock.
        self._inbound_bus_path = None  # Path to the local validated-message fan-out bus.
        self._inbound_bus_offset = 0  # Current read offset in the local fan-out bus.
        self._inbound_bus_seen_update_ids = set()  # Deduplicate messages read from local fan-out.
        self._last_inbound_lock_attempt_time = 0.0  # Bound local polling-lock takeover retries.
        self._inbound_poll_timeout_seconds = 10  # Preserve listener settings for later local ownership takeover.
        self._inbound_retry_delay_seconds = 5  # Preserve listener settings for later local ownership takeover.

        if verify_filepath_exists(env_path):
            load_dotenv(env_path)  # Preserve environment precedence over an available private provider.
        elif env_file is not None or not (os.getenv("TELEGRAM_API_KEY") and os.getenv("CHAT_ID")):
            print(
                f"{BackgroundColors.RED}Error: {BackgroundColors.CYAN}.env{BackgroundColors.RED} file not found at"
                f" {env_path}.{Style.RESET_ALL}"
            )
            return

        self.TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_API_KEY")  # Get the Telegram bot token
        self.CHAT_ID = os.getenv("CHAT_ID")  # Get the chat ID
        self._control_bot_token = os.getenv("DDOS_TELEGRAM_CONTROL_API_KEY")

        self._control_mode = self._resolve_control_mode()

        missing_vars = []  # List to track missing variables
        if not self.TELEGRAM_BOT_TOKEN:  # If TELEGRAM_API_KEY is missing
            missing_vars.append("TELEGRAM_API_KEY")  # Add to missing variables list
        if not self.CHAT_ID:  # If CHAT_ID is missing
            missing_vars.append("CHAT_ID")  # Add to missing variables list

        if missing_vars:  # If there are missing variables
            print(
                f"{BackgroundColors.RED}Error: The following required variables were not found in {env_path}:"
                f" {BackgroundColors.CYAN}{', '.join(missing_vars)}{BackgroundColors.RED}.{Style.RESET_ALL}"
            )
            self.bot = None  # Set bot to None if tokens are missing
        elif self.TELEGRAM_BOT_TOKEN and self.CHAT_ID:  # If both tokens are present
            _redact_transport_logs()
            self.bot = Bot(token=self.TELEGRAM_BOT_TOKEN)  # Initialize the Telegram bot
        else:  # If tokens are missing but no specific missing_vars identified (unlikely)
            print(f"{BackgroundColors.RED}Bot initialization failed due to configuration errors.{Style.RESET_ALL}")
            self.bot = None  # Set bot to None

    def get_chat_id(self, chat_id):
        """
        Get the chat ID to use, defaulting to self.CHAT_ID if not provided.

        :param chat_id: The chat ID provided (can be None)
        :return: The chat ID to use
        """

        if chat_id is None:  # If no chat_id is provided
            return self.CHAT_ID  # Use the default chat ID
        return chat_id  # Return the provided chat_id

    async def send_message(self, text, chat_id=None):
        """Durably accept MarkdownV2 content; delivery runs independently."""
        self._accept_messages([text], chat_id)

    async def send_long_message(self, text, chat_id=None):
        """Durably accept all parts without performing network I/O in this loop."""
        self._accept_messages([text], chat_id)

    async def run_bot(self, messages, chat_id=None):
        """Keep the public async entry point on the common durable outbound path."""
        self._accept_messages([messages] if isinstance(messages, str) else list(messages), chat_id)

    async def send_messages(self, messages, chat_id=None):
        """Accept messages locally or raise; return None for async API compatibility."""
        self._accept_messages([messages] if isinstance(messages, str) else list(messages), chat_id)

    def _accept_messages(self, messages, chat_id=None):
        if not self.TELEGRAM_BOT_TOKEN or not self.get_chat_id(chat_id):
            raise RuntimeError("Telegram credentials unavailable; notification not accepted")
        enqueue_telegram_messages(self, messages, chat_id)
        try:
            from utils.oom_notifications import _kick_drainer

            _kick_drainer(os.getcwd(), (str(self.TELEGRAM_BOT_TOKEN), str(self.CHAT_ID)))
        except Exception:
            print("Telegram notification accepted; dispatcher unavailable, restart the delivery service.")

    async def _send_transport_part(self, text, chat_id, parse_mode="MarkdownV2"):
        """Transport-only primitive: a fresh bounded client, verified recipient and API ACK."""
        if not self.TELEGRAM_BOT_TOKEN or not chat_id:
            raise RuntimeError("Telegram credentials unavailable")

        token = self.TELEGRAM_BOT_TOKEN

        async def request():
            async with Bot(token=token) as client:
                message = await client.send_message(
                    text=text,
                    chat_id=chat_id,
                    parse_mode=parse_mode,
                    read_timeout=15,
                    write_timeout=15,
                    connect_timeout=10,
                    pool_timeout=5,
                )
                recipient = getattr(message, "chat", None)
                actual = getattr(recipient, "id", None)
                expected = str(chat_id)
                matches = str(actual) == expected
                if expected.startswith("@"):
                    matches = str(getattr(recipient, "username", "")).lower() == expected[1:].lower()
                if not matches or not isinstance(getattr(message, "message_id", None), int):
                    raise RuntimeError("Telegram acknowledgement missing or recipient mismatch")
                return {
                    "message_id": message.message_id,
                    "chat_id": actual,
                    "chat_type": getattr(recipient, "type", None),
                    "confirmed_at": time.time(),
                }

        return await asyncio.wait_for(request(), timeout=30)

    def _resolve_control_mode(self) -> str:
        """Require an explicit distinct token for host-local control on a producer."""
        mode = telegram_queue.environment().get('DDOS_TELEGRAM_CONTROL_MODE')
        dedicated = self._control_token() != self.TELEGRAM_BOT_TOKEN
        if dedicated and str(self._control_token()).split(':')[0] == str(self.TELEGRAM_BOT_TOKEN).split(':')[0]:
            return 'blocked'
        if mode is not None:
            return 'shared' if mode == 'shared' and not dedicated else 'blocked'
        if not dedicated and telegram_queue.relay_selected():
            return 'shared'
        return 'local'

    def _local_control(self) -> bool:
        """Reject local polling after a routing change until the coordinator restarts."""
        return self._control_mode == 'local' and self._resolve_control_mode() == 'local'

    def _start_shared_control(self, callback) -> bool:
        """Start a pull client without initializing the host-local bus or poller."""
        if self._control_mode != 'shared' or self._resolve_control_mode() != 'shared' or not EXECUTION_ID:
            print('Telegram control blocked. Check shared mode, credentials and coordinator execution ID.')
            return False

        def deliver(message):
            if callback is None:
                self.inbound_messages.put(message)
            else:
                callback(message)
                self.complete_inbound_message(message)

        # Never carry a previous incarnation's queued commands into a restarted listener.
        self.inbound_messages = queue.Queue(maxsize=1)
        self._shared_control = SharedControl(
            str(self.TELEGRAM_BOT_TOKEN),
            str(self.CHAT_ID),
            EXECUTION_ID,
            deliver,
            lambda text, event: accept_telegram_message(self, text, event_id=event),
        )
        self._inbound_listener_stop_event.clear()
        self._inbound_listener_owner_pid = os.getpid()
        self._inbound_listener_thread = threading.Thread(
            target=run_sinks.owned_thread(self._shared_control.run, 'Telegram', shared=True),
            args=(self._inbound_listener_stop_event,),
            name='telegram-shared-control',
            daemon=True,
        )
        self._inbound_listener_thread.start()
        return True

    def complete_inbound_message(self, message, reply=None):
        """Release a shared command for acknowledgement after the consumer returns."""
        if self._shared_control is None:
            raise ValueError('No shared control session')
        self._shared_control.complete(message, reply)

    def start_inbound_listener(self, callback=None, poll_timeout_seconds=10, retry_delay_seconds=5):
        """
        Start one non-blocking Telegram getUpdates listener for configured chat text messages.

        :param callback: Optional callable receiving one validated inbound message dictionary
        :param poll_timeout_seconds: Telegram long-poll timeout in seconds
        :param retry_delay_seconds: Delay after temporary Telegram/network failures
        :return: True if a listener is running, False otherwise
        """

        if (
            not self.TELEGRAM_BOT_TOKEN or not self.CHAT_ID or self.bot is None
        ):  # Require the same configured bot used by outbound messages
            return False  # Cannot listen without configured Telegram credentials
        with self._inbound_listener_lock:  # Serialize startup so one process cannot create duplicate pollers
            if (
                self._inbound_listener_thread is not None and self._inbound_listener_thread.is_alive()
            ):  # Listener already active
                return True  # Report the existing listener
            if not self._local_control():
                return self._start_shared_control(callback)
            self._initialize_inbound_bus_paths()  # Prepare shared local fan-out before deciding poll ownership.
            self._inbound_bus_offset = self._get_inbound_bus_size()  # Ignore historical local bus entries on startup.
            self._inbound_listener_callback = callback  # Store application delivery callback for this process.
            self._inbound_poll_timeout_seconds = poll_timeout_seconds  # Preserve caller-selected polling timeout.
            self._inbound_retry_delay_seconds = retry_delay_seconds  # Preserve caller-selected retry delay.
            if not self._acquire_inbound_polling_lock():  # Telegram allows only one getUpdates poller per bot token.
                print(
                    f"{BackgroundColors.YELLOW}Telegram inbound polling owned by another local process; using local"
                    f" inbound message bus only.{Style.RESET_ALL}"
                )  # Explain why this process will not poll.
                return False  # Outbound Telegram still works; inbound commands arrive through the local bus.
            self._inbound_listener_stop_event.clear()  # Reset stop signal before starting
            self._inbound_listener_owner_pid = os.getpid()  # Own listener in the creating process only
            self._inbound_listener_thread = threading.Thread(
                target=run_sinks.owned_thread(self._run_inbound_listener, "Telegram", shared=True),
                args=(poll_timeout_seconds, retry_delay_seconds),
                name="telegram-inbound-listener",
                daemon=True,
            )  # Create one daemon thread so experiment shutdown cannot be blocked forever by network I/O
            self._inbound_listener_thread.start()  # Start polling without blocking the experiment
            return True  # Report that the listener is active

    def stop_inbound_listener(self, timeout_seconds=12):
        """
        Stop the inbound Telegram listener owned by this process.

        :param timeout_seconds: Maximum join time for the listener thread
        :return: None
        """

        with self._inbound_listener_lock:  # Serialize shutdown with startup
            thread = self._inbound_listener_thread  # Read current listener thread
            if thread is None:  # No listener to stop
                return  # Nothing to do
            if self._inbound_listener_owner_pid != os.getpid():  # Do not stop a listener owned by another process
                return  # Preserve process ownership boundary
            self._inbound_listener_stop_event.set()  # Ask polling loop to stop after current request
        if thread is not threading.current_thread():  # Avoid joining the current listener thread
            thread.join(timeout_seconds)  # Wait for bounded long-poll shutdown
        with self._inbound_listener_lock:  # Clear stopped thread state
            if self._shared_control is not None and thread.is_alive():
                print('Telegram control shutdown still pending. Check the relay for outstanding work.')
            if (
                self._inbound_listener_thread is thread and thread is not None and not thread.is_alive()
            ):  # Clear only the stopped listener
                self._inbound_listener_thread = None  # Mark listener stopped
                self._inbound_listener_owner_pid = None  # Clear owner identity
                self._release_inbound_polling_lock()  # Release per-machine getUpdates ownership.

    def _inbound_ready(self):
        """Keep stale or inherited commands out of both public consumers."""
        return self._shared_control is None or (
            self._shared_control.current()
            and self._inbound_listener_owner_pid == os.getpid()
            and self._inbound_listener_thread is not None
            and self._inbound_listener_thread.is_alive()
            and not self._inbound_listener_stop_event.is_set()
        )

    def get_inbound_message(self, timeout=None):
        """
        Read one validated inbound Telegram message from the listener queue.

        :param timeout: Optional queue timeout in seconds, None blocks until one message is available
        :return: Message dictionary, or None when no message is available before timeout
        """

        try:  # Read without exposing queue exceptions to callers
            if self._shared_control is not None and self._inbound_listener_owner_pid != os.getpid():
                return None
            value = self.inbound_messages.get(timeout=timeout)
            return value if self._inbound_ready() else None
        except queue.Empty:  # No message available before timeout
            return None  # Preserve narrow, simple consumer API

    def drain_inbound_messages(self):
        """
        Return all currently queued validated inbound Telegram messages.

        :return: List of message dictionaries
        """

        if not self._inbound_ready():
            return []
        messages = []  # Accumulate currently queued messages
        while True:  # Drain without blocking
            try:  # Read one queued message
                messages.append(self.inbound_messages.get_nowait())  # Add message to result list
            except queue.Empty:  # Queue drained
                break  # Continue with local bus drain when applicable.
        if not self._local_control():
            return messages
        self._maybe_take_over_inbound_polling()  # Let a sibling become poller if the previous local owner exited.
        if (
            self._inbound_listener_owner_pid != os.getpid()
        ):  # Non-polling sibling processes consume validated messages from the local fan-out bus.
            messages.extend(self._drain_inbound_bus_messages())  # Read messages produced by the single local poller.
        return messages  # Return all available messages

    def _initialize_inbound_bus_paths(self):
        """
        Initialize per-bot local paths for getUpdates ownership and validated-message fan-out.

        :return: None.
        """

        if self._inbound_lock_path and self._inbound_bus_path:  # Already initialized
            return  # Preserve existing paths
        identity = f"{self._control_token()}:{self.CHAT_ID}".encode(
            "utf-8", errors="ignore"
        )  # Include token only in memory.
        digest = hashlib.sha256(identity).hexdigest()[:24]  # Non-secret stable key for local filenames.
        base_dir = tempfile.gettempdir()  # Use per-machine temp storage shared by same-user processes.
        self._inbound_lock_path = os.path.join(
            base_dir, f"ddos_detector_telegram_{digest}.lock"
        )  # Lock one getUpdates owner per bot/chat.
        self._inbound_bus_path = os.path.join(
            base_dir, f"ddos_detector_telegram_{digest}.jsonl"
        )  # Fan out validated updates to sibling executions.

    def _get_inbound_bus_size(self):
        """
        Return current local inbound bus size.

        :return: Bus file size in bytes.
        """

        if not self._inbound_bus_path:
            return 0
        try:
            return os.path.getsize(self._inbound_bus_path)
        except OSError:
            return 0

    def _acquire_inbound_polling_lock(self):
        """
        Try to acquire the per-machine Telegram getUpdates ownership lock.

        :return: True when this process owns polling, False when another local process owns it.
        """

        self._initialize_inbound_bus_paths()
        try:
            import fcntl  # Unix advisory locks cover the Linux SSH server use case.

            assert self._inbound_lock_path is not None
            lock_file = open(self._inbound_lock_path, "a+", encoding="utf-8")
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock_file.seek(0)
            lock_file.truncate()
            lock_file.write(str(os.getpid()))
            lock_file.flush()
            self._inbound_lock_file = lock_file
            return True
        except BlockingIOError:
            try:
                lock_file.close()
            except Exception:
                pass
            return False
        except Exception as e:
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound polling lock unavailable:"
                f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
            )
            return False

    def _release_inbound_polling_lock(self):
        """
        Release the per-machine Telegram getUpdates ownership lock held by this process.

        :return: None.
        """

        lock_file = self._inbound_lock_file
        self._inbound_lock_file = None
        if lock_file is None:
            return
        try:
            import fcntl

            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
        except Exception:
            pass
        try:
            lock_file.close()
        except Exception:
            pass

    def _maybe_take_over_inbound_polling(self):
        """
        Try to become the local getUpdates poller after another owner exits.

        :return: None.
        """

        if not self._local_control():
            return
        if self._inbound_listener_owner_pid == os.getpid():  # This process already owns polling.
            return
        now = time.monotonic()
        if (
            now - self._last_inbound_lock_attempt_time < 30.0
        ):  # Avoid tight lock retry loops during coordinator polling.
            return
        self._last_inbound_lock_attempt_time = now
        with self._inbound_listener_lock:
            if self._inbound_listener_thread is not None and self._inbound_listener_thread.is_alive():
                return
            if not self._acquire_inbound_polling_lock():
                return
            self._inbound_listener_stop_event.clear()
            self._inbound_listener_owner_pid = os.getpid()
            self._inbound_listener_thread = threading.Thread(
                target=run_sinks.owned_thread(self._run_inbound_listener, "Telegram", shared=True),
                args=(self._inbound_poll_timeout_seconds, self._inbound_retry_delay_seconds),
                name="telegram-inbound-listener",
                daemon=True,
            )
            self._inbound_listener_thread.start()
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound polling ownership moved to this process.{Style.RESET_ALL}"
            )

    def _append_inbound_bus_message(self, inbound_message):
        """
        Append one validated Telegram message to the local fan-out bus.

        :param inbound_message: Validated inbound message dictionary.
        :return: None.
        """

        self._initialize_inbound_bus_paths()
        try:
            assert self._inbound_bus_path is not None
            with open(self._inbound_bus_path, "a", encoding="utf-8") as bus_file:
                bus_file.write(json.dumps(inbound_message, default=str, ensure_ascii=True) + "\n")
        except Exception as e:
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound bus write failed:"
                f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
            )

    def _drain_inbound_bus_messages(self):
        """
        Read newly appended validated Telegram messages from the local fan-out bus.

        :return: List of validated inbound message dictionaries.
        """

        self._initialize_inbound_bus_paths()
        messages = []
        try:
            assert self._inbound_bus_path is not None
            with open(self._inbound_bus_path, "r", encoding="utf-8") as bus_file:
                bus_file.seek(self._inbound_bus_offset)
                for line in bus_file:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        inbound_message = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    update_id = inbound_message.get("update_id")
                    if update_id is not None and update_id in self._inbound_bus_seen_update_ids:
                        continue
                    if update_id is not None:
                        self._inbound_bus_seen_update_ids.add(update_id)
                    messages.append(inbound_message)
                self._inbound_bus_offset = bus_file.tell()
        except FileNotFoundError:
            self._inbound_bus_offset = 0
        except Exception as e:
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound bus read failed:"
                f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
            )
        return messages

    def _run_inbound_listener(self, poll_timeout_seconds, retry_delay_seconds):
        """
        Run the async Telegram polling loop inside the listener thread.

        :param poll_timeout_seconds: Telegram long-poll timeout in seconds
        :param retry_delay_seconds: Delay after temporary Telegram/network failures
        :return: None
        """

        try:  # Keep listener failures isolated from experiments
            asyncio.run(
                self._poll_inbound_messages(poll_timeout_seconds, retry_delay_seconds)
            )  # Run async getUpdates loop in this thread
        except Exception as e:  # Listener thread must never crash the experiment
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound listener stopped:"
                f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
            )  # Report listener failure without token data

    async def _poll_inbound_messages(self, poll_timeout_seconds, retry_delay_seconds):
        """
        Poll Telegram updates, validate configured chat, and deliver text messages.

        :param poll_timeout_seconds: Telegram long-poll timeout in seconds
        :param retry_delay_seconds: Delay after temporary Telegram/network failures
        :return: None
        """

        if not self._local_control():
            return
        control_token = self._control_token()
        assert control_token is not None
        polling_bot = Bot(
            token=control_token
        )  # Use a separate bot instance so outbound sends keep their existing context behavior
        safe_poll_timeout = max(1, int(poll_timeout_seconds))  # Avoid tight polling loops
        safe_retry_delay = max(1, int(retry_delay_seconds))  # Avoid tight retry loops on network failures
        async with polling_bot:  # Initialize and close the polling bot in this listener thread
            discard_ok, update_offset = await self._discard_pending_inbound_updates(
                polling_bot
            )  # Avoid replaying historical startup backlog
            while (
                not discard_ok and not self._inbound_listener_stop_event.is_set()
            ):  # Never process backlog if startup discard failed
                await asyncio.sleep(safe_retry_delay)  # Back off before retrying startup discard
                discard_ok, update_offset = await self._discard_pending_inbound_updates(
                    polling_bot
                )  # Retry until backlog state is known
            while not self._inbound_listener_stop_event.is_set():  # Continue until owner asks for shutdown
                try:  # Isolate every Telegram API poll
                    updates = await polling_bot.get_updates(
                        offset=update_offset, timeout=safe_poll_timeout, allowed_updates=["message"]
                    )  # Long-poll text message updates
                except Exception as e:  # Temporary Telegram/network failure
                    print(
                        f"{BackgroundColors.YELLOW}Telegram inbound polling failed:"
                        f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
                    )  # Report without token data
                    await asyncio.sleep(safe_retry_delay)  # Back off before retrying
                    continue  # Keep experiments unaffected
                for update in updates:  # Process each returned update once
                    update_id = getattr(update, "update_id", None)  # Read Telegram update identity
                    if (
                        update_id is not None
                        and self._last_inbound_update_id is not None
                        and int(update_id) <= int(self._last_inbound_update_id)
                    ):  # Skip duplicate API responses
                        continue  # Do not deliver duplicate update
                    self._last_inbound_update_id = update_id  # Mark update consumed even if chat is unrelated
                    if update_id is not None:  # Advance offset past every seen update, including ignored chats
                        update_offset = int(update_id) + 1  # Prevent repeated processing
                    inbound_message = self._build_inbound_message(update)  # Validate chat and text content
                    if inbound_message is None:  # Ignore unrelated chats or non-text messages
                        continue  # Move to next update
                    self._deliver_inbound_message(inbound_message)  # Expose validated message without interpreting it

    async def _discard_pending_inbound_updates(self, polling_bot):
        """
        Drop historical pending updates on listener startup and return the next offset.

        :param polling_bot: Telegram Bot instance used for polling
        :return: Tuple of discard success flag and update offset for the next polling request
        """

        try:  # Best-effort backlog discard before normal polling
            updates = await polling_bot.get_updates(
                offset=-1, limit=1, timeout=0, allowed_updates=["message"]
            )  # Ask Telegram for only the newest queued update
        except Exception as e:  # Startup discard failure should not stop listener
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound backlog discard failed:"
                f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
            )  # Report without token data
            return False, None  # Retry discard before normal polling
        if not updates:  # No pending backlog
            return True, None  # Start normal polling without offset
        update_id = getattr(updates[-1], "update_id", None)  # Read newest update id
        if update_id is None:  # Defensive fallback for unexpected Telegram object shape
            return True, None  # Start normal polling without offset
        self._last_inbound_update_id = int(update_id)  # Do not deliver the startup backlog update
        return True, int(update_id) + 1  # Start after newest queued update

    def _build_inbound_message(self, update):
        """
        Convert one Telegram update into a validated inbound message dictionary.

        :param update: Telegram Update object
        :return: Message dictionary, or None when update is not a configured-chat text message
        """

        message = getattr(update, "effective_message", None) or getattr(
            update, "message", None
        )  # Resolve message payload across python-telegram-bot versions
        if message is None:  # Ignore non-message updates
            return None  # No application delivery
        chat = getattr(message, "chat", None)  # Resolve chat metadata
        chat_id = getattr(chat, "id", None)  # Resolve chat id
        if str(chat_id) != str(self.CHAT_ID):  # Validate configured chat exactly
            return None  # Ignore unrelated chats
        text = getattr(message, "text", None)  # Receive text messages only
        if not text:  # Ignore non-text or empty messages
            return None  # No application delivery
        from_user = getattr(message, "from_user", None)  # Capture sender metadata without requiring it
        return {
            "update_id": getattr(update, "update_id", None),
            "chat_id": chat_id,
            "message_id": getattr(message, "message_id", None),
            "date": getattr(message, "date", None),
            "text": text,
            "from_user_id": getattr(from_user, "id", None),
            "from_username": getattr(from_user, "username", None),
        }  # Return narrow validated inbound message payload

    def _deliver_inbound_message(self, inbound_message):
        """
        Deliver one validated inbound message through queue and optional callback.

        :param inbound_message: Validated inbound message dictionary
        :return: None
        """

        self.inbound_messages.put(inbound_message)  # Preserve message for application polling
        self._append_inbound_bus_message(
            inbound_message
        )  # Fan out validated messages to sibling executions using the same bot.
        callback = self._inbound_listener_callback  # Read optional callback
        if callback is None:  # No callback registered
            return  # Queue delivery is enough for this step
        try:  # Keep callback failures isolated from Telegram polling and experiments
            callback(inbound_message)  # Notify application-owned callback
        except Exception as e:  # Callback failed
            print(
                f"{BackgroundColors.YELLOW}Telegram inbound callback failed:"
                f" {self._safe_inbound_error(e)}{Style.RESET_ALL}"
            )  # Report without stopping polling

    def _control_token(self):
        """Allow each command host its own inbound bot while sharing outbound authority."""
        return getattr(self, "_control_bot_token", None) or self.TELEGRAM_BOT_TOKEN

    def _safe_inbound_error(self, error):
        """
        Return an inbound-listener error string with Telegram token redacted.

        :param error: Exception or message object.
        :return: Safe message string.
        """

        message = str(error)  # Preserve existing concise error reporting.
        token = str(self.TELEGRAM_BOT_TOKEN or "")  # Resolve configured token without logging it.
        if token:
            message = message.replace(token, "[redacted]")
        control_token = self._control_token()
        return message.replace(control_token, "[redacted]") if control_token else message


def verbose_output(true_string="", false_string=""):
    """
    Outputs a message if the VERBOSE constant is set to True.

    :param true_string: The string to be outputted if the VERBOSE constant is set to True.
    :param false_string: The string to be outputted if the VERBOSE constant is set to False.
    :return: None
    """

    runtime_logging.emit_verbose(VERBOSE, true_string, false_string, print)


def get_local_ip():
    """
    Get the local IP address of the device in a cross-platform way.

    :return: Local IP address as string
    """

    verbose_output("Attempting to get local IP address...")  # Output the verbose message

    try:  # Try to get the local IP address
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as connection:
            connection.connect(("8.8.8.8", 80))  # Connect to Google's DNS
            return connection.getsockname()[0]  # Get the local IP address
    except OSError:  # Network lookup failures fall back without leaking the socket.
        return "127.0.0.1"  # Fallback to localhost


def strip_ansi(text: str) -> str:
    """
    Strips ANSI escape sequences from the given text.

    :param text: The text to strip ANSI sequences from
    :return: The text without ANSI sequences
    """

    try:  # Try to strip ANSI sequences
        return notification_context.strip_ansi(text)
    except Exception:  # If any error occurs
        return text  # Return the original text


def escape_markdown_v2(text: str) -> str:
    """
    Escape Telegram MarkdownV2 special characters in `text` by prefixing
    them with a backslash so Telegram will not interpret them as formatting.

    Characters escaped: _ * [ ] ( ) ~ ` > # + - = | { } . !

    :param text: Input string
    :return: Escaped string safe for MarkdownV2
    """

    try:  # Try to escape special characters
        return notification_context.escape_markdown_v2(text)
    except Exception:  # If any error occurs
        return text  # Return the original text


def resolve_telegram_queue_paths(bot: TelegramBot) -> tuple[str, str]:
    """Resolve private persistent outbound storage for the existing bot."""
    return telegram_queue.queue_paths(str(bot.TELEGRAM_BOT_TOKEN or ""), str(bot.CHAT_ID or ""))


def acquire_telegram_queue_lock(lock_path: str) -> Any:
    """Acquire only the short local queue mutation lock."""
    return telegram_queue.acquire_lock(lock_path)


def release_telegram_queue_lock(lock_file: Any) -> None:
    """Release the producer lock without allowing cleanup failures into training."""
    try:
        telegram_queue.release_lock(lock_file)
    except (OSError, ValueError):
        pass


def read_telegram_queue(queue_path: str) -> list[dict[str, Any]]:
    """Read durable queue records, preserving corrupt evidence on failure."""
    return telegram_queue.read_queue(queue_path)


def write_telegram_queue(queue_path: str, items: list[dict[str, Any]]) -> None:
    """Atomically replace and synchronize the queue and its directory."""
    telegram_queue.write_queue(queue_path, items)


def append_telegram_queue_item(queue_path: str, item: dict[str, Any]) -> None:
    """Append under caller-owned mutation lock without exposing partial records."""
    items = read_telegram_queue(queue_path)
    items.append(item)
    write_telegram_queue(queue_path, items)


def enqueue_telegram_messages(
    bot: TelegramBot,
    messages: list[str],
    chat_id: Any = None,
    *,
    event_id: str | None = None,
    stream_id: str | None = None,
) -> bool:
    """Durably enqueue locally; repeated lifecycle event IDs are not appended again."""
    context = {"script": str(RUNNING_CODE), "execution_id": str(EXECUTION_ID), "event_kind": "notification"}
    messages, event_id = run_sinks.notification(messages, event_id, context, escape_markdown_v2)
    return telegram_queue.enqueue(
        str(bot.TELEGRAM_BOT_TOKEN or ""),
        str(bot.CHAT_ID or ""),
        messages,
        target_chat_id=chat_id,
        event_id=event_id,
        stream_id=stream_id,
        context=context,
    )


def next_due_telegram_retry(bot: TelegramBot) -> float | None:
    """Return a pending retry deadline for the existing detached outbound worker."""
    return telegram_queue.next_due(str(bot.TELEGRAM_BOT_TOKEN or ""), str(bot.CHAT_ID or ""))


def resolve_telegram_retry_delay(error: Exception, attempts: int) -> float:
    """Honor the full provider cooldown; bound only ordinary exponential backoff."""
    retry_after = getattr(error, "retry_after", None)
    if retry_after is not None:
        raw = retry_after.total_seconds() if hasattr(retry_after, "total_seconds") else retry_after
        try:
            delay = float(raw)
        except (TypeError, ValueError, OverflowError):
            delay = float('nan')
        if math.isfinite(delay):
            return max(1.0, delay)
    delay = TELEGRAM_QUEUE_RETRY_BASE_SECONDS * (2 ** min(63, max(0, attempts - 1)))
    return min(delay * random.SystemRandom().uniform(1.0, 1.2), TELEGRAM_QUEUE_RETRY_MAX_SECONDS)


def send_telegram_payload(
    bot: TelegramBot, messages: list[str], chat_id: Any = None, *, parse_mode: str | None = "MarkdownV2"
) -> dict[str, Any]:
    """Send exactly one persisted part using an internal, acknowledged transport."""
    if getattr(bot, "bot", None) is None:
        raise RuntimeError("Bot not initialized.")
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        pass
    else:
        raise RuntimeError("Synchronous dispatcher cannot run inside an active event loop")
    return asyncio.run(bot._send_transport_part("\n".join(messages), bot.get_chat_id(chat_id), parse_mode))


def defer_telegram_queue_item(item: dict[str, Any], error: Exception) -> bool:
    """Persist retry evidence without storing or printing provider credential text."""
    kind = type(error).__name__
    item["last_error"] = kind
    if isinstance(error, (BadRequest, Forbidden, InvalidToken)):
        item["status"] = "rejected"
        item["rejected_at"] = time.time()
        print(f"Telegram outbound message rejected permanently ({kind}); record retained for inspection.")
        return True
    attempts = int(item.get("attempts", 0) or 0) + (0 if item.get("status") == "sending" else 1)
    delay = resolve_telegram_retry_delay(error, attempts)
    item["attempts"] = attempts
    item["next_attempt_at"] = time.time() + delay
    item["status"] = "deferred"
    print(f"Telegram outbound delivery deferred for {delay:.1f}s ({kind}).")
    return True


def find_due_telegram_queue_index(items: list[dict[str, Any]], now: float) -> Any:
    """Select due work while respecting a persisted bot-wide provider cooldown."""
    return telegram_queue.find_due_index(items, now)


def _pacing_intervals(chat_id: Any) -> tuple[float, float]:
    """Conservative free-tier limits; negative numeric IDs include group destinations."""
    intervals = []
    minimum_chat = 3.1 if str(chat_id).startswith(("-", "@")) else 1.05
    for name, minimum in (
        ("DDOS_TELEGRAM_BOT_INTERVAL_SECONDS", 0.04),
        ("DDOS_TELEGRAM_CHAT_INTERVAL_SECONDS", minimum_chat),
    ):
        value = float(os.environ.get(name, str(minimum)))
        if not math.isfinite(value) or value < minimum:
            raise ValueError(f"{name} must be finite and at least {minimum} seconds")
        intervals.append(value)
    return intervals[0], intervals[1]


def drain_telegram_queue(bot: TelegramBot) -> bool:
    """Send due parts with short mutations and one host-wide request permit per bot."""
    from utils.telegram_relay import relay_configured, transfer_pending

    if relay_configured():
        return transfer_pending(str(bot.TELEGRAM_BOT_TOKEN), str(bot.CHAT_ID))
    token, chat = str(bot.TELEGRAM_BOT_TOKEN or ""), str(bot.CHAT_ID or "")
    queue_path, lock_path = resolve_telegram_queue_paths(bot)
    authority_path, permit_path = telegram_queue.authority_paths(token, chat)
    while True:
        # A kernel-held permit cannot expire while an earlier process still owns a request.
        with telegram_queue.locked(permit_path, blocking=False) as permit:
            if permit is None:
                return False
            controls = read_telegram_queue(authority_path)
            control: dict[str, Any] = (
                controls[0] if controls else {"bot_not_before": 0, "chats": {}, "streams": {}, "sequence": 0}
            )
            now = time.time()
            with telegram_queue.locked(lock_path):
                items = read_telegram_queue(queue_path)
                quarantined = False
                for record in items:
                    try:
                        telegram_queue.validate_pending_record(record)
                    except (ValueError, TypeError, UnicodeError):
                        record.update(status="quarantined", last_error="InvalidPendingRecord", quarantined_at=now)
                        quarantined = True
                if quarantined:
                    write_telegram_queue(queue_path, items)
                    print("Telegram malformed pending record quarantined; inspect retained queue state.")
                if control.get("credential_blocked") or float(control["bot_not_before"]) > now:
                    return True
                candidates = []
                for index, record in telegram_queue._pending_heads(items):
                    target = str(record["chat_id"] if record.get("chat_id") is not None else chat)
                    if (
                        max(
                            float(record.get("next_attempt_at", 0) or 0),
                            telegram_queue.destination_deadline(control["chats"], target),
                        )
                        <= now
                    ):
                        stream = str(record.get("stream_id") or record.get("pid") or "legacy")
                        candidates.append((control["streams"].get(stream, 0), index, stream))
                if not candidates:
                    return True
                _, index, stream = min(candidates)
                item = dict(items[index])
                item.setdefault("item_id", uuid.uuid4().hex)
                item.setdefault(
                    "parts",
                    telegram_queue.message_parts(list(item.get("messages", [])), item.get("parse_mode", "MarkdownV2")),
                )
                part_index = next((i for i, p in enumerate(item["parts"]) if p.get("status") != "confirmed"), None)
                if part_index is None:
                    raise ValueError("Invalid Telegram part state; record retained")
                part = item["parts"][part_index]
                target = item["chat_id"] if item.get("chat_id") is not None else chat
                try:
                    bot_interval, chat_interval = _pacing_intervals(target)
                except (ValueError, TypeError, OverflowError):
                    item.update(status="blocked", last_error="InvalidPacingConfiguration")
                    items[index] = item
                    write_telegram_queue(queue_path, items)
                    print("Telegram pacing configuration invalid; notification retained blocked before transport.")
                    continue
                if item.get("status") == "sending":
                    item["ambiguous_attempts"] = int(item.get("ambiguous_attempts", 0)) + 1
                item.update(
                    status="sending",
                    attempts=int(item.get("attempts", 0)) + 1,
                    attempt_id=uuid.uuid4().hex,
                    attempt_started_at=now,
                    next_attempt_at=now + 60,
                )
                # If the process dies, retain an uncertain attempt and a conservative
                # recovery hold. A live process still owns the kernel request permit.
                control["bot_not_before"] = now + 60
                write_telegram_queue(authority_path, [control])
                items[index] = item
                write_telegram_queue(queue_path, items)
            failure = None
            acknowledgement = None
            try:
                # The compatibility primitive verifies the real API ACK before returning.
                if part.get("parse_mode", "MarkdownV2") == "MarkdownV2":
                    acknowledgement = send_telegram_payload(bot, [part["text"]], target)
                else:
                    acknowledgement = send_telegram_payload(
                        bot, [part["text"]], target, parse_mode=part.get("parse_mode")
                    )
            except Exception as error:
                failure = error
                defer_telegram_queue_item(item, error)
                if (
                    isinstance(error, BadRequest)
                    and part.get("parse_mode") == "MarkdownV2"
                    and any(
                        fragment in str(error).lower() for fragment in ("parse entities", "can't parse", "too long")
                    )
                ):
                    part["text"] = re.sub(r"\\([\\_*\[\]()~`>#+=|{}.!-])", r"\1", part["text"])
                    part["parse_mode"] = None
                    item["status"] = "pending"
                    item["last_error"] = "MarkdownV2LiteralFallback"
                    item["next_attempt_at"] = 0
                if not isinstance(error, (BadRequest, Forbidden, InvalidToken, RetryAfter)):
                    item["ambiguous_attempts"] = int(item.get("ambiguous_attempts", 0)) + 1
            completed = time.time()
            control["bot_not_before"] = completed + bot_interval
            control["chats"][str(target)] = completed + chat_interval
            if acknowledgement and acknowledgement.get("chat_id") is not None:
                canonical = str(acknowledgement["chat_id"])
                control["chats"][canonical] = max(float(control["chats"].get(canonical, 0)), completed + chat_interval)
            control["sequence"] += 1
            control["streams"][stream] = control["sequence"]
            if isinstance(failure, RetryAfter):
                control["bot_not_before"] = max(control["bot_not_before"], item["next_attempt_at"])
                control["retry_after"] = item["next_attempt_at"]
            if isinstance(failure, InvalidToken):
                control["credential_blocked"] = True
            with telegram_queue.locked(lock_path):
                items = read_telegram_queue(queue_path)
                current_index = next(
                    (i for i, record in enumerate(items) if record.get("item_id") == item["item_id"]), None
                )
                if current_index is None:
                    raise RuntimeError("Telegram pending record disappeared before acknowledgement")
                if failure is None:
                    part.update(status="confirmed", acknowledgement=acknowledgement or {}, confirmed_at=completed)
                    item["next_attempt_at"] = 0
                    item["status"] = "pending"
                    if all(p.get("status") == "confirmed" for p in item["parts"]):
                        receipt = telegram_queue.receipt(item)
                        if receipt is None:
                            items.pop(current_index)
                        else:
                            items[current_index] = receipt
                    else:
                        items[current_index] = item
                else:
                    items[current_index] = item
                    if isinstance(failure, RetryAfter):
                        items = [record for record in items if record.get("status") != "cooldown"]
                        items.append({"status": "cooldown", "next_attempt_at": item["next_attempt_at"]})
                write_telegram_queue(authority_path, [control])
                write_telegram_queue(queue_path, items)
            # Release the permit before any pacing, backoff, or selection of another part.
        if isinstance(failure, RetryAfter):
            return True


def accept_telegram_message(bot, messages, condition=True, *, event_id=None, stream_id=None):
    """
    Durably accept a notification if configured and the condition is met.

    :param bot: TelegramBot instance
    :param messages: List of messages to send
    :param condition: Additional condition to verify before sending
    :return: True after durable local acceptance, False otherwise; never a delivery acknowledgement.
    """

    bot_token = getattr(bot, "TELEGRAM_BOT_TOKEN", None) if bot is not None else None  # Get bot token
    chat_id_val = getattr(bot, "CHAT_ID", None) if bot is not None else None  # Get chat ID
    if condition and bot is not None and bot_token and chat_id_val:  # If condition met and Telegram is configured
        try:  # Try to send message
            if isinstance(messages, str):  # If a single string is provided
                messages = [messages]  # Convert it to a list

            # Stacking's asynchronous and synchronous senders share one contextual envelope at enqueue.
            active = run_context.current()
            scoped = active is not None and bool(active.execution_id or active.run_id)
            execution_suffix = f" - Execution ID: {EXECUTION_ID}" if EXECUTION_ID and not scoped else ""
            prefixed_messages = [  # Prefix each message with device info and running code
                escape_markdown_v2(
                    strip_ansi(f"{str(TELEGRAM_DEVICE_INFO)} - {str(RUNNING_CODE)}{execution_suffix}: {str(msg)}")
                )
                for msg in messages
            ]
            stream = stream_id or (
                notification_context.notification_stream_id(RUNNING_CODE, EXECUTION_ID) if EXECUTION_ID else None
            )
            enqueue_telegram_messages(bot, prefixed_messages, event_id=event_id, stream_id=stream)
            from utils.oom_notifications import _kick_drainer

            try:
                _kick_drainer(os.getcwd(), (str(bot_token), str(chat_id_val)))
            except Exception:
                print("Telegram notification accepted; dispatcher unavailable, restart the delivery service.")
            return True
        except Exception as e:  # Preserve experiment flow after Telegram queue or delivery failure
            error_text = f"Telegram outbound send lifecycle failed: {type(e).__name__}"
            print(f"{BackgroundColors.YELLOW}{error_text}{Style.RESET_ALL}")  # Report failure
            return False
    if condition:
        print("Telegram notification not accepted: credentials unavailable.")
    return False


def send_telegram_message(bot, messages, condition=True):
    """Backward-compatible notification wrapper; use accept_telegram_message for status."""
    accept_telegram_message(bot, messages, condition)


def send_exception_via_telegram(exc_type, exc_value, exc_tb):  # Custom exception handler exposed for global use
    """
    Custom exception handler that sends uncaught exceptions to Telegram.

    :param exc_type: Exception type
    :param exc_value: Exception value
    :param exc_tb: Exception traceback object
    :return: None
    """

    from utils.oom_supervisor import exit_if_coordinator_memory_exhaustion

    exit_if_coordinator_memory_exhaustion(exc_value)
    try:  # Attempt to format the traceback into a string for the message
        tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))  # Traceback string
    except Exception as e:  # Formatting may fail, provide safe fallback and notify minimally
        print(str(e))  # Print formatting error to terminal for visibility
        try:  # Try to inform via Telegram about the formatting failure as a minimal message
            send_telegram_message(TELEGRAM_BOT, f"Failed to format traceback: {e}")  # Minimal notify
        except Exception:  # Sending may fail, but must not raise further
            pass  # Ignore notification failures to avoid recursion
        tb = "Could not format traceback."  # Fallback traceback string when formatting fails

    msg = (  # Construct notification message including running code context
        f"Uncaught exception in {RUNNING_CODE}:\n{exc_value}\n\nTraceback:\n{tb}"
    )

    try:  # Attempt to ensure bot is initialized in this module before sending
        if "TELEGRAM_BOT" in globals() and TELEGRAM_BOT is None:  # If module bot variable exists but not set
            try:  # Try to initialize or at least attempt a setup hint (do not import-circular)
                pass  # No-op placeholder: actual bot initialization controlled by caller modules
            except Exception as e:  # If any problem arises attempting to initialize, print for diagnostics
                print(str(e))  # Print bot setup error to terminal for diagnostics
                try:  # Attempt to notify via any available bot instance about setup failure
                    send_telegram_message(TELEGRAM_BOT, f"Failed to initialize bot: {e}")  # Minimal notify
                except Exception:  # If notification fails, swallow to avoid recursion
                    pass  # Ignore further errors
        send_telegram_message(TELEGRAM_BOT, msg)  # Send the detailed exception message to Telegram
    except Exception as e:  # If sending fails, ensure terminal still receives full diagnostics
        try:  # Try to print an error marker to stderr for immediate visibility
            print(
                f"{BackgroundColors.RED}Failed to send telegram message: {e}{Style.RESET_ALL}", file=sys.stderr
            )  # Print to stderr
            traceback.print_exc()  # Print the internal send failure traceback to stderr
        except Exception as e:  # If printing to stderr fails, fall back to stdout printing
            try:  # Attempt to output the error to stdout as a last-resort visible channel
                print(str(e))  # Print to stdout when stderr is unavailable
            except Exception:  # If that also fails, give up silently to avoid crashing handler
                pass  # Swallow to avoid cascading failures

    try:  # Always call the original platform excepthook after notifications
        sys.__excepthook__(exc_type, exc_value, exc_tb)  # Invoke default system excepthook for normal terminal behavior
    except Exception:  # If default excepthook itself fails, swallow to avoid loops
        pass  # Ignore exceptions from the original excepthook to avoid recursion


_GLOBAL_HOOK_INSTALLED = False  # Internal flag tracking whether the global hook was installed


def setup_global_exception_hook():  # Install the global excepthook to route uncaught exceptions here
    """
    Install the module-level global exception hook to forward uncaught exceptions to Telegram.

    :return: None
    """

    global _GLOBAL_HOOK_INSTALLED  # Refer to the module-level installation flag
    if _GLOBAL_HOOK_INSTALLED:  # If already installed, do nothing to avoid duplicate hooks
        return  # Skip installation when already done
    try:  # Try to set the system excepthook to the module handler
        sys.excepthook = send_exception_via_telegram  # Set the global excepthook to forward to Telegram sender
        _GLOBAL_HOOK_INSTALLED = True  # Mark as installed to prevent re-installation
    except Exception as e:  # If installation fails, log and attempt a safe notification
        print(str(e))  # Print installation error to terminal for visibility
        try:  # Attempt to notify about the hook setup failure via the same handler
            send_exception_via_telegram(type(e), e, e.__traceback__)  # Send configuration error details via Telegram
        except Exception:  # If notification fails, do not re-raise to avoid import-time recursion
            pass  # Ignore Telegram send errors during hook configuration


def verify_filepath_exists(filepath):
    """
    Verify if a file or folder exists at the specified path.

    :param filepath: Path to the file or folder
    :return: True if the file or folder exists, False otherwise
    """

    return os.path.exists(filepath)  # Return True if the file or folder exists, False otherwise


def play_sound():
    """
    Plays a sound when the program finishes and skips if the operating system is Windows.

    :param: None
    :return: None
    """

    current_os = platform.system()  # Get the current operating system
    if current_os == "Windows":  # If the current operating system is Windows
        return  # Do nothing

    if verify_filepath_exists(SOUND_FILE):  # If the sound file exists
        if current_os in SOUND_COMMANDS:  # If the platform.system() is in the SOUND_COMMANDS dictionary
            os.system(f"{SOUND_COMMANDS[current_os]} {SOUND_FILE}")  # Play the sound
        else:  # If the platform.system() is not in the SOUND_COMMANDS dictionary
            print(
                f"{BackgroundColors.RED}The {BackgroundColors.CYAN}{current_os}{BackgroundColors.RED} is not in the"
                f" {BackgroundColors.CYAN}SOUND_COMMANDS dictionary{BackgroundColors.RED}. Please add"
                f" it!{Style.RESET_ALL}"
            )
    else:  # If the sound file does not exist
        print(
            f"{BackgroundColors.RED}Sound file {BackgroundColors.CYAN}{SOUND_FILE}{BackgroundColors.RED} not found."
            f" Make sure the file exists.{Style.RESET_ALL}"
        )


async def main():
    """
    Main function for standalone execution.

    :param: None
    :return: None
    """

    parser = argparse.ArgumentParser(description="Inspect Telegram CLI usage; send a test only by explicit request.")
    parser.add_argument("--send-test", action="store_true", help="durably queue a real Telegram test notification")
    args = parser.parse_args()
    if not args.send_test:
        parser.print_help()
        return

    print(
        f"{BackgroundColors.CLEAR_TERMINAL}{BackgroundColors.BOLD}{BackgroundColors.GREEN}Welcome to the"
        f" {BackgroundColors.CYAN}Telegram Bot Notification{BackgroundColors.GREEN} program!{Style.RESET_ALL}",
        end="\n\n",
    )  # Output the welcome message

    bot = TelegramBot()  # Initialize the Telegram bot
    if not bot.TELEGRAM_BOT_TOKEN or not bot.CHAT_ID:  # If the Telegram bot token or chat ID is not set
        print(f"{BackgroundColors.RED}TELEGRAM_API_KEY or CHAT_ID not set in .env file.{Style.RESET_ALL}")
        return  # Exit the program

    messages = [  # Test messages
        "Test message",
    ]

    if messages:  # If there are messages to send
        await bot.send_messages(messages)  # Send messages
        print(f"{BackgroundColors.GREEN}Messages durably queued for Telegram delivery.{Style.RESET_ALL}")

    print(
        f"\n{BackgroundColors.BOLD}{BackgroundColors.GREEN}Program finished.{Style.RESET_ALL}"
    )  # Output the end of the program message

    (
        atexit.register(play_sound) if RUN_FUNCTIONS["Play Sound"] else None
    )  # Register the play_sound function to be called when the program finishes


if __name__ == "__main__":
    """
    This is the standard boilerplate that calls the main() function.

    :return: None
    """

    asyncio.run(main())  # Call the main function
