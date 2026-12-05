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
        - Handling long messages by splitting into parts
        - Error handling for message sending failures
        - Integration with sound notification system (optional)

Usage:
    As a module:
        from telegram_bot import TelegramBot
        bot = TelegramBot()
        bot.send_messages(["Hello", "World"])

    Standalone:
        1. Create a .env file in the project root with TELEGRAM_API_KEY and CHAT_ID.
        2. Install dependencies: pip install python-telegram-bot python-dotenv
        3. Run the script: $ python telegram_bot.py
        4. Outputs are sent to the Telegram chat specified in .env.

Outputs:
    - Messages sent to Telegram chat (no local files generated)

TODOs:
    - Add support for sending images or files
    - Implement message queuing for batch processing
    - Add retry mechanism for failed sends
    - Support multiple chat IDs for different notifications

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


from utils import runtime_logging
import atexit  # For playing a sound when the program finishes
import asyncio  # For asynchronous operations
import fcntl  # Provide process-safe Telegram queue serialization
import hashlib  # For non-secret local Telegram lock and bus names
import json  # For process-local inbound message fan-out
import os  # For environment variables and file operations
import platform  # For getting the operating system name
import queue  # For thread-safe inbound Telegram message delivery
import re  # For stripping ANSI sequences
import socket  # For getting the local IP address
import sys  # For system-level hooks and excepthook manipulation
import tempfile  # For per-machine Telegram polling lock and message bus paths
import threading  # For non-blocking inbound Telegram polling
import time  # For bounded local polling-lock takeover retries
import traceback  # For formatting and printing exception tracebacks
from typing import Any  # For narrow queue item annotations
from colorama import Style  # For coloring the terminal
from dotenv import load_dotenv  # For loading .env file
from telegram import Bot  # For Telegram bot operations
from telegram.error import BadRequest, RetryAfter  # For handling Telegram errors

# Telegram Configuration:
TELEGRAM_DEVICE_INFO = ""  # Device info for Telegram messages, set by calling script
RUNNING_CODE = ""  # Name of the running script, set by calling script
EXECUTION_ID = ""  # Stable top-level execution ID, set by calling script when available
TELEGRAM_BOT: "TelegramBot | None" = None  # Optional module-level TelegramBot instance usable by the global handler
TELEGRAM_QUEUE_RETRY_BASE_SECONDS = 5.0  # Base delay for retryable Telegram delivery failures
TELEGRAM_QUEUE_RETRY_MAX_SECONDS = 300.0  # Maximum retry delay for retryable Telegram delivery failures
TELEGRAM_QUEUE_RATE_LIMIT_MAX_SLEEP_SECONDS = 60.0  # Maximum in-lock sleep for Telegram RetryAfter handling
TELEGRAM_QUEUE_RATE_LIMIT_ATTEMPTS = 3  # Immediate RetryAfter retries before returning work to the queue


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

        if not verify_filepath_exists(env_path):  # Verify if the .env file exists
            print(
                f"{BackgroundColors.RED}Error: {BackgroundColors.CYAN}.env{BackgroundColors.RED} file not found at"
                f" {env_path}.{Style.RESET_ALL}"
            )
            self.bot = None  # Set bot to None if .env file is missing
            return  # Exit the constructor

        load_dotenv(env_path)  # Load environment variables from .env file

        self.TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_API_KEY")  # Get the Telegram bot token
        self.CHAT_ID = os.getenv("CHAT_ID")  # Get the chat ID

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
        """
        Sends a message via Telegram bot.

        :param text: The message text to send
        :param chat_id: The chat ID to send the message to (optional, uses self.CHAT_ID if not provided)
        :return: None
        """

        chat_id = self.get_chat_id(chat_id)  # Get the chat ID to use

        if chat_id is None:  # If chat ID is not set
            print(f"{BackgroundColors.RED}Chat ID not set.{Style.RESET_ALL}")
            return  # Exit the function

        verbose_output(
            f"{BackgroundColors.GREEN}Sending message to chat ID {BackgroundColors.CYAN}{chat_id}{Style.RESET_ALL}"
        )  # Output the verbose message

        if self.bot:  # If the bot is initialized
            async with self.bot:  # Use the bot context
                await self.bot.send_message(
                    text=text, chat_id=chat_id, parse_mode="MarkdownV2"
                )  # Send the message with MarkdownV2 parse mode
        else:  # If the bot is not initialized
            print(f"{BackgroundColors.RED}Bot not initialized.{Style.RESET_ALL}")

    async def send_long_message(self, text, chat_id=None):
        """
        Sends a long message by splitting it into parts if it exceeds 4096 characters.

        :param text: The message text to send
        :param chat_id: The chat ID to send the message to (optional, uses self.CHAT_ID if not provided)
        :return: None
        """

        chat_id = self.get_chat_id(chat_id)  # Get the chat ID to use

        if chat_id is None:  # If chat ID is not set
            print(f"{BackgroundColors.RED}Chat ID not set.{Style.RESET_ALL}")
            return  # Exit the function

        verbose_output(
            f"{BackgroundColors.GREEN}Sending long message to chat ID {BackgroundColors.CYAN}{chat_id}{Style.RESET_ALL}"
        )  # Output the verbose message

        MAX_MESSAGE_LENGTH = 4096  # Maximum message length for Telegram
        parts = [
            text[i : i + MAX_MESSAGE_LENGTH] for i in range(0, len(text), MAX_MESSAGE_LENGTH)
        ]  # Split the text into parts
        if self.bot:  # If the bot is initialized
            async with self.bot:  # Use the bot context
                for part in parts:  # Send each part
                    try:  # Try to send the message part
                        await self.bot.send_message(
                            chat_id=chat_id, text=part, parse_mode="MarkdownV2"
                        )  # Send the message part with MarkdownV2 parse mode
                    except BadRequest as e:  # Handle BadRequest error
                        print(f"{BackgroundColors.RED}Failed to send message part: {str(e)}{Style.RESET_ALL}")
                        raise  # Preserve queued work until Telegram confirms delivery
        else:  # If the bot is not initialized
            print(f"{BackgroundColors.RED}Bot not initialized.{Style.RESET_ALL}")

    async def run_bot(self, messages, chat_id=None):
        """
        Runs the bot to send messages.

        :param messages: List of message strings
        :param chat_id: The chat ID to send messages to (optional, uses self.CHAT_ID if not provided)
        :return: None
        """

        chat_id = self.get_chat_id(chat_id)  # Get the chat ID to use

        if chat_id is None:  # If chat ID is not set
            print(f"{BackgroundColors.RED}Chat ID not set.{Style.RESET_ALL}")
            return  # Exit the function

        verbose_output(
            f"{BackgroundColors.GREEN}Running Telegram bot to send messages to chat ID"
            f" {BackgroundColors.CYAN}{chat_id}{Style.RESET_ALL}"
        )  # Output the verbose message

        text = "\n".join(messages)  # Join messages into a single string
        await self.send_long_message(text, chat_id)  # Send the long message

    async def send_messages(self, messages, chat_id=None):
        """
        Asynchronous wrapper to send messages.

        :param messages: List of message strings or a single string
        :param chat_id: The chat ID to send messages to (optional)
        :return: None
        """

        if isinstance(messages, str):  # If a single string is provided
            messages = [messages]  # Convert it to a list

        if not self.TELEGRAM_BOT_TOKEN or not self.CHAT_ID:  # If the Telegram bot token or chat ID is not set
            print(f"{BackgroundColors.RED}TELEGRAM_API_KEY or CHAT_ID not set.{Style.RESET_ALL}")
            return  # Exit the function

        await self.run_bot(messages, chat_id)  # Run the bot to send messages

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
                target=self._run_inbound_listener,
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
            if (
                self._inbound_listener_thread is thread and thread is not None and not thread.is_alive()
            ):  # Clear only the stopped listener
                self._inbound_listener_thread = None  # Mark listener stopped
                self._inbound_listener_owner_pid = None  # Clear owner identity
                self._release_inbound_polling_lock()  # Release per-machine getUpdates ownership.

    def get_inbound_message(self, timeout=None):
        """
        Read one validated inbound Telegram message from the listener queue.

        :param timeout: Optional queue timeout in seconds, None blocks until one message is available
        :return: Message dictionary, or None when no message is available before timeout
        """

        try:  # Read without exposing queue exceptions to callers
            if timeout is None:  # Blocking read
                return self.inbound_messages.get()  # Return one validated inbound message
            return self.inbound_messages.get(timeout=timeout)  # Return one message within timeout
        except queue.Empty:  # No message available before timeout
            return None  # Preserve narrow, simple consumer API

    def drain_inbound_messages(self):
        """
        Return all currently queued validated inbound Telegram messages.

        :return: List of message dictionaries
        """

        messages = []  # Accumulate currently queued messages
        while True:  # Drain without blocking
            try:  # Read one queued message
                messages.append(self.inbound_messages.get_nowait())  # Add message to result list
            except queue.Empty:  # Queue drained
                break  # Continue with local bus drain when applicable.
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
        identity = f"{self.TELEGRAM_BOT_TOKEN}:{self.CHAT_ID}".encode(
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
                target=self._run_inbound_listener,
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

        assert self.TELEGRAM_BOT_TOKEN is not None
        polling_bot = Bot(
            token=self.TELEGRAM_BOT_TOKEN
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

    def _safe_inbound_error(self, error):
        """
        Return an inbound-listener error string with Telegram token redacted.

        :param error: Exception or message object.
        :return: Safe message string.
        """

        message = str(error)  # Preserve existing concise error reporting.
        token = str(self.TELEGRAM_BOT_TOKEN or "")  # Resolve configured token without logging it.
        return message.replace(token, "[redacted]") if token else message  # Remove token if any dependency included it.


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
        text = re.sub(r"\x1B\[[0-?]*[ -/]*[@-~]", "", text)  # Remove ANSI escape sequences
        text = re.sub(r"\[\d+(?:;\d+)*m", "", text)  # Remove color codes
        return text  # Return the cleaned text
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
        return re.sub(
            r"([_\*\[\]\(\)~`>\#\+\-\=\|\{\}\.\!])", r"\\\1", str(text)
        )  # Escape the set of special characters for MarkdownV2
    except Exception:  # If any error occurs
        return text  # Return the original text


def resolve_telegram_queue_paths(bot: TelegramBot) -> tuple[str, str]:
    """
    Resolve durable outbound Telegram queue and lock paths.

    :param bot: TelegramBot instance.
    :return: Queue path and lock path tuple.
    """

    identity = f"{bot.TELEGRAM_BOT_TOKEN}:{bot.CHAT_ID}".encode(
        "utf-8", errors="ignore"
    )  # Build per-bot identity without writing token text
    digest = hashlib.sha256(identity).hexdigest()[:24]  # Build non-secret stable filename key
    base_dir = tempfile.gettempdir()  # Use per-machine temp storage shared by independent framework processes
    queue_path = os.path.join(
        base_dir, f"ddos_detector_telegram_outbound_{digest}.jsonl"
    )  # Store pending outbound messages durably
    lock_path = os.path.join(
        base_dir, f"ddos_detector_telegram_outbound_{digest}.lock"
    )  # Serialize producers and consumers across OS processes
    return queue_path, lock_path  # Return both queue coordination paths


def acquire_telegram_queue_lock(lock_path: str) -> Any:
    """
    Acquire one outbound Telegram queue lock.

    :param lock_path: Lock file path.
    :return: Open lock file object.
    """

    lock_file = open(lock_path, "a+", encoding="utf-8")  # Open shared advisory-lock file
    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)  # Hold exclusive ownership for one queue mutation or drain
    return lock_file  # Return lock owner handle


def release_telegram_queue_lock(lock_file: Any) -> None:
    """
    Release one outbound Telegram queue lock.

    :param lock_file: Open lock file object.
    :return: None.
    """

    try:  # Release advisory lock without affecting experiment flow
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)  # Release exclusive queue ownership
    except Exception:  # Preserve Telegram failure isolation
        pass  # Ignore lock-release failure during cleanup
    try:  # Close lock file descriptor after unlock
        lock_file.close()  # Close queue lock handle
    except Exception:  # Preserve Telegram failure isolation
        pass  # Ignore close failure during cleanup


def read_telegram_queue(queue_path: str) -> list[dict[str, Any]]:
    """
    Read pending outbound Telegram queue items.

    :param queue_path: Queue file path.
    :return: Pending queue items.
    """

    items: list[dict[str, Any]] = []  # Accumulate valid queue entries in file order
    try:  # Read queue file when it already exists
        with open(queue_path, "r", encoding="utf-8") as queue_file:  # Open queue for complete locked read
            for line in queue_file:  # Iterate durable records in append order
                text = line.strip()  # Normalize record text
                if not text:  # Skip empty records
                    continue  # Continue with next queue record
                try:  # Decode one queued message record
                    item = json.loads(text)  # Parse JSON queue item
                except json.JSONDecodeError as error:  # Detect a corrupted partial record
                    error_text = f"Telegram outbound queue record ignored: {error}"  # Build queue corruption message
                    print(f"{BackgroundColors.YELLOW}{error_text}{Style.RESET_ALL}")  # Report bad queue record
                    continue  # Avoid blocking all later valid messages
                if isinstance(item, dict):  # Accept only object records
                    items.append(item)  # Preserve valid queue item
    except FileNotFoundError:  # Missing queue means no pending outbound work
        return items  # Return empty queue
    return items  # Return pending records


def write_telegram_queue(queue_path: str, items: list[dict[str, Any]]) -> None:
    """
    Atomically replace pending outbound Telegram queue items.

    :param queue_path: Queue file path.
    :param items: Pending queue items.
    :return: None.
    """

    temp_path = f"{queue_path}.{os.getpid()}.tmp"  # Build process-specific replacement path
    with open(temp_path, "w", encoding="utf-8") as queue_file:  # Write replacement queue before atomic swap
        for item in items:  # Preserve current queue order
            queue_file.write(json.dumps(item, ensure_ascii=True, default=str) + "\n")  # Write one durable queue record
        queue_file.flush()  # Flush Python buffer before atomic replacement
        os.fsync(queue_file.fileno())  # Flush queue contents to disk before replacement
    os.replace(temp_path, queue_path)  # Atomically publish new queue state


def append_telegram_queue_item(queue_path: str, item: dict[str, Any]) -> None:
    """
    Append one outbound Telegram queue item.

    :param queue_path: Queue file path.
    :param item: Queue item to append.
    :return: None.
    """

    with open(queue_path, "a", encoding="utf-8") as queue_file:  # Open queue append-only under lock
        queue_file.write(json.dumps(item, ensure_ascii=True, default=str) + "\n")  # Write one pending record
        queue_file.flush()  # Flush Python buffer before releasing queue lock
        os.fsync(queue_file.fileno())  # Flush appended message before any sender can claim it


def enqueue_telegram_messages(bot: TelegramBot, messages: list[str], chat_id: Any = None) -> None:
    """
    Append outbound Telegram messages for serialized delivery.

    :param bot: TelegramBot instance.
    :param messages: Escaped Telegram message strings.
    :param chat_id: Optional chat identifier.
    :return: None.
    """

    queue_path, lock_path = resolve_telegram_queue_paths(bot)  # Resolve per-bot queue files
    lock_file = acquire_telegram_queue_lock(lock_path)  # Serialize enqueue with every producer and sender
    try:  # Keep enqueue atomic across independent OS processes
        item = {  # Build pending payload
            "created_at": time.time(),  # Store enqueue timestamp
            "pid": os.getpid(),  # Store producer process identity
            "chat_id": chat_id,  # Preserve optional target chat
            "messages": messages,  # Preserve escaped Telegram payload
            "attempts": 0,  # Start retryable attempt count
            "next_attempt_at": 0.0,  # Make new item immediately due
        }
        append_telegram_queue_item(queue_path, item)  # Store payload without overwriting siblings
    finally:  # Release queue ownership after durable append
        release_telegram_queue_lock(lock_file)  # Let another process enqueue or drain


def resolve_telegram_retry_delay(error: Exception, attempts: int) -> float:
    """
    Resolve retry delay for one Telegram delivery failure.

    :param error: Delivery exception.
    :param attempts: Queue delivery attempt count.
    :return: Delay seconds before next attempt.
    """

    retry_after = getattr(error, "retry_after", None)  # Read python-telegram-bot rate-limit delay when exposed
    if retry_after is not None and hasattr(retry_after, "total_seconds"):  # Accept datetime.timedelta retry values
        return min(float(retry_after.total_seconds()), TELEGRAM_QUEUE_RETRY_MAX_SECONDS)  # Bound rate-limit retry delay
    if retry_after is not None:  # Accept numeric retry values
        return min(float(retry_after), TELEGRAM_QUEUE_RETRY_MAX_SECONDS)  # Bound numeric rate-limit retry delay
    delay = TELEGRAM_QUEUE_RETRY_BASE_SECONDS * (2 ** max(0, attempts - 1))  # Compute exponential backoff
    return min(delay, TELEGRAM_QUEUE_RETRY_MAX_SECONDS)  # Bound retryable failure delay


def send_telegram_payload(bot: TelegramBot, messages: list[str], chat_id: Any = None) -> None:
    """
    Send one queued Telegram payload using existing bot delivery.

    :param bot: TelegramBot instance.
    :param messages: Escaped Telegram message strings.
    :param chat_id: Optional chat identifier.
    :return: None.
    """

    attempts = 0  # Count immediate rate-limit retries while this process owns delivery
    if getattr(bot, "bot", None) is None:  # Require initialized Telegram transport before acknowledging delivery
        raise RuntimeError("Bot not initialized.")  # Keep queued message pending when transport is unavailable
    while True:  # Retry bounded RetryAfter responses before requeueing
        try:  # Attempt actual Telegram API delivery
            asyncio.run(bot.send_messages(messages, chat_id))  # Reuse existing async sender and long-message splitting
            return  # Acknowledge only after existing sender returns successfully
        except RetryAfter as error:  # Respect Telegram API rate-limit feedback
            attempts += 1  # Count one immediate rate-limit retry
            if attempts >= TELEGRAM_QUEUE_RATE_LIMIT_ATTEMPTS:  # Bound in-lock rate-limit retries
                raise  # Return payload to queue for later recovery
            retry_after = resolve_telegram_retry_delay(error, attempts)  # Resolve bounded Telegram retry delay
            time.sleep(min(retry_after, TELEGRAM_QUEUE_RATE_LIMIT_MAX_SLEEP_SECONDS))  # Preserve API serialization


def defer_telegram_queue_item(item: dict[str, Any], error: Exception) -> bool:
    """
    Defer one failed outbound Telegram queue item.

    :param item: Queue item that failed delivery.
    :param error: Delivery exception.
    :return: True when item should remain queued.
    """

    if isinstance(error, BadRequest):  # Treat Telegram payload rejection as permanent for this exact message
        error_text = f"Telegram outbound message rejected permanently: {error}"  # Build permanent failure message
        print(f"{BackgroundColors.RED}{error_text}{Style.RESET_ALL}")  # Report permanent delivery failure
        return False  # Drop only permanent Telegram rejection so later messages continue
    attempts = int(item.get("attempts", 0) or 0) + 1  # Increase retryable attempt count
    delay = resolve_telegram_retry_delay(error, attempts)  # Compute recoverable delivery delay
    item["attempts"] = attempts  # Persist attempt count for bounded backoff
    item["last_error"] = str(error)  # Store concise latest failure evidence
    item["next_attempt_at"] = time.time() + delay  # Delay this item without blocking later due messages forever
    error_text = f"Telegram outbound delivery deferred for {delay:.1f}s: {error}"  # Build retryable failure message
    print(f"{BackgroundColors.YELLOW}{error_text}{Style.RESET_ALL}")  # Report retryable delivery failure
    return True  # Keep message recoverable in durable queue


def find_due_telegram_queue_index(items: list[dict[str, Any]], now: float) -> Any:
    """
    Find earliest due outbound Telegram queue index.

    :param items: Pending queue items.
    :param now: Current timestamp.
    :return: Queue index or None.
    """

    for index, item in enumerate(items):  # Scan queue in FIFO order
        next_attempt_at = float(item.get("next_attempt_at", 0.0) or 0.0)  # Read due timestamp
        if next_attempt_at <= now:  # Select first currently due item
            return index  # Return due queue index
    return None  # Report no due item


def drain_telegram_queue(bot: TelegramBot) -> None:
    """
    Deliver queued Telegram messages under one process-safe owner.

    :param bot: TelegramBot instance.
    :return: None.
    """

    queue_path, lock_path = resolve_telegram_queue_paths(bot)  # Resolve per-bot queue files
    lock_file = acquire_telegram_queue_lock(lock_path)  # Claim sole queue consumer ownership across OS processes
    try:  # Drain while preventing duplicate consumers
        while True:  # Continue until no due message remains
            items = read_telegram_queue(queue_path)  # Load current durable queue state
            now = time.time()  # Read one timestamp for due-message selection
            due_index = find_due_telegram_queue_index(items, now)  # Select earliest due queued item
            if due_index is None:  # No currently sendable messages
                return  # Leave delayed messages durable for later send lifecycles
            item = items[due_index]  # Claim one due item under the process lock
            try:  # Send before acknowledging queue removal
                messages = list(item.get("messages", []))  # Read queued Telegram payload
                send_telegram_payload(bot, messages, item.get("chat_id"))  # Deliver through existing API path
            except Exception as error:  # Preserve training when Telegram delivery fails
                items.pop(due_index)  # Remove failed item from its current FIFO position
                if defer_telegram_queue_item(item, error):  # Decide whether message remains recoverable
                    items.append(item)  # Move retryable failure behind other pending work
                write_telegram_queue(queue_path, items)  # Persist failure state before releasing ownership
                if isinstance(error, RetryAfter):  # Stop after rate limit so next lifecycle respects Telegram cooldown
                    return  # Leave queue durable for later drain attempt
                continue  # Continue with later due messages after non-rate-limit failure
            items.pop(due_index)  # Acknowledge only after Telegram sender returned successfully
            write_telegram_queue(queue_path, items)  # Persist successful removal exactly once under lock
    finally:  # Release queue owner after drain attempt
        release_telegram_queue_lock(lock_file)  # Allow other producers or consumers to proceed


def send_telegram_message(bot, messages, condition=True):
    """
    Sends a message via Telegram bot if configured and condition is met.

    :param bot: TelegramBot instance
    :param messages: List of messages to send
    :param condition: Additional condition to verify before sending
    :return: None
    """

    bot_token = getattr(bot, "TELEGRAM_BOT_TOKEN", None) if bot is not None else None  # Get bot token
    chat_id_val = getattr(bot, "CHAT_ID", None) if bot is not None else None  # Get chat ID
    if condition and bot is not None and bot_token and chat_id_val:  # If condition met and Telegram is configured
        try:  # Try to send message
            if isinstance(messages, str):  # If a single string is provided
                messages = [messages]  # Convert it to a list

            execution_suffix = f" - Execution ID: {str(EXECUTION_ID)}" if EXECUTION_ID else ""  # Preserve old prefix
            prefixed_messages = [  # Prefix each message with device info and running code
                escape_markdown_v2(
                    strip_ansi(f"{str(TELEGRAM_DEVICE_INFO)} - {str(RUNNING_CODE)}{execution_suffix}: {str(msg)}")
                )
                for msg in messages
            ]
            enqueue_telegram_messages(bot, prefixed_messages)  # Persist outbound message before any delivery attempt
            drain_telegram_queue(bot)  # Serialize actual Telegram delivery across independent framework processes
        except Exception as e:  # Preserve experiment flow after Telegram queue or delivery failure
            error_text = f"Telegram outbound send lifecycle failed: {e}"  # Build concise failure message
            print(f"{BackgroundColors.YELLOW}{error_text}{Style.RESET_ALL}")  # Report failure


def send_exception_via_telegram(exc_type, exc_value, exc_tb):  # Custom exception handler exposed for global use
    """
    Custom exception handler that sends uncaught exceptions to Telegram.

    :param exc_type: Exception type
    :param exc_value: Exception value
    :param exc_tb: Exception traceback object
    :return: None
    """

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
        print(f"{BackgroundColors.GREEN}Messages sent to Telegram chat.{Style.RESET_ALL}")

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
