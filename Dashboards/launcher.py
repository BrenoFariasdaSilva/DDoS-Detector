"""Run the local dashboard on the first available configured loopback port."""

import os
import re
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from urllib.error import URLError
from urllib.request import urlopen


def launch_settings(environ):
    """Validate the launcher configuration without passing shell text to Streamlit."""
    try:
        port = int(environ.get("DASHBOARD_PORT", "8517"))
        attempts = int(environ.get("DASHBOARD_MAX_PORT_ATTEMPTS", "100"))
    except ValueError as error:
        raise ValueError("Dashboard port and attempt limit must be integers") from error
    if not 1 <= port <= 65535 or attempts < 1:
        raise ValueError("Dashboard port or attempt limit is outside the TCP port range")
    automatic = environ.get("DASHBOARD_AUTO_PORT", "true").lower()
    headless = environ.get("DASHBOARD_HEADLESS", "false").lower()
    if automatic not in ("true", "false") or headless not in ("true", "false"):
        raise ValueError("DASHBOARD_AUTO_PORT and DASHBOARD_HEADLESS must be true or false")
    path = environ.get("DASHBOARD_BASE_URL_PATH", "DDoS-Detector").strip("/")
    if path and not re.fullmatch(r"[A-Za-z0-9_-]+(?:/[A-Za-z0-9_-]+)*", path):
        raise ValueError("Invalid dashboard base URL path")
    watcher = environ.get("DASHBOARD_FILE_WATCHER", "poll")
    if watcher not in ("auto", "watchdog", "poll", "none"):
        raise ValueError("Invalid dashboard file watcher type")
    return port, min(attempts, 65536 - port) if automatic == "true" else 1, path, headless, watcher


def available(port):
    """Check loopback availability; a later bind race is handled by retrying."""
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def dashboard_url(port, path):
    """Return the public local URL from the same settings passed to Streamlit."""
    return f"http://127.0.0.1:{port}/{path + '/' if path else ''}"


def streamlit_command(port, path, headless, watcher):
    """Build an argument vector so configuration cannot execute shell commands."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "Dashboards/app.py",
        "--server.address=127.0.0.1",
        f"--server.port={port}",
        f"--server.baseUrlPath={path}",
        f"--server.headless={headless}",
        "--server.showEmailPrompt=false",
        "--browser.serverAddress=127.0.0.1",
        f"--browser.serverPort={port}",
        "--browser.gatherUsageStats=false",
        "--logger.hideWelcomeMessage=true",
        f"--server.fileWatcherType={watcher}",
    ]


def healthy(url):
    """Probe the route below the configured base path."""
    try:
        with urlopen(url + "_stcore/health", timeout=0.5) as response:
            return response.status == 200
    except (OSError, URLError):
        return False


def relay_output(stream, lines, port, url, started):
    """Keep startup diagnostics visible while retaining only recent lines for bind errors."""
    for line in stream:
        lines.append(line)
        print(line, end="", flush=True)
        if f"Uvicorn server started on 127.0.0.1:{port}" in line or f"URL: {url.rstrip('/')}" in line:
            started.set()


def main():
    """Retry address conflicts only; preserve every other Streamlit failure."""
    try:
        preferred, attempts, path, headless, watcher = launch_settings(os.environ)
    except ValueError as error:
        print(f"Dashboard configuration error: {error}", file=sys.stderr)
        return 2
    print("Starting DDoS-Detector Results Dashboard...", flush=True)
    print(f"Preferred port: {preferred}", flush=True)
    for port in range(preferred, preferred + attempts):
        if not available(port):
            print(f"Port {port} is already in use. Trying the next port...", flush=True)
            continue
        url = dashboard_url(port, path)
        server = subprocess.Popen(
            streamlit_command(port, path, headless, watcher),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines: deque[str] = deque(maxlen=100)
        started = threading.Event()
        relay = threading.Thread(target=relay_output, args=(server.stdout, lines, port, url, started), daemon=True)
        relay.start()
        try:
            for _ in range(100):
                if server.poll() is not None:
                    break
                if started.is_set() and healthy(url):
                    print(f"Selected port: {port}\nURL: {url}", flush=True)
                    return server.wait()
                time.sleep(0.1)
        except KeyboardInterrupt:
            if server.poll() is None:
                server.terminate()
            server.wait()
            return 130
        if server.poll() is None:
            server.terminate()
            server.wait()
        relay.join(timeout=1)
        log = "".join(lines)
        if re.search(r"(address already in use|port \d+ is already in use|errno 48|errno 98)", log, re.I):
            print(f"Port {port} became unavailable. Trying the next port...", flush=True)
            continue
        print(f"Dashboard failed to start on port {port}.", file=sys.stderr)
        return server.returncode or 1
    print(f"No available port in {attempts} candidate(s) starting at {preferred}.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
