"""Provision Playwright and render result tables without a desktop/browser dependency.

All browser downloads belong to the active Python environment. Installation and
health checks are shared by Make, direct CLI entry points and lazy exporters.
Keep module imports in the standard library so a fresh checkout can explain
both preflight and the browser child command before dependency installation.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any, cast

_ROOT = Path(__file__).resolve().parents[1]
_SCRIPT = Path(__file__).resolve()
_LOCK = threading.RLock()
_backend: tuple[int, str] | None = None
_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _log(message: str) -> None:
    print(f"[TABLE IMAGES] {message}", flush=True)


def browser_directory() -> Path:
    """Keep browser revisions in the venv, separate from its pip packages."""
    return Path(sys.prefix).resolve() / "playwright-browsers"


def _environment() -> dict[str, str]:
    env = os.environ.copy()
    env["PLAYWRIGHT_BROWSERS_PATH"] = str(browser_directory())
    env["PIP_USER"] = "0"
    env.setdefault("PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT", "30000")
    return env


def _run(command: list[str], timeout: float) -> None:
    """Bound external operations; preserve the useful tail of failure output."""
    try:
        result = subprocess.run(
            command,
            env=_environment(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise RuntimeError(f"{command[1:]}: {exc}") from exc
    if result.returncode:
        raise RuntimeError(f"{command[1:]} exited {result.returncode}: {result.stdout[-3000:]}")


def _package_requirement() -> str:
    for line in (_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.lower().startswith("playwright=="):
            return line.strip()
    raise RuntimeError("Playwright must be pinned in requirements.txt")


def _ensure_package() -> None:
    # Never use a global pip or silently mutate a system Python installation.
    try:
        _run([sys.executable, "-c", "from playwright.sync_api import sync_playwright"], 30)
        return
    except RuntimeError:
        if sys.prefix == sys.base_prefix:
            raise RuntimeError("Playwright is unavailable; use the project's virtual environment")
    _log("Installing/repairing Playwright in the active virtual environment")
    _run([sys.executable, "-m", "pip", "install", "--no-user", "--force-reinstall", _package_requirement()], 300)


def _install_chromium() -> None:
    if sys.platform.startswith("linux"):
        from importlib.metadata import version

        try:
            release = platform.freedesktop_os_release()
        except OSError:
            release = {}
        # Playwright 1.58 has no Chromium download for Ubuntu 26.04.
        if release.get("ID") == "ubuntu" and release.get("VERSION_ID") == "26.04" and version("playwright") == "1.58.0":
            raise RuntimeError("No managed build for Ubuntu 26.04 with Playwright 1.58.0")
    _log(f"Installing Chromium into {browser_directory()}")
    _run([sys.executable, "-m", "playwright", "install", "chromium"], 600)


def _install_linux_dependencies() -> None:
    if not sys.platform.startswith("linux"):
        return
    command = [sys.executable, "-m", "playwright", "install-deps", "chromium"]
    if os.geteuid() != 0:
        sudo = shutil.which("sudo")
        if not sudo:
            raise RuntimeError("Linux browser libraries require administrator access; sudo unavailable")
        # Never block detached jobs waiting for a sudo password.
        command = [sudo, "-n", "--", *command]
    _log("Installing Chromium system libraries (non-interactive)")
    _run(command, 600)


def _verify_png(path: Path) -> None:
    from PIL import Image

    with path.open("rb") as stream:
        if stream.read(8) != _PNG_SIGNATURE:
            raise ValueError(f"Not a PNG: {path}")
    with Image.open(path) as image:
        if image.width <= 0 or image.height <= 0:
            raise ValueError(f"Empty PNG: {path}")
        image.verify()


def _browser_render(html: Path, output: Path, timeout_ms: int, backend: str) -> None:
    """Executed in a child interpreter, including when caller has an asyncio loop."""
    from playwright.sync_api import sync_playwright

    options: dict[str, Any] = {"headless": True, "timeout": timeout_ms}
    if backend.startswith("channel:"):
        options["channel"] = backend.split(":", 1)[1]
    elif backend.startswith("executable:"):
        options["executable_path"] = backend.split(":", 1)[1]
    elif backend != "managed":
        raise ValueError(f"Unknown browser backend: {backend}")
    with sync_playwright() as playwright:
        with playwright.chromium.launch(**options) as browser:
            page = browser.new_page(device_scale_factor=1, java_script_enabled=False)
            page.set_default_timeout(timeout_ms)
            # Results are local data; never fetch remote resources or execute scripts.
            page.route("**/*", lambda route: route.abort())
            page.set_content(html.read_text(encoding="utf-8"), wait_until="load", timeout=timeout_ms)
            table = page.locator("table").first
            table.screenshot(path=str(output), timeout=timeout_ms, animations="disabled")
    _verify_png(output)


def _browser_subprocess(html: Path, output: Path, timeout_ms: int, backend: str) -> None:
    _run(
        [
            sys.executable,
            str(_SCRIPT),
            "--render",
            str(html),
            str(output),
            "--timeout-ms",
            str(timeout_ms),
            "--backend",
            backend,
        ],
        max(30, timeout_ms / 1000 * 3 + 15),
    )
    _verify_png(output)


def _probe(backend: str) -> None:
    """Check actual Chromium launch and PNG screenshot, not merely importability."""
    if backend == "managed" and not any(browser_directory().glob("chromium*")):
        raise RuntimeError("Chromium has not been installed in this environment")
    with tempfile.TemporaryDirectory(prefix="ddos-table-probe-") as directory:
        html = Path(directory) / "table.html"
        png = Path(directory) / "table.png"
        html.write_text("<table><tr><td>Chromium ready</td></tr></table>", encoding="utf-8")
        _browser_subprocess(html, png, 15000, backend)


def _system_backends():
    for name in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable", "msedge"):
        executable = shutil.which(name)
        if executable:
            yield f"executable:{executable}"
    yield "channel:chrome"
    yield "channel:msedge"


def _prepare_browser() -> str:
    _ensure_package()
    try:
        _probe("managed")
        return "managed"
    except (OSError, RuntimeError, ValueError) as exc:
        _log(f"Managed Chromium needs setup: {exc}")
    try:
        _install_chromium()
        try:
            _probe("managed")
        except (OSError, RuntimeError, ValueError):
            if not sys.platform.startswith("linux"):
                raise
            _install_linux_dependencies()
            _probe("managed")
        return "managed"
    except (OSError, RuntimeError, ValueError) as exc:
        _log(f"Managed Chromium unavailable: {exc}")
    for backend in _system_backends():
        try:
            _probe(backend)
            return backend
        except (OSError, RuntimeError, ValueError):
            continue
    return "native"


def _native_render(html: Path, output: Path) -> None:
    """Browser-free PNG fallback: preserve displayed text and zebra rows.

    Use the Styler HTML (not reconstructed numeric values), including its headers,
    index, formatting, and spans. CSS-specific decoration is not guaranteed.
    """
    from bs4 import BeautifulSoup, Tag
    from PIL import Image, ImageDraw, ImageFont

    table = BeautifulSoup(html.read_text(encoding="utf-8"), "html.parser").find("table")
    if table is None:
        raise ValueError("No table in rendered Styler HTML")
    # Expand row/column spans without duplicating the original displayed label.
    occupied: dict[tuple[int, int], str] = {}
    headers: set[int] = set()
    rows = table.find_all("tr")
    for r, row in enumerate(rows):
        if row.find_parent("thead") is not None:
            headers.add(r)
        col = 0
        for cell_node in row.find_all(["th", "td"], recursive=False):
            cell = cast(Tag, cell_node)
            while (r, col) in occupied:
                col += 1
            rowspan = int(cast(str, cell.get("rowspan", "1")))
            colspan = int(cast(str, cell.get("colspan", "1")))
            for rr in range(r, r + rowspan):
                for cc in range(col, col + colspan):
                    occupied[rr, cc] = ""
            occupied[r, col] = cell.get_text(" ", strip=False).replace("\xa0", " ")
            col += colspan
    if not occupied:
        raise ValueError("No cells in rendered Styler HTML")
    height = max(r for r, _ in occupied) + 1
    width = max(c for _, c in occupied) + 1
    # Matplotlib ships DejaVu Sans even on minimal/headless systems.
    import matplotlib

    font = ImageFont.truetype(str(Path(matplotlib.get_data_path()) / "fonts/ttf/DejaVuSans.ttf"), 14)
    pad = 8
    line_height = 20
    max_cell = 560

    def wrap(text: str) -> list[str]:
        lines = []
        for paragraph in text.splitlines() or [""]:
            current = ""
            for word in paragraph.split(" "):
                candidate = f"{current} {word}" if current else word
                if font.getlength(candidate) <= max_cell:
                    current = candidate
                    continue
                if current:
                    lines.append(current)
                current = ""
                for char in word:
                    if current and font.getlength(current + char) > max_cell:
                        lines.append(current)
                        current = ""
                    current += char
            lines.append(current)
        return lines or [""]

    cells = [[wrap(occupied.get((r, c), "")) for c in range(width)] for r in range(height)]
    widths = [
        max(48, int(max(font.getlength(line) for row in cells for line in row[c]) + 2 * pad + 1)) for c in range(width)
    ]
    heights = [max(len(lines) for lines in row) * line_height + 2 * pad for row in cells]
    image = Image.new("RGB", (sum(widths) + 1, sum(heights) + 1), "white")
    draw = ImageDraw.Draw(image)
    y = 0
    for r, rendered_row in enumerate(cells):
        x = 0
        fill = "#dbe3ed" if r in headers else ("#f1f1f1" if r % 2 else "white")
        for c, lines in enumerate(rendered_row):
            draw.rectangle((x, y, x + widths[c], y + heights[r]), fill=fill, outline="#d0d0d0")
            for i, line in enumerate(lines):
                draw.text((x + pad, y + pad + i * line_height), line, fill="#202020", font=font)
            x += widths[c]
        y += heights[r]
    image.save(output, format="PNG")
    image.close()
    _verify_png(output)


def _probe_native() -> None:
    with tempfile.TemporaryDirectory(prefix="ddos-native-probe-") as directory:
        html = Path(directory) / "table.html"
        png = Path(directory) / "table.png"
        html.write_text(
            "<table><thead><tr><th>Ready</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>", encoding="utf-8"
        )
        _native_render(html, png)


def ensure_table_images() -> str:
    """Return the cached backend or probe it under process and installation locks.

    Require filelock for setup. Browser failures select the native renderer.
    Propagate native probe errors without caching an unverified backend.
    """
    from filelock import FileLock

    global _backend
    with _LOCK:
        if _backend is not None and _backend[0] == os.getpid():
            return _backend[1]
        backend = "native"
        try:
            directory = browser_directory()
            directory.mkdir(parents=True, exist_ok=True)
            with FileLock(str(directory / ".ddos-install.lock"), timeout=1500):
                backend = _prepare_browser()
        except Exception as exc:
            _log(f"Browser setup unavailable: {exc}")
        # Verify fallback as well, so missing rendering dependencies fail at startup.
        if backend == "native":
            _probe_native()
            _log("WARNING: using verified browser-free PNG rendering; CSS styling may differ")
        else:
            _log(f"Verified Chromium screenshot ({backend})")
        _backend = (os.getpid(), backend)
        return backend


def preflight_table_images() -> None:
    """CLI preflight: leave help/version invocations side-effect free."""
    if not any(arg in {"-h", "--help", "--version"} for arg in sys.argv[1:]):
        ensure_table_images()


def render_table_image(styled_df: Any, output_path: str | Path, *, timeout_ms: int = 30000) -> str:
    """Write a verified PNG atomically. Fall back if Chromium later fails."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    backend = ensure_table_images()
    if not hasattr(styled_df, "to_html"):
        raise TypeError("Expected a pandas DataFrame or Styler")
    # No silent pandas Styler truncation, and preserve the supplied CSS/formatters.
    import pandas as pd

    if isinstance(styled_df, pd.DataFrame):
        styled_df = styled_df.style
    data = styled_df.data
    with pd.option_context("styler.render.max_elements", max(1, int(data.size))):
        markup = styled_df.to_html(max_rows=len(data), max_columns=len(data.columns))
    markup = (
        "<!doctype html><html><head><meta charset='utf-8'><meta http-equiv='Content-Security-Policy'"
        " content=\"default-src 'none'; style-src 'unsafe-inline'; img-src"
        " data:\"><style>body{margin:0;background:white;font:14px"
        " Arial,sans-serif}table{border-collapse:collapse;background:white;width:max-content}th,td{padding:6px"
        " 9px;text-align:right;white-space:pre-wrap;overflow-wrap:anywhere;max-width:650px}thead"
        " th{background:#e5e7eb;border-bottom:1px solid #aaa}</style></head><body>"
        + markup
        + "</body></html>"
    )
    with tempfile.TemporaryDirectory(prefix=".ddos-table-", dir=target.parent) as directory:
        html = Path(directory) / "table.html"
        png = Path(directory) / "table.png"
        html.write_text(markup, encoding="utf-8")
        if backend != "native":
            try:
                _browser_subprocess(html, png, timeout_ms, backend)
            except (OSError, RuntimeError, ValueError) as exc:
                _log(f"WARNING: Chromium export failed for {target.name}; using browser-free renderer: {exc}")
                backend = "native"
        if backend == "native":
            _native_render(html, png)
        _verify_png(png)
        os.replace(png, target)
    _log(f"Saved {target} ({backend})")
    return backend


def build_cli_parser(prog: str | None = None) -> argparse.ArgumentParser:
    """Build fresh table-image options for the invoked or supplied program without running setup."""
    parser = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Check table-image support or render one local table. With no --render, run preflight.\n"
            "Help needs only Python and exits before setup. No YAML settings or positional arguments.\n"
            "Make experiment-dependencies runs preflight without forwarding ARGS.\n"
            "Repeated options use the last value or path pair."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Preflight requires filelock. Managed setup needs write access to create\n"
            "sys.prefix/playwright-browsers and waits up to 1500 seconds for the install lock.\n"
            "Setup can reinstall pinned Playwright in a virtual environment, download Chromium\n"
            "and install Linux libraries as root or with sudo -n. Allow network and disk space.\n"
            "Child processes use that browser directory over PLAYWRIGHT_BROWSERS_PATH,\n"
            "PIP_USER=0 and PLAYWRIGHT_DOWNLOAD_CONNECTION_TIMEOUT (default 30000 ms).\n"
            "Import, pip and browser or library setup limits are 30, 300 and 600 seconds\n"
            "respectively. Browser probes use temporary files and a 15000 ms timeout.\n"
            "After managed Chromium fails, browser setup can try PATH executables and\n"
            "Chrome or Edge channels. Setup errors can select the native fallback using\n"
            "Beautiful Soup, Pillow and Matplotlib. Styling may differ. A failed native\n"
            "probe stops preflight. Check dependencies, permissions and network access.\n"
            "\nExamples (the last two perform real work)\n"
            "  python -B -m utils.table_images --help\n"
            "  python -m utils.table_images\n"
            "  python utils/table_images.py --render \"my table.html\" \"my table.png\"\n"
            "    (append --backend channel:chrome --timeout-ms 15000 on the same line)"
        ),
    )
    parser.add_argument(
        "--render",
        nargs=2,
        metavar=("HTML", "PNG"),
        help=(
            "Internal browser worker. Supply two paths in order, relative to the working directory or absolute."
            " Quote spaces. Read UTF-8 HTML and screenshot its first table to a distinct writable .png file,"
            " overwriting existing output before PNG verification. Requires Playwright, a working Chromium"
            " backend and Pillow. JavaScript is disabled and routed requests are blocked. No installation or"
            " native fallback here. Missing tables, launch errors or invalid PNGs can fail the command."
        ),
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=30000,
        help=(
            "Integer milliseconds per browser operation with --render (default 30000). Use a positive value."
            " Zero disables Playwright timeouts. Negative integers parse without a range check and may fail."
            " The parent exporter separately limits the child to max(30, 3 * timeout_ms / 1000 + 15) seconds."
            " Ignored during preflight."
        ),
    )
    parser.add_argument(
        "--backend",
        default="managed",
        help=(
            "Browser for --render only. Use managed (default), channel:NAME for an installed Playwright"
            " channel such as chrome or msedge, or executable:PATH for a trusted Chromium binary."
            " Quote the entire value for spaces. Other forms including native fail at render time."
            " Preflight selects its own backend."
        ),
    )
    return parser


def main() -> None:
    """Parse the table-image command, then run preflight or pass both paths and controls to the browser."""
    args = build_cli_parser().parse_args()
    if args.render:
        _browser_render(Path(args.render[0]), Path(args.render[1]), args.timeout_ms, args.backend)
    else:
        ensure_table_images()


if __name__ == "__main__":
    main()
