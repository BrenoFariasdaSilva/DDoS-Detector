"""Present interactive ablation status separately from machine-readable results."""

from argparse import Namespace
import os
from pathlib import Path
import sys
from threading import Event, Thread
from typing import Any, TextIO


class BackgroundColors:
    """Match the bright green and cyan used by the dataset descriptor."""

    GREEN = CYAN = RESET = ""

    def __init__(self, stream: TextIO) -> None:
        if not stream.isatty() or "NO_COLOR" in os.environ or os.getenv("TERM") == "dumb":
            return
        try:
            from colorama import Fore, Style
        except ImportError:
            # The minimal offline replay environment omits terminal styling.
            return
        self.GREEN = Fore.LIGHTGREEN_EX
        self.CYAN = Fore.LIGHTCYAN_EX
        self.RESET = Style.RESET_ALL


def complete(options: Namespace, count: int) -> None:
    """Keep verbose stdout JSON-only and render available measurements once."""
    if options.quiet or not count:
        return
    stream = sys.stderr if options.verbose or sys.stderr.isatty() else sys.stdout
    colors = BackgroundColors(stream)
    metrics = options.resource_report["summary"] if options.resource_report else {}
    fields = [f"{count} dataset" + ("s" if count != 1 else "")]
    for key, unit in (
        ("wall_s", "s"),
        ("average_process_cpu_percent", "% CPU"),
        ("peak_sampled_rss_mib", "MiB sampled peak"),
    ):
        if metrics.get(key) is not None:
            fields.append(f"{metrics[key]:.2f} {unit}")
    label = f"{colors.GREEN}Ablation completed{colors.RESET}"
    print(" · ".join([label, *(f"{colors.CYAN}{field}{colors.RESET}" for field in fields)]), file=stream)


class Progress:
    """Maintain one stderr line, including while a single dataset is busy."""

    def __init__(self, options: Namespace) -> None:
        self.enabled = options.progress and not options.quiet and sys.stderr.isatty() and os.getenv("TERM") != "dumb"
        self.root = Path(options.dataset_root).resolve() if self.enabled else None
        self.bar: Any = None
        self.stop = Event()

    def __enter__(self) -> "Progress":
        if self.enabled:
            from tqdm import tqdm

            self.colors = BackgroundColors(sys.stderr)
            self.bar = tqdm(
                file=sys.stderr,
                leave=False,
                dynamic_ncols=True,
                colour="green" if self.colors.GREEN else None,
                desc=self._label("Scanning results"),
                bar_format="{desc} · {elapsed}",
            )
            if self.bar.disable:
                self.bar = None
                return self
            self.worker = Thread(target=self._tick, name="ablation-progress", daemon=True)
            self.worker.start()
        return self

    def _tick(self) -> None:
        while not self.stop.wait(1):
            self.bar.refresh()

    def _label(self, label: str) -> str:
        return f"{self.colors.GREEN}{label}{self.colors.RESET}"

    def phase(self, label: str) -> None:
        """Show elapsed time without claiming an ETA for an unmeasured stage."""
        if self.bar is not None:
            with self.bar.get_lock():
                self.bar.bar_format = "{desc} · {elapsed}"
                self.bar.set_description_str(self._label(label))

    def dataset(self, name: str, completed: int, total: int) -> None:
        """Display completed dataset count and estimate remaining analysis time."""
        if self.bar is None:
            return
        with self.bar.get_lock():
            if not completed:
                self.bar.reset(total=total)
            self.bar.n = completed
            self.bar.bar_format = "{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} {elapsed} ETA {remaining}"
            if completed == total:
                self.bar.set_description_str(self._label("Analyzed"))
                return
            if self.root and Path(name).is_relative_to(self.root):
                name = str(Path(name).relative_to(self.root))
            columns = self.bar.ncols or 80
            label = "Analyzing" if columns >= 65 else "Run"
            available = max(4, columns - len(label) - 45)
            clean = "".join(c for c in name if c.isprintable())
            if len(clean) > available:
                clean = "..." + clean[-(available - 3) :]
            self.bar.set_description_str(f"{self._label(label)} {self.colors.CYAN}{clean}{self.colors.RESET}")

    def __exit__(self, *exc: object) -> None:
        if self.bar is not None:
            self.stop.set()
            self.worker.join()
            self.bar.close()
