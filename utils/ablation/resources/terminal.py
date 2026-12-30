"""Present interactive ablation status separately from machine-readable results."""

from argparse import Namespace
import os
import sys
from typing import TextIO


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
