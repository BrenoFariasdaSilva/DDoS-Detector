"""Measure one process-cold and one warm report on Linux or macOS."""

import argparse
import hashlib
import json
import platform
import resource
import sys
import time
from typing import Any

import numpy
import scipy.stats

from utils.stacking.statistics_summary import AGGREGATED_METRICS, build_summary_rows


def digest(value: Any) -> str:
    """Preserve insertion order, including the order of output fields."""
    return hashlib.sha256(json.dumps(value, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def fixture(case: str) -> dict:
    """Keep the original audit serialization while varying finite counts."""
    groups = {}
    for i in range(128):
        runs = {
            r: {
                key: ((i + r + j) % 101) / 100
                for j, (key, *_) in enumerate(AGGREGATED_METRICS)
                if case == "complete" or r <= (i + j) % 11
            }
            for r in range(1, 11)
        }
        groups[str(i)] = dict(representative={"dataset": str(i)}, runs=list(runs), run_rows=runs)
    return groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("complete", "sparse"))
    args = parser.parse_args()
    if sys.platform not in ("linux", "darwin"):
        parser.error("RSS units require Linux or macOS")
    groups = fixture(args.case)
    source = digest(groups)
    previous = None
    for call in ("cold", "warm"):
        before = resource.getrusage(resource.RUSAGE_SELF)
        start = time.perf_counter()
        rows = build_summary_rows(groups)
        elapsed = time.perf_counter() - start
        after = resource.getrusage(resource.RUSAGE_SELF)
        result = digest(rows)
        if len(rows) != len(groups) or digest(groups) != source or (previous is not None and previous != result):
            raise RuntimeError("Missing groups, mutated inputs or divergent reports")
        previous = result
        cpu = (after.ru_utime - before.ru_utime) + (after.ru_stime - before.ru_stime)
        record = dict(
            case=args.case,
            call=call,
            input=source,
            output=result,
            ms=elapsed * 1000,
            groups_per_s=len(rows) / elapsed,
            cpu_percent=100 * cpu / elapsed,
            rss_mib=after.ru_maxrss / (2**20 if sys.platform == "darwin" else 1024),
            blocks_in=after.ru_inblock - before.ru_inblock,
            blocks_out=after.ru_oublock - before.ru_oublock,
            gpu_percent=None,
            vram_mib=None,
            python=platform.python_version(),
            scipy=scipy.__version__,
            numpy=numpy.__version__,
        )
        print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
