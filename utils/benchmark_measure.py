"""Measure one owned, sequential foreground child without global monitors or signals."""

import json
import os
from pathlib import Path
import resource
import subprocess
import time

import psutil

from utils.benchmark_options import ROOT


def storage(folder: Path) -> int:
    """Sum logical lengths of regular files in the private workload directory."""
    return sum(p.stat().st_size for p in folder.rglob("*") if not p.is_symlink() and p.is_file())


def cpu() -> float:
    """Read kernel accounting for waited-for children, including reaped descendants."""
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def sample(process: psutil.Process) -> tuple[int, int]:
    """Never substitute system memory for an inaccessible process tree."""
    total = misses = 0
    try:
        children = process.children(recursive=True)
    except psutil.Error:
        children = []
        misses += 1
    for child in [process, *children]:
        try:
            total += child.memory_info().rss
        except psutil.Error:
            misses += 1
    return total, misses


def measure(command: list[str], home: Path, log: Path, sample_ms: int) -> tuple[dict, dict]:
    """Sample the foreground child tree and keep stdout and stderr out of memory."""
    env = dict(
        PATH=os.defpath,
        HOME=str(home),
        TMPDIR=str(home),
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONNOUSERSITE="1",
        DDOS_NOTIFICATIONS_DISABLED="1",
        STREAMLIT_BROWSER_GATHER_USAGE_STATS="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
    )
    before = storage(home)
    peak = count = misses = 0
    out = log.with_suffix(".stdout")
    with out.open("xb") as stdout, log.with_suffix(".stderr").open("xb") as stderr:
        used = cpu()
        start = time.perf_counter()
        with subprocess.Popen(
            command, env=env, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr
        ) as child:
            process = psutil.Process(child.pid)
            while child.poll() is None:
                rss, lost = sample(process)
                peak = max(peak, rss)
                count += 1
                misses += lost
                try:
                    child.wait(timeout=sample_ms / 1000)
                except subprocess.TimeoutExpired:
                    continue
        wall = time.perf_counter() - start
        seconds = cpu() - used
    if child.returncode != 0 or not peak:
        raise RuntimeError(f"{log.name} failed or had no RSS samples (exit {child.returncode}). See private logs.")
    with out.open("rb") as stream:
        stream.seek(max(0, stream.seek(0, 2) - 65536))
        result = json.loads(stream.read().splitlines()[-1])
    after = storage(home)
    return result, dict(
        wall_s=wall,
        cpu_s=seconds,
        peak_sampled_rss_bytes=peak,
        samples=count,
        rss_quality="sparse" if count < 3 else ("partial" if misses else "sampled"),
        missed_processes=misses,
        storage_bytes=after,
        storage_delta_bytes=after - before,
        exit_code=child.returncode,
    )
