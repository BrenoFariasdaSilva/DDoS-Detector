"""Private, bounded SQLite workspaces for a single results-only refresh."""

from argparse import Namespace
from collections.abc import Iterator
from contextlib import closing, contextmanager
from contextvars import ContextVar
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile
from typing import Any

from .resources import sampling

MIB = 1024**2
SCHEMA = """
CREATE TABLE sources(id INTEGER PRIMARY KEY, dataset TEXT, path TEXT, digest TEXT, kind TEXT, errors TEXT);
CREATE TABLE records(source INTEGER, position INTEGER, number INTEGER, payload TEXT,
                     PRIMARY KEY(source,position)) WITHOUT ROWID;
CREATE TABLE candidates(batch INTEGER, identity TEXT, payload TEXT);
CREATE INDEX candidate_key ON candidates(batch,identity);
CREATE TABLE observations(batch INTEGER, identity TEXT, payload TEXT, PRIMARY KEY(batch,identity)) WITHOUT ROWID;
CREATE TABLE conflicts(batch INTEGER, identity TEXT, payload TEXT);
CREATE TABLE memberships(batch INTEGER, block TEXT, identity TEXT);
CREATE INDEX group_keys ON memberships(batch,block,identity);
CREATE TABLE blocks(batch INTEGER, block TEXT, position INTEGER, PRIMARY KEY(batch,block)) WITHOUT ROWID;
CREATE INDEX block_order ON blocks(batch,position);
"""


class CapacityError(Exception):
    """Distinguish storage failures from rejected input records."""


class Store:
    """Maintain deterministic batches and stop before the configured storage limit."""

    def __init__(self, connection: sqlite3.Connection, root: Path, config: dict[str, Any]) -> None:
        self.db = connection
        self.root = root
        self.config = config
        self.budget = config["temporary_storage_budget_mb"] * MIB
        self.reserve = config["minimum_free_disk_mb"] * MIB
        self.memory = config["memory_budget_mb"] * MIB
        self.fetch = min(config["fetch_size"], max(1, self.memory // 65536))
        self.chunk = min(config["chunk_size"], max(1, self.memory // 65536))
        self.process = sampling.read(lambda: sampling.psutil.Process())
        self.serial = 0
        self.peak = 0
        self.scan_only = False
        self.page = connection.execute("PRAGMA page_size").fetchone()[0]
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(f"PRAGMA cache_size=-{min(8192, max(128, self.memory//8192))}")
        self.check()
        connection.executescript(SCHEMA)
        self.check()

    def batch(self) -> int:
        """Return an execution-local grouping namespace."""
        rss = sampling.read(lambda: self.process.memory_info().rss)
        if rss is not None:
            # A soft target controls future reads, never the size of a scientific sample.
            records = max(1, (self.memory - rss) // 65536)
            self.fetch = min(self.config["fetch_size"], records)
            self.chunk = min(self.config["chunk_size"], max(16, records), max(1, self.memory // 65536))
        self.serial += 1
        return self.serial

    def check(self, extra: int = 0, *, pending: int = 0) -> None:
        """Budget the database, current journal and any member being decoded."""
        try:
            free = shutil.disk_usage(self.root).free - self.reserve
            used = sum(p.stat().st_size for p in self.root.iterdir())
            size = (self.root / "work.sqlite3").stat().st_size
        except OSError as error:
            raise CapacityError("Temporary storage check failed") from error
        self.peak = max(self.peak, used + extra)
        available = min(self.budget - used - extra, free - pending)
        pages = self.db.execute("PRAGMA page_count").fetchone()[0]
        # Leave room for a rollback journal including page numbers, checksums and headers.
        # Recheck during long transactions since other processes can consume free space.
        headroom = 2 * self.page + max(size, pages * self.page) + pages * 16
        cap = (size + available - headroom) // self.page
        if available < self.page or cap < pages:
            raise CapacityError("Insufficient temporary storage or free disk reserve")
        self.db.execute(f"PRAGMA max_page_count={cap}")

    def group_limit(self, size: int) -> None:
        """Fail explicitly instead of truncating a scientific group."""
        if size > self.memory:
            raise CapacityError("A single comparison group exceeds the soft memory target. Narrow the selection.")


CURRENT: ContextVar[Store | None] = ContextVar("ablation_workspace", default=None)


def strategy(options: Namespace, input_bytes: int) -> str:
    """Choose scratch storage from the frozen inventory and the effective soft target."""
    requested = options.execution_strategy
    if requested != "auto":
        return requested
    config = options.config["execution"]["streaming"]
    if not config["enabled"] or not config["spill_to_disk"]:
        return "memory"
    # Compressed sizes cannot reliably estimate the decoded inventory.
    if options.archives:
        return "streaming"
    target = config["memory_budget_mb"] * MIB
    available = sampling.read(lambda: sampling.psutil.virtual_memory().available)
    if available is not None:
        target = min(target, available)
    # Allow eight times the source bytes for retained structures, plus 20% headroom.
    return "streaming" if input_bytes and 10 * input_bytes >= target else "memory"


@contextmanager
def workspace(options: Namespace, *, input_bytes: int = 0) -> Iterator[Store | None]:
    """Close every cursor and connection before releasing only the private directory."""
    from .resources.monitor import disk

    selected = strategy(options, input_bytes)
    if (metrics := disk()) is not None:
        metrics["storage_strategy"] = selected
    if selected == "memory":
        yield None
        return
    config = options.config["execution"]["streaming"]
    parent = config["temporary_directory"]
    base = Path(parent or tempfile.gettempdir()).expanduser().absolute()
    if (parent and base.is_symlink()) or not base.is_dir():
        raise ValueError("Expected a real temporary directory without redirects")
    base = base.resolve(strict=True)
    for location in [options.dataset_root, *options.dataset_paths]:
        if base.is_relative_to(Path(location).resolve()):
            raise ValueError("Temporary storage cannot be inside a selected dataset")
    parent = str(base)
    root = Path(tempfile.mkdtemp(prefix="ablation-", dir=parent))
    try:
        with closing(sqlite3.connect(root / "work.sqlite3")) as connection:
            store = Store(connection, root, config)
            marker = CURRENT.set(store)
            try:
                yield store
            finally:
                CURRENT.reset(marker)
                if (metrics := disk()) is not None:
                    metrics["temporary_peak_observed_bytes"] = store.peak
    except (CapacityError, sqlite3.Error) as error:
        raise ValueError(f"Intermediate storage failed: {error}") from error
    finally:
        if config["cleanup_temporary_files"]:
            shutil.rmtree(root)
        else:
            print(f"Retained private intermediate storage at {root}", file=sys.stderr)
