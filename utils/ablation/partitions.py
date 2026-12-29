"""Ordered scratch tables for exact within-group statistics and replayable exports."""

from collections.abc import Iterator, Sequence
from itertools import groupby
import json
from statistics import mean
from typing import overload

from .effects import Record
from .storage import Store

SCHEMA = """
CREATE TABLE IF NOT EXISTS measurements(batch INTEGER, identity TEXT, design TEXT, source TEXT,
    value REAL, payload TEXT);
CREATE INDEX IF NOT EXISTS metric_order ON measurements(batch,identity);
CREATE INDEX IF NOT EXISTS source_order ON measurements(batch,design,source);
CREATE TABLE IF NOT EXISTS seen_pairs(batch INTEGER, pair TEXT, PRIMARY KEY(batch,pair)) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS estimates(batch INTEGER, site TEXT, payload TEXT);
CREATE INDEX IF NOT EXISTS estimate_batch ON estimates(batch);
CREATE INDEX IF NOT EXISTS estimate_order ON estimates(batch,site);
"""


class Estimates(Sequence[Record]):
    """Replay all estimates or a single dataset without duplicating the full table."""

    def __init__(self, store: Store, batch: int, site: str | None = None):
        self.store = store
        self.batch = batch
        self.where = "batch=?" if site is None else "batch=? AND site=?"
        self.args = (batch,) if site is None else (batch, site)
        self.length = store.db.execute("SELECT COUNT(*) FROM estimates WHERE " + self.where, self.args).fetchone()[0]

    def __len__(self) -> int:
        return self.length

    def __iter__(self) -> Iterator[Record]:
        for (payload,) in self.store.db.execute(
            "SELECT payload FROM estimates WHERE " + self.where + " ORDER BY rowid", self.args
        ):
            yield json.loads(payload)

    @overload
    def __getitem__(self, index: int) -> Record: ...
    @overload
    def __getitem__(self, index: slice) -> Sequence[Record]: ...

    def __getitem__(self, index: int | slice) -> Record | Sequence[Record]:
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self.store.db.execute(
            "SELECT payload FROM estimates WHERE " + self.where + " ORDER BY rowid LIMIT 1 OFFSET ?",
            (*self.args, index),
        ).fetchone()
        return json.loads(row[0])


class Partitions:
    """Deduplicate metric pairs and retrieve one ordered exact sample at a time."""

    def __init__(self, store: Store):
        self.store = store
        self.batch = store.batch()
        self.db = store.db
        self.db.executescript(SCHEMA)
        self.store.check()
        self.count = 0

    def first(self, pair: tuple) -> bool:
        """Identify the first occurrence across studies and supporting comparisons."""
        return (
            self.db.execute("INSERT OR IGNORE INTO seen_pairs VALUES(?,?)", (self.batch, json.dumps(pair))).rowcount
            == 1
        )

    def add(self, key: str, row: Record, eligible: bool) -> None:
        """Keep original order for ties, interpolation and paired provenance."""
        self.db.execute(
            "INSERT INTO measurements VALUES(?,?,?,?,?,?)",
            (
                self.batch,
                key,
                row["info"]["design"],
                row["info"]["source_unit"] if eligible else None,
                row["value"],
                json.dumps(row, allow_nan=False),
            ),
        )
        self.count += 1
        if self.count % self.store.chunk == 0:
            self.store.check()

    def units(self, conflicts: set[str]) -> Iterator[tuple[str, dict[str, list[float]]]]:
        """Reduce repeated measurements with the same exact mean as the memory estimator."""
        cursor = self.db.execute(
            """SELECT design,source,value FROM measurements WHERE batch=? AND source IS NOT NULL
               ORDER BY design,source,rowid""",
            (self.batch,),
        )
        for design, rows in groupby(cursor, lambda r: r[0]):
            if design in conflicts:
                continue
            units: dict[str, list[float]] = {}
            for source, repeats in groupby(rows, lambda r: r[1]):
                self.store.group_limit((len(units) + 1) * 128)
                units[source] = [mean(r[2] for r in repeats)]
            yield design, units

    def groups(self) -> Iterator[list[Record]]:
        """Read a complete sample for exact quantiles, never truncate a group."""
        self.store.check()
        cursor = self.db.execute(
            "SELECT identity,payload FROM measurements WHERE batch=? ORDER BY identity,rowid", (self.batch,)
        )
        for _, rows in groupby(cursor, lambda r: r[0]):
            group = []
            size = 0
            for _, payload in rows:
                size += len(payload)
                self.store.group_limit(size)
                group.append(json.loads(payload))
            yield group

    def save(self, rows: Iterator[Record]) -> Estimates:
        """Retain only ordered estimates after the complete family has been corrected."""
        with self.db:
            for i, row in enumerate(rows, 1):
                self.db.execute(
                    "INSERT INTO estimates VALUES(?,?,?)",
                    (self.batch, row["dataset"], json.dumps(row, allow_nan=False)),
                )
                if i % self.store.chunk == 0:
                    self.store.check()
            self.store.check()
        with self.db:
            self.db.execute("DELETE FROM measurements WHERE batch=?", (self.batch,))
            self.db.execute("DELETE FROM seen_pairs WHERE batch=?", (self.batch,))
            self.store.check()
        return Estimates(self.store, self.batch)
