"""Resolve directed interaction squares without holding a graph of all comparisons."""

from collections.abc import Iterator
import json
from typing import Any

from .storage import Store

Row = dict[str, Any]


class InteractionIndex:
    """Retain outgoing edge order and the last matching directed edge."""

    def __init__(self, store: Store) -> None:
        self.batch = store.batch()
        self.store = store
        self.db = store.db
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS edges(batch INTEGER, source TEXT, label TEXT, payload TEXT);
            CREATE INDEX IF NOT EXISTS edge_key ON edges(batch,source,label);
            CREATE INDEX IF NOT EXISTS edge_order ON edges(batch,source);
            CREATE TABLE IF NOT EXISTS vertices(batch INTEGER, source TEXT, UNIQUE(batch,source));
            CREATE INDEX IF NOT EXISTS vertex_batch ON vertices(batch);
        """)
        store.check()
        self.count = 0

    def add(self, row: Row) -> None:
        """Append a complete comparison, preserving first-seen vertex order."""
        start = row["reference"]
        label = json.dumps([row["factor"], row["before"], row["after"]])
        self.db.execute("INSERT OR IGNORE INTO vertices VALUES(?,?)", (self.batch, start))
        self.db.execute(
            "INSERT INTO edges VALUES(?,?,?,?)", (self.batch, start, label, json.dumps(row, allow_nan=False))
        )
        self.count += 1
        if self.count % self.store.chunk == 0:
            self.store.check()

    def get(self, key: tuple) -> Row | None:
        """Match the in-memory lookup when directed labels repeat."""
        record = self.db.execute(
            "SELECT payload FROM edges WHERE batch=? AND source=? AND label=? ORDER BY rowid DESC LIMIT 1",
            (self.batch, key[0], json.dumps(key[1:])),
        ).fetchone()
        return json.loads(record[0]) if record else None

    def groups(self) -> Iterator[tuple[str, list[Row]]]:
        """Limit enumeration to neighbors of the current starting point."""
        self.store.check()
        for (start,) in self.db.execute("SELECT source FROM vertices WHERE batch=? ORDER BY rowid", (self.batch,)):
            rows = []
            size = 0
            for (payload,) in self.db.execute(
                "SELECT payload FROM edges WHERE batch=? AND source=? ORDER BY rowid", (self.batch, start)
            ):
                size += len(payload)
                self.store.group_limit(size)
                rows.append(json.loads(payload))
            yield start, rows
