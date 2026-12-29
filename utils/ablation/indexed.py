"""Order normalized candidates and factor memberships with narrow SQLite indexes."""

from collections.abc import Iterable, Iterator
from itertools import groupby
import json

from .observations import Audit, Origin, Result
from .storage import Store


def _encode(item: Result) -> str:
    # Private round trip only. CSV score arrays can carry NaN before metric selection.
    return json.dumps([item.row, [vars(origin) for origin in item.origins]], allow_nan=True)


def _decode(key: str, payload: str) -> Result:
    row, origins = json.loads(payload)
    if "_incompatible_timings" in row:
        row["_incompatible_timings"] = tuple(row["_incompatible_timings"])
    return Result(key, row, tuple(Origin(**origin) for origin in origins))


class Candidates:
    """Keep incoming duplicates together in stable order before reconciliation."""

    def __init__(self, store: Store) -> None:
        self.store = store
        self.batch = store.batch()
        self.count = 0

    def add(self, result: Result) -> None:
        """Persist a normalized record including its unique origin."""
        self.store.db.execute("INSERT INTO candidates VALUES(?,?,?)", (self.batch, result.identity, _encode(result)))
        self.count += 1
        if self.count % self.store.chunk == 0:
            self.store.check()

    def groups(self) -> Iterator[tuple[str, list[Result]]]:
        """Read only one exact identity at a time in original insertion order."""
        cursor = self.store.db.execute(
            "SELECT identity,payload FROM candidates WHERE batch=? ORDER BY identity,rowid", (self.batch,)
        )
        for key, rows in groupby(cursor, key=lambda r: r[0]):
            items = []
            size = 0
            for _, payload in rows:
                size += len(payload)
                self.store.group_limit(size)
                items.append(_decode(key, payload))
            yield key, items

    def finish(self, items: list[Result], audit: list[Audit]) -> None:
        """Keep independent provenance and conflict records for this execution."""
        with self.store.db:
            for index, item in enumerate(items, 1):
                self.store.db.execute(
                    "INSERT INTO observations VALUES(?,?,?)", (self.batch, item.identity, _encode(item))
                )
                if index % self.store.chunk == 0:
                    self.store.check()
            for index, entry in enumerate(audit, 1):
                self.store.db.execute(
                    "INSERT INTO conflicts VALUES(?,?,?)",
                    (
                        self.batch,
                        entry.identity,
                        json.dumps([entry.status, entry.reason, [vars(o) for o in entry.origins]]),
                    ),
                )
                if index % self.store.chunk == 0:
                    self.store.check()
            self.store.check()


def blocks(
    store: Store, observations: Iterable[Result], factor: str, output: list
) -> Iterator[dict[str, list[Result]]]:
    """Preserve first-observation group order and lexicographic identity order within groups."""
    from .matching import Contrast, controls, exclusion, level

    batch = store.batch()
    db = store.db
    with db:
        for count, item in enumerate(observations, 1):
            db.execute("INSERT INTO observations VALUES(?,?,?)", (batch, item.identity, _encode(item)))
            if count % store.chunk == 0:
                store.check()
        ordered = db.execute("SELECT identity,payload FROM observations WHERE batch=? ORDER BY identity", (batch,))
        for position, (identity, payload) in enumerate(ordered):
            row = _decode(identity, payload).row
            reason = exclusion(row)
            if reason or not level(row, factor):
                output.append(Contrast(factor, identity, None, "C", reason or "Unrecorded level", {}))
                continue
            key = controls(row, frozenset({factor}))
            db.execute("INSERT OR IGNORE INTO blocks VALUES(?,?,?)", (batch, key, position))
            db.execute("INSERT INTO memberships VALUES(?,?,?)", (batch, key, identity))
            if (position + 1) % store.chunk == 0:
                store.check()
        store.check()
    try:
        for (key,) in db.execute("SELECT block FROM blocks WHERE batch=? ORDER BY position", (batch,)):
            cursor = db.execute(
                """SELECT o.identity,o.payload FROM memberships m JOIN observations o
                    ON m.batch=o.batch AND m.identity=o.identity
                    WHERE m.batch=? AND m.block=? ORDER BY m.identity""",
                (batch, key),
            )
            levels: dict[str, list[Result]] = {}
            size = 0
            for identity, payload in cursor:
                size += len(payload)
                store.group_limit(size)
                item = _decode(identity, payload)
                levels.setdefault(level(item.row, factor), []).append(item)
            yield levels
    finally:
        with db:
            db.execute("DELETE FROM memberships WHERE batch=?", (batch,))
            db.execute("DELETE FROM blocks WHERE batch=?", (batch,))
            db.execute("DELETE FROM observations WHERE batch=?", (batch,))
