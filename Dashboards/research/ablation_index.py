"""Index oversized immutable result tables in a private disposable SQLite database."""

from collections.abc import Generator, Iterator, Mapping
from contextlib import closing
import csv
from hashlib import sha256
import io
import json
import os
import sqlite3
import stat
from typing import BinaryIO
import weakref

from Dashboards.readers import safe_path
from .ablation_source import Row, Snapshot

MAX_RECORD = 1024**2
PAGE_BYTES = 8 * 1024**2
PAGE_ROWS = 100
MAX_TABLE = 2 * 1024**3
FIELDS = (
    "metric",
    "grade",
    "factor",
    "model_name",
    "dataset",
    "source_unit",
    "run",
    "experiment_run",
    "feature_set",
    "augmentation_ratio",
    "hyperparameter_mode",
    "compatibility",
    "candidate_model",
    "datasets",
    "sources",
    "eligibility",
    "paired_run",
    "status",
    "before",
    "after",
)


def _identity(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _json_rows(stream: BinaryIO) -> Generator[Row, None, None]:
    """Parse a strict array of objects while bounding incomplete records and whitespace."""
    decoder = json.JSONDecoder()
    text = ""
    state = "start"
    buffer = io.TextIOWrapper(stream, encoding="utf-8", newline="")
    try:
        while True:
            block = buffer.read(65536)
            text = (text + block).lstrip(" \r\n\t")
            while text:
                if state == "start" and text.startswith("["):
                    state = "first"
                    text = text[1:]
                elif state in {"first", "separator"} and text.startswith("]"):
                    state = "end"
                    text = text[1:]
                elif state == "separator" and text.startswith(","):
                    state = "next"
                    text = text[1:]
                elif state in {"first", "next"} and text.startswith("{"):
                    try:
                        row, end = decoder.raw_decode(text)
                    except json.JSONDecodeError:
                        if not block or len(text) > MAX_RECORD:
                            raise ValueError("Malformed or oversized JSON record") from None
                        break
                    if len(text[:end].encode()) > MAX_RECORD:
                        raise ValueError("Record exceeds the indexed reader limit")
                    yield row
                    state = "separator"
                    text = text[end:]
                else:
                    raise ValueError("Malformed report array")
                text = text.lstrip(" \r\n\t")
            if not block:
                if state != "end":
                    raise ValueError("Incomplete report array")
                return
    finally:
        buffer.detach()


def _csv_rows(stream: BinaryIO, columns: list[str]) -> Generator[Row, None, None]:
    used = 0

    def lines() -> Iterator[str]:
        nonlocal used
        while line := stream.readline(MAX_RECORD + 1):
            used += len(line)
            if used > MAX_RECORD:
                raise ValueError("Oversized CSV record")
            yield line.decode("utf-8")

    reader = csv.reader(lines(), strict=True)
    if next(reader, None) != columns:
        raise ValueError("Unexpected CSV header")
    used = 0
    for values in reader:
        used = 0
        item: Row = dict(zip(columns, values, strict=True))
        if item.get("deltas"):
            item["deltas"] = json.loads(item["deltas"])
        yield item


def tags(row: Row) -> Iterator[tuple[str, str]]:
    """Include nested membership without splitting the published unit of analysis."""
    for field in FIELDS:
        value = row.get(field)
        if field == "paired_run" and isinstance(row.get("pairs"), list):
            value = [pair["run"] for pair in row["pairs"] if isinstance(pair, dict) and "run" in pair]
        if field == "eligibility" and isinstance(row.get("inference"), dict):
            value = row["inference"].get("status")
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, (str, int, float)) and len(str(item)) <= 256:
                yield field, str(item)


class ReportIndex:
    """Keep a single verified table per browsing session and page in source order."""

    def __init__(self, snapshot: Snapshot, table: str):
        self.snapshot = snapshot
        self.key = (str(snapshot.root), snapshot.folder, snapshot.version, table)
        spec = snapshot.manifest["tables"][table]
        files = snapshot.manifest["files"]
        suffix = ".json" if table + ".json" in files else ".csv"
        name = table + suffix
        self.relative = f"{snapshot.folder}/snapshots/{snapshot.version}/{name}"
        path = safe_path(snapshot.root, self.relative)
        self.identity = _identity(path.stat())
        self.db = sqlite3.connect("", check_same_thread=False)
        self.close = weakref.finalize(self, self.db.close)
        try:
            self.db.executescript("""
                PRAGMA cache_size=-4096;
                PRAGMA temp_store=FILE;
                PRAGMA max_page_count=524288;
                CREATE TABLE evidence(id INTEGER PRIMARY KEY, payload TEXT NOT NULL);
                CREATE TABLE tags(field TEXT,value TEXT,id INTEGER,PRIMARY KEY(field,value,id)) WITHOUT ROWID;
                """)
            flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            with os.fdopen(os.open(path, flags), "rb") as stream, self.db:
                info = os.fstat(stream.fileno())
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_size > MAX_TABLE
                    or info.st_nlink != 1
                    or self.identity != _identity(info)
                ):
                    raise ValueError("Invalid or oversized report file")
                if not 0 <= spec["rows"] <= 2_000_000 or len(spec["columns"]) > 512:
                    raise ValueError("Index capacity exceeded")
                digest = sha256()
                while chunk := stream.read(65536):
                    digest.update(chunk)
                if digest.hexdigest() != files[name]:
                    raise ValueError("Report checksum mismatch")
                stream.seek(0)
                rows = _json_rows(stream) if suffix == ".json" else _csv_rows(stream, spec["columns"])
                count = 0
                with closing(rows):
                    for count, row in enumerate(rows, 1):
                        if count > spec["rows"] or set(row) - set(spec["columns"]):
                            raise ValueError("Inconsistent report table")
                        payload = json.dumps(row, ensure_ascii=False, allow_nan=False)
                        if len(payload.encode()) > MAX_RECORD:
                            raise ValueError("Record exceeds the indexed reader limit")
                        self.db.execute("INSERT INTO evidence VALUES(?,?)", (count, payload))
                        self.db.executemany(
                            "INSERT OR IGNORE INTO tags VALUES(?,?,?)",
                            ((field, value, count) for field, value in tags(row)),
                        )
                if count != spec["rows"] or self.identity != _identity(os.fstat(stream.fileno())):
                    raise ValueError("Incomplete or changing report table")
                self.check()
        except BaseException:
            self.close()
            raise

    def check(self) -> None:
        """Invalidate the session index when its pinned file changes or disappears."""
        if not self.close.alive or _identity(safe_path(self.snapshot.root, self.relative).stat()) != self.identity:
            raise ValueError("Report changed during browsing")

    def choices(self) -> dict[str, list[str]]:
        """Bound option inventories independently of the number of evidence rows."""
        self.check()
        result = {}
        for key in FIELDS:
            values = [
                r[0]
                for r in self.db.execute(
                    "SELECT DISTINCT value FROM tags WHERE field=? ORDER BY value LIMIT 101", (key,)
                )
            ]
            if values:
                result[key] = values
        return result

    def query(self, filters: Mapping[str, str], search: str, page: int) -> tuple[int, list[tuple[int, Row]]]:
        """Count matching rows and fetch only one bounded page with original row numbers."""
        self.check()
        if set(filters) - set(FIELDS) or not 1 <= page <= 2_000_000 or len(search) > 256:
            raise ValueError("Invalid page or filter")
        where = []
        params = []
        for key, value in filters.items():
            where.append("id IN (SELECT id FROM tags WHERE field=? AND value=?)")
            params.extend([key, value])
        if search:
            where.append("instr(lower(payload),lower(?))>0")
            params.append(search)
        condition = " WHERE " + " AND ".join(where) if where else ""
        total = self.db.execute("SELECT count(*) FROM evidence" + condition, params).fetchone()[0]
        result = []
        size = 0
        for number, payload in self.db.execute(
            "SELECT id,payload FROM evidence" + condition + " ORDER BY id LIMIT ? OFFSET ?",
            [*params, PAGE_ROWS, (page - 1) * PAGE_ROWS],
        ):
            size += len(payload.encode())
            if size > PAGE_BYTES:
                raise ValueError("Page exceeds byte budget. Narrow the filters.")
            result.append((number, json.loads(payload)))
        self.check()
        return total, result
