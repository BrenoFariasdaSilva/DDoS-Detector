"""Serialize machine tables and human-readable publication summaries."""

from collections.abc import Iterator, Mapping, Sequence
import csv
from hashlib import sha256
from itertools import chain
import html
import json
from pathlib import Path
from typing import Any

from .effects import Record

LIMITATIONS = (
    "Observed differences do not imply causation. Deltas are candidate minus reference. "
    "Scores use native units and times use seconds. Relative changes omit zero baselines. "
    "Repeated runs are not independent populations. Grade A requires verified matching. "
    "Grade B is partial evidence. Other grades are excluded from paired estimates. "
    "Coverage describes the source inventory before observation filters."
)
TEX = {
    **{c: "\\" + c for c in "#$%&_{}"},
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}


def encode(value: Any) -> str:
    """Encode nested values as deterministic strict JSON."""
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def cell(value: Any) -> Any:
    """Keep numeric cells numeric and prevent spreadsheet interpretation of text."""
    if isinstance(value, (dict, list, tuple)):
        return encode(value)
    if isinstance(value, str) and (
        value.lstrip().startswith(("=", "+", "-", "@")) or value.startswith(("\r", "\t", "\n"))
    ):
        return "'" + value
    return value


def write_table(
    folder: Path, name: str, rows: Sequence[Record], settings: Record, *, digests: dict[str, str] | None = None
) -> Record:
    """Export one table with a deterministic union of fields and explicit row count."""
    columns = sorted({key for row in rows for key in row})

    def write(suffix: str, chunks: Iterator[str]) -> None:
        path = folder / f"{name}.{suffix}"
        digest = sha256()
        with path.open("wb") as stream:
            for chunk in chunks:
                data = chunk.encode("utf-8")
                stream.write(data)
                digest.update(data)
        if digests is not None:
            digests[path.name] = digest.hexdigest()

    def array() -> Iterator[str]:
        yield "["
        for i, row in enumerate(rows):
            if i:
                yield ","
            yield encode(row)
        yield "]\n"

    def records() -> Iterator[str]:
        from io import StringIO

        buffer = StringIO(newline="")
        writer = csv.writer(buffer)
        writer.writerow(columns)
        yield buffer.getvalue()
        for row in rows:
            buffer.seek(0)
            buffer.truncate()
            writer.writerow([cell(row.get(k)) for k in columns])
            yield buffer.getvalue()

    if settings["export_json"]:
        write("json", array())
    if settings["export_csv"]:
        write("csv", records())
    return dict(rows=len(rows), columns=columns)


def escape(value: Any, latex: bool) -> str:
    """Escape untrusted labels without interpreting links, markup or TeX commands."""
    if value is None or value == "":
        return "--"
    text = " ".join(str(value).splitlines())
    if latex:
        return "".join(TEX.get(c, c) for c in text)
    return "".join("&#" + str(ord(c)) + ";" if c in r"\|`*_[]!$~" else html.escape(c) for c in text)


def _rows(tables: Mapping[str, Sequence[Record]]) -> dict[str, Iterator[tuple[str, str]]]:
    """Use compact source identifiers that resolve to the full inventory and source hashes."""
    codes = {row["dataset"]: f"D{i}" for i, row in enumerate(tables["Datasets"], 1)}
    datasets = [
        (
            codes[row["dataset"]],
            f'{row["dataset"]} ({row["observations"]} observations). SHA-256 {row["source_digest"]}',
        )
        for row in tables["Datasets"]
    ]
    studies = [
        (codes.get(row.get("dataset"), "D1") + " " + row["study"], row["status"])
        for row in tables["Study_Availability"]
    ]

    def effects() -> Iterator[tuple[str, str]]:
        for row in tables.get("Effects", []):
            label = f' / {row["label"]}' if row.get("label") is not None else ""
            key = f'{codes[row["dataset"]]} / {row["model_name"]} / {row["metric"]}{label}'
            detail = (
                f'{row["factor"]} from {row["before"]} to {row["after"]}. '
                f'Grade {row["grade"]}, n = {row["Sample Count"]}. '
                f'Mean {row["Mean"]:.6g} {row["unit"]}, median {row["median"]:.6g}, IQR {row["iqr"]:.6g}. '
                f'Design {row["design"][:12]}.'
            )
            yield key, detail

    sections: dict[str, Iterator[tuple[str, str]]] = {"Datasets": iter(datasets), "Study availability": iter(studies)}
    if "Effects" in tables:
        sections["Paired effects"] = effects()
    if "Cross_Dataset_Summary" in tables:
        sections["Shared effects"] = (
            (
                f"{row['factor']} / {row['metric']} / {row['design'][:12]}",
                (
                    f"{row['compatibility']} · Grade {row['grade']}, {row['dataset_count']} datasets,"
                    f" {row['paired_count']} pairs. Equal-dataset mean change {row['mean_delta']:.6g}."
                ),
            )
            for row in tables["Cross_Dataset_Summary"]
        )
    return sections


def _wrap(value: str) -> str:
    """Permit line breaks inside long identifiers without changing printed content."""
    return " ".join(
        (
            r"\allowbreak{}".join(escape(word[i : i + 9], True) for i in range(0, len(word), 9))
            if len(word) > 14
            else escape(word, True)
        )
        for word in value.split()
    )


def publication(folder: Path, tables: Mapping[str, Sequence[Record]], latex: bool) -> None:
    """Print traceable study availability and effects, retaining empty evidence explicitly."""
    path = folder / ("Summary.tex" if latex else "Summary.md")
    heading = r"\subsection*{Results-only ablation}" if latex else "# Results-only ablation"
    with path.open("w", encoding="utf-8") as stream:
        print(heading, "", LIMITATIONS, "", sep="\n", file=stream)
        for name, rows in _rows(tables).items():
            print((r"\paragraph{" + name + "}" if latex else "## " + name), file=stream)
            first = next(rows, None)
            if first is None:
                print("\nInsufficient evidence.\n", file=stream)
                continue
            if latex:
                print(r"\begin{longtable}{@{}p{0.32\linewidth}p{0.60\linewidth}@{}}", file=stream)
            else:
                print("\n| Evidence | Result |\n| --- | --- |", file=stream)
            for key, value in chain((first,), rows):
                if latex:
                    print(
                        r"\raggedright " + _wrap(key) + r" & \raggedright " + _wrap(value) + r" \tabularnewline",
                        file=stream,
                    )
                else:
                    print(f"| {escape(key, False)} | {escape(value, False)} |", file=stream)
            print(r"\end{longtable}" if latex else "", file=stream)
