"""Read-only execution, generation and retention views for the research workspace."""

from collections import Counter
import csv
from datetime import datetime, timezone
from hashlib import sha256
import io
from itertools import islice
import json
from pathlib import Path
from time import time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from yaml import YAMLError

from Dashboards.readers import MAX_ROWS, read_bytes, safe_path
from Dashboards.table_view import interactive_table
from Dashboards.theme import plotly_chart
from utils.ablation.resources.index import validated
from utils.stacking.statistics_identity import token
from .ablation_source import Row, Snapshot, discover_reports


def executions(snapshot: Snapshot) -> list[Row]:
    """Read a checked execution index without creating missing folders or locks."""
    relative = snapshot.folder + "/resources"
    data = json.loads(read_bytes(snapshot.root, relative + "/current.json", 16 * 1024**2))
    return validated(safe_path(snapshot.root, relative), data)


def detail(snapshot: Snapshot, entry: Row, name: str) -> pd.DataFrame:
    """Read only bounded, checksummed measurement tables for this execution."""
    if name not in {"Resource_By_Stage.csv", "Resource_By_Dataset.csv", "Resource_Samples.csv", "Storage_Summary.csv"}:
        raise ValueError("Unknown measurement")
    raw = read_bytes(snapshot.root, f"{snapshot.folder}/resources/executions/{entry['id']}/{name}")
    if sha256(raw).hexdigest() != entry["files"][name]:
        raise ValueError("Measurement checksum mismatch")
    rows = list(islice(csv.DictReader(io.StringIO(raw.decode("utf-8"))), MAX_ROWS + 1))
    if len(rows) > MAX_ROWS:
        raise ValueError("Measurement table exceeds the row budget")
    return pd.DataFrame(rows)


def _value(value: float | None, unit: str) -> str:
    return "Unavailable" if value is None else f"{value:,.2f} {unit}"


def _trend(frame: pd.DataFrame, axis: str, fields: dict[str, str], key: str) -> None:
    chart = go.Figure()
    for field, label in fields.items():
        if field in frame and frame[field].notna().any():
            chart.add_scatter(
                x=frame[axis],
                y=pd.to_numeric(frame[field], errors="raise"),
                name=label,
                mode="lines+markers",
                marker_size=5,
            )
    if len(chart.data):
        chart.update_layout(height=260, margin=dict(l=12, r=12, t=18, b=35), legend=dict(orientation="h"))
        plotly_chart(chart, key=key, width="stretch")


def resources(snapshot: Snapshot) -> None:
    """Show recorded workload, trends and bounded details without resampling the host."""
    st.subheader("Resource consumption")
    try:
        entries = executions(snapshot)
    except FileNotFoundError:
        st.info("No local execution history. Check the combined report or enable resource monitoring.")
        return
    st.caption("Recorded measurements for this report. Each execution has a unique identifier.")
    key = snapshot.version + "-execution"
    by_id = {e["id"]: e for e in entries}
    selected = st.selectbox(
        "Execution", list(by_id), format_func=lambda v: _date(by_id[v]["time"]) + " · " + v[:8], key=key
    )
    entry = by_id[selected]
    row = entry["summary"]
    columns = st.columns(3)
    for column, (label, field, unit) in zip(
        columns,
        [
            ("Duration", "wall_s", "s"),
            ("Peak sampled RAM", "peak_sampled_rss_mib", "MiB"),
            ("Average CPU", "average_process_cpu_percent", "%"),
        ],
        strict=True,
    ):
        column.metric(label, _value(row.get(field), unit), border=True)
    st.caption("Process CPU can exceed 100% across cores. Sampled peaks can miss short spikes.")
    frame = pd.DataFrame(
        [
            dict(
                e["summary"],
                recorded=_date(e["time"]) + " · " + e["id"][:8],
                publication=(
                    "Mixed"
                    if e["summary"].get("snapshots_reused") and e["summary"].get("snapshots_generated")
                    else (
                        "Reused"
                        if e["summary"].get("snapshots_reused")
                        else "Generated" if e["summary"].get("snapshots_generated") else "Unrecorded"
                    )
                ),
            )
            for e in entries
        ]
    )
    _trend(frame.iloc[:100].iloc[::-1], "recorded", {"wall_s": "Duration (s)", "cpu_s": "CPU time (s)"}, key + "-time")
    interactive_table(frame, key=snapshot.version + "-executions", scope="Execution history")
    tables = [
        n
        for n in ("Resource_Samples.csv", "Resource_By_Stage.csv", "Resource_By_Dataset.csv", "Storage_Summary.csv")
        if n in entry["files"]
    ]
    if not tables:
        st.info("No detailed measurements were exported for this execution.")
        return
    name = st.selectbox("Measurement table", tables, format_func=lambda n: n[:-4].replace("_", " "))
    details = detail(snapshot, entry, name)
    if name == "Resource_Samples.csv" and "elapsed_s" in details:
        sample = details.iloc[:: max(1, (len(details) + 499) // 500)].copy()
        sample["elapsed_s"] = pd.to_numeric(sample["elapsed_s"])
        st.caption(f"{len(sample):,} of {len(details):,} samples by elapsed second. Peak cards use all samples.")
        _trend(sample, "elapsed_s", {"process_cpu_percent": "CPU (%)"}, key + "-cpu")
        _trend(sample, "elapsed_s", {"rss_mib": "Resident memory (MiB)"}, key + "-rss")
    if "dataset" in details:
        labels = {token(d["dataset"]): Path(d["dataset"]).name for d in snapshot.manifest["datasets"]}
        details["dataset"] = details["dataset"].map(lambda v: labels.get(v, v[:12] or "Shared"))
    interactive_table(details, key=snapshot.version + "-measurements", scope="Measurements")


def _date(stamp: float | None) -> str:
    return datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC") if stamp else "Unknown"


def generations(snapshot: Snapshot) -> tuple[list[Row], Counter[str]]:
    """Check all in-scope dependencies before estimating deletions without acquiring write leases."""
    from utils.ablation.configuration import resolve
    from utils.ablation.snapshots.inventory import inventory
    from utils.ablation.snapshots.registry import registrations, pins
    from utils.ablation.snapshots.retention import plan

    folders = discover_reports(snapshot.root, "All datasets")
    roots = [safe_path(snapshot.root, f) for f in folders]
    if (
        len(roots) > 256
        or sum(
            1
            for r in roots
            for _ in islice(
                safe_path(snapshot.root, (r / "snapshots").relative_to(snapshot.root).as_posix()).iterdir(), 513
            )
        )
        > 512
    ):
        raise ValueError("History exceeds dashboard scope")
    records = inventory(roots)
    if any(r.errors for r in records):
        raise ValueError("Unverified publication dependencies")
    registered = registrations(roots)
    choices = plan(records, registered, set().union(*(pins(r) for r in roots)), resolve([]).retention, time())
    rows = []
    types: Counter[str] = Counter()
    for record in records:
        folder = record.root / "snapshots" / record.version
        meta = json.loads(
            read_bytes(snapshot.root, (folder / "manifest.json").relative_to(snapshot.root).as_posix(), 4 * 1024**2)
        )
        if token(meta) != record.digest:
            raise ValueError("History changed during inspection")
        decision = choices[record.version]
        for name in meta["files"]:
            path = safe_path(snapshot.root, (folder / name).relative_to(snapshot.root).as_posix())
            types[path.suffix] += path.stat().st_size
        refresh = meta.get("refresh", {})
        rows.append(
            dict(
                report=record.root.relative_to(snapshot.root).as_posix(),
                snapshot=record.version,
                current=record.current,
                created=_date(decision.created_at),
                size_bytes=record.size_bytes,
                observations=sum(d["observations"] for d in meta["datasets"]),
                effects=meta["tables"].get("Effects", {}).get("rows", 0),
                source=refresh.get("sources"),
                configuration=refresh.get("settings"),
                **{f"settings.{key}": token(value) for key, value in meta.get("settings", {}).items()},
                referenced=record.referenced,
                protection=decision.retention_reason,
                status=decision.retention_status,
                pinned=decision.pinned,
                unmet_bytes=decision.unmet_bytes,
            )
        )
    return rows, types


def differences(first: Row, second: Row) -> list[Row]:
    """Compare both directions when earlier publications lack newer settings."""
    missing = object()
    return [
        dict(field=field, first=str(first.get(field, "Unavailable")), second=str(second.get(field, "Unavailable")))
        for field in sorted(first.keys() | second.keys())
        if first.get(field, missing) != second.get(field, missing)
    ]


def lifecycle(snapshot: Snapshot, storage: bool) -> None:
    """Compare immutable metadata or preview retention with a conservative dependency check."""
    st.subheader("Storage and retention" if storage else "Snapshot history")
    st.caption("Read-only estimate across discovered reports using the current configuration. Refresh to recheck.")
    with st.spinner("Verifying generations and their dependencies…"):
        try:
            rows, types = generations(snapshot)
        except YAMLError:
            st.error("Cannot estimate retention. Check the YAML configuration and refresh.")
            return
    if not storage:
        group = sorted(
            [r for r in rows if r["report"] == snapshot.folder],
            key=lambda r: (r["current"], r["created"]),
            reverse=True,
        )
        interactive_table(pd.DataFrame(group), key=snapshot.version + "-generations", scope="Snapshot history")
        if len(group) > 1:
            names = {r["snapshot"]: r for r in group}
            a, b = st.columns(2)
            first = a.selectbox("Earlier snapshot", list(names), index=1)
            second = b.selectbox("Comparison snapshot", list(names))
            changes = differences(names[first], names[second])
            if changes:
                interactive_table(pd.DataFrame(changes), key=snapshot.version + "-changes", scope="Changed fields")
            else:
                st.info("These snapshot fields match.")
        return
    frame = pd.DataFrame(rows)
    left, mid, right = st.columns(3)
    left.metric("Snapshot storage", f"{frame['size_bytes'].sum()/1024**2:,.1f} MiB", border=True)
    mid.metric("Protected", f"{(frame.status == 'protected').sum()} of {len(rows)}", border=True)
    size = frame.loc[frame.status == "eligible", "size_bytes"].sum()
    right.metric("Estimated reclaimable", f"{size/1024**2:,.1f} MiB", border=True)
    if frame["unmet_bytes"].max():
        st.warning("Protected evidence prevents the configured storage target from being met.")
    st.caption("Logical snapshot bytes by report and exported bytes by file type. Shared reports count once.")
    interactive_table(
        frame.groupby("report")["size_bytes"].sum().reset_index(),
        key=snapshot.version + "-distribution",
        scope="Storage by report",
    )
    interactive_table(
        pd.DataFrame(types.items(), columns=["type", "bytes"]),
        key=snapshot.version + "-types",
        scope="Storage by file type",
    )
    interactive_table(
        frame[["report", "snapshot", "status", "protection", "size_bytes", "unmet_bytes"]],
        key=snapshot.version + "-retention",
        scope="Retention decisions",
    )
    st.code("make ablation-cleanup-dry-run", language="bash")
    st.subheader("Cleanup history")
    try:
        raw = read_bytes(snapshot.root, snapshot.folder + "/maintenance/Cleanup_History.jsonl")
    except FileNotFoundError:
        st.info("No cleanup events recorded for this report.")
        return
    events = [json.loads(line) for line in islice(io.BytesIO(raw), MAX_ROWS + 1)]
    if len(events) > MAX_ROWS or not all(isinstance(item, dict) for item in events):
        raise ValueError("Invalid cleanup history")
    interactive_table(pd.DataFrame(events), key=snapshot.version + "-events", scope="Cleanup history")
