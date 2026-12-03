"""Publication outputs from explicitly selected analytical tables and figures."""

import hashlib
import io
import json
import zipfile

from Dashboards.analytics import export_csv


def latex_table(frame):
    """Escape LaTeX control characters in labels and values; omit dataframe index."""
    return frame.to_latex(index=False, escape=True, na_rep="--").encode("utf-8")


def figure_bytes(figure, format_name):
    """Generate static figure bytes without writing to experiment directories."""
    if format_name not in {"png", "svg", "pdf"}:
        raise ValueError("Unsupported figure format")
    return figure.to_image(
        format=format_name,
        width=1400,
        height=900,
        scale=2 if format_name == "png" else 1,
    )


def publication_bundle(analysis, source, figure=None, static_format=None):
    """Package exact analytical rows, escaped LaTeX, optional rendered figure and manifest."""
    csv_bytes = export_csv(
        analysis.frame.columns, analysis.frame.itertuples(index=False, name=None)
    )
    if len(csv_bytes) > 32 * 1024**2:
        raise ValueError("Publication table exceeds the 32 MiB budget")
    members = {"analysis.csv": csv_bytes, "analysis.tex": latex_table(analysis.frame)}
    if figure is not None:
        members["figure.json"] = figure.to_json().encode("utf-8")
        if static_format is not None:
            members[f"figure.{static_format}"] = figure_bytes(figure, static_format)
    if sum(map(len, members.values())) > 64 * 1024**2:
        raise ValueError("Publication bundle exceeds the 64 MiB budget")
    metadata = {
        "schema_version": 1,
        "analysis_title": analysis.title,
        "source_context": source,
        "note": analysis.note,
        "analytical_rows": len(analysis.frame),
        "csv_representation": "spreadsheet-safe",
        "figure_represents_display_sample": figure is not None,
        "files": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in members.items()
        },
    }
    members["manifest.json"] = json.dumps(
        metadata, ensure_ascii=False, indent=2, allow_nan=False
    ).encode("utf-8")
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return stream.getvalue()
