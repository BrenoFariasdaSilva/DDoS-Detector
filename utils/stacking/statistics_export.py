"""Publish cache-derived statistics as CSV and headless PNG without training."""

from collections import defaultdict
from collections.abc import Callable
import csv
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile
from typing import Any

from utils.artifact_integrity import sha256_stream
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.stacking import statistics_analysis as analysis, statistics_cache, statistics_summary

PLOT_METRICS = ("weighted_f1_score", "accuracy", "elapsed_time_s")
PAIR_FIELDS = (
    "experiment_run",
    "cache_family",
    "dataset",
    "execution_mode",
    "cv_method",
    "n_samples_test",
    "attack_scope",
    "baseline",
    "candidate",
    "baseline_identity",
    "candidate_identity",
    "baseline_scientific_context",
    "candidate_scientific_context",
)
PAIR_METADATA = (
    "feature_set",
    "model_name",
    "hyperparameter_mode",
    "experiment_mode",
    "augmentation_ratio",
    "n_samples_train",
    "n_features",
    "features_list",
    "hyperparameters",
    "Hardware",
)
SOURCE_FIELDS = ("cache_family", "experiment_run", "source", "status", "rows", "error")
SUMMARY_STATS = (
    "Sample Count",
    "Mean",
    "Standard Deviation",
    "95% CI Lower",
    "95% CI Upper",
    "Best",
    "Best Run",
    "Worst",
    "Worst Run",
)


def safe_directory(root: Path, name: str) -> Path:
    """Reject symlinked or escaped report destinations."""
    path = root / name
    if path.is_symlink() or path.resolve().parent != root.resolve():
        raise ValueError(f"Unsafe statistics directory: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_figure(figure: Any, path: Path) -> None:
    """Write a headless figure through an atomic same-directory replacement."""
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            figure.savefig(stream, format="png", dpi=160)
            flush_and_sync(stream)
        os.replace(temporary, path)
        if os.name != "nt":
            sync_directory(str(path.parent))
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
        figure.clear()


def plot_metrics(path: Path, rows: list[dict], title: str, *, paired: bool = False, across: bool = False) -> None:
    """Plot every finite observation or exact-configuration mean; no global pyplot state."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 8), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(3, 1)
    figure.suptitle(title)
    labels = {metric: label for metric, label, _, _ in statistics_summary.AGGREGATED_METRICS}
    for axis, metric in zip(axes, PLOT_METRICS):
        points = []
        for row in rows:
            if across:
                value = statistics_summary.finite_number(row.get(f"{labels[metric]} Mean"))
                x = row["configuration_index"]
            elif paired:
                value = statistics_summary.finite_number(row.get(f"delta_{metric}"))
                x = row["experiment_run"]
            else:
                value = analysis.metric_value(row, metric)
                x = row["experiment_run"]
            if value is not None:
                points.append((x, value, row))
        if points:
            axis.scatter([p[0] for p in points], [p[1] for p in points], s=12, alpha=0.45)
            if across:
                intervals = []
                for x, _, row in points:
                    lower = statistics_summary.finite_number(row.get(f"{labels[metric]} 95% CI Lower"))
                    upper = statistics_summary.finite_number(row.get(f"{labels[metric]} 95% CI Upper"))
                    if lower is not None and upper is not None:
                        intervals.append((x, lower, upper))
                if intervals:
                    axis.vlines(
                        [p[0] for p in intervals],
                        [p[1] for p in intervals],
                        [p[2] for p in intervals],
                        alpha=0.25,
                        linewidth=0.7,
                    )
        else:
            axis.text(0.5, 0.5, "No valid observations", ha="center", va="center", transform=axis.transAxes)
        if paired:
            axis.axhline(0, color="black", linewidth=0.7)
        axis.set_ylabel(f"{'Δ ' if paired else ''}{labels[metric]}")
        axis.set_xlabel("Configuration index (see CSV)" if across else "Experiment run")
        axis.grid(axis="y", alpha=0.2)
    save_figure(figure, path)


def plot_contrasts(path: Path, pairs: list[dict]) -> None:
    """Show every matched F1/accuracy contrast, identified by numeric CSV contrast index."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(11, 6), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 1)
    for axis, metric in zip(axes, PLOT_METRICS[:2]):
        points = [
            (pair["contrast_index"], pair[f"delta_{metric}"]) for pair in pairs if pair[f"delta_{metric}"] is not None
        ]
        if points:
            axis.scatter([x for x, _ in points], [y for _, y in points], s=15, alpha=0.45)
        else:
            axis.text(0.5, 0.5, "No matched observations", ha="center", va="center", transform=axis.transAxes)
        axis.axhline(0, color="black", linewidth=0.7)
        axis.set_xlabel("Contrast index (see Contrasts.csv)")
        axis.set_ylabel(f"Δ {metric}")
        axis.grid(axis="y", alpha=0.2)
    figure.suptitle("Matched contrasts: candidate minus baseline (one point per pair/run)")
    save_figure(figure, path)


def clean_metric_groups(groups: dict) -> dict:
    """Exclude invalid metric values from statistics while retaining raw source rows."""
    result = {}
    for key, group in groups.items():
        run_rows = {
            run: {**row, **{metric: analysis.metric_value(row, metric) for metric in analysis.METRICS}}
            for run, row in group["run_rows"].items()
        }
        result[key] = {**group, "run_rows": run_rows}
    return result


def coverage_rows(rows: list[dict]) -> list[dict]:
    """Count observations and per-metric availability by cache family and run."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["cache_family"], row["experiment_run"])].append(row)
    return [
        dict(
            cache_family=family,
            experiment_run=run,
            observations=len(members),
            **{
                f"valid_{metric}": sum(analysis.metric_value(row, metric) is not None for row in members)
                for metric in analysis.METRICS
            },
        )
        for (family, run), members in sorted(groups.items())
    ]


def file_digest(path: Path) -> str:
    """Hash a published output without loading it into memory."""
    with path.open("rb") as stream:
        return sha256_stream(stream)


def write_rows_atomically(output_path: Path, header: list[str], rows: list[dict]) -> None:
    """
    Write summary rows through a same-directory atomic replacement.

    :param output_path: Final Run_Metrics.csv path.
    :param header: Ordered CSV header.
    :param rows: Ordered summary rows.
    :return: None.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists.
    temporary_descriptor, temporary_path = tempfile.mkstemp(  # Stage summary beside destination.
        dir=str(output_path.parent),  # Use destination directory for atomic replacement.
        prefix=f".{output_path.name}.",  # Use hidden destination-specific temporary prefix.
        suffix=".tmp",  # Use existing temporary suffix style.
    )
    try:  # Serialize the complete summary before replacement.
        with os.fdopen(temporary_descriptor, "w", encoding="utf-8", newline="") as temporary_file:  # Own descriptor.
            writer = csv.DictWriter(temporary_file, fieldnames=header, extrasaction="ignore")  # Create CSV writer.
            writer.writeheader()  # Write header even when no rows qualify.
            for row in rows:  # Write rows in deterministic order.
                output_row = {  # Serialize known columns.
                    column: statistics_summary.format_summary_value(row.get(column, ""))
                    for column in header  # Format one field.
                }
                writer.writerow(output_row)  # Write one summary row.
            flush_and_sync(temporary_file, os_module=os)
        os.replace(temporary_path, output_path)  # Atomically publish the completed summary.
        if os.name != "nt":  # Synchronize directory metadata on POSIX platforms.
            sync_directory(str(output_path.parent), os_module=os)
    except Exception:  # Preserve original serialization or replacement failure.
        if os.path.exists(temporary_path):  # Remove incomplete staged summary.
            os.unlink(temporary_path)  # Delete the temporary summary file.
        raise  # Re-raise original failure.


def publish_statistics(root: Path, groups: dict, sources: list[dict]) -> dict:
    """Publish a fixed set of reports; an incomplete manifest detects partial refreshes."""
    manifest = root / "Manifest.csv"
    started = datetime.now(timezone.utc).isoformat()
    manifest_header = ["status", "snapshot_started_utc", "file", "rows", "sha256"]
    write_rows_atomically(manifest, manifest_header, [{"status": "incomplete", "snapshot_started_utc": started}])
    files: list[tuple[Path, int | str]] = []

    def csv_output(directory: Path, name: str, header: list[str], rows: list[dict]) -> None:
        path = directory / name
        write_rows_atomically(path, header, rows)
        files.append((path, len(rows)))

    def graph_output(directory: Path, name: str, plot: Callable, *args, **kwargs) -> None:
        path = directory / name
        plot(path, *args, **kwargs)
        files.append((path, ""))

    rows = analysis.observations(groups)
    fields = sorted(
        set(statistics_summary.EXPERIMENT_CONFIGURATION_COLUMNS)
        | set(analysis.METRICS)
        | {column for row in rows for column in row} - {"cache_family", "experiment_run", "cache_identity"}
    )
    raw_header = ["cache_family", "experiment_run", "cache_identity", *fields]
    within = safe_directory(root, "Within_Runs")
    csv_output(within, "Observations.csv", raw_header, rows)
    csv_output(within, "Classifier_Rankings.csv", [*raw_header, "cohort_rank", "cohort_size"], analysis.rankings(rows))
    graph_output(within, "Observed_Metrics.png", plot_metrics, rows, "Cached observations by run")

    across = safe_directory(root, "Across_Runs")
    repeated = analysis.repeated_groups(rows)
    summaries = statistics_summary.build_summary_rows(
        clean_metric_groups(repeated), minimum_runs=1, include_family=True
    )
    for index, summary in enumerate(summaries, 1):
        summary["configuration_index"] = index
    csv_output(
        across,
        statistics_cache.RUN_METRICS_FILENAME,
        ["configuration_index", "cache_family", *statistics_summary.build_run_metrics_header()],
        summaries,
    )
    graph_output(
        across,
        "Configuration_Means.png",
        plot_metrics,
        summaries,
        "Resume-identity configuration means and available 95% t intervals",
        across=True,
    )

    run_pairs = analysis.run_deltas(repeated)
    csv_output(
        across,
        "Run_Deltas.csv",
        [
            "cache_family",
            "dataset",
            "cache_identity",
            "scientific_context",
            "model",
            "classifier_type",
            "cv_method",
            "n_samples_test",
            "baseline_run",
            "experiment_run",
            *(f"{prefix}_{metric}" for metric in analysis.METRICS for prefix in ("baseline", "candidate", "delta")),
        ],
        run_pairs,
    )
    graph_output(
        across,
        "Run_Deltas.png",
        plot_metrics,
        run_pairs,
        "Same configuration: later run minus earlier run",
        paired=True,
    )

    pair_counts = {}
    pair_header = [
        *PAIR_FIELDS,
        "contrast_index",
        *(f"{side}_{name}" for name in PAIR_METADATA for side in ("baseline", "candidate")),
        *(f"same_{field}" for field in ("features_list", "hyperparameters", "n_samples_train", "Hardware")),
        *(f"{prefix}_{metric}" for metric in analysis.METRICS for prefix in ("baseline", "candidate", "delta")),
    ]
    summary_header = [*PAIR_FIELDS[1:], "metric", "matched_runs", *SUMMARY_STATS]
    for dimension in analysis.DIMENSIONS:
        directory = safe_directory(root, dimension)
        pairs = analysis.matched_pairs(rows, dimension)
        pair_counts[dimension] = len(pairs)
        levels = sorted({(pair["baseline"], pair["candidate"]) for pair in pairs})
        indices = {level: index for index, level in enumerate(levels, 1)}
        for pair in pairs:
            pair["contrast_index"] = indices[(pair["baseline"], pair["candidate"])]
        csv_output(directory, "Matched_Pairs.csv", pair_header, pairs)
        csv_output(directory, "Matched_Run_Summary.csv", summary_header, analysis.paired_summary(pairs))
        csv_output(
            directory,
            "Contrasts.csv",
            ["contrast_index", "baseline", "candidate"],
            [dict(contrast_index=index, baseline=level[0], candidate=level[1]) for level, index in indices.items()],
        )
        graph_output(
            directory,
            "Matched_Deltas_By_Run.png",
            plot_metrics,
            pairs,
            f"{dimension.replace('_', ' ')}: candidate minus baseline",
            paired=True,
        )
        graph_output(directory, "Matched_Contrasts.png", plot_contrasts, pairs)

    coverage = safe_directory(root, "Coverage")
    csv_output(coverage, "Sources.csv", list(SOURCE_FIELDS), sources)
    csv_output(
        coverage,
        "Run_Coverage.csv",
        ["cache_family", "experiment_run", "observations", *(f"valid_{metric}" for metric in analysis.METRICS)],
        coverage_rows(rows),
    )
    manifest_rows = [
        dict(
            status="complete",
            snapshot_started_utc=started,
            file=str(path.relative_to(root)),
            rows=count,
            sha256=file_digest(path),
        )
        for path, count in files
    ]
    write_rows_atomically(manifest, manifest_header, manifest_rows)
    return {
        "path": str(root),
        "rows": len(rows),
        "configurations": len(summaries),
        "pairs": pair_counts,
        "files": len(files) + 1,
        "logical_runs": len({(s["cache_family"], s["experiment_run"]) for s in sources}),
    }


def refresh_cache_statistics(
    cache_path: str, config: dict, identity_builder: Callable, reader: Callable, merger: Callable, lock: Callable
) -> dict:
    """Read all cache families/runs with shared locks and serialize report refreshes."""
    directory = Path(cache_path).resolve().parent
    root = statistics_cache.statistics_root(directory, config)
    if root.is_symlink():
        raise ValueError(f"Unsafe statistics root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    if (root / "Manifest.csv.lock").is_symlink():
        raise ValueError("Unsafe statistics manifest lock")
    with lock(str(root / "Manifest.csv"), exclusive=True):
        sources: list[dict] = []
        groups = statistics_cache.group_logical_cache_runs(
            directory, config, identity_builder, reader, merger, lock, on_source=sources.append
        )
        return publish_statistics(root, groups, sources)
