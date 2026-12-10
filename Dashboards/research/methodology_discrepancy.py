"""Exact native-field reconciliation of verified report and active cache."""

import json
from collections import Counter
from pathlib import PurePosixPath

from Dashboards.readers import ArtifactError
from Dashboards.research.methodology_source import load_source_with_audit
from utils.stacking.statistics_cache import parse_logical_run_filename

LINEAGE_FIELDS = {"source_artifact", "source_row"}
MAX_RECONCILIATION_ROWS = 150_000


def same_results_root(report_path, cache_path):
    report = PurePosixPath(report_path)
    cache = PurePosixPath(cache_path)
    if (
        report.name != "Observations.csv"
        or "statistics" not in {part.casefold() for part in report.parts}
        or cache.parent.name.casefold() != "cache_results"
    ):
        return False
    statistics = next((parent for parent in report.parents if parent.name.casefold() == "statistics"), None)
    return statistics is not None and statistics.parent == cache.parent.parent


def reconcile_rows(report_rows, cache_rows, *, report_path, cache_path):
    """Compare one family without merging or choosing a conflicting value."""
    if not same_results_root(report_path, cache_path):
        raise ArtifactError("Report and cache belong to different result roots")
    # The selected active cache family is authoritative for the comparison scope.
    parsed = parse_logical_run_filename(PurePosixPath(cache_path).name)
    if parsed is None:
        raise ArtifactError("Selected cache is not a producer family member")
    family = parsed[0]
    families = {row.get("cache_family") for row in cache_rows}
    if families - {family}:
        raise ArtifactError("Select one unambiguous active cache family")

    def indexed(rows, *, report):
        values = {}
        for position, row in enumerate(rows, start=2):
            if row.get("cache_family") != family:
                continue
            try:
                identity = json.dumps(json.loads(row["cache_identity"]))
                key = (family, int(row["experiment_run"]), identity)
            except (KeyError, TypeError, ValueError) as exc:
                raise ArtifactError("Source contains invalid canonical identity") from exc
            if key in values:
                raise ArtifactError("Source contains ambiguous duplicate identity")
            values[key] = (row, position if report else row.get("source_row"))
        return values

    exported = indexed(report_rows, report=True)
    active = indexed(cache_rows, report=False)
    if len(set(exported) | set(active)) > MAX_RECONCILIATION_ROWS:
        raise ArtifactError("Exact source reconciliation exceeds the row budget; narrow the source scope")
    results = []
    for key in sorted(set(exported) | set(active)):
        left = exported.get(key)
        right = active.get(key)
        if left is None or right is None:
            status = "cache_only" if left is None else "export_only"
            fields = []
        else:
            a, b = left[0], right[0]
            fields = sorted(
                name
                for name in (set(a) | set(b)) - LINEAGE_FIELDS
                if name not in a or name not in b or a[name] != b[name]
            )
            status = "changed_fields" if fields else "exact_match"
        results.append(
            {
                "cache_family": key[0],
                "experiment_run": key[1],
                "cache_identity": key[2],
                "status": status,
                "changed_fields": json.dumps(fields),
                "report_artifact": report_path if left else None,
                "report_row": left[1] if left else None,
                "cache_artifact": right[0].get("source_artifact", cache_path) if right else None,
                "cache_row": right[1] if right else None,
                "differences": json.dumps(
                    {name: {"export": left[0].get(name), "cache": right[0].get(name)} for name in fields},
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                ),
            }
        )
    return {
        "rows": results,
        "counts": dict(Counter(row["status"] for row in results)),
        "export_scope_rows": len(exported),
        "cache_scope_rows": len(active),
        "other_export_families": len(report_rows) - len(exported),
        "family": family,
    }


def load_discrepancy(root, report_path, cache_path):
    """Read independently verified complete source snapshots; retain exclusions."""
    if not same_results_root(report_path, cache_path):
        raise ArtifactError("Report and cache belong to different result roots")
    report = load_source_with_audit(root, report_path)
    cache = load_source_with_audit(root, cache_path)
    if report["source_kind"] != "export" or cache["source_kind"] != "cache":
        raise ArtifactError("Select a verified report and an active cache family")
    if report != load_source_with_audit(root, report_path) or cache != load_source_with_audit(root, cache_path):
        raise ArtifactError("Sources changed during reconciliation; refresh")
    result = reconcile_rows(report["rows"], cache["rows"], report_path=report_path, cache_path=cache_path)
    result["report_audit"] = report["audit"]
    result["cache_audit"] = cache["audit"]
    return result
