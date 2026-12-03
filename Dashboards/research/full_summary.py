"""Exact descriptive statistics over a complete size-bounded CSV snapshot."""

import csv
import io
import math
import re

from Dashboards.normalization import DESCRIPTOR_COUNTS
from Dashboards.research.metric_validation import metric_number
from Dashboards.readers import (
    ArtifactError,
    is_top_features_report,
    parse_artifact_table,
)


def full_metric_summary(content, relative, metric, *, producer=""):
    """Count all rows, using online mean and sample variance without preview truncation."""
    columns = parse_artifact_table(content, relative).columns
    if metric not in columns:
        raise ArtifactError("Unknown metric")
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig")), strict=True)
    header = next(reader)
    if is_top_features_report(relative) and header[0] == "":
        header[0] = "feature_name"
    if tuple(header) != columns:
        raise ArtifactError("Unexpected CSV header")
    index = columns.index(metric)
    count = valid = 0
    mean = m2 = 0.0
    minimum = maximum = None
    for row in reader:
        if not row:
            continue
        if len(row) != len(columns):
            raise ArtifactError("CSV contains an inconsistent row width")
        count += 1
        value = row[index]
        if (
            producer == "descriptor"
            and metric in DESCRIPTOR_COUNTS
            and re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+", value)
        ):
            value = value.replace(",", "")
        number = metric_number(metric, value)
        if number is None:
            continue
        valid += 1
        delta = number - mean
        mean += delta / valid
        m2 += delta * (number - mean)
        minimum = number if minimum is None else min(minimum, number)
        maximum = number if maximum is None else max(maximum, number)
    if not math.isfinite(mean) or not math.isfinite(m2):
        raise ArtifactError(
            "Numerical range exceeds floating-point aggregation capacity"
        )
    return {
        "rows": count,
        "valid": valid,
        "missing_or_invalid": count - valid,
        "mean": mean if valid else None,
        "sample_sd": math.sqrt(max(0, m2) / (valid - 1)) if valid > 1 else None,
        "minimum": minimum,
        "maximum": maximum,
    }
