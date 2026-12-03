"""Exact descriptive statistics over a complete size-bounded CSV snapshot."""

import csv
import io
import math
import re

from Dashboards.normalization import DESCRIPTOR_COUNTS
from Dashboards.research.metric_validation import metric_number
from dataclasses import dataclass

from Dashboards.readers import (
    ArtifactError,
    is_top_features_report,
    parse_table,
)


@dataclass
class Moments:
    """Online descriptive moments for one explicitly selected cohort."""

    rows: int = 0
    valid: int = 0
    mean: float = 0.0
    m2: float = 0.0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, number):
        self.rows += 1
        if number is None:
            return
        self.valid += 1
        delta = number - self.mean
        self.mean += delta / self.valid
        self.m2 += delta * (number - self.mean)
        self.minimum = number if self.minimum is None else min(self.minimum, number)
        self.maximum = number if self.maximum is None else max(self.maximum, number)

    def summary(self):
        if not math.isfinite(self.mean) or not math.isfinite(self.m2):
            raise ArtifactError(
                "Numerical range exceeds floating-point aggregation capacity"
            )
        return {
            "rows": self.rows,
            "valid": self.valid,
            "missing_or_invalid": self.rows - self.valid,
            "mean": self.mean if self.valid else None,
            "sample_sd": math.sqrt(max(0, self.m2) / (self.valid - 1))
            if self.valid > 1
            else None,
            "minimum": self.minimum,
            "maximum": self.maximum,
        }


def grouped_full_summary(
    content, relative, metric, *, producer="", group_by=(), max_groups=1000
):
    """Scan all bounded CSV rows; refuse excessive groups rather than sample them."""
    columns = parse_table(
        content, max_rows=1, allow_feature_index=is_top_features_report(relative)
    ).columns
    if (
        metric not in columns
        or not set(group_by).issubset(columns)
        or metric in group_by
        or len(set(group_by)) != len(group_by)
    ):
        raise ArtifactError("Unknown or conflicting summary columns")
    reader = csv.reader(io.StringIO(content.decode("utf-8-sig")), strict=True)
    header = next(reader)
    if is_top_features_report(relative) and header[0] == "":
        header[0] = "feature_name"
    if tuple(header) != columns:
        raise ArtifactError("Unexpected CSV header")
    index = columns.index(metric)
    indices = [columns.index(name) for name in group_by]
    groups = {} if group_by else {(): Moments()}
    for row in reader:
        if not row:
            continue
        if len(row) != len(columns):
            raise ArtifactError("CSV contains an inconsistent row width")
        key = tuple(row[i] for i in indices)
        if key not in groups:
            if len(groups) >= max_groups:
                raise ArtifactError(
                    "Cohort budget exceeded; select fewer grouping columns"
                )
            groups[key] = Moments()
        value = row[index]
        if (
            producer == "descriptor"
            and metric in DESCRIPTOR_COUNTS
            and re.fullmatch(r"[0-9]{1,3}(?:,[0-9]{3})+", value)
        ):
            value = value.replace(",", "")
        groups[key].add(metric_number(metric, value))
    return [
        {**dict(zip(group_by, key)), **moments.summary()}
        for key, moments in groups.items()
    ]


def full_metric_summary(content, relative, metric, *, producer=""):
    """Compatibility entry point for a single complete bounded metric."""
    return grouped_full_summary(content, relative, metric, producer=producer)[0]
