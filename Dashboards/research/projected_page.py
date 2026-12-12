"""Project a bounded CSV snapshot without retaining unselected rows or columns."""

from Dashboards.readers import (
    ArtifactError,
    MAX_BYTES,
    iter_artifact_csv,
)


def projected_page(content, relative, columns, page=1, page_size=1000):
    """Scan every row for width validity; return only the requested raw page."""
    if (
        len(content) > MAX_BYTES
        or not 1 <= page_size <= 1000
        or page < 1
        or not columns
        or len(set(columns)) != len(columns)
    ):
        raise ArtifactError("Invalid projected page request")
    header, reader = iter_artifact_csv(content, relative)
    if not set(columns).issubset(header):
        raise ArtifactError("Unknown projected column")
    positions = [header.index(column) for column in columns]
    first = (page - 1) * page_size
    count, rows = 0, []
    for row in reader:
        if first <= count < first + page_size:
            rows.append(tuple(row[index] for index in positions))
        count += 1
    if first >= count and page != 1:
        raise ArtifactError("Page outside the complete snapshot")
    return count, rows
