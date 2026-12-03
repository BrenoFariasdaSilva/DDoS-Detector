"""Apply explicit observation filters without mutating source data."""


def select_observations(frame, filters):
    """Keep rows satisfying every selected dimension; empty choices are neutral."""
    result = frame
    for column, values in filters.items():
        if column not in result:
            raise ValueError(f"Unknown filter dimension: {column}")
        if values:
            result = result[result[column].astype(str).isin(values)]
    return result
