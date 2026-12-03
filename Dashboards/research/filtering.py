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


def scientific_frame(full, selected):
    """Ranking rows and confusion matrices are indivisible analytical evidence."""
    columns = set(full.columns)
    if (
        {"feature_name", "importance_rank"}.issubset(columns)
        or "true_label" in columns
        or {"feature", "shap_importance"}.issubset(columns)
    ):
        return full
    return selected
