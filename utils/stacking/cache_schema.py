"""Optional cache metadata is independent of initialized experiment context."""

REMOVED_COLUMNS = {'cache_provenance', 'cache_schema_version', 'hpo_parameter_sources'}
OPTIONAL_COLUMNS = ('experiment_seed',)
LEGACY_COLUMNS = {
    'precision',
    'recall',
    'f1_score',
    'top_features',
    'seed',
    'random_state',
    'experiment_seed',
    'evaluation_seed',
}


def present_columns(columns, present):
    """Keep canonical ordering without inventing optional metadata on older files."""
    return [column for column in columns if column not in OPTIONAL_COLUMNS or column in present]


def validate_columns(columns, expected, source):
    """Reject foreign fields before normalization can discard them."""
    unsupported = set(columns) - set(expected) - LEGACY_COLUMNS - REMOVED_COLUMNS
    if unsupported:
        raise ValueError(f'Unsupported cache columns in {source}: {sorted(unsupported)}')
