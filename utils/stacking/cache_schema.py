"""Optional cache metadata is independent of initialized experiment context."""

import json
import math

OPTIONAL_COLUMNS = ('hpo_parameter_sources',)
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
    unsupported = set(columns) - set(expected) - LEGACY_COLUMNS
    if unsupported:
        raise ValueError(f'Unsupported cache columns in {source}: {sorted(unsupported)}')


def validate_hpo_sources(values):
    """Validate populated JSON mappings without changing recorded source strings."""
    for value in values:
        if value is None or (isinstance(value, float) and math.isnan(value)) or value == '':
            continue
        try:
            decoded = json.loads(value)
            if not isinstance(decoded, dict) or any(
                not name or not isinstance(proof, dict) for name, proof in decoded.items()
            ):
                raise ValueError('expected classifier-to-source mapping')
            json.dumps(decoded, allow_nan=False)
        except (ValueError, TypeError) as error:
            raise ValueError('Malformed hpo_parameter_sources') from error
