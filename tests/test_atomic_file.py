"""Verify atomic output publication under failed writes."""

from pathlib import Path

import pytest

from utils.atomic_file import atomic_write


def test_failed_writer_preserves_prior_output(tmp_path):
    target = tmp_path / 'result.csv'
    target.write_text('old\n')

    def fail(staged: str) -> None:
        Path(staged).write_text('partial')
        raise MemoryError('simulated interrupted write')

    with pytest.raises(MemoryError):
        atomic_write(target, fail)
    assert target.read_text() == 'old\n'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['result.csv']


def test_failed_validation_preserves_prior_output(tmp_path):
    target = tmp_path / 'result.csv'
    target.write_text('old\n')

    def reject(_staged: Path) -> None:
        raise ValueError('invalid artifact')

    with pytest.raises(ValueError, match='invalid artifact'):
        atomic_write(target, lambda staged: Path(staged).write_text('new\n'), reject)
    assert target.read_text() == 'old\n'
