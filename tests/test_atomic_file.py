"""Verify atomic output publication under failed writes."""

from pathlib import Path

import pytest

from utils.atomic_file import atomic_write, cleanup_staged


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

    def write(staged: str) -> None:
        Path(staged).write_text('new\n')

    with pytest.raises(ValueError, match='invalid artifact'):
        atomic_write(target, write, reject)
    assert target.read_text() == 'old\n'


def test_cleanup_removes_only_matching_regular_staging_files(tmp_path):
    target = tmp_path / 'result.csv'
    target.write_text('complete\n')
    orphan = tmp_path / '.result.abcdefgh.csv'
    orphan.write_text('partial')
    unrelated = tmp_path / '.result.short.csv'
    unrelated.write_text('keep')
    link = tmp_path / '.result.12345678.csv'
    link.symlink_to(target)

    cleanup_staged(target)
    assert not orphan.exists()
    assert unrelated.read_text() == 'keep'
    assert link.is_symlink()
    assert target.read_text() == 'complete\n'
