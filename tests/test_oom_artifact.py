"""Completed artifacts are reused only for matching identity and bytes."""

from utils.oom_artifact import completed_matches, output_lock, publish_completion


def test_completion_record_requires_exact_identity_and_bytes(tmp_path):
    artifact = tmp_path / 'result.csv'
    artifact.write_text('value\n1\n')
    with output_lock(artifact):
        publish_completion(artifact, 'first-run')
        assert completed_matches(artifact, 'first-run')
        assert not completed_matches(artifact, 'different-run')
        artifact.write_text('value\n2\n')
        assert not completed_matches(artifact, 'first-run')


def test_incomplete_record_is_ignored(tmp_path):
    artifact = tmp_path / 'result.csv'
    artifact.write_text('value\n1\n')
    assert not completed_matches(artifact, 'run')
    artifact.with_suffix('.csv.oom-complete.json').write_text('{broken')
    assert not completed_matches(artifact, 'run')
