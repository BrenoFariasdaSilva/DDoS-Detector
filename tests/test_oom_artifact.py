"""Completed artifacts are reused only for matching identity and bytes."""

from utils.oom_artifact import (
    bundle_completed_matches,
    completed_matches,
    output_lock,
    publish_bundle_completion,
    publish_completion,
)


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


def test_bundle_requires_every_output_and_exact_identity(tmp_path):
    report = tmp_path / 'report.csv'
    image = tmp_path / 'plot.png'
    report.write_text('value\n1\n')
    image.write_bytes(b'valid plot')
    publish_bundle_completion(report, 'first-run', [image])
    assert bundle_completed_matches(report, 'first-run')
    assert not bundle_completed_matches(report, 'different-run')
    image.write_bytes(b'partial')
    assert not bundle_completed_matches(report, 'first-run')
    image.unlink()
    assert not bundle_completed_matches(report, 'first-run')
