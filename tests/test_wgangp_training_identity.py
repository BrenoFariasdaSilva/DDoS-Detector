"""Test source and encoded generator population identity independently."""

import numpy as np
import pytest

from utils.wgangp_training_identity import describe_training_population, source_revision


def test_population_binds_encoded_order_and_schema_independently_of_path(tmp_path):
    source = tmp_path / 'original.csv'
    source.write_bytes(b'feature,label\n1,a\n2,b\n')
    copied = tmp_path / 'copy.csv'
    copied.write_bytes(source.read_bytes())
    features = np.array([[1.0], [2.0]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    identity = describe_training_population(source, source_revision(source), features, labels, ['x'], ['a', 'b'])
    assert identity == describe_training_population(
        copied, source_revision(copied), features, labels, ['x'], ['a', 'b']
    )
    ordered_differently = describe_training_population(
        source, source_revision(source), features[::-1], labels[::-1], ['x'], ['a', 'b']
    )
    assert identity['encoded_sha256'] != ordered_differently['encoded_sha256']
    assert identity['source_sha256'] == ordered_differently['source_sha256']


def test_source_modified_between_load_and_fingerprinting_is_rejected(tmp_path):
    source = tmp_path / 'original.csv'
    source.write_text('source', encoding='utf-8')
    revision = source_revision(source)
    source.write_text('different source', encoding='utf-8')
    with pytest.raises(RuntimeError, match='Source changed'):
        describe_training_population(source, revision, np.zeros((2, 1)), np.zeros(2), ['x'], ['a'])
