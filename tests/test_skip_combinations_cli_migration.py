"""Regression coverage for the plural CLI and legacy recovery arguments."""

import argparse

import pytest

from utils.stacking.cli_config import register_pipeline_options
from utils.stacking.oom_recovery import extract_skip_values, remove_skip_tokens, transform_argv_with_skip_rule
from utils.oom_supervisor import validate_stacking_handoff


def test_plural_and_legacy_cli_options_share_destination():
    parser = argparse.ArgumentParser()
    register_pipeline_options(parser, int, int)
    assert parser.parse_args([]).skip_combination is None
    args = parser.parse_args(['--skip-combinations', 'optimized||svm', '--skip-combination=full&knn'])
    assert args.skip_combination == ['optimized||svm', 'full&knn']


def test_mixed_recovery_arguments_preserve_original_prefix():
    argv = [
        'python',
        'stacking.py',
        '--skip-combination',
        'svm',
        '--skip-combinations=optimized',
        '--skip-combination=0',
        '--skip-combinations',
        'pca',
        '--dataset-path',
        'data set',
    ]
    assert extract_skip_values(argv) == ['svm', 'optimized', '0', 'pca']
    assert remove_skip_tokens(argv) == ['python', 'stacking.py', '--dataset-path', 'data set']
    rule = 'full&knn&default&0'
    result = transform_argv_with_skip_rule(argv, rule, [], rule, set(extract_skip_values(argv)), str)
    assert result['ok'] and result['only_skip_args_changed']
    assert result['updated_argv'] == argv + ['--skip-combinations', rule]


@pytest.mark.parametrize('option', ['--skip-combinations', '--skip-combination'])
def test_supervisor_accepts_both_recovery_spellings(option):
    argv = ['python', 'stacking.py']
    payload = {'argv': argv + [option, 'full&knn&default&0'], 'cwd': '/tmp', 'attempt': 1, 'delay': 0}
    validate_stacking_handoff(payload, argv, '/tmp', 0, 3)
    payload['argv'] = argv + ['--dataset-path', 'full&knn&default&0']
    with pytest.raises(ValueError):
        validate_stacking_handoff(payload, argv, '/tmp', 0, 3)
