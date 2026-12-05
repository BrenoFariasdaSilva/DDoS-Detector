"""Interrupted converter writes must not corrupt existing inputs or results."""

from pathlib import Path

import pandas as pd
import pytest

from utils.conversion_metadata import observed_conversion


def test_failed_conversion_keeps_prior_target(tmp_path):
    target = tmp_path / 'converted.csv'
    target.write_text('feature\nold\n')

    def fail(_frame, staged):
        Path(staged).write_text('partial')
        raise MemoryError('simulated OOM during conversion')

    with pytest.raises(MemoryError):
        observed_conversion(fail, pd.DataFrame({'feature': ['new']}), target)
    assert target.read_text() == 'feature\nold\n'


def test_conversion_reuses_only_matching_completion(tmp_path):
    target = tmp_path / 'converted.csv'
    frame = pd.DataFrame({'feature': ['new']})
    observed_conversion(
        lambda data, staged: data.to_csv(staged, index=False), frame, target, completion_identity='first'
    )
    original = target.read_bytes()

    def should_not_run(_frame, _staged):
        raise AssertionError('completed conversion repeated')

    observed_conversion(should_not_run, frame, target, completion_identity='first')
    assert target.read_bytes() == original
    with pytest.raises(AssertionError, match='completed conversion repeated'):
        observed_conversion(should_not_run, frame, target, completion_identity='different')


def test_changed_source_prevents_conversion_publication(tmp_path):
    target = tmp_path / 'converted.csv'
    target.write_text('feature\nold\n')
    with pytest.raises(ValueError, match='source or configuration changed'):
        observed_conversion(
            lambda data, staged: data.to_csv(staged, index=False),
            pd.DataFrame({'feature': ['new']}),
            target,
            completion_identity='run',
            completion_allowed=lambda: False,
        )
    assert target.read_text() == 'feature\nold\n'


def test_in_place_cleaning_keeps_source_when_interrupted(tmp_path, monkeypatch):
    import dataset_converter as converter

    source = tmp_path / 'input.csv'
    source.write_text('feature,Label\n1,0\n')

    def fail_clean(_input, staged):
        Path(staged).write_text('partial')
        raise MemoryError('simulated OOM during cleaning')

    monkeypatch.setattr(converter, 'clean_file', fail_clean)
    monkeypatch.setattr(converter, 'send_telegram_message', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'send_exception_via_telegram', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'is_supported_extension', lambda ext: True)
    monkeypatch.setattr(converter, 'verify_filepath_exists', lambda path: Path(path).exists())
    monkeypatch.setattr(converter, 'verbose_output', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'resolve_destination_directory', lambda *args: str(tmp_path))
    monkeypatch.setattr(converter, 'resolve_output_file_formats', lambda formats: formats)
    params = {
        'input_path': str(source),
        'input_directory': str(tmp_path),
        'output_directory': 'in-place',
        'formats_list': ['txt'],
        'len_dataset_files': 1,
        'pbar': None,
    }
    with pytest.raises(MemoryError):
        converter.process_single_input_file(1, params)
    assert source.read_text() == 'feature,Label\n1,0\n'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['input.csv']


def test_in_place_conversion_reuses_only_verified_target(tmp_path, monkeypatch):
    import dataset_converter as converter

    source = tmp_path / 'input.csv'
    source.write_text('feature,Label\n1,0\n2,1\n')
    monkeypatch.setattr(converter, 'DEFAULTS', converter.get_default_config())
    monkeypatch.setattr(converter, 'VERBOSE', False, raising=False)
    monkeypatch.setattr(converter, 'send_telegram_message', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'send_exception_via_telegram', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'resolve_destination_directory', lambda *args: str(tmp_path))
    monkeypatch.setattr(converter, 'resolve_output_file_formats', lambda formats: formats)
    monkeypatch.setenv(converter.SUPERVISED_ENV, '1')
    params = {
        'input_path': str(source),
        'input_directory': str(tmp_path),
        'output_directory': 'in-place',
        'formats_list': ['txt'],
        'len_dataset_files': 1,
        'pbar': None,
    }
    converter.process_single_input_file(1, params)
    target = tmp_path / 'input.txt'
    original = target.read_bytes()
    marker = target.with_suffix('.txt.oom-complete.json')
    assert marker.exists()
    original_clean = converter.clean_file
    monkeypatch.setattr(converter, 'clean_file', lambda *args: pytest.fail('verified conversion repeated'))
    converter.process_single_input_file(1, params)
    assert target.read_bytes() == original
    target.write_text('partial')
    monkeypatch.setattr(converter, 'clean_file', original_clean)
    converter.process_single_input_file(1, params)
    assert target.read_bytes() == original
