"""Interrupted converter writes must not corrupt existing inputs or results."""

from pathlib import Path
import json
import os
import subprocess
import sys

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
    assert sorted(path.name for path in tmp_path.iterdir()) == ['.ddos-oom-work', 'input.csv', 'input.csv.oom.lock']
    assert not converter.clean_work_file(str(source)).exists()


def test_in_place_conversion_reuses_only_verified_target(tmp_path, monkeypatch):
    import dataset_converter as converter

    notices = []
    monkeypatch.setattr(converter, "record_validated_recovery", lambda *args: notices.append(args))

    source = tmp_path / 'input.csv'
    source.write_text(' feature , Label \n 1 , 0 \n 2 , 1 \n')
    source_bytes = source.read_bytes()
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
    assert source.read_bytes() == source_bytes
    target = tmp_path / 'input.txt'
    original = target.read_bytes()
    marker = target.with_suffix('.txt.oom-complete.json')
    assert marker.exists()
    work_file = converter.clean_work_file(str(source))
    assert not work_file.exists()
    work_file.write_text('orphan from killed attempt')
    assert str(work_file) not in converter.get_dataset_files(str(tmp_path))
    original_clean = converter.clean_file
    monkeypatch.setattr(converter, 'clean_file', lambda *args: pytest.fail('verified conversion repeated'))
    converter.process_single_input_file(1, params)
    assert target.read_bytes() == original
    assert len(notices) == 1
    assert notices[0][0] == str(target)
    assert not work_file.exists()
    target.write_text('partial')
    monkeypatch.setattr(converter, 'clean_file', original_clean)
    converter.process_dataset_file(1, 1, str(source), str(tmp_path), 'in-place', ['txt'], None)
    assert target.read_bytes() == original
    assert source.read_bytes() == source_bytes
    assert len(notices) == 1  # Rebuilding the corrupted target is not restored progress.


@pytest.mark.parametrize('in_place', [False, True])
def test_source_change_during_cleaning_is_not_published(tmp_path, monkeypatch, in_place):
    import dataset_converter as converter

    source = tmp_path / 'input.csv'
    source.write_text('feature,Label\n1,0\n')
    destination = tmp_path if in_place else tmp_path / 'converted'
    monkeypatch.setattr(converter, 'DEFAULTS', converter.get_default_config())
    monkeypatch.setattr(converter, 'VERBOSE', False)
    monkeypatch.setattr(converter, 'send_telegram_message', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'send_exception_via_telegram', lambda *args, **kwargs: None)
    monkeypatch.setattr(converter, 'resolve_destination_directory', lambda *args: str(destination))
    monkeypatch.setattr(converter, 'resolve_output_file_formats', lambda formats: formats)
    monkeypatch.setenv(converter.SUPERVISED_ENV, '1')

    def change_source(_input, staged):
        Path(staged).write_text('feature,Label\n1,0\n')
        source.write_text('feature,Label\n2,1\n')

    monkeypatch.setattr(converter, 'clean_file', change_source)
    params = {
        'input_path': str(source),
        'input_directory': str(tmp_path),
        'output_directory': 'in-place' if in_place else str(destination),
        'formats_list': ['txt'],
        'len_dataset_files': 1,
        'pbar': None,
    }
    with pytest.raises(RuntimeError, match='source changed during cleaning'):
        converter.process_single_input_file(1, params)
    assert source.read_text() == 'feature,Label\n2,1\n'
    assert not (destination / 'input.txt').exists()


def test_symlink_alias_uses_source_scratch_lock(tmp_path):
    import dataset_converter as converter

    source = tmp_path / 'input.csv'
    source.write_text('feature,Label\n1,0\n')
    alias = tmp_path / 'alias.csv'
    alias.symlink_to(source)
    work_file = converter.clean_work_file(str(alias))
    work_file.parent.mkdir(parents=True, exist_ok=True)
    work_file.write_text('orphan')
    converter.reclaim_clean_work_file(str(alias))
    assert not work_file.exists()
    assert source.with_suffix('.csv.oom.lock').exists()
    assert not alias.with_suffix('.csv.oom.lock').exists()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision only')
def test_converter_resumes_after_late_memory_error(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    source = (repository / 'dataset_converter.py').read_text()
    before_clean = (
        '        df, updated_identity = load_prepared_dataset(str(input_path), cleaned_path, source_identity)\n'
    )
    after_conversion = '        )  # Perform only the conversions that were detected as necessary\n'
    assert source.count(before_clean) == 2
    assert source.count(after_conversion) == 1
    clean_hook = (
        '        with open(os.environ["CONVERTER_TEST_CLEANS"], "a") as output:\n'
        '            output.write(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] + "\\n")\n'
    )
    offset = source.rfind(before_clean)
    source = source[:offset] + clean_hook + source[offset:]
    source = source.replace(
        after_conversion,
        after_conversion
        + '        if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '            raise MemoryError("synthetic OOM after conversion")\n',
        1,
    )
    bottom = 'if __name__ == "__main__":\n    """\n    This is the standard boilerplate'
    assert source.count(bottom) == 1
    source = source.replace(
        bottom,
        'setup_telegram_bot = lambda: None\n'
        'send_telegram_message = lambda *args, **kwargs: None\n'
        'send_exception_via_telegram = lambda *args, **kwargs: None\n'
        'RUN_FUNCTIONS["Play Sound"] = False\n\n'
        + bottom,
        1,
    )
    script = tmp_path / 'dataset_converter.py'
    script.write_text(source)
    dataset = tmp_path / 'input.csv'
    dataset.write_text('feature,Label\n1,0\n2,1\n')
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    max_restart_attempts: 1\n    restart_delay_seconds: 0\n')
    cleans = tmp_path / 'cleans.txt'
    environment = os.environ.copy()
    environment['CONVERTER_TEST_CLEANS'] = str(cleans)
    environment['PYTHONPATH'] = str(repository)
    result = subprocess.run(
        [sys.executable, str(script), '--config', str(config), '-i', str(dataset), '-o', 'in-place', '-f', 'txt'],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert cleans.exists(), (result.stdout, result.stderr)
    assert cleans.read_text() == '0\n'
    assert (tmp_path / 'input.txt').is_file()
    events = [
        json.loads(line.removeprefix('[OOM RECOVERY] '))
        for line in result.stderr.splitlines()
        if line.startswith('[OOM RECOVERY] {')
    ]
    assert any(event['event'] == 'restart_scheduled' and event['next_attempt'] == 1 for event in events)
    assert events[-1]['event'] == 'recovered'
