"""Main classifier recovery preserves completed model results."""

import os
from pathlib import Path
import subprocess
import sys

import pandas as pd
import pytest
from PIL import Image


def test_main_preserves_prior_report_when_csv_export_fails(tmp_path, monkeypatch):
    import main

    report = tmp_path / 'report.csv'
    report.write_text('previous,complete\n1,2\n', encoding='utf-8')
    monkeypatch.setattr(main.run_metadata, 'annotate_hardware', lambda frame: frame)
    monkeypatch.setattr(main, 'send_exception_via_telegram', lambda *_args: None)

    def interrupted_export(_frame, path, **_kwargs):
        with open(path, 'w', encoding='utf-8') as stream:
            stream.write('partial,')
        raise MemoryError('simulated CSV allocation failure')

    monkeypatch.setattr(pd.DataFrame, 'to_csv', interrupted_export)
    with pytest.raises(MemoryError, match='simulated CSV allocation failure'):
        main.generate_csv_and_image(pd.DataFrame({'new': [1]}), str(report), is_visualizable=False)

    assert report.read_text(encoding='utf-8') == 'previous,complete\n1,2\n'
    assert sorted(path.name for path in tmp_path.iterdir()) == ['report.csv']


def test_main_reuses_only_matching_complete_model_results(tmp_path, monkeypatch):
    import main

    notices = []
    monkeypatch.setattr(main, "record_validated_recovery", lambda *args: notices.append(args))

    class ToyModel:
        def get_params(self, deep=True):
            return {'seed': 42}

    source = tmp_path / 'input.csv'
    source.write_text('feature,Label\n1,0\n2,1\n', encoding='utf-8')
    monkeypatch.setattr(main, 'MAIN_INPUT_FILES', (str(source),))
    monkeypatch.setattr(main, 'MAIN_INPUT_IDENTITY', main._main_source_identity((str(source),)))
    monkeypatch.setattr(main, 'MAIN_LABEL_COLUMN', 'Label')
    monkeypatch.setattr(main, 'get_models', lambda: {'Toy': ToyModel()})
    monkeypatch.setattr(main, 'send_telegram_message', lambda *_args: None)
    monkeypatch.setattr(main, 'generate_overall_performance_summary', lambda *_args, **_kwargs: None)
    calls = []

    def evaluate(_model, _x_train, _x_test, _y_train, _y_test, results_dir, index, name, suffix, *_args):
        calls.append(1)
        output = Path(results_dir)
        output.mkdir(exist_ok=True)
        (output / f'{index:02d}-{name}{suffix}-Classification_report.csv').write_text('report\n1\n')
        (output / f'{index:02d}-{name}{suffix}-Extended_metrics.csv').write_text('metric\n1\n')
        image = output / f'{index:02d}-{name}{suffix}-Classification_report.png'
        Image.new('RGB', (2, 2)).save(image)
        _args[-1].append(image)
        return {'Dataset': 'input', 'Model': name, 'F1-Score': 0.8}

    monkeypatch.setattr(main, 'train_evaluate_and_build_metrics', evaluate)
    monkeypatch.setenv(main.SUPERVISED_ENV, '1')
    monkeypatch.setenv(main.AUTO_RESTART_ATTEMPT_ENV, '0')
    args = (None, None, None, None, tmp_path, 'input')
    _, first = main.train_and_evaluate_models(*args, use_cv=False)
    monkeypatch.setenv(main.AUTO_RESTART_ATTEMPT_ENV, '1')
    _, recovered = main.train_and_evaluate_models(*args, use_cv=False)
    assert recovered == first
    assert len(calls) == 1
    assert len(notices) == 1

    (tmp_path / 'Results' / '01-Toy-Extended_metrics.csv').write_text('corrupt')
    main.train_and_evaluate_models(*args, use_cv=False)
    assert len(calls) == 2

    (tmp_path / 'Results' / '01-Toy-Classification_report.png').write_bytes(b'corrupt')
    main.train_and_evaluate_models(*args, use_cv=False)
    assert len(calls) == 3

    monkeypatch.setattr(main, 'MAIN_LABEL_COLUMN', 'Other')
    main.train_and_evaluate_models(*args, use_cv=False)
    assert len(calls) == 4

    source.write_text('feature,Label\n3,0\n4,1\n', encoding='utf-8')
    monkeypatch.setattr(main, 'MAIN_INPUT_IDENTITY', main._main_source_identity((str(source),)))
    main.train_and_evaluate_models(*args, use_cv=False)
    assert len(calls) == 5
    assert len(notices) == 1  # Rejected/corrupted artifacts caused computation, not recovery acknowledgements.


def test_main_image_export_preserves_previous_complete_image(tmp_path, monkeypatch):
    import main

    image = tmp_path / 'report.png'
    Image.new('RGB', (2, 2)).save(image)
    original = image.read_bytes()
    monkeypatch.setattr(main, 'send_exception_via_telegram', lambda *_args: None)

    def fail_render(_styled, path):
        Path(path).write_bytes(b'partial image')
        raise MemoryError('simulated image allocation failure')

    monkeypatch.setattr(main, 'render_table_image', fail_render)
    with pytest.raises(MemoryError, match='simulated image allocation failure'):
        main.export_dataframe_image(object(), image)
    assert image.read_bytes() == original


def test_main_does_not_certify_old_image_when_table_is_too_large(tmp_path, monkeypatch):
    import main

    csv_path = tmp_path / 'report.csv'
    old_image = tmp_path / 'report.png'
    old_image.write_bytes(b'old image')
    monkeypatch.setattr(main.run_metadata, 'annotate_hardware', lambda frame: frame)
    artifacts: list[Path | None] = []
    main.generate_csv_and_image(pd.DataFrame({'value': range(101)}), csv_path, image_artifacts=artifacts)
    assert csv_path.exists()
    assert old_image.read_bytes() == b'old image'
    assert artifacts == [None]


def test_main_real_model_result_is_reused_after_late_failure(tmp_path, monkeypatch):
    import main
    from sklearn.linear_model import LogisticRegression

    source = tmp_path / 'input.csv'
    source.write_text('feature,Label\n1,0\n2,1\n', encoding='utf-8')
    monkeypatch.setattr(main, 'MAIN_INPUT_FILES', (str(source),))
    monkeypatch.setattr(main, 'MAIN_INPUT_IDENTITY', main._main_source_identity((str(source),)))
    monkeypatch.setattr(main, 'MAIN_LABEL_COLUMN', 'Label')
    monkeypatch.setenv(main.SUPERVISED_ENV, '1')
    monkeypatch.setenv(main.AUTO_RESTART_ATTEMPT_ENV, '0')
    monkeypatch.setattr(main, 'get_models', lambda: {'Logistic Regression': LogisticRegression(max_iter=100)})
    monkeypatch.setattr(main, 'send_telegram_message', lambda *_args: None)
    monkeypatch.setattr(main, 'generate_overall_performance_summary', lambda *_args, **_kwargs: None)
    monkeypatch.setattr(main.run_metadata, 'annotate_hardware', lambda frame: frame)
    monkeypatch.setattr(
        main,
        'generate_table_image_from_dataframe',
        lambda _frame, csv_path: Image.new('RGB', (2, 2)).save(Path(csv_path).with_suffix('.png')),
    )
    x_train = pd.DataFrame({'feature': list(range(20))})
    y_train = pd.Series([0, 1] * 10)
    x_test = pd.DataFrame({'feature': [2, 3, 4, 5]})
    y_test = pd.Series([0, 1, 0, 1])
    args = (x_train, x_test, y_train, y_test, tmp_path, 'input')
    _, first = main.train_and_evaluate_models(*args, use_cv=False)
    assert first and first[0]['Model'] == 'Logistic Regression'

    def repeat_training(*_args, **_kwargs):
        raise AssertionError('verified completed model was trained again')

    monkeypatch.setattr(main, 'train_evaluate_and_build_metrics', repeat_training)
    monkeypatch.setenv(main.AUTO_RESTART_ATTEMPT_ENV, '1')
    _, replay = main.train_and_evaluate_models(*args, use_cv=False)
    assert replay == first


@pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision only')
def test_main_retries_typed_allocation_failure(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    source = (repository / 'main.py').read_text(encoding='utf-8')
    entry = '        main()  # Call the main function\n'
    assert source.count(entry) == 1
    source = source.replace(
        entry,
        '        with open(os.environ["MAIN_TEST_ATTEMPTS"], "a") as output:\n'
        '            output.write(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] + "\\n")\n'
        '        if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '            raise MemoryError("synthetic main allocation failure")\n',
    )
    source = source.replace(
        'if __name__ == "__main__":\n    """\n    This is the standard boilerplate',
        'if __name__ == "__main__":\n    send_exception_via_telegram = lambda *args, **kwargs: None\n    """\n    This'
        ' is the standard boilerplate',
    )
    script = tmp_path / 'main.py'
    script.write_text(source, encoding='utf-8')
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    restart_delay_seconds: 0\n    max_restart_attempts: 1\n')
    attempts = tmp_path / 'attempts.txt'
    environment = os.environ.copy()
    environment['MAIN_TEST_ATTEMPTS'] = str(attempts)
    environment['PYTHONPATH'] = str(repository)
    result = subprocess.run(
        [sys.executable, str(script), '--config', str(config)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert attempts.read_text() == '0\n1\n'
