"""Exercise the Extra Trees entry point without fitting a production model."""

import os
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import pytest


def test_completed_result_reuse_requires_matching_sources_and_artifact(tmp_path):
    import pandas as pd

    import extratrees

    source = tmp_path / 'dataset.csv'
    source.write_text('feature,Label\n1,0\n2,1\n')
    config = {
        'execution': {'combined_files': False},
        'extra_trees': {'export': {'results_dir': 'results', 'results_filename': 'ranked.csv'}},
    }
    identity = extratrees.recovery_identity(config, str(source))
    _, result_path = extratrees.resolve_output_paths(config, str(source))
    extratrees.save_results(pd.DataFrame({'feature_name': ['feature'], 'selected': [True]}), result_path, identity)
    with (
        patch.dict(os.environ, {extratrees.SUPERVISED_ENV: '1', extratrees.AUTO_RESTART_ATTEMPT_ENV: '1'}),
        patch.object(extratrees, 'load_dataset', side_effect=AssertionError('completed work repeated')),
        patch.object(extratrees, 'record_validated_recovery') as acknowledgement,
    ):
        assert extratrees.run_extra_trees_feature_selection(config, str(source)) == result_path
    acknowledgement.assert_called_once()
    assert acknowledgement.call_args.args[0] == str(result_path)
    assert not extratrees.completed_result_matches(
        result_path, extratrees.recovery_identity({**config, 'seed': 2}, str(source))
    )
    source.write_text('feature,Label\n3,0\n4,1\n')
    assert extratrees.recovery_identity(config, str(source)) != identity
    result_path.write_text('corrupted')
    assert not extratrees.completed_result_matches(result_path, identity)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision only')
def test_extratrees_retries_a_typed_memory_failure(tmp_path):
    source = (Path(__file__).resolve().parents[1] / 'extratrees.py').read_text()
    hook = (
        '    from pathlib import Path\n'
        '    import os\n'
        '    with Path(os.environ["EXTRATREES_TEST_ATTEMPTS"]).open("a") as output:\n'
        '        output.write(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] + "\\n")\n'
        '    if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '        raise MemoryError("synthetic allocation failure")\n'
        '    return\n'
    )
    source = source.replace(
        '    start_time = datetime.datetime.now()  # Record program start time\n',
        hook + '    start_time = datetime.datetime.now()  # Record program start time\n',
        1,
    )
    source = source.replace(
        'if __name__ == "__main__":  # Execute only when called as a script\n',
        'if __name__ == "__main__":  # Execute only when called as a script\n    send_exception_via_telegram = None\n',
        1,
    )
    script = tmp_path / 'extratrees.py'
    script.write_text(source)
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    restart_delay_seconds: 0\n    max_restart_attempts: 1\n')
    attempts = tmp_path / 'attempts.txt'
    environment = os.environ.copy()
    environment['EXTRATREES_TEST_ATTEMPTS'] = str(attempts)
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, str(script), '--config', str(config)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert attempts.read_text() == '0\n1\n'
    events = [
        json.loads(line.removeprefix('[OOM RECOVERY] '))
        for line in result.stderr.splitlines()
        if line.startswith('[OOM RECOVERY] {')
    ]
    assert any(event['event'] == 'restart_scheduled' and event['next_attempt'] == 1 for event in events)
    assert events[-1]['event'] == 'recovered'


@pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision only')
def test_extratrees_reuses_real_completed_csv_after_late_oom(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    source = (repository / 'extratrees.py').read_text()
    load_line = '    dataframe = load_dataset(csv_path, config)  # Load dataset once\n'
    export_line = '    save_results(results, csv_output, identity)  # Persist ranked results\n'
    assert source.count(load_line) == source.count(export_line) == 1
    source = source.replace(
        load_line,
        '    with open(os.environ["EXTRATREES_TEST_FITS"], "a") as output:\n'
        '        output.write(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] + "\\n")\n'
        + load_line,
    )
    source = source.replace(
        export_line,
        export_line
        + '    if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '        raise MemoryError("synthetic failure after completed export")\n',
    )
    source = source.replace(
        'if __name__ == "__main__":  # Execute only when called as a script\n',
        'if __name__ == "__main__":  # Execute only when called as a script\n    send_exception_via_telegram = None\n',
        1,
    )
    script = tmp_path / 'extratrees.py'
    script.write_text(source)
    dataset = tmp_path / 'dataset.csv'
    dataset.write_text(
        'feature_a,feature_b,Label\n' + ''.join(f'{index},{index % 7},{index % 2}\n' for index in range(40))
    )
    config = tmp_path / 'config.yaml'
    config.write_text(
        'execution:\n  dataset_path: dataset.csv\n  oom_recovery:\n    max_restart_attempts: 1\n'
        '    restart_delay_seconds: 0\n'
        'extra_trees:\n  selection:\n    n_features_to_select: 2\n'
        '  cross_validation:\n    enabled: false\n'
        '  model:\n    n_estimators: 2\n    n_jobs: 1\n'
        '  export:\n    results_dir: results\n    results_filename: ranked.csv\n'
        'telegram:\n  enabled: false\n'
        f'paths:\n  logs_dir: {tmp_path / "logs"}\n'
    )
    fits = tmp_path / 'fits.txt'
    environment = os.environ.copy()
    environment['EXTRATREES_TEST_FITS'] = str(fits)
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
    assert fits.read_text() == '0\n'
    from utils.selection_evidence import training_directory, read

    report = training_directory(tmp_path / "results", dataset) / "ranked.csv"
    assert report.is_file() and read(report)["method"] == "extra_trees"
    assert not (tmp_path / "results" / "ranked.csv").exists()
    assert '[OOM RECOVERY] Reusing completed Extra Trees result' in result.stdout
    log = (tmp_path / 'logs' / 'extratrees.log').read_text()
    assert 'synthetic failure after completed export' in log
    assert '[OOM RECOVERY] Reusing completed Extra Trees result' in log


@pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision only')
def test_extratrees_rejects_changed_source_before_completion(tmp_path):
    import pandas as pd

    import extratrees

    source = tmp_path / 'dataset.csv'
    source.write_text("feature,Label\n" + "".join(f"{i},{i % 2}\n" for i in range(40)))
    config = {"execution": {"combined_files": False}, "extra_trees": {"export": {"results_dir": "results"}}}
    _, result_path = extratrees.resolve_training_paths(config, str(source))
    with (
        patch.dict(os.environ, {extratrees.SUPERVISED_ENV: "1"}),
        patch.object(extratrees, 'evaluate_cross_validation_metrics', return_value=({}, 'disabled')),
        patch.object(extratrees, 'fit_extra_trees_rankings', return_value=(pd.DataFrame(), 0, {}, None)),
        patch.object(extratrees, 'evaluate_selector_metrics', return_value=({}, 0)),
        patch.object(
            extratrees,
            'build_results_dataframe',
            side_effect=lambda *args: (source.write_text('changed'), pd.DataFrame())[1],
        ),
    ):
        with pytest.raises(RuntimeError, match='source data changed'):
            extratrees.run_extra_trees_feature_selection(config, str(source))
    assert not result_path.exists()
