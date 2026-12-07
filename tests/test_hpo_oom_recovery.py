"""Entry-point coverage for bounded HPO OOM supervision."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(os.name == 'nt', reason='POSIX primary-process supervision only')
def test_hpo_retries_typed_allocation_failure(tmp_path):
    repository = Path(__file__).resolve().parents[1]
    source = (repository / 'hyperparameters_optimization.py').read_text(encoding='utf-8')
    entry = '    args = parse_cli_args()  # Parse CLI arguments once using the unified parser\n'
    assert source.count(entry) == 1
    source = source.replace(
        entry,
        '    with open(os.environ["HPO_TEST_ATTEMPTS"], "a") as output:\n'
        '        output.write(os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] + "\\n")\n'
        '    if os.environ["DDOS_DETECTOR_AUTO_RESTART_ATTEMPT"] == "0":\n'
        '        raise MemoryError("synthetic HPO allocation failure")\n'
        '    return\n',
    )
    source = source.replace(
        'if __name__ == "__main__":\n    run_cli()\n',
        'if __name__ == "__main__":\n'
        '    notify_hpo = lambda *args, **kwargs: None\n'
        '    log_hpo_exception = lambda *args, **kwargs: None\n'
        '    run_cli()\n',
    )
    script = tmp_path / 'hyperparameters_optimization.py'
    script.write_text(source, encoding='utf-8')
    config = tmp_path / 'config.yaml'
    config.write_text('execution:\n  oom_recovery:\n    restart_delay_seconds: 0\n    max_restart_attempts: 1\n')
    attempts = tmp_path / 'attempts.txt'
    environment = os.environ.copy()
    environment['HPO_TEST_ATTEMPTS'] = str(attempts)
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
