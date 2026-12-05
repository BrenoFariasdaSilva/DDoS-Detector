"""Exercise the Extra Trees entry point without fitting a production model."""

import os
from pathlib import Path
import subprocess
import sys

import pytest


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
    assert '[OOM RECOVERY] Restart 1/1' in result.stderr
