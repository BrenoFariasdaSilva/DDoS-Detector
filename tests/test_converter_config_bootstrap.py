"""Configuration loading must work before runtime verbosity is initialized."""

import os
from pathlib import Path
import subprocess
import sys


def test_converter_reads_yaml_before_verbose_is_initialized(tmp_path):
    config = tmp_path / 'config.yaml'
    config.write_text('dataset_converter:\n  low_memory: true\n')
    code = (
        'import dataset_converter as converter, sys\n'
        'converter.initialize_defaults(sys.argv[1])\n'
        'assert converter.DEFAULTS["dataset_converter"]["low_memory"] is True\n'
    )
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(Path(__file__).resolve().parents[1])
    result = subprocess.run(
        [sys.executable, '-c', code, str(config)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 0, result.stderr
