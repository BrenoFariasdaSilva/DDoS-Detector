"""Verify offline Stacking option registration and the separate configuration dependency."""

import argparse
from io import StringIO
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch


def _probe() -> None:
    """Register options in a fresh interpreter and require YAML only when loading configuration."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from utils.stacking import cli_config, run_selection

    parser = argparse.ArgumentParser()
    cli_config.register_pipeline_options(parser, int, int)
    flag = "--experiment-run-workers"
    assert flag in parser.format_help()
    assert parser.parse_args([flag, "3=1,1=0"]).experiment_run_workers == {3: 1, 1: 0}
    run_selection.validate_launch({}, [flag, "1=0"])
    assert not {"yaml", "stacking", "numpy", "pandas", "sklearn", "utils.boot_recovery"}.intersection(sys.modules)
    with patch.dict(sys.modules, {"yaml": None}):
        try:
            run_selection.load_yaml(StringIO(""))
        except ModuleNotFoundError as error:
            assert error.name == "yaml"
        else:
            raise AssertionError("configuration must require the real YAML loader")


def test_registration_without_site_packages(tmp_path: Path) -> None:
    """Render help and exercise worker selection without site packages, services or working directory writes."""
    cwd = tmp_path / "offline registration"
    cwd.mkdir()
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-W", "error", str(Path(__file__).resolve())],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert result.returncode == 0, result.stderr
    assert not result.stdout and not result.stderr
    assert not list(cwd.iterdir())


def test_loader_ownership() -> None:
    """Check empty, merged and duplicate worker mappings and disposal without closing caller streams."""
    import pytest
    import yaml

    from utils.stacking import run_selection

    dispose = yaml.SafeLoader.dispose
    empty = StringIO("")
    merged = StringIO("workers: &ids {2: 1}\nevaluation: {experiment_run_workers: {<<: *ids, 3: 0}}")
    duplicate = StringIO("evaluation: {experiment_run_workers: {2: 1, '2': 0}}")
    with patch.object(yaml.SafeLoader, "dispose", autospec=True, side_effect=dispose) as cleanup:
        assert run_selection.load_yaml(empty) is None
        config = run_selection.load_yaml(merged)
        assert config["evaluation"]["experiment_run_workers"] == {2: 1, 3: 0}
        with pytest.raises(run_selection.RunSelectionError, match="Duplicate"):
            run_selection.load_yaml(duplicate)
        assert cleanup.call_count == 3
    for stream in (empty, merged, duplicate):
        assert not stream.closed
        stream.close()


if __name__ == "__main__":
    _probe()
