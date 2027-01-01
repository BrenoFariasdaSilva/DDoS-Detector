"""Verify offline descriptor declarations without loading the analysis runtime."""

import argparse
from dataclasses import replace
from hashlib import sha256

import pytest

from Scripts.help_arguments import render_arguments
from Scripts.help_descriptor import descriptor_notes
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot
from utils.oom_policy import add_oom_recovery_arguments


def parser(prog: str | None = None, *, help_enabled: bool = False) -> argparse.ArgumentParser:
    """Retain the worker's unknown-option behavior and add standard help only for discovery."""
    parser = argparse.ArgumentParser(prog=prog, add_help=help_enabled)
    parser.add_argument('--process-name', type=str, default=None)
    low_memory_group = parser.add_mutually_exclusive_group()
    low_memory_group.add_argument('--low-memory', dest='low_memory', action='store_true', default=None)
    low_memory_group.add_argument('--no-low-memory', dest='low_memory', action='store_false', default=None)
    parser.add_argument(
        '--include_preprocessing_metrics', dest='include_preprocessing_metrics', action='store_true', default=None
    )
    parser.add_argument(
        '--no-include_preprocessing_metrics', dest='include_preprocessing_metrics', action='store_false', default=None
    )
    parser.add_argument(
        '--include_data_augmentation_info', dest='include_data_augmentation_info', action='store_true', default=None
    )
    parser.add_argument(
        '--no-include_data_augmentation_info', dest='include_data_augmentation_info', action='store_false', default=None
    )
    parser.add_argument('--generate_table_image', dest='generate_table_image', action='store_true', default=None)
    parser.add_argument('--no-generate_table_image', dest='generate_table_image', action='store_false', default=None)
    parser.add_argument('--table_image_format', dest='table_image_format', default=None)
    parser.add_argument('--csv_output_suffix', dest='csv_output_suffix', default=None)
    parser.add_argument('--class_column_name', dest='class_column_name', default=None)
    parser.add_argument('--dropna_before_analysis', dest='dropna_before_analysis', action='store_true', default=None)
    parser.add_argument(
        '--no-dropna_before_analysis', dest='dropna_before_analysis', action='store_false', default=None
    )
    parser.add_argument(
        '--compute_class_distribution', dest='compute_class_distribution', action='store_true', default=None
    )
    parser.add_argument(
        '--no-compute_class_distribution', dest='compute_class_distribution', action='store_false', default=None
    )
    parser.add_argument(
        '--compute_feature_statistics', dest='compute_feature_statistics', action='store_true', default=None
    )
    parser.add_argument(
        '--no-compute_feature_statistics', dest='compute_feature_statistics', action='store_false', default=None
    )
    parser.add_argument('--round_decimals', dest='round_decimals', type=int, default=None)
    parser.add_argument('--batch_threshold_gb', dest='batch_threshold_gb', type=float, default=None)
    parser.add_argument('--config', dest='config', default='config.yaml')
    parser.add_argument('--descriptor-memory-mb', type=int, help='Descriptor workspace budget in MiB (default 24576)')
    parser.add_argument(
        '--tsne-drop-empty-columns',
        action='store_true',
        default=None,
        help='When no rows survive, retry projections without entirely missing non-target columns',
    )
    parser.add_argument('--retry-skipped', action='store_true', default=None, help='Recheck skipped t-SNE samples')
    parser.add_argument('--dataset-tsne', action='store_true', default=None, help='Pool files by dataset for t-SNE')
    parser.add_argument('--no-dataset-tsne', dest='dataset_tsne', action='store_false', default=None)
    parser.add_argument(
        '--tsne-variability-percent',
        type=float,
        help='Minimum per-class variance agreement in percent (0, 100], default 95',
    )
    parser.add_argument('--tsne-max-samples', type=int, help='Maximum rows per embedding (default 2000000)')
    parser.add_argument('--tsne-max-iter', type=int, help='Maximum iterations per embedding (minimum 251)')
    parser.add_argument('--tsne-jobs', type=int, help='Worker count for t-SNE (default 1)')
    parser.add_argument('--tsne-heartbeat-seconds', type=int, help='Stage heartbeat interval (default 60 seconds)')
    add_oom_recovery_arguments(parser)
    return parser


def options() -> Arguments:
    """Exercise the discovery parser and reviewed notes together before publication."""
    cli = parser("dataset_descriptor.py", help_enabled=True)
    return Arguments(cli, snapshot(cli), descriptor_notes())


def test_descriptor_parity() -> None:
    """Match the independently captured worker snapshot and preserve ignored unknown tokens."""
    cli = parser("dataset_descriptor.py")
    original = "ebd21c64f5f8fccdc3a38c03365c9aee62e40c0d4d2b0cc54812511184d0d9b2"
    assert sha256(snapshot(cli).encode()).hexdigest() == original
    args, extra = cli.parse_known_args(["--unknown", "file", "--conf=custom.yml", "--no-dataset-tsne"])
    assert extra == ["--unknown", "file"]
    assert args.config == "custom.yml" and args.dataset_tsne is False
    assert cli.parse_known_args(["-h", "--help"])[1] == ["-h", "--help"]


@pytest.mark.parametrize("flag", ["-h", "--help"])
def test_descriptor_discovery(flag: str, capsys: pytest.CaptureFixture[str]) -> None:
    """Enable help only for discovery and retain the exclusive memory group."""
    cli = parser("dataset_descriptor.py", help_enabled=True)
    with pytest.raises(SystemExit) as result:
        cli.parse_args([flag])
    assert result.value.code == 0
    assert capsys.readouterr() == (cli.format_help(), "")
    with pytest.raises(SystemExit) as error:
        cli.parse_args(["--low-memory", "--no-low-memory"])
    assert error.value.code == 2


def test_descriptor_notes(capsys: pytest.CaptureFixture[str]) -> None:
    """Keep every worker option and both help spellings connected to effective behavior."""
    arguments = options()
    page = render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
    assert len(arguments.notes) == len(arguments.parser._actions) == 43
    assert sum(len(action.option_strings) for action in arguments.parser._actions) == 44
    assert capsys.readouterr() == ("", "")
    for phrase in (
        "At most one of --low-memory, --no-low-memory",
        "dataset_descriptor.datasets then top-level datasets",
        "dataset_descriptor.dataset_labels",
        "dataset_descriptor.process_name",
        "dataset_descriptor.oom_recovery.enabled",
        "dataset_descriptor.boot_recovery.policy",
        "provenance.enabled",
        "does not branch on this setting",
        "Projection-only retry",
        "Integer >= 256 MiB",
        "Integer >= 32 rows",
        "Integer >= 251",
        "relative variance tolerance is 5 percent",
        "150000 rows",
        "Per-file projections remain eligible",
    ):
        assert phrase in page
    again = options()
    assert render_arguments(again.parser, again.snapshot, again.notes) == page


def test_descriptor_drift() -> None:
    """Fail closed on missing guidance, blank semantics or changed option declarations."""
    arguments = options()
    cli, expected, notes = arguments.parser, arguments.snapshot, arguments.notes
    with pytest.raises(ValueError, match="missing argument note"):
        render_arguments(cli, expected, notes[1:])
    with pytest.raises(ValueError, match="missing argument detail"):
        render_arguments(cli, expected, (replace(notes[0], values=" "), *notes[1:]))
    cli.add_argument("--unexpected")
    with pytest.raises(ValueError):
        render_arguments(cli, expected, notes)
