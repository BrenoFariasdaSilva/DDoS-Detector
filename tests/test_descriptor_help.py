"""Verify offline descriptor declarations without loading the analysis runtime."""

from hashlib import sha256

import pytest

from Scripts.parser_metadata import snapshot
from utils.descriptor_cli import parser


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
