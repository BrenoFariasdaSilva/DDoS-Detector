"""Check dynamic action evidence with no operational imports, credentials or publication."""

from itertools import combinations
from pathlib import Path

import pytest

from Scripts.cli_action_coverage import verify_actions
from Scripts.cli_publication_flags import publication_actions
from Scripts.help_arguments import Note, render_arguments
from Scripts.help_pages import Arguments
from Scripts.parser_metadata import snapshot

_SOURCE = Path(__file__).resolve().parents[1] / "Scripts" / "zenodo_publish.py"
_FLAGS = ("--draft-only", "--publish", "--dry-run")
_REVIEW = "146edd7419a3c5fc583f40041bc64d6ed837820dbbee2bfd77e95b4aa6920ed0"


def _fixture() -> Arguments:
    """Pair the isolated group with fixture notes, independent of final public help."""
    cli = publication_actions(_SOURCE.read_bytes())
    descriptions = ("Save a draft", "Publish a verified draft", "Verify without deposit")
    notes = tuple(
        Note(
            (flag,),
            "Switch",
            "None",
            "Select one action for noninteractive bundle processing.",
            "None",
            "Explicit action precedes interactive selection.",
            description,
        )
        for flag, description in zip(_FLAGS, descriptions, strict=True)
    )
    return Arguments(cli, snapshot(cli), notes)


def test_action_evidence() -> None:
    """Count three real declarations and require the separate action review."""
    args = _fixture()
    section = render_arguments(args.parser, args.snapshot, args.notes)
    assert "At most one of --draft-only, --publish, --dry-run" in section
    result = verify_actions("zenodo-actions", _fixture(), section, _REVIEW)
    assert result.report() == "zenodo-actions actions=3/3 spellings=3/3"
    assert verify_actions("zenodo-actions", args, section, "stale").problem
    partial = section.replace("--publish", "")
    assert verify_actions("zenodo-actions", args, partial, _REVIEW).problem


@pytest.mark.parametrize("flag", _FLAGS)
def test_action_values(flag: str) -> None:
    """Check optional selection, exact spelling, no aliases and repeated identical actions."""
    cli = _fixture().parser
    assert [item.option_strings for item in cli._actions] == [[name] for name in _FLAGS]
    assert cli.parse_args([]).action is None
    assert cli.parse_args([flag]).action == cli.parse_args([flag, flag]).action == flag[2:]


@pytest.mark.parametrize("pair", list(combinations(_FLAGS, 2)) + [("--unknown",), ("--publish=yes",)])
def test_unsupported_actions(pair: tuple[str, ...], capsys: pytest.CaptureFixture[str]) -> None:
    """Reject conflicting actions and unsupported syntax in the isolated selector."""
    with pytest.raises(SystemExit) as error:
        _fixture().parser.parse_args(pair)
    assert error.value.code == 2
    assert "zenodo-actions" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (b'"--draft-only", "--publish",', b'"--draft-only",'),
        (b"const=flag[2:]", b"const=flag"),
        (b"action.add_argument(flag,", b'action.add_argument(flag, "-p",'),
        (b"action = parser.add_mutually_exclusive_group()", b"action = parser"),
        (b"if args.action:", b"if False:"),
    ],
)
def test_stale_source(old: bytes, new: bytes) -> None:
    """Fail before constructing the selector after changes to registration or guards."""
    source = _SOURCE.read_bytes()
    assert old in source
    with pytest.raises(ValueError, match="review publication"):
        publication_actions(source.replace(old, new))
