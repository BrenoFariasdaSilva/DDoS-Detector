"""Verify Make help independently of normal launchers and prerequisites."""

from pathlib import Path

from utils.ablation.configuration import parser

MAKEFILE = Path(__file__).resolve().parents[1] / "Makefile"


def test_ablation_usage() -> None:
    """Require the offline ablation options to retain every parser action in order."""
    cli = parser()
    formatter = cli._get_formatter()
    expected = []
    for action in cli._actions:
        expected.append(formatter._format_action_invocation(action))
        if action.help:
            expected.append(action.help)
    source = MAKEFILE.read_text(encoding="utf-8")
    usage = source.split("override define ABLATION_USAGE\n")[1].split("\nendef")[0]
    assert usage.split() == " ".join(expected).split()
