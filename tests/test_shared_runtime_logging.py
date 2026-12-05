"""Regression tests for shared logging behavior."""

from typing import Any

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from utils.runtime_logging import emit_verbose, redirect_streams


@pytest.mark.parametrize(
    "verbose, yes, no, truthy, expected",
    [
        (True, "yes", "no", False, ["yes"]),
        (False, "yes", "no", False, ["no"]),
        (True, "", "no", False, ["no"]),
        (True, "", "no", True, []),
        (True, None, "no", False, [None]),
        (True, None, "no", True, []),
        (False, "yes", 0, False, [0]),
        (False, "yes", 0, True, []),
    ],
)
def test_verbose(verbose, yes, no, truthy, expected):
    seen: list[Any] = []
    emit_verbose(verbose, yes, no, seen.append, truthy_messages=truthy)
    assert seen == expected


def test_redirect_streams():
    logger = Mock()
    streams = SimpleNamespace(stdout=object(), stderr=object())
    redirect_streams(logger, streams)
    assert streams.stdout is logger and streams.stderr is logger
