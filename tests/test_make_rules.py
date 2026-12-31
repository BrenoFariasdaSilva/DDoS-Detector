"""Exercise public command discovery independently of Make help and .PHONY."""

import pytest

from Scripts.make_rules import public_rules


def test_rule_forms() -> None:
    """Count both platforms, grouped names, aliases and checks without executing anything."""
    source = """
.PHONY: stale
override PUBLIC_COMMANDS := stale
define TEXT
not-a-command:
endef
COMMANDS := check-docstrings \\
            check-make-help
$(COMMANDS):
\techo recipe:
alias: group
group second &: prerequisites
ifeq ($(OS),Windows_NT)
windows:
else
unix:
endif
settings: export PORT := 80
"""
    assert public_rules(source, "fixture") == {
        "alias",
        "group",
        "second",
        "check-docstrings",
        "check-make-help",
        "unix",
        "windows",
    }


@pytest.mark.parametrize(
    "statement",
    [".UNKNOWN:", "$(eval hidden:)", "$(MISSING):", "%.out:", "define TEXT", "bad: " + chr(92)],
)
def test_unknown_rules(statement: str) -> None:
    """Reject unsupported generators and exclusions with source coordinates."""
    with pytest.raises(ValueError, match="fixture:1"):
        public_rules(statement, "fixture")
