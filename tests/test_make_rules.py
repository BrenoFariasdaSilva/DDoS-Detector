"""Exercise public command discovery independently of Make help and .PHONY."""

import pytest

from Scripts.make_rules import REVIEWER, public_rules, repository_rules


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


def test_entry_points() -> None:
    """Keep included commands with their entry point and separate duplicate names."""
    files = {
        "Makefile": "GROUP := demo demo-analysis\ninclude rules.mk",
        "rules.mk": "include platform.mk\n$(GROUP):",
        "platform.mk": "alias: demo",
        "tools/GNUmakefile": "include tools.mk",
        "tools/tools.mk": "demo:",
        "utils/reviewer.py": r'MAKE = b"demo:\ndemo-analysis:"',
    }
    assert repository_rules(files) == {
        ("Makefile", "demo"),
        ("Makefile", "demo-analysis"),
        ("Makefile", "alias"),
        ("tools/GNUmakefile", "demo"),
        (REVIEWER, "demo"),
        (REVIEWER, "demo-analysis"),
    }


@pytest.mark.parametrize(
    ("path", "source", "error"),
    [
        ("Makefile", "include missing.mk", "unresolved"),
        ("Makefile", "include Makefile", "cyclic"),
        ("extra.mk", "added:", "unclassified"),
        ("utils/reviewer.py", "MAKE = generate()", "literal"),
    ],
)
def test_incomplete_inputs(path: str, source: str, error: str) -> None:
    """Fail on incomplete source discovery instead of reducing coverage totals."""
    files = {"Makefile": "demo:", "utils/reviewer.py": 'MAKE = b"demo:"'}
    files[path] = source
    with pytest.raises(ValueError, match=error):
        repository_rules(files)
