"""Exercise public command discovery independently of Make help and .PHONY."""

from pathlib import Path

import pytest

from Scripts.make_rules import REVIEWER, public_rules, repository_rules, require_pages, tracked_rules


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


def test_tracked_commands() -> None:
    """Retain both reviewer commands and verify the independent root set against routing."""
    root = Path(__file__).resolve().parents[1]
    rules = tracked_rules(root)
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    aliases = makefile.split("ABLATION_TARGETS := ")[1].splitlines()[0]
    registry = makefile.split("override PUBLIC_COMMANDS := ")[1].splitlines()[0]
    routed = registry.replace("$(value ABLATION_TARGETS)", aliases).split()
    assert len(set(routed)) >= 102
    assert {"help", "ablation-help"} <= set(routed)
    expected = {("Makefile", command) for command in routed}
    assert rules == expected | {(REVIEWER, "demo"), (REVIEWER, "demo-analysis")}


def test_page_membership() -> None:
    """Report stale, missing and blank entries, retaining source identity across packages."""
    files = {"Makefile": "demo:\nalias: demo", "utils/reviewer.py": 'MAKE = b"demo:"'}
    rules = repository_rules(files)
    pages = {key: f"Instructions for {key}" for key in rules}
    require_pages(rules, pages)
    del pages[REVIEWER, "demo"]
    pages["Makefile", "alias"] = " "
    pages["Makefile", "deleted"] = "Old instructions"
    files["Makefile"] += "\ninclude added.mk"
    files["added.mk"] = "new-command:"
    with pytest.raises(ValueError) as error:
        require_pages(repository_rules(files), pages)
    assert str(error.value).splitlines() == [
        "Makefile: missing page for alias",
        "Makefile: stale page for deleted",
        "Makefile: missing page for new-command",
        f"{REVIEWER}: missing page for demo",
    ]
