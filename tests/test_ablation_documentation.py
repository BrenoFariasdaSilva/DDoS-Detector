"""Keep documented analysis commands synchronized without executing any example."""

from pathlib import Path
import re
import shlex

from utils.ablation.configuration import parser

ROOT = Path(__file__).resolve().parents[1]


def test_documented_make_interface() -> None:
    """Check targets and both layers of argument quoting against the actual CLI."""
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    targets = next(line.split(":=", 1)[1] for line in makefile.splitlines() if line.startswith("ABLATION_TARGETS :="))
    expected = set(targets.split()) | {"ablation-test"}
    flags = dict(re.findall(r"^(ablation-[\w-]+): ABLATION_FLAG := (\S+)$", makefile, re.MULTILINE))
    assert set(flags) == expected - {"ablation", "ablation-test"}
    documented = set()
    cli = parser()
    for name in (
        "README.md",
        "RESULTS.md",
        "DASHBOARDS.md",
        "docs/architecture/README.md",
        "docs/ablation/README.md",
        "docs/ablation/benchmarks.md",
        "docs/ablation/dashboard.md",
        "docs/ablation/figures.md",
    ):
        text = (ROOT / name).read_text(encoding="utf-8")
        for command in re.findall(
            r"(?:^|\x60|/usr/bin/time -l )make (ablation[\w-]*(?: ARGS=[^\x60\n]+)?)", text, re.MULTILINE
        ):
            target, *assignments = shlex.split(command)
            assert target in expected, (name, command)
            documented.add(target)
            if target in {"ablation-test", "ablation-help"}:
                continue
            arguments = [flags[target]] if target in flags else []
            for item in assignments:
                assert item.startswith("ARGS="), (name, command)
                arguments.extend(shlex.split(item.removeprefix("ARGS=")))
            cli.parse_args(arguments)
    assert documented == expected
