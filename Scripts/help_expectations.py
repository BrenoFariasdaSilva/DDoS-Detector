"""Assemble exact root help responses without invoking Make or importing test launchers."""

from Scripts.help_dispatch import verify_dispatch
from Scripts.help_documentation import documentation_check
from Scripts.help_evidence import Route, routes
from Scripts.help_pages import render_page
from Scripts.help_probe import Expected
from Scripts.make_rules import public_rules


def legacy_lines(source: str, opening: str, goal: str) -> str:
    """Extract a unique literal block without trusting its routing condition."""
    lines = source.splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("$(info " + opening)]
    if len(starts) != 1:
        raise ValueError(f"missing or ambiguous help block for {goal}")
    result = []
    for line in lines[starts[0] :]:
        if not line.startswith("$(info "):
            break
        depth = 0
        for char in line[1:-1]:
            depth += (char == "(") - (char == ")")
            if depth < 1:
                raise ValueError(f"unexpected trailing help text for {goal}")
        if depth != 1 or not line.endswith(")"):
            raise ValueError(f"unterminated help line for {goal}")
        result.append(line[7:-1].replace("$(HELP_PAGE)", goal))
    return "\n".join(result) + "\n"


def expected_body(source: str, goal: str) -> str:
    """Bind each known family to its text, keeping legacy and header-only pages pending."""
    if goal == "help":
        menu = legacy_lines(source, "Ask about one command", goal)
        names = sorted(public_rules(source, "Makefile"))
        return menu.replace("$(sort $(PUBLIC_COMMANDS))", " ".join(names))
    if goal == "check-docstrings":
        return render_page(goal, documentation_check()) + "\n"
    if goal in {"stacking", "stacking-full"}:
        return legacy_lines(source, "Run classifier evaluation", goal)
    if goal == "hyperparameters_optimization":
        return legacy_lines(source, "make hyperparameters_optimization ARGS=", goal)
    if goal in {"demo-bootstrap", "demo-smoke", "demo-assets"}:
        return legacy_lines(source, "Use --demo-parent", goal)
    if goal == "ablation" or (goal.startswith("ablation-") and goal != "ablation-test"):
        marker = "override define ABLATION_USAGE\n"
        if source.count(marker) != 1:
            raise ValueError("missing or ambiguous ablation usage")
        usage, end, following = source.split(marker)[1].partition("\nendef\n")
        if not end or not usage.strip() or not following.startswith("$(info $(value ABLATION_USAGE))\n"):
            raise ValueError("invalid ablation usage")
        return legacy_lines(source, "Analyze published experiment results", goal) + usage + "\n"
    return ""


def root_expectations(data: bytes) -> dict[Route, Expected]:
    """Build independent expectations for a guarded probe of the root Makefile.

    Verify generated text before assigning review status. The probe still
    checks its own safety pin. Reconcile observations against all entry
    points separately so missing reviewer evidence stays visible.
    """
    normalized = data.replace(b"\r\n", b"\n")
    verify_dispatch(normalized)
    source = normalized.decode()
    names = public_rules(source, "Makefile")
    pages = {}
    for goal in names | {"help"}:
        header = f'make {goal}\nUse make help TARGET={goal} or make {goal} ARGS="--help" without operational options.\n'
        if goal != "help":
            header += f"Ordinary invocation: make {goal}\n"
        pages[goal] = Expected(header + expected_body(source, goal), goal == "check-docstrings")
    return {route: pages[route.target or "help"] for route in routes({("Makefile", name) for name in names})}
