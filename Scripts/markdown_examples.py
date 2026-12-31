"""Bind reviewed Markdown inputs to exact fences before language analysis.

The catalogue identifies a document, one-based fence ordinal, disposition and
SHA-256 of the opening line through the closing marker, excluding its final LF.
Use original UTF-8 bytes without newline conversion. Inspect each changed block
for first-party declarations and external inputs before updating a decision.
"""

from collections.abc import Mapping
from hashlib import sha256

from Scripts.example_inventory import ExampleSite, example_sites
from Scripts.markdown_inventory import Fence, markdown_fences

# Five commit message templates contain placeholders, not programs. The Windows
# launcher only checks a version and creates a venv. The installer fetches an
# external script. No downloaded or environment-provided source is inspected.
# Keep the two reviewed Python aliases tied to the venv binding and its consumer.
_REVIEWS = (
    ("CONTRIBUTING.md", 2, "commit-template", "7d12087b9d28905e55cef462a08e10450be5bb6b917b70a32e7d1881dfd532d3"),
    ("CONTRIBUTING.md", 3, "commit-template", "149caf85f31e6430d1e6b065bd1df4bd6b921566ce56aaa45e42c4e5678fa08d"),
    ("CONTRIBUTING.md", 4, "commit-template", "4c8d0becca276d1b01ff67b459930b054b5894f34d4e83e8ccf1693b3462b48a"),
    ("CONTRIBUTING.md", 5, "commit-template", "8c7fcb84248a6370069b6d6e50674bf32aedd889dd0a1bbd4439957239b1711c"),
    ("CONTRIBUTING.md", 6, "commit-template", "1d27fafef18b1076c96c8099cfa848b2a8f092ebab207ab13b62aafd385368f7"),
    ("DASHBOARDS.md", 7, "dashboard-activation", "6741afd916b3df8f229480f7f43d20b3de1d75d0e9525156862dc072e44bd842"),
    ("README.md", 2, "homebrew-installer", "618a5dce15a2a0705ac14a2fee6e78b2107f5963e5378bb3a7a3f2eb849b4db1"),
    ("README.md", 7, "windows-launcher", "0a80b0e3dc79a85794f66800f408212685ed6dd7f255788f1a6ea06d7b23a6cb"),
    (
        "Scripts/reviewer.md",
        2,
        "reviewer-activation",
        "855b3bf4b1bbd350790aa080097000e832fed6a891f7d20ef9b9745fe6cf7abb",
    ),
    (
        "docs/architecture/README.md",
        1,
        "archify-draft",
        "d15e1392e94ce5c69f15af5bdb62dbbc2cfe0ae27d94c88756951d8006e34317",
    ),
    (
        "docs/architecture/README.md",
        2,
        "archify-finalize",
        "3d6f105d4ad7e352e62cf2891695527bcf3ab80fa5839998df230882a9ee263a",
    ),
    ("docs/reproduce.md", 1, "python-alias", "771f6794f9a0ea9c1370e57503681775ff26e90eb658ac93da6d21d363de07e8"),
    ("docs/reproduce.md", 2, "python-alias", "f66ded1ebd024b2e8acd0e9409585866e45b76c2259e7bdb7cf299edbdd0036d"),
)


def reviewed_fences(documents: Mapping[str, bytes]) -> list[tuple[Fence, str | None]]:
    """Return every block with its checked decision, rejecting stale or duplicate evidence."""
    pending: dict[tuple[str, int], tuple[str, str]] = {}
    for path, ordinal, action, digest in _REVIEWS:
        key = path, ordinal
        if key in pending:
            raise ValueError(f"{path}: duplicate decision for fence {ordinal}")
        pending[key] = action, digest

    result: list[tuple[Fence, str | None]] = []
    for path, data in sorted(documents.items()):
        lines = data.split(b"\n")
        for fence in markdown_fences(path, data.decode("utf-8")):
            decision = pending.pop((path, fence.ordinal), None)
            if decision is None:
                result.append((fence, None))
                continue
            action, digest = decision
            raw = b"\n".join(lines[fence.line - 1 : fence.line + len(fence.columns) + 1])
            if sha256(raw).hexdigest() != digest:
                raise ValueError(f"{path}:{fence.line}: changed fence {fence.ordinal} ({action})")
            result.append((fence, action))
    if pending:
        raise ValueError(f"missing reviewed fences: {sorted(pending)}")
    return result


# Replace only these external invocations, retaining the surrounding shell
# commands. Activation files come from the virtual environment. The variable
# Archify path names the installed CLI, whose source is outside the repository.
_EXTERNAL_LINES = {
    "dashboard-activation": 1,
    "reviewer-activation": 2,
    "homebrew-installer": 1,
    "archify-draft": 1,
    "archify-finalize": 3,
}


def _analyze(fence: Fence, action: str | None, revision: str) -> list[ExampleSite]:
    """Apply a reviewed boundary without changing original example bytes or offsets."""
    if action is None:
        return example_sites(fence, revision)
    if action == "python-alias":
        return example_sites(fence, revision, aliases={"$py": "python"})
    if action == "commit-template" and not fence.language:
        return []
    if action == "windows-launcher" and fence.language == "powershell":
        return []
    if action not in _EXTERNAL_LINES or fence.language not in {"sh", "bash"}:
        raise ValueError(f"{fence.path}:{fence.line}: unsupported disposition {action!r}")

    lines = fence.source.split("\n")
    index = _EXTERNAL_LINES[action] - 1
    lines[index] = ":".ljust(len(lines[index].encode()))
    projected = fence._replace(source="\n".join(lines))
    return [site._replace(example=fence) for site in example_sites(projected, revision)]


def markdown_sites(documents: Mapping[str, bytes], revision: str) -> list[ExampleSite]:
    """Inspect a complete tracked Markdown snapshot with strict defaults for new blocks."""
    return [site for fence, action in reviewed_fences(documents) for site in _analyze(fence, action, revision)]
