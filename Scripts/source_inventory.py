"""Discover first-party source candidates without importing project code."""

import argparse
import json
from pathlib import Path
import subprocess
import unicodedata


def register_path(name: str, mode: str, seen: dict[str, str]) -> None:
    """Record a regular Git path in seen or reject a nonportable collision."""
    key = unicodedata.normalize("NFC", name.casefold())
    if key in seen:
        raise ValueError(f"ambiguous Git entry {name!r} (conflicts with {seen[key]!r})")
    if mode not in ("100644", "100755"):
        raise ValueError(f"Unsupported Git mode {mode} for {name!r}")
    seen[key] = name


def tracked_paths(root: Path) -> list[str]:
    """Return index paths in Git order, requiring a complete, portable checkout.

    The index defines membership even for ignored files. Consumers read working
    files, so reject links, submodules, missing entries and unresolved merges.
    """
    top = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root, text=True).rstrip("\n")
    if root.resolve() != Path(top).resolve():
        raise ValueError("Inventory requires the repository root")
    entries = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=root).decode("utf-8")
    if not entries:
        raise ValueError("Cannot inventory an empty Git index")

    paths: list[str] = []
    seen: dict[str, str] = {}
    for record in entries.removesuffix("\0").split("\0"):
        metadata, name = record.split("\t", 1)
        mode, _, stage = metadata.split()
        if stage != "0":
            raise ValueError(f"Unmerged index entry {name!r}")
        register_path(name, mode, seen)
        paths.append(name)

    for name in paths:
        path = root / name
        if not path.is_file() or path.resolve() != root.resolve() / name:
            raise ValueError(f"Missing or redirected file {name!r}")
    return paths


# Keep embedded source containers eligible even when they declare no functions today.
LANGUAGES = {
    ".py": "Python",
    ".pyi": "Python stub",
    ".sh": "Shell",
    ".md": "Markdown",
    ".html": "HTML",
    ".js": "JavaScript",
    ".css": "CSS",
}
SPECIAL_SOURCES = {"Makefile": "Make", "containers/demo.Dockerfile": "Dockerfile"}
NON_SOURCE = {
    "generated viewer": {"docs/architecture/experimental-path/index.html"},
    "dependency specification": {
        "website/package.json",
        "website/package-lock.json",
        "requirements.txt",
        "requirements-dev.txt",
        "requirements-dashboard.txt",
        "requirements-demo-tools.in",
        "requirements-demo.in",
        "requirements-demo.lock",
    },
    "configuration": {
        "website/.node-version",
        ".env.example",
        ".flake8",
        ".gitattributes",
        ".gitignore",
        ".streamlit/config.toml",
        "config.yaml",
        "config.yaml.example",
        "containers/demo.Dockerfile.dockerignore",
        "dashboard-config.example.json",
        "pyproject.toml",
    },
    "reference material": {
        ".assets/Icons/Icons URLs.txt",
        "CITATION.cff",
        "LICENSE",
        "NOTICE",
        "Scripts/cli_reviews.json",
        "Scripts/embedded_decisions.tsv",
        "Scripts/embedded_sources.tsv",
        "Scripts/generated.sha256",
        "Scripts/reviewer.sha256",
        "Scripts/zenodo_references.json",
        "docs/architecture/experimental-path/experimental-path.architecture.json",
        "main.bib",
    },
    "fixture data": {
        "examples/demo-analysis/Stacking/Cache_Results/Cache-Probe_Results_Run_1.csv",
        "examples/demo-analysis/manifest.json",
        "examples/wine/wine.data",
        "tests/fixtures/telegram_notification_source_edits.json",
        "utils/ga_legacy_raw_v3.json.gz",
    },
}


def classify(name: str) -> str:
    """Assign a Git-relative path to a maintained language or an explicit exclusion reason."""
    path = Path(name)
    if {"vendor", "vendored", "third_party", "node_modules"} & {part.casefold() for part in path.parts[:-1]}:
        raise ValueError(f"Review third-party ownership of {name!r}")
    if name in SPECIAL_SOURCES:
        return SPECIAL_SOURCES[name]
    if name.startswith(".github/workflows/") and path.suffix in {".yml", ".yaml"}:
        return "Workflow"
    for reason, names in NON_SOURCE.items():
        if name in names:
            return reason
    if (name.startswith(("docs/", ".assets/")) or name == "website/public/mark.svg") and path.suffix == ".svg":
        return "SVG"  # Vector documents can contain executable scripts.
    if name in {"website/public/effect.png", "website/public/records.png", "website/public/social.png"}:
        return "media"
    if name.startswith(("docs/", ".assets/")) and path.suffix in {".png", ".webp", ".wav", ".jpg"}:
        return "media"
    if len(path.parts) == 1 or path.parts[0] in {
        "Dashboards",
        "Scripts",
        "classifiers",
        "deploy",
        "docs",
        "examples",
        "tests",
        "utils",
        "website",
    }:
        if path.suffix in LANGUAGES:
            return LANGUAGES[path.suffix]
    raise ValueError(f"Unclassified tracked path {name!r}")


def inventory(root: Path) -> dict[str, object]:
    """Group all tracked paths once, rejecting unknown or source-free inventories."""
    sources: dict[str, list[str]] = {}
    exclusions: dict[str, list[str]] = {}
    paths = tracked_paths(root)
    for name in paths:
        category = classify(name)
        bucket = exclusions if category in NON_SOURCE or category == "media" else sources
        bucket.setdefault(category, []).append(name)
    if not sources:
        raise ValueError("Index contains no source files")
    return {
        "sources": sources,
        "exclusions": exclusions,
        "counts": {key: len(names) for key, names in (sources | exclusions).items()},
        "total": len(paths),
    }


def main() -> None:
    """Print deterministic JSON on success, or report discovery failures on stderr."""
    parser = argparse.ArgumentParser(description=__doc__, epilog="Run from the repository root. Output is JSON.")
    parser.parse_args()
    try:
        report = inventory(Path.cwd())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
