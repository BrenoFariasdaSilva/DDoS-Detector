"""Exercise repository discovery using disposable indexes without production inputs."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from Scripts import source_inventory


def git(root: Path, *args: str) -> None:
    """Limit fixture operations to the temporary repository."""
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Create an empty index with one untracked, ignored script."""
    # Hooks may export absolute paths into the caller's repository.
    local_names = subprocess.check_output(["git", "rev-parse", "--local-env-vars"], text=True)
    for name in local_names.splitlines():
        monkeypatch.delenv(name, raising=False)
    git(tmp_path, "init", "-q", "--initial-branch=fixture")
    (tmp_path / ".gitignore").write_text("ignored.py\n")
    (tmp_path / "ignored.py").touch()
    return tmp_path


def test_rename_and_ignored_paths(repo: Path) -> None:
    """Use current index names even for whitespace, renames and forced additions."""
    (repo / "before.py").touch()
    git(repo, "add", "before.py")
    git(repo, "mv", "before.py", "after rename.py")
    assert source_inventory.tracked_paths(repo) == ["after rename.py"]
    git(repo, "add", "-f", "ignored.py")
    assert source_inventory.tracked_paths(repo) == ["after rename.py", "ignored.py"]


def test_missing_files_and_empty_index(repo: Path) -> None:
    """Fail instead of silently reducing the coverage denominator."""
    with pytest.raises(ValueError, match="empty"):
        source_inventory.tracked_paths(repo)
    script = repo / "missing.py"
    script.touch()
    git(repo, "add", script.name)
    script.unlink()
    with pytest.raises(ValueError, match="missing.py"):
        source_inventory.tracked_paths(repo)


def test_ambiguous_names(repo: Path) -> None:
    """Reject case collisions even when the local filesystem folds names."""
    (repo / "case.py").touch()
    git(repo, "add", "case.py")
    digest = subprocess.check_output(["git", "rev-parse", ":case.py"], cwd=repo, text=True).strip()
    git(repo, "-c", "core.ignorecase=false", "update-index", "--add", "--cacheinfo", f"100644,{digest},CASE.py")
    with pytest.raises(ValueError, match="ambiguous"):
        source_inventory.tracked_paths(repo)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("tests/example.py", "Python"),
        ("deploy/launch.sh", "Shell"),
        ("Makefile", "Make"),
        ("containers/demo.Dockerfile", "Dockerfile"),
        (".github/workflows/check.yml", "Workflow"),
        ("docs/example.md", "Markdown"),
        ("Dashboards/preferences_frontend/index.html", "HTML"),
        ("Dashboards/research/augmentation.js", "JavaScript"),
        ("docs/architecture/experimental-path/index.html", "generated viewer"),
        ("docs/figure.png", "media"),
        ("website/public/effect.png", "media"),
        ("website/public/records.png", "media"),
        ("docs/interactive.svg", "SVG"),
        (".assets/Icons/Bash.svg", "SVG"),
        ("requirements.txt", "dependency specification"),
    ],
)
def test_ownership(name: str, expected: str) -> None:
    """Keep maintained source containers distinct from reviewed exclusions."""
    assert source_inventory.classify(name) == expected


@pytest.mark.parametrize(
    "name",
    [
        "tests/example.rb",
        "vendor/library.py",
        "utils/vendor/copy.py",
        "unknown",
        "src/unknown.json",
        "website/public/other.png",
    ],
)
def test_unknown_ownership(name: str) -> None:
    """New languages and unreviewed source roots require classification."""
    with pytest.raises(ValueError, match=name):
        source_inventory.classify(name)


def run_inventory(root: Path) -> subprocess.CompletedProcess[str]:
    """Invoke the standalone report without project imports or site packages."""
    return subprocess.run(
        [sys.executable, "-ISB", "-W", "error", str(Path(source_inventory.__file__).resolve())],
        cwd=root,
        capture_output=True,
        text=True,
    )


def test_report(repo: Path) -> None:
    """Every indexed path appears once, including exclusions, without executing source."""
    (repo / "tool.py").write_text("raise RuntimeError()")
    (repo / "LICENSE").touch()
    git(repo, "add", "tool.py", "LICENSE")
    before = sorted(repo.rglob("*"))
    result = run_inventory(repo)
    assert result.returncode == 0, result.stderr
    assert result.stdout == run_inventory(repo).stdout
    assert sorted(repo.rglob("*")) == before
    assert json.loads(result.stdout) == {
        "sources": {"Python": ["tool.py"]},
        "exclusions": {"reference material": ["LICENSE"]},
        "counts": {"Python": 1, "reference material": 1},
        "total": 2,
    }


def test_incomplete_report(repo: Path) -> None:
    """An unknown language or source-free checkout cannot yield a partial report."""
    (repo / "LICENSE").touch()
    git(repo, "add", "LICENSE")
    result = run_inventory(repo)
    assert result.returncode and not result.stdout and "no source" in result.stderr
    (repo / "example.rs").touch()
    git(repo, "add", "example.rs")
    result = run_inventory(repo)
    assert result.returncode and not result.stdout and "example.rs" in result.stderr


def test_website_ownership() -> None:
    """Count maintained website programs while rejecting arbitrary public data files."""
    assert source_inventory.classify("website/build.js") == "JavaScript"
    assert source_inventory.classify("website/public/index.html") == "HTML"
    assert source_inventory.classify("website/package.json") == "dependency specification"
    assert source_inventory.classify("website/package-lock.json") == "dependency specification"
    assert source_inventory.classify("website/.node-version") == "configuration"
    with pytest.raises(ValueError, match="Unclassified"):
        source_inventory.classify("website/data.json")
