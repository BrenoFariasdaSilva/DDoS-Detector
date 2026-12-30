"""Exercise repository discovery using disposable indexes without production inputs."""

from pathlib import Path
import subprocess

import pytest

from Scripts import source_inventory


def git(root: Path, *args: str) -> None:
    """Limit fixture operations to the temporary repository."""
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create an empty index with one untracked, ignored script."""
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
        ("requirements.txt", "dependency specification"),
    ],
)
def test_ownership(name: str, expected: str) -> None:
    """Keep maintained source containers distinct from reviewed exclusions."""
    assert source_inventory.classify(name) == expected


@pytest.mark.parametrize("name", ["tests/example.rb", "vendor/library.py", "unknown", "src/unknown.json"])
def test_unknown_ownership(name: str) -> None:
    """New languages and unreviewed source roots require classification."""
    with pytest.raises(ValueError, match=name):
        source_inventory.classify(name)
