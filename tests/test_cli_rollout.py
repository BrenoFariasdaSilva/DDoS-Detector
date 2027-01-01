"""Exercise CLI drift across manual, shared and partially verified sources."""

from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from Scripts.cli_action_coverage import Coverage
from Scripts.cli_rollout import REGISTRY, Verified, check_checkout, compare_sources

_TOOL = "tool.py"
_BASE = {_TOOL: b"parser.add_argument('--flag', default=0)"}


def _registry(data: str) -> bytes:
    """Encode the same literal data format as the maintained review registry."""
    return ('"""Fixture."""\nREVIEWS = ' + repr(data)).encode()


def _pin(files: dict[str, bytes], names: list[str], pending: str = "") -> dict[str, bytes]:
    """Create synthetic source evidence without modifying real ownership records."""
    row = {"path": _TOOL, "sha256": sha256(files[_TOOL]).hexdigest(), "entries": names, "pending": pending}
    return {**files, REGISTRY: _registry(json.dumps([row]))}


def test_shared_review() -> None:
    """Require results for each consumer and reject wrong paths or stale semantics."""
    files = _pin(_BASE, ["one", "two"])
    verified = {name: Verified(Coverage(name, 1, 1), frozenset({_TOOL})) for name in ("one", "two")}
    compare_sources(_BASE, files, verified).require_valid(final=True)
    for invalid in (
        {"one": verified["one"]},
        {**verified, "two": verified["two"]._replace(paths=frozenset({"other.py"}))},
        {**verified, "two": Verified(Coverage("two", 1, 1, "stale"), frozenset({_TOOL}))},
    ):
        with pytest.raises(ValueError, match="unverified command"):
            compare_sources(_BASE, files, invalid).require_valid(final=False)
    lost = _pin(_BASE, ["one"])
    with pytest.raises(ValueError, match="lost review"):
        compare_sources(files, lost, {"one": verified["one"]}).require_valid(final=False)


def test_pending_sources() -> None:
    """Expose unresolved sites and forbid treating a partial review as complete."""
    pending = _pin(_BASE, [], "Existing command")
    for files in (_BASE, pending):
        report = compare_sources(_BASE, files, {})
        report.require_valid(final=False)
        assert report.pending and not report.entries
        with pytest.raises(ValueError, match="unknown argument"):
            report.require_valid(final=True)


@pytest.mark.parametrize(
    "source",
    [
        b"parser.add_argument('--other', default=0)",
        b"parser.add_argument('--flag', default=False)",
        b"import sys\nvalue = sys.argv[1]",
    ],
)
def test_changed_inputs(source: bytes) -> None:
    """Refuse equal-count replacements, defaults and manual substitutions."""
    changed = {_TOOL: source}
    for current in (changed, _pin(changed, [], "Pending")):
        with pytest.raises(ValueError):
            compare_sources(_BASE, current, {}).require_valid(final=False)


@pytest.mark.parametrize("path", ["tool.sh", "tool.ps1", "tool.js"])
def test_manual_sources(path: str) -> None:
    """Block new, modified and removed manual inputs during rollout."""
    current = {**_BASE, path: b"process.argv"}
    for other in (_BASE, {**current, path: b"process.argv[2]"}):
        assert compare_sources(other, current, {}).problems
        assert compare_sources(current, other, {}).problems


def test_invalid_registry() -> None:
    """Reject ambiguous decisions, stale pins and missing discovery."""
    with pytest.raises(ValueError, match="duplicate review"):
        compare_sources(_BASE, {**_BASE, REGISTRY: _registry('[{"path":"a","path":"b"}]')}, {})
    stale = {**_pin(_BASE, ["tool"]), _TOOL: b"parser.add_argument('--new')"}
    with pytest.raises(ValueError, match="stale source"):
        compare_sources(_BASE, stale, {})
    with pytest.raises(ValueError, match="no Python command"):
        compare_sources(_BASE, {}, {})


def test_checkout_pilot() -> None:
    """Read the published pilot and real dynamic source with a controlled history boundary."""
    root = Path(__file__).resolve().parents[1]
    paths = ["Scripts/check_docstrings.py", "Scripts/documentation_report.py"]
    assets = [
        "Scripts/parser_metadata.py",
        "website/build.test.js",
        "website/functions/api/star.js",
        "website/page.js",
        "website/public/copy.js",
        "website/public/motion.js",
        "website/public/navigation.js",
        "website/public/trace.js",
        "website/star.test.js",
    ]
    paths += ["Scripts/check_help.py", "Scripts/help_options.py", "Scripts/help_verification.py"]
    paths.append("Scripts/make_check_help.py")
    paths += ["Scripts/zenodo_bundle.py", "Scripts/help_bundle.py", "Scripts/zenodo_roots.py"]
    paths += [
        "main.py",
        "utils/baseline_cli.py",
        "dataset_converter.py",
        "utils/converter_cli.py",
        "Scripts/help_converter.py",
        "dataset_descriptor.py",
        "hyperparameters_optimization.py",
        "pca.py",
        "utils/pca_cli.py",
        "Scripts/help_pca.py",
        "rfe.py",
        "utils/rfe_cli.py",
        "Scripts/help_rfe.py",
        "extratrees.py",
        "utils/extratrees_cli.py",
        "Scripts/help_extratrees.py",
        "genetic_algorithm.py",
        "utils/ga_cli.py",
        "Scripts/help_ga.py",
        "utils/hpo_cli.py",
        "utils/hpo_controls.py",
        "Scripts/help_search.py",
        "Scripts/help_scheduling.py",
        "utils/stacking/target_resolution.py",
        "utils/descriptor_cli.py",
        "Scripts/help_descriptor.py",
        "utils/oom_supervisor.py",
        "Scripts/help_main.py",
        "utils/boot_policy.py",
        "utils/oom_policy.py",
        "utils/provenance_options.py",
    ]
    paths += assets
    paths += ["Scripts/help_publication.py", "Scripts/cli_publication_flags.py"]
    paths += [REGISTRY, "Scripts/zenodo_publish.py", "download_datasets.sh"]
    sources = {path: (root / path).read_bytes() for path in paths}
    with (
        patch("Scripts.cli_rollout.merge_base", return_value="base"),
        patch("Scripts.cli_rollout.revision_sources", return_value=("base", sources)),
        patch("Scripts.cli_rollout.tracked_paths", return_value=paths),
    ):
        result = check_checkout(root, "base")
    result.require_valid(final=False)
    assert result.entries == (
        Coverage("all", 15, 16),
        Coverage("check-docstrings", 9, 11),
        Coverage("check-help", 3, 4),
        Coverage("dataset-descriptor", 43, 44),
        Coverage("dataset_converter", 22, 27),
        Coverage("dataset_descriptor", 43, 44),
        Coverage("download_datasets", 0, 0),
        Coverage("extratrees", 27, 30),
        Coverage("genetic_algorithm", 43, 44),
        Coverage("hyperparameters_optimization", 44, 60),
        Coverage("main", 15, 16),
        Coverage("pca", 33, 34),
        Coverage("python -B -m Scripts.check_help", 3, 4),
        Coverage("python -m Scripts.zenodo_bundle", 9, 13),
        Coverage("python -m Scripts.zenodo_publish", 11, 12),
        Coverage("python dataset_converter.py", 22, 27),
        Coverage("python dataset_descriptor.py", 43, 44),
        Coverage("python extratrees.py", 27, 30),
        Coverage("python genetic_algorithm.py", 43, 44),
        Coverage("python hyperparameters_optimization.py", 44, 60),
        Coverage("python main.py", 15, 16),
        Coverage("python pca.py", 33, 34),
        Coverage("python rfe.py", 29, 30),
        Coverage("rfe", 29, 30),
        Coverage("zenodo-bundle-all", 9, 13),
        Coverage("zenodo-bundle-dataset", 9, 13),
        Coverage("zenodo-publish", 11, 12),
    )
    assert [item.path for item in result.excluded] == assets
    assert all(item.reason and item.digest == sha256(sources[item.path]).hexdigest() for item in result.excluded)
    assert result.pending
    assert all(path not in message for path in assets for message in result.pending)


def test_pending_context() -> None:
    """Do not accept a refreshed digest for a changed dynamic loop or shared parser."""
    base = {_TOOL: b"for flag in ('--a',): parser.add_argument(flag)"}
    changed = {_TOOL: b"for flag in ('--a', '--b'): parser.add_argument(flag)"}
    assert compare_sources(base, _pin(changed, [], "Pending"), {}).problems
    branch = {_TOOL: _BASE[_TOOL] + b"\nif not check: parser.add_argument('--extra')"}
    partial = Verified(Coverage("check", 1, 1), frozenset({_TOOL}), complete=False)
    for reason in ("", "Pending"):
        assert compare_sources(_BASE, _pin(branch, ["check"], reason), {"check": partial}).problems


def test_indirect_javascript_inputs() -> None:
    """Require review of new modules even without a literal process.argv access."""
    for script in (b"import {argv} from 'node:process'", b"process['argv']"):
        assert compare_sources(_BASE, {**_BASE, "tool.mjs": script}, {}).problems


def test_module_review_requires_independent_bytes() -> None:
    """Reject changed modules and unrelated sources even with matching registry digests."""
    for path in ("website/public/navigation.js", "website/public/motion.js", "other.js"):
        script = b"const args = process.argv.slice(2)"
        row = {"path": path, "sha256": sha256(script).hexdigest(), "module": "Fixture"}
        current = {**_BASE, path: script, REGISTRY: _registry(json.dumps([row]))}
        with pytest.raises(ValueError, match="unapproved module exclusion"):
            compare_sources(_BASE, current, {})


def test_metadata_review_rejects_new_commands() -> None:
    """A new CLI invalidates the annotation-only decision even after updating the registry digest."""
    path = "Scripts/parser_metadata.py"
    script = (Path(__file__).resolve().parents[1] / path).read_bytes()
    changed = script + b"\nargparse.ArgumentParser().parse_args()\n"
    row = {"path": path, "sha256": sha256(changed).hexdigest(), "module": "No command"}
    current = {**_BASE, path: changed, REGISTRY: _registry(json.dumps([row]))}
    with pytest.raises(ValueError, match="unapproved module exclusion"):
        compare_sources(_BASE, current, {})


def test_download_review() -> None:
    """Reject new shell parameters or changed claims even before checking registry ownership."""
    from Scripts.cli_rollout import _download

    root = Path(__file__).resolve().parents[1]
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    path = "download_datasets.sh"
    script = (root / path).read_bytes()
    with pytest.raises(ValueError, match="review downloader arguments"):
        _download(makefile, {path: script + b'echo "$1"\n'})
    with pytest.raises(ValueError, match="review downloader arguments"):
        _download(makefile.replace("No script arguments are accepted.", "Specify a URL."), {path: script})


def test_supervisor_review_scope() -> None:
    """Block shared changes even when a new registry pin claims descriptor coverage."""
    path = "utils/oom_supervisor.py"
    source = (Path(__file__).resolve().parents[1] / path).read_bytes()
    entry = "python dataset_descriptor.py"
    verified = Verified(Coverage(entry, 43, 44), frozenset({path}))
    for extra in (b"\n", b"\nparser.add_argument('--shared')\n"):
        changed = source + extra
        row = {
            "path": path,
            "sha256": sha256(changed).hexdigest(),
            "entries": [entry],
            "pending": "Other supervised launchers await review.",
        }
        current = {path: changed, REGISTRY: _registry(json.dumps([row]))}
        result = compare_sources({path: source}, current, {entry: verified})
        assert result.pending
        assert result.problems == (f"changed CLI source needs complete evidence {path}",)


def test_bundle_help_drift() -> None:
    """Reject missing bundle pages and parser changes absent from the reviewed text."""
    from Scripts import help_bundle, help_publication
    from Scripts.cli_action_coverage import verify_actions
    from Scripts.help_documentation import reviewed_section

    source = (Path(__file__).resolve().parents[1] / "Makefile").read_text(encoding="utf-8")
    for goal, factory in (
        ("zenodo-bundle-all", help_bundle.options),
        ("zenodo-bundle-dataset", help_bundle.options),
        ("zenodo-publish", help_publication.options),
    ):
        section, pin = reviewed_section(source, goal)
        with pytest.raises(ValueError, match="missing or duplicate"):
            reviewed_section(source.replace(f"override define HELP_PAGE_{goal}", ""), goal)
        options = factory()
        options.parser.add_argument("--unexpected")
        assert verify_actions(goal, options, section, pin).problem
