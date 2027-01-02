"""Exercise CLI drift across manual, shared and partially verified sources."""

import ast
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from Scripts.cli_action_coverage import Coverage
from Scripts.cli_rollout import REGISTRY, Verified, _stacking_transfer, check_checkout, compare_sources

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
    paths += ["demo.py", "Scripts/help_demo.py"]
    paths += ["demo_recovery.py", "Scripts/help_demo_recovery.py"]
    paths += ["Scripts/demo_dashboard_check.py", "Scripts/demo_dashboard_help.py", "Scripts/help_dashboard_demo.py"]
    paths += ["Scripts/benchmark_pipeline.py", "utils/benchmark_options.py", "Scripts/help_benchmark.py"]
    paths += ["Scripts/reproduction.py", "Scripts/help_reproduction.py"]
    paths += [
        "Scripts/imports_placement.py",
        "Scripts/imports_scanner.py",
        "Scripts/readme_sections_committer.py",
        "Scripts/standalone_comments_cleaner.py",
        "Scripts/unused_functions_finder.py",
    ]
    paths += [
        "Scripts/comments_standardizer.py",
        "Scripts/configuration_sections_standardizer.py",
        "Scripts/function_order_validator.py",
        "Scripts/function_size_reporter.py",
        "Scripts/functions_committer.py",
        "Scripts/maintenance_help.py",
        "Scripts/help_maintenance.py",
    ]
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
        "wgangp.py",
        "utils/wgangp_cli.py",
        "Scripts/help_wgangp.py",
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
        _STACK,
        "telegram_bot.py",
        "utils/telegram_bot_cli.py",
        "Scripts/help_bot.py",
        "Scripts/help_memory.py",
        "Scripts/help_service.py",
        "utils/service_setup.py",
        "utils/service_cli.py",
        "Scripts/help_table_images.py",
        "utils/table_images.py",
        "utils/stacking/memory_telemetry.py",
        "utils/stacking/memory_cli.py",
        "Scripts/help_stacking.py",
        "utils/stacking/run_selection.py",
        "stacking.py",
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
        Coverage("benchmark-pipeline", 16, 17),
        Coverage("check-docstrings", 9, 11),
        Coverage("check-help", 3, 4),
        Coverage("comments_standardizer", 1, 2),
        Coverage("configuration_sections_standardizer", 1, 2),
        Coverage("dataset-descriptor", 43, 44),
        Coverage("dataset_converter", 22, 27),
        Coverage("dataset_descriptor", 43, 44),
        Coverage("download_datasets", 0, 0),
        Coverage("extratrees", 27, 30),
        Coverage("function_order_validator", 1, 2),
        Coverage("function_size_reporter", 1, 2),
        Coverage("functions_committer", 1, 2),
        Coverage("genetic_algorithm", 43, 44),
        Coverage("hyperparameters_optimization", 44, 60),
        Coverage("imports_placement", 1, 2),
        Coverage("imports_scanner", 1, 2),
        Coverage("main", 15, 16),
        Coverage("pca", 33, 34),
        Coverage("python -B -m Scripts.benchmark_pipeline", 16, 17),
        Coverage("python -B -m Scripts.check_help", 3, 4),
        Coverage("python -B -m Scripts.comments_standardizer", 1, 2),
        Coverage("python -B -m Scripts.configuration_sections_standardizer", 1, 2),
        Coverage("python -B -m Scripts.demo_dashboard_check", 1, 2),
        Coverage("python -B -m Scripts.documentation_report", 9, 11),
        Coverage("python -B -m Scripts.function_order_validator", 1, 2),
        Coverage("python -B -m Scripts.function_size_reporter", 1, 2),
        Coverage("python -B -m Scripts.functions_committer", 1, 2),
        Coverage("python -B -m Scripts.imports_placement", 1, 2),
        Coverage("python -B -m Scripts.imports_scanner", 1, 2),
        Coverage("python -B -m Scripts.readme_sections_committer", 1, 2),
        Coverage("python -B -m Scripts.reproduction", 9, 10),
        Coverage("python -B -m Scripts.standalone_comments_cleaner", 1, 2),
        Coverage("python -B -m Scripts.unused_functions_finder", 1, 2),
        Coverage("python -B -m demo", 10, 11),
        Coverage("python -B -m demo_recovery", 9, 10),
        Coverage("python -B -m utils.service_setup", 10, 14),
        Coverage("python -B -m utils.stacking.memory_telemetry", 6, 7),
        Coverage("python -B -m utils.table_images", 4, 5),
        Coverage("python -B Scripts/comments_standardizer.py", 1, 2),
        Coverage("python -B Scripts/configuration_sections_standardizer.py", 1, 2),
        Coverage("python -B Scripts/demo_dashboard_check.py", 1, 2),
        Coverage("python -B Scripts/function_order_validator.py", 1, 2),
        Coverage("python -B Scripts/function_size_reporter.py", 1, 2),
        Coverage("python -B Scripts/functions_committer.py", 1, 2),
        Coverage("python -B Scripts/imports_placement.py", 1, 2),
        Coverage("python -B Scripts/imports_scanner.py", 1, 2),
        Coverage("python -B Scripts/readme_sections_committer.py", 1, 2),
        Coverage("python -B Scripts/standalone_comments_cleaner.py", 1, 2),
        Coverage("python -B Scripts/unused_functions_finder.py", 1, 2),
        Coverage("python -B demo.py", 10, 11),
        Coverage("python -B demo_recovery.py", 9, 10),
        Coverage("python -B utils/service_setup.py", 10, 14),
        Coverage("python -B utils/table_images.py", 4, 5),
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
        Coverage("python stacking.py", 86, 88),
        Coverage("python telegram_bot.py", 2, 3),
        Coverage("python wgangp.py", 75, 91),
        Coverage("readme_committer", 1, 2),
        Coverage("reproduction-package", 9, 10),
        Coverage("reproduction-verify", 9, 10),
        Coverage("rfe", 29, 30),
        Coverage("stacking", 86, 88),
        Coverage("stacking-full", 86, 88),
        Coverage("standalone_comments_cleaner", 1, 2),
        Coverage("telegram_bot", 2, 3),
        Coverage("unused_functions_finder", 1, 2),
        Coverage("wgangp", 75, 91),
        Coverage("zenodo-bundle-all", 9, 13),
        Coverage("zenodo-bundle-dataset", 9, 13),
        Coverage("zenodo-publish", 11, 12),
    )
    assert [item.path for item in result.excluded] == assets
    assert all(item.reason and item.digest == sha256(sources[item.path]).hexdigest() for item in result.excluded)
    assert all(_PENDING not in message for message in result.pending)
    for source in ("Scripts/check_docstrings.py", "Scripts/documentation_report.py"):
        assert not any(message.startswith(source + " ") for message in result.pending)
    assert all(path not in message for path in assets for message in result.pending)


def test_memory_argument_drift() -> None:
    """Reject omitted notes, altered guidance and changed thresholds even with the old rendered help."""
    from dataclasses import replace

    from Scripts.cli_action_coverage import review_digest, verify_actions
    from Scripts.help_memory import ENTRY, options, section

    original = options()
    published = section(original)
    pin = review_digest(ENTRY, original.snapshot, published)
    for index, note in enumerate(original.notes):
        missing = original.notes[:index] + original.notes[index + 1 :]
        assert verify_actions(ENTRY, replace(original, notes=missing), published, pin).problem
        stale = replace(original, notes=(*missing, replace(note, default="Changed")))
        assert verify_actions(ENTRY, stale, section(stale), pin).problem
    original.parser.set_defaults(threshold_percent=80.0)
    assert verify_actions(ENTRY, original, published, pin).problem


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


@pytest.mark.parametrize("path", ("Scripts/help_stacking.py", "Scripts/parser_metadata.py"))
def test_metadata_review_rejects_new_commands(path: str) -> None:
    """A new CLI invalidates the annotation-only decision even after updating the registry digest."""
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


_STACK = "utils/stacking/cli_config.py"
_PENDING = "Stacking help pending in #641"


def _registration(name: str, parameters: list[str], body: list[ast.stmt]) -> ast.FunctionDef:
    """Construct a documented registration node for inert synthetic modules."""
    args = ast.arguments(
        posonlyargs=[], args=[ast.arg(arg=key) for key in parameters], kwonlyargs=[], kw_defaults=[], defaults=[]
    )
    return ast.FunctionDef(
        name=name, args=args, body=[ast.Expr(ast.Constant("Register.")), *body], decorator_list=[], type_params=[]
    )


def _extraction() -> tuple[bytes, bytes]:
    """Move three distinct option registrations behind helpers without running either module."""
    validators = ["parser", "validate_cached_rerun_count", "validate_max_cached_experiments"]
    original: list[ast.stmt] = []
    helpers: list[ast.stmt] = []
    calls: list[ast.stmt] = []
    for group in ("recovery", "maintenance", "counts"):
        name = "_register_cache_" + group
        parameters = validators if group == "counts" else ["parser"]
        option = ast.parse(_BASE[_TOOL].replace(b"flag", group.encode())).body
        original.extend(option)
        helpers.append(_registration(name, parameters, option))
        forwarded: list[ast.expr] = [ast.Name(key, ast.Load()) for key in parameters]
        calls.append(ast.Expr(ast.Call(ast.Name(name, ast.Load()), forwarded, [])))
    pipeline = "register_pipeline_options"
    before = _registration(pipeline, validators, original)
    after = ast.Module(body=[*helpers, _registration(pipeline, validators, calls)], type_ignores=[])
    return (
        ast.unparse(ast.fix_missing_locations(before)).encode(),
        ast.unparse(ast.fix_missing_locations(after)).encode(),
    )


def _stack_snapshot(
    source: bytes, path: str = _STACK, pending: str = _PENDING, *, credit: bool = False
) -> dict[str, bytes]:
    """Pair the candidate with an independent fully verified command."""
    rows = [
        {"path": _TOOL, "sha256": sha256(_BASE[_TOOL]).hexdigest(), "entries": ["one"], "pending": ""},
        {"path": path, "sha256": sha256(source).hexdigest(), "entries": ["one"] if credit else [], "pending": pending},
    ]
    return {**_BASE, path: source, REGISTRY: _registry(json.dumps(rows))}


def test_stacking_transfer_scope() -> None:
    """Require exact source, path, discovery and ownership without granting any new coverage."""
    before, after = _extraction()
    pair = (sha256(before).hexdigest(), sha256(after).hexdigest())
    base = {**_BASE, _STACK: before}
    current = _stack_snapshot(after)
    one = Verified(Coverage("one", 1, 1), frozenset({_TOOL}))
    verified = {"one": one}
    with patch("Scripts.cli_rollout._STACKING_TRANSFER", pair):
        report = compare_sources(base, current, verified)
        report.require_valid(final=False)
        assert report.pending == (f"{_STACK} {_PENDING}",) and report.entries == (one.coverage,)
        with pytest.raises(ValueError, match="unknown argument"):
            report.require_valid(final=True)
        for old, new in (
            ({**base, _STACK: before + b"\n"}, current),
            (base, _stack_snapshot(after + b"\n")),
            ({**_BASE, "other.py": before}, _stack_snapshot(after, "other.py")),
            (_stack_snapshot(before), current),
            (base, _stack_snapshot(after, pending="Other")),
            ({**base, "other.py": before}, {**current, "other.py": after}),
            ({**base, "other.py": before}, current),
        ):
            assert compare_sources(old, new, verified).problems
        shared = {"one": one._replace(paths=frozenset({_TOOL, _STACK}))}
        assert compare_sources(base, _stack_snapshot(after, credit=True), shared).problems
        with pytest.raises(ValueError, match="padded"):
            compare_sources(base, _stack_snapshot(after, pending=_PENDING + " "), verified)
        both = {_TOOL, _STACK}
        for discovery in ((both, {_TOOL}), ({_TOOL}, both)):
            with patch("Scripts.cli_rollout._sites", side_effect=discovery):
                assert compare_sources(base, current, verified).problems


def test_stacking_structure() -> None:
    """Challenge the AST proof independently of the exact raw source checks."""
    before, after = _extraction()
    head, call = after.rsplit(b"_register_cache_counts", 1)
    first = b"    _register_cache_recovery(parser)"
    second = b"    _register_cache_maintenance(parser)"
    for changed in (
        after.replace(b"default=0", b"default=1", 1),
        after.replace(b"--maintenance", b"--other"),
        after.replace(b"parser)", b"parser=None)", 1),
        after.replace(b"parser)", b"other)", 1),
        after.replace(b"validate_cached_rerun_count", b"other", 1),
        head
        + b"_register_cache_counts"
        + call.replace(b"validate_cached_rerun_count", b"validate_max_cached_experiments"),
        head + b"_register_cache_counts" + call.replace(b"parser,", b"parser, parser,"),
        head + b"_register_cache_counts" + call.replace(b")", b", extra=True)"),
        after.replace(second, first),
        after.replace(first, b"").replace(second, second + b"\n" + first),
        after.replace(first, b""),
        after.replace(b"register_pipeline_options", b"other"),
        after + b"\n" + _BASE[_TOOL],
    ):
        assert changed != after
        pair = (sha256(before).hexdigest(), sha256(changed).hexdigest())
        with patch("Scripts.cli_rollout._STACKING_TRANSFER", pair):
            assert not _stacking_transfer(before, changed)


def _assert_pending_only(path: str, base: dict[str, bytes], current: dict[str, bytes]) -> dict[str, Verified]:
    """Check the migration preserves existing credit and still blocks final coverage, then return the control."""
    one = Verified(Coverage("one", 1, 1), frozenset({_TOOL}))
    verified = {"one": one}
    result = compare_sources(base, current, verified)
    result.require_valid(final=False)
    assert result.pending == (f"{path} {_PENDING}",)
    assert result.entries == (one.coverage,)
    with pytest.raises(ValueError, match="unknown argument"):
        result.require_valid(final=True)
    return verified


def test_stacking_assembly_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the historical parser transfer on an isolated declaration fixture after standalone delivery."""
    path = "stacking.py"
    lines = [b"\n"] * 12022
    lines[1396] = b"def _build_cli_parser():\n"
    lines[1398] = b"    parser = argparse.ArgumentParser()\n"
    lines[1451] = b"    return parser\n"
    lines[1454] = b"def parse_cli_args():\n"
    lines[1456:1459] = [b"    try:\n", b"        parser = _build_cli_parser()\n", b"    finally: pass\n"]
    after = b"".join(lines)
    header = b'''def parse_cli_args():
    """
    Parse command-line arguments for stacking pipeline.

    :return: Namespace object containing parsed arguments
    """

    try:
'''
    declarations = b"".join(b"    " + line for line in lines[1398:1451])
    before = b"".join(lines[:1396]) + header + declarations + b"\n" + b"".join(lines[1458:])
    pair = (sha256(before).hexdigest(), sha256(after).hexdigest())
    monkeypatch.setattr("Scripts.cli_rollout._STACKING_ASSEMBLY", pair)
    base = {**_BASE, path: before}
    current = _stack_snapshot(after, path)
    verified = _assert_pending_only(path, base, current)
    for old, new in (
        ({**base, path: before + b"\n"}, current),
        (base, _stack_snapshot(after + b"\n", path)),
        (base, _stack_snapshot(after, path, pending="Other")),
        (_stack_snapshot(before, path), current),
    ):
        assert compare_sources(old, new, verified).problems
    for line in (61, 1403, 1451, 1457, 1458):
        changed = lines.copy()
        changed[line] += b"\n"
        source = b"".join(changed)
        pair = (sha256(before).hexdigest(), sha256(source).hexdigest())
        with patch("Scripts.cli_rollout._STACKING_ASSEMBLY", pair):
            assert compare_sources(base, _stack_snapshot(source, path), verified).problems


def test_selection_import_scope() -> None:
    """Keep the YAML import move pending and reject registration, launch and configuration changes."""
    path = "utils/stacking/run_selection.py"
    after = (Path(__file__).resolve().parents[1] / path).read_bytes().replace(b"\r\n", b"\n")
    lines = after.splitlines(keepends=True)
    old_doc = b'    """Check the original spellings and duplicates before SafeLoader constructs dictionaries."""\n'
    before = b"".join(lines[:10] + [b"import yaml\n\n"] + lines[10:78] + [old_doc] + lines[85:])
    base = {**_BASE, path: before}
    current = _stack_snapshot(after, path)
    verified = _assert_pending_only(path, base, current)
    assert compare_sources(_stack_snapshot(before, path), current, verified).problems
    assert compare_sources(base, _stack_snapshot(after + b"\n", path), verified).problems
    for text in (b"--experiment-run-workers", b"import yaml", b"loader.dispose()", b"--both"):
        other = after.replace(text, text + b" ", 1)
        pair = (sha256(before).hexdigest(), sha256(other).hexdigest())
        with patch("Scripts.cli_rollout._SELECTION_IMPORT", pair):
            assert compare_sources(base, _stack_snapshot(other, path), verified).problems
