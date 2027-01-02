"""Detect rollout drift without crediting unresolved command sources as documented."""

import ast
from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path
from typing import NamedTuple

from Scripts import help_benchmark, help_dashboard_demo, help_demo, help_demo_recovery
from Scripts import help_bot, help_extratrees, help_memory, help_pca, help_publication, help_rfe, help_stacking
from Scripts import help_bundle, help_converter, help_descriptor, help_ga, help_main, help_options, help_search
from Scripts import help_maintenance, help_reproduction, help_service, help_table_images, help_wgangp, reproduction
from Scripts.cli_action_coverage import Coverage, verify_actions
from Scripts.cli_discovery import discover
from Scripts.cli_registration import registration_groups
from Scripts.documentation_history import merge_base
from Scripts.help_arguments import render_arguments
from Scripts.help_documentation import documentation_check, report_arguments, reviewed_section
from Scripts.help_pages import Arguments, NoArguments
from Scripts.python_declarations import revision_sources
from Scripts.source_inventory import tracked_paths
from utils import benchmark_options

REGISTRY = "Scripts/cli_review_data.py"
_MAINTENANCE_TARGETS = {
    "comments_standardizer": "comments_standardizer",
    "configuration_sections_standardizer": "configuration_sections_standardizer",
    "function_order_validator": "function_order_validator",
    "function_size_reporter": "function_size_reporter",
    "functions_committer": "functions_committer",
    "imports_placement": "imports_placement",
    "imports_scanner": "imports_scanner",
    "readme_sections_committer": "readme_committer",
    "standalone_comments_cleaner": "standalone_comments_cleaner",
    "unused_functions_finder": "unused_functions_finder",
}
_MAINTENANCE = {
    "imports_placement": (
        "c4ab6a053565b988b4332abd0258b41f90c485383c372db60031f811ddb2594e",
        "40dd8f89359db5c103e39b7d9003d8322f5ed91381b09f2dd833117e86149f55",
    ),
    "imports_scanner": (
        "227edb6dd54ce2811ccf9a3a7f5419e5cf562d0f7a40959a35c39b053bdaf195",
        "4e143a49a70201fdbde535f7000e172ca586e6a10ad491f2cbeffbc7988804aa",
    ),
    "readme_sections_committer": (
        "169e91ca492d1e43b07f8b4f6d9fdd845e43fa9962859fd9bb34eb0c2909592b",
        "2e083687a97efaf25279eaa434234703d97ec1a67b010033799e2987353a86e0",
    ),
    "standalone_comments_cleaner": (
        "268e8e526146264e02803cf3455c696b7ac2f5e2a36f8a0aeda53c3438f16f1d",
        "889ec5b1b5a65ce661b5d7d652b3c4b2cf94909f631c6bf00d74c3bdda6d8fd8",
    ),
    "unused_functions_finder": (
        "53486f136727938c7afe6394c902f523d02c85ab82163945fbd11a6e8f8f6ad9",
        "c79c15e037593078a6628fdad080738fcb195ae0396eece65f20726b525dab16",
    ),
    "comments_standardizer": (
        "113c431d2eab4794399ead3f3e596a7a8c4e86daf1bd89a67efd656e4cd470b5",
        "95fbb691aa9c1d7fb216066c4e702b88218f4add9c60848332583ccfe186aecf",
    ),
    "configuration_sections_standardizer": (
        "0e222b8c94b9244d450a6678f2475fb179c50bc5b70c33a338a1e31423c15afc",
        "e82a9910ee1ea09a21fb5adbba85437498f9b33d58c5b44e07fb251eff47ae93",
    ),
    "function_order_validator": (
        "7c94595abc17289f8defd3dcb64b845a01b4d385fd8044638ab60f118cc69a4b",
        "434a7318a56ddb9e395e06068fdf89d6bdaae2a71aab7637de6afd39b03ebc8b",
    ),
    "function_size_reporter": (
        "7289f4277d19245c831668bedd9e3d646639d7aaf5300f8331e32396f6810ea6",
        "3d1daa843da63584513767730de10b4d87f0c68eff2da4a8545b6cf62d8833e2",
    ),
    "functions_committer": (
        "88545f2ef35a8ec91a3e91e882b777a461c7c07d4c91d5fce624cb6d48f59e75",
        "d610b640ed02349848abe4709548f5c90cb9fb9a5f952b0fd7fd105c4c560320",
    ),
}
_SELECTION_PATH = "utils/stacking/run_selection.py"
_SELECTION_IMPORT = (
    "d71e5662dc32e47146c1676eca8e1589c8d69467a7da2cd48fd94dc0f306a55d",
    "5e032b1f1761dc77231443424f86ee8e5a3e5db148c73b93724a536cc38a0fdd",
)
_STACKING_WORKER = "stacking.py"
_STACKING_ASSEMBLY = (
    "9d3cbd9a56781802e5fad1a65d6a5a611e1e0eda417444905ee79a7277fc9913",
    "4815ffa4cb8cae8a52f83cfc78177b6c77a53e9d1ce271026068913ab1508046",
)
_STACKING_PATH = "utils/stacking/cli_config.py"
_STACKING_TRANSFER = (
    "e79bbd402b35a0058e8c51b364ba87da557df63f5f5862f60ef5aa35fb1889e5",
    "eb97f91b9f8a8ff3e257264b9dbd64cba605c4ea31d8df7ad79acb5268f89008",
)


class Review(NamedTuple):
    """Associate one pinned source with consuming commands and any incomplete review."""

    entries: tuple[str, ...]
    pending: str
    browser: str = ""
    module: str = ""


class Exclusion(NamedTuple):
    """Report the exact non-command bytes and their reason separately from verified commands."""

    path: str
    digest: str
    reason: str


# Independent of the registry. Review the complete script and its consumers
# before approving new bytes. Never derive approvals from a checkout at runtime.
_BROWSER = {
    "website/public/copy.js": "2cd0aa024409b20a8e86277610dc2c17b15b791a6e3670722bcbe8c1d6a67ece",
    "website/public/motion.js": "ea0621d91cd88341bb5e2c28deff40632478f54de4ed2a77e52c3eef29a87d21",
}


# Independently reviewed support modules, browser code and test fixtures.
# Only these exact bytes qualify. Keep standalone DOM scripts under the stricter filter below.
_MODULES = {
    "Scripts/parser_metadata.py": "ef69b1260ae5440d0ebee21e92f84a83412de95f94bef5f2d27b0cfd4b755ad1",
    "website/functions/api/star.js": "4cb190804acf1728f0c2f60eaba6b1b7028df64672cf36ed0f5073901fe25e3e",
    "website/star.test.js": "ed8924e7f3f42eefb0c3f35b14563d09b44da792d8922df37538f1f0dd83765f",
    "website/build.test.js": "0066e4779fe49dd6f671f6be4c5d5ccf24ab4c03474d39362197f248b82638fa",
    "website/page.js": "c86f9bf6fdc0f9fbdd100ac1897d0ac7c8de35be515740c3dba1ec207e1ed24f",
    "website/public/navigation.js": "89a514b194ee30db1b45d66c8d65affb88c1f88628ddc953c19029cadbeb487e",
    "website/public/trace.js": "9e78fb604f293df00ad95a66c4cb09f0f9e96e25a3c9f119820f18172fb391c0",
}


def _browser(path: str, source: bytes, reason: str) -> Exclusion:
    """Require independent byte approval and reject command or dynamic bindings.

    Limit approvals to standalone DOM scripts without module loading,
    computed property access or escapes. The conservative syntax filter
    supplements the exact allowlist. It cannot certify arbitrary JavaScript.
    """
    digest = sha256(source).hexdigest()
    unsafe = (
        b"argv",
        b"process",
        b"import",
        b"require",
        b"export",
        b"eval",
        b"Function",
        b"globalThis",
        b"Deno",
        b"Bun",
        b"#!",
        b"[",
        b"\\",
    )
    if _BROWSER.get(path) != digest or b"document." not in source or any(token in source for token in unsafe):
        raise ValueError(f"unapproved browser exclusion {path}")
    return Exclusion(path, digest, reason)


class Verified(NamedTuple):
    """Bind an independently verified entry to all its consuming source paths."""

    coverage: Coverage
    paths: frozenset[str]
    complete: bool = True


class Rollout(NamedTuple):
    """Keep verified per-entry counts separate from unknown repository-wide totals."""

    entries: tuple[Coverage, ...]
    pending: tuple[str, ...]
    problems: tuple[str, ...]
    excluded: tuple[Exclusion, ...] = ()

    def require_valid(self, *, final: bool) -> None:
        """Block drift immediately and unresolved totals at final integration."""
        if self.problems:
            raise ValueError("\n".join(self.problems))
        if final and (self.pending or not self.entries):
            raise ValueError("unknown argument denominator")


def _unique(items: list[tuple[str, object]]) -> dict[str, object]:
    """Reject ambiguous source records before decoding review decisions."""
    if len(items) != len(dict(items)):
        raise ValueError("duplicate review field")
    return dict(items)


def _reviews(files: Mapping[str, bytes]) -> dict[str, Review]:
    """Read source-bound decisions, rejecting stale bytes and unsupported records."""
    if REGISTRY not in files:
        return {}
    tree = ast.parse(files[REGISTRY])
    if len(tree.body) != 2 or not ast.get_docstring(tree):
        raise ValueError("invalid registry module")
    record = tree.body[1]
    if not isinstance(record, ast.Assign) or [ast.unparse(t) for t in record.targets] != ["REVIEWS"]:
        raise ValueError("invalid registry assignment")
    rows = json.loads(ast.literal_eval(record.value), object_pairs_hook=_unique)
    if not isinstance(rows, list):
        raise ValueError("invalid review list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) not in (
            {"path", "sha256", "entries", "pending"},
            {"path", "sha256", "browser"},
            {"path", "sha256", "module"},
        ):
            raise ValueError("invalid review fields")
        path = row["path"]
        if not isinstance(path, str) or path not in files or path in result:
            raise ValueError("unknown or duplicate reviewed source")
        if sha256(files[path]).hexdigest() != row["sha256"]:
            raise ValueError(f"stale source review {path}")
        if "browser" in row or "module" in row:
            kind = "browser" if "browser" in row else "module"
            reason = row[kind]
            if not isinstance(reason, str) or not reason.strip() or not reason.isprintable():
                raise ValueError(f"invalid {kind} reason {path}")
            if kind == "browser":
                result[path] = Review((), "", browser=reason.strip())
            else:
                result[path] = Review((), "", module=reason.strip())
            continue
        entries, pending = row["entries"], row["pending"]
        if (
            not isinstance(entries, list)
            or any(not isinstance(name, str) or not name.strip() for name in entries)
            or len(entries) != len(set(entries))
            or not isinstance(pending, str)
            or not (entries or pending.strip())
        ):
            raise ValueError(f"invalid source decision {path}")
        if path in (_STACKING_PATH, _STACKING_WORKER, _SELECTION_PATH) and pending != pending.strip():
            raise ValueError("padded Stacking review")
        result[path] = Review(tuple(entries), pending.strip())
    return result


def _sites(files: Mapping[str, bytes]) -> set[str]:
    """Include every supported shell and JavaScript source, regardless of argv spelling."""
    python = {path: data for path, data in files.items() if path.endswith(".py")}
    manual = {path for path in files if path.endswith((".sh", ".ps1", ".js", ".mjs", ".cjs"))}
    return manual | {site.path for site in discover(python)}


def _descriptor_help_change(path: str, before: bytes, after: bytes, entries: tuple[str, ...]) -> bool:
    """Verify the isolated supervisor renderer migration while other launchers remain pending.

    Bind the original supervisor and the replacement function independently
    of the registry. Require identical bytes for every other function and
    the exact removal of the old renderer's unused syntax-tree import.
    The caller still requires complete command evidence and blocks final
    coverage until all supervisor consumers have been reviewed.
    """
    if path != "utils/oom_supervisor.py" or entries != ("python dataset_descriptor.py",):
        return False
    if sha256(before).hexdigest() != "fa1bdd463ed0732f0646a01549d9738b7daae69ff32172ff05bcdd2a579f99a2":
        return False
    start = before.index(b"def _print_descriptor_help(")
    end = before.index(b"def maybe_supervise(", start)
    prefix = before[:start].replace(b"import ast\n", b"", 1)
    suffix = before[end:]
    if not after.startswith(prefix) or not after.endswith(suffix):
        return False
    renderer = after[len(prefix) : -len(suffix)]
    return sha256(renderer).hexdigest() == "8638b02e24ef33aebef5ce340538a61cc05ad366d1fb8afbc30b57e67ee6f81d"


def _stacking_pipeline(tree: ast.Module) -> ast.FunctionDef | None:
    """Remove only the unique pipeline registration docstring from a disposable syntax tree."""
    name = "register_pipeline_options"
    matches = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
    if len(matches) != 1 or not ast.get_docstring(matches[0]):
        return None
    matches[0].body.pop(0)
    return matches[0]


def _stacking_transfer(before: bytes, after: bytes) -> bool:
    """Prove the pinned cache helper extraction without executing the supplied modules.

    The original registration body must reappear in full when each helper
    is inlined once with its original positional bindings. Only the four
    registration docstrings may differ. The hash pair also binds comments,
    helper placement and the reviewed local scope of the maintenance group.
    """
    if (sha256(before).hexdigest(), sha256(after).hexdigest()) != _STACKING_TRANSFER:
        return False
    original, candidate = ast.parse(before), ast.parse(after)
    validators = ("parser", "validate_cached_rerun_count", "validate_max_cached_experiments")
    signatures = {
        "_register_cache_recovery": ("parser",),
        "_register_cache_maintenance": ("parser",),
        "_register_cache_counts": validators,
    }
    helpers: dict[str, ast.FunctionDef] = {}
    for node in candidate.body:
        if isinstance(node, ast.FunctionDef) and node.name in signatures:
            args = node.args
            if (
                node.name in helpers
                or node.decorator_list
                or node.returns
                or bool(getattr(node, "type_params", ()))
                or not ast.get_docstring(node)
                or args.defaults
                or args.posonlyargs
                or args.kwonlyargs
                or args.vararg
                or args.kwarg
                or any(arg.annotation for arg in args.args)
                or tuple(arg.arg for arg in args.args) != signatures[node.name]
            ):
                return False
            helpers[node.name] = node
    if helpers.keys() != signatures.keys():
        return False
    candidate.body = [stmt for stmt in candidate.body if stmt not in helpers.values()]
    pipeline = _stacking_pipeline(candidate)
    if pipeline is None or _stacking_pipeline(original) is None:
        return False
    expanded: list[ast.stmt] = []
    for stmt in pipeline.body:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
            call = stmt.value
            if isinstance(call.func, ast.Name) and call.func.id in signatures:
                key = call.func.id
                forwarded = tuple(arg.id if isinstance(arg, ast.Name) else None for arg in call.args)
                if key not in helpers or call.keywords or forwarded != signatures[key]:
                    return False
                expanded.extend(helpers.pop(key).body[1:])
                continue
        expanded.append(stmt)
    pipeline.body = expanded
    return not helpers and ast.dump(original) == ast.dump(candidate)


def _stacking_assembly(before: bytes, after: bytes) -> bool:
    """Recognize only the reviewed parser extraction pending standalone delivery in #641.

    Bind both complete files. Compare the 53 original declaration lines
    byte for byte after removing one level of indentation. Preserve all bytes
    outside the reviewed wrapper, including launch and cross-option checks.
    """
    if (sha256(before).hexdigest(), sha256(after).hexdigest()) != _STACKING_ASSEMBLY:
        return False
    original, candidate = before.splitlines(keepends=True), after.splitlines(keepends=True)
    return (
        len(original) == len(candidate) == 12022
        and original[:1396] == candidate[:1396]
        and original[1458:] == candidate[1458:]
        and original[1404:1457] == [b"    " + line for line in candidate[1398:1451]]
        and candidate[1451] == b"    return parser\n"
        and candidate[1457] == b"        parser = _build_cli_parser()\n"
    )


def _selection_import(before: bytes, after: bytes) -> bool:
    """Verify the exact PyYAML import relocation pending delivery in #641, without running either source."""
    if (sha256(before).hexdigest(), sha256(after).hexdigest()) != _SELECTION_IMPORT:
        return False
    original, candidate = before.splitlines(keepends=True), after.splitlines(keepends=True)
    return (
        original[:10] == candidate[:10]
        and original[10:12] == [b"import yaml\n", b"\n"]
        and original[12:80] == candidate[10:78]
        and candidate[83:85] == [b"    import yaml\n", b"\n"]
        and original[81:] == candidate[85:]
    )


def compare_sources(
    base: Mapping[str, bytes], current: Mapping[str, bytes], verified: Mapping[str, Verified]
) -> Rollout:
    """Compare independent snapshots with fresh, individually verified command results.

    Include non-test Python, shell and JavaScript sources and the review
    registry in both mappings. Require explicit source review even when
    a changed helper leaves registration text untouched. Pending-only
    decisions cannot authorize new sites. Never infer completeness from
    equal counts or automatically renew a pin.
    """
    old, new = _sites(base), _sites(current)
    prior, reviews = _reviews(base), _reviews(current)
    problems = []
    pending = []
    excluded = []
    for path in sorted(old | new | prior.keys() | reviews.keys()):
        previous = prior.get(path, Review((), ""))
        review = reviews.get(path)
        if path in old and path not in new:
            problems.append(f"removed CLI source {path}")
        if path in prior and (not review or not set(previous.entries) <= set(review.entries)):
            problems.append(f"lost review {path}")
        if review and review.module:
            digest = sha256(current[path]).hexdigest()
            if _MODULES.get(path) != digest:
                raise ValueError(f"unapproved module exclusion {path}")
            excluded.append(Exclusion(path, digest, review.module))
            continue
        if review and review.browser:
            excluded.append(_browser(path, current[path], review.browser))
            continue
        if not review:
            pending.append(f"{path} unclassified")
            if base.get(path) != current.get(path):
                problems.append(f"unreviewed change {path}")
        else:
            if review.pending:
                pending.append(f"{path} {review.pending}")
            partial = any(name in verified and not verified[name].complete for name in review.entries)
            if partial and not review.pending:
                problems.append(f"unresolved ownership {path}")
            changed = base.get(path) != current.get(path)
            if changed and (
                partial
                or (
                    review.pending
                    and not _descriptor_help_change(path, base.get(path, b""), current[path], review.entries)
                    and not (
                        path in old
                        and path in new
                        and path not in prior
                        and review == Review((), "Stacking help pending in #641")
                        and (
                            (path == _STACKING_PATH and _stacking_transfer(base[path], current[path]))
                            or (path == _SELECTION_PATH and _selection_import(base[path], current[path]))
                            or (path == _STACKING_WORKER and _stacking_assembly(base[path], current[path]))
                        )
                    )
                )
            ):
                problems.append(f"changed CLI source needs complete evidence {path}")
    expected = {name for review in reviews.values() for name in review.entries}
    for name in sorted(expected | verified.keys()):
        result = verified.get(name)
        paths = {path for path, review in reviews.items() if name in review.entries}
        if not paths or not result or result.paths != paths or result.coverage.entry != name or result.coverage.problem:
            problems.append(f"unverified command {name}")
    return Rollout(
        tuple(verified[name].coverage for name in sorted(verified)), tuple(pending), tuple(problems), tuple(excluded)
    )


def _tracked(path: str) -> bool:
    """Retain command candidates and review data independently of parser ownership."""
    return not path.startswith("tests/") and (
        path == REGISTRY or path.endswith((".py", ".sh", ".ps1", ".js", ".mjs", ".cjs"))
    )


def _download(makefile: str, files: Mapping[str, bytes]) -> Verified:
    """Credit zero actions only for the reviewed script and explicit public statement."""
    target = "download_datasets"
    path = "download_datasets.sh"
    published, digest = reviewed_section(makefile, target)
    if published != NoArguments.VERIFIED.value or sha256(files.get(path, b"")).hexdigest() != digest:
        raise ValueError("review downloader arguments")
    return Verified(Coverage(target, 0, 0), frozenset({path}))


def check_checkout(root: Path, base: str) -> Rollout:
    """Compare tracked edits with the verified merge base and exercise the real pilot.

    Run from the same development checkout as the imported factories.
    Check the dynamic publication action group against the offline parser.
    Supply additional verified families here as they acquire independent
    ownership and content pins.
    """
    common = merge_base(root, base)
    _, blobs = revision_sources(root, common, all_files=True)
    previous = {path: data for path, data in blobs.items() if _tracked(path)}
    current = {path: (root / path).read_bytes() for path in tracked_paths(root) if _tracked(path)}
    publisher = help_publication.options()
    registration_groups(publisher.parser, "Scripts/zenodo_publish.py", (), current)
    arguments = documentation_check().arguments
    if not isinstance(arguments, Arguments):
        raise ValueError("missing documentation parser")
    makefile = (root / "Makefile").read_text(encoding="utf-8")
    section, approved = reviewed_section(makefile)
    check = "check-docstrings"
    verified = Verified(
        verify_actions(check, arguments, section, approved),
        frozenset({"Scripts/check_docstrings.py", "Scripts/documentation_report.py"}),
    )
    report = report_arguments()
    report_entry = report.parser.prog
    snapshot_report = Verified(
        verify_actions(
            report_entry,
            report,
            render_arguments(report.parser, report.snapshot, report.notes),
            "969895a89fc9b1ed9743a63b66f8fd1c09955c6f3fd6c8a5d4a35a1ccfce8c97",
        ),
        frozenset({"Scripts/documentation_report.py"}),
    )
    standalone = help_options.options()
    entry = help_options.ENTRY
    development = Verified(
        verify_actions(
            entry,
            standalone,
            help_options.section(standalone),
            "747ca810752807af9540c24e9a38ac247d0e3bbf93d10ce44657f748045efe8c",
        ),
        frozenset({"Scripts/check_help.py", "Scripts/help_options.py", "Scripts/help_verification.py"}),
    )
    target = "check-help"
    published, pin = reviewed_section(makefile, target)
    wrapper = Verified(
        verify_actions(target, standalone, published, pin),
        development.paths | {"Scripts/make_check_help.py"},
    )
    baseline = help_main.options()
    evaluation = Verified(
        verify_actions(
            help_main.ENTRY,
            baseline,
            help_main.section(baseline),
            "8cf88c9d054da5fc97f65bb0a6dd6b01be55d990f2b2dd294599b387ad2ceee7",
        ),
        frozenset(
            {
                "main.py",
                "utils/baseline_cli.py",
                "Scripts/help_main.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    entries = {
        check: verified,
        report_entry: snapshot_report,
        entry: development,
        target: wrapper,
        help_main.ENTRY: evaluation,
    }
    for name, (script_pin, module_pin) in _MAINTENANCE.items():
        arguments = help_maintenance.options(name)
        rendered = render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
        path = f"Scripts/{name}.py"
        for label, approved in (
            (f"python -B {path}", script_pin),
            (f"python -B -m Scripts.{name}", module_pin),
        ):
            entries[label] = Verified(
                verify_actions(label, arguments, rendered, approved),
                frozenset({path, "Scripts/maintenance_help.py", "Scripts/help_maintenance.py"}),
            )
        if goal := _MAINTENANCE_TARGETS.get(name):
            published, pin = reviewed_section(makefile, goal)
            entries[goal] = Verified(
                verify_actions(goal, arguments, published, pin), entries[f"python -B {path}"].paths
            )
    for name, arguments, script_pin, module_pin in (
        (
            "demo",
            help_demo.options(),
            "90e39de5b42a12fd8409011648083bda0665e5c392482cd0ef8935dc9778e272",
            "89bb976748c2ff3617b1303290a4201067253059f8b60bb1f002c17780f9b06f",
        ),
        (
            "demo_recovery",
            help_demo_recovery.options(),
            "03fe317fe3efe2dc4960fe5d0332f077da0fc1768f7ddf3f94284b5663776c7e",
            "9f03ba29bc03cd5d5576aa2c75472d4d43b5111844372b3586ee01a78d57fc7c",
        ),
    ):
        rendered = render_arguments(arguments.parser, arguments.snapshot, arguments.notes)
        demo_paths = frozenset({f"{name}.py", f"Scripts/help_{name}.py", "utils/provenance_options.py"})
        for label, approved in ((f"python -B {name}.py", script_pin), (f"python -B -m {name}", module_pin)):
            entries[label] = Verified(verify_actions(label, arguments, rendered, approved), demo_paths)
    dashboard = help_dashboard_demo.options()
    rendered = render_arguments(dashboard.parser, dashboard.snapshot, dashboard.notes)
    for label, approved in (
        (
            "python -B Scripts/demo_dashboard_check.py",
            "d6736f736635606d4f7ae813cb148a1b7bf27ee38db751c498cace0b4e95198d",
        ),
        (
            "python -B -m Scripts.demo_dashboard_check",
            "c193b086b3012a4dd934dc4ce94761bb8f780d61f5871482adf02cd11453bd3b",
        ),
    ):
        entries[label] = Verified(
            verify_actions(label, dashboard, rendered, approved),
            frozenset(
                {"Scripts/demo_dashboard_check.py", "Scripts/demo_dashboard_help.py", "Scripts/help_dashboard_demo.py"}
            ),
        )
    bot = help_bot.options()
    command = "python telegram_bot.py"
    entries[command] = Verified(
        verify_actions(
            command,
            bot,
            help_bot.section(bot),
            "8a0ef7dca9ad984d40460ae75dbbb79021dd2aaa74f80dff9c2e0052a1992490",
        ),
        frozenset({"telegram_bot.py", "utils/telegram_bot_cli.py", "Scripts/help_bot.py"}),
    )
    goal = "telegram_bot"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, bot, published, pin), entries[command].paths)
    memory = help_memory.options()
    entries[help_memory.ENTRY] = Verified(
        verify_actions(
            help_memory.ENTRY,
            memory,
            help_memory.section(memory),
            "c9ded9b78e53bf3eac1bd668d9821212c10960cf41ac899028b3b178ce8090c6",
        ),
        frozenset({"utils/stacking/memory_cli.py", "utils/stacking/memory_telemetry.py", "Scripts/help_memory.py"}),
    )
    for entry, digest in (
        (help_table_images.MODULE, "433b5a3796d5ceaa5d8b7839f4d5726876bc1dbde8c63fd2014ca868d340a6bb"),
        (help_table_images.SCRIPT, "99fcb1ee7f8886fe0b86f24003d529007b86d81abe923d48c170edb5df49b726"),
    ):
        renderer = help_table_images.options(entry)
        details = render_arguments(renderer.parser, renderer.snapshot, renderer.notes)
        entries[entry] = Verified(
            verify_actions(entry, renderer, details, digest),
            frozenset({"utils/table_images.py", "Scripts/help_table_images.py"}),
        )
    for entry, digest in (
        (help_service.MODULE, "4cd0d058a2c06962ac3d233b0bf26ecc0c24bd0e0ce021408fea942748d91c55"),
        (help_service.SCRIPT, "2a017143eb79c01ef54c7d65deb794715c3b73ece77537f136c8e192e753e978"),
    ):
        service = help_service.options(entry)
        details = render_arguments(service.parser, service.snapshot, service.notes)
        entries[entry] = Verified(
            verify_actions(entry, service, details, digest),
            frozenset({"utils/service_setup.py", "utils/service_cli.py", "Scripts/help_service.py"}),
        )
    converter = help_converter.options()
    command = "python dataset_converter.py"
    entries[command] = Verified(
        verify_actions(
            command,
            converter,
            help_converter.section(converter),
            "371492d36b2fa27bdfc078be290e4431119b5da2324775ac090fec04bd4c5b72",
        ),
        frozenset(
            {
                "dataset_converter.py",
                "utils/converter_cli.py",
                "Scripts/help_converter.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "dataset_converter"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, converter, published, pin), entries[command].paths)
    selector = help_extratrees.options()
    command = "python extratrees.py"
    entries[command] = Verified(
        verify_actions(
            command,
            selector,
            help_extratrees.section(selector),
            "bf57f63986446a1c13d4b0471b8b94eb30bf15a64ba98adeadb180fbb9df815a",
        ),
        frozenset(
            {
                "extratrees.py",
                "utils/extratrees_cli.py",
                "Scripts/help_extratrees.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "extratrees"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, selector, published, pin), entries[command].paths)
    stacking = help_stacking.display_options()
    command = "python stacking.py"
    entries[command] = Verified(
        verify_actions(
            command,
            stacking,
            help_stacking.section(stacking),
            "5b7957794c87f22ddd545fde4f9cc75e5ff3f27ebb0c127fcf5a214cd3d3f377",
        ),
        frozenset(
            {
                "stacking.py",
                "Scripts/help_stacking.py",
                "utils/stacking/cli_config.py",
                "utils/stacking/run_selection.py",
                "utils/stacking/target_resolution.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    for goal in ("stacking", "stacking-full"):
        published, pin = reviewed_section(makefile, goal)
        entries[goal] = Verified(verify_actions(goal, stacking, published, pin), entries[command].paths)
    generator = help_wgangp.options()
    command = "python wgangp.py"
    entries[command] = Verified(
        verify_actions(
            command,
            generator,
            help_wgangp.section(generator),
            "5cc2635aad25ab1b20f29521653e2af8db43afbb55fbc353d2cf49e28e630dc4",
        ),
        frozenset(
            {
                "wgangp.py",
                "utils/wgangp_cli.py",
                "Scripts/help_wgangp.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "wgangp"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, generator, published, pin), entries[command].paths)
    projection = help_pca.options()
    command = "python pca.py"
    entries[command] = Verified(
        verify_actions(
            command,
            projection,
            help_pca.section(projection),
            "5a24fb256d56fd8bf73c38ae18bb04a36f37bbb47f3e59fdceb9e0600c27b790",
        ),
        frozenset(
            {
                "pca.py",
                "utils/pca_cli.py",
                "Scripts/help_pca.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "pca"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, projection, published, pin), entries[command].paths)
    elimination = help_rfe.options()
    command = "python rfe.py"
    entries[command] = Verified(
        verify_actions(
            command,
            elimination,
            help_rfe.section(elimination),
            "7ec45ffb50eafabd83a18c4bf03ad8e563c8c61a4913940c8917de9fb8bfc0aa",
        ),
        frozenset(
            {
                "rfe.py",
                "utils/rfe_cli.py",
                "Scripts/help_rfe.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "rfe"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, elimination, published, pin), entries[command].paths)
    feature = help_ga.options()
    command = "python genetic_algorithm.py"
    entries[command] = Verified(
        verify_actions(
            command,
            feature,
            help_ga.section(feature),
            "778ba0b17354db1700b018a2900eadeab67d9ad45fc5aba69e38b3fd294029b2",
        ),
        frozenset(
            {
                "genetic_algorithm.py",
                "utils/ga_cli.py",
                "Scripts/help_ga.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "genetic_algorithm"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, feature, published, pin), entries[command].paths)
    search = help_search.options()
    command = "python hyperparameters_optimization.py"
    entries[command] = Verified(
        verify_actions(
            command,
            search,
            help_search.section(search),
            "ef92938ce70dfd41d09cf1bd5098649a5e53e2bd7f7a728f2b357db786359809",
        ),
        frozenset(
            {
                "hyperparameters_optimization.py",
                "utils/hpo_cli.py",
                "utils/hpo_controls.py",
                "Scripts/help_search.py",
                "Scripts/help_scheduling.py",
                "utils/stacking/target_resolution.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    goal = "hyperparameters_optimization"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, search, published, pin), entries[command].paths)
    descriptor = help_descriptor.options()
    command = "python dataset_descriptor.py"
    entries[command] = Verified(
        verify_actions(
            command,
            descriptor,
            help_descriptor.section(descriptor),
            "f6009c3454f3bbe20471b01542ea48ce9316ca49467b1f23bd25c4588476aac1",
        ),
        frozenset(
            {
                "dataset_descriptor.py",
                "utils/descriptor_cli.py",
                "Scripts/help_descriptor.py",
                "utils/oom_supervisor.py",
                "utils/boot_policy.py",
                "utils/oom_policy.py",
                "utils/provenance_options.py",
            }
        ),
    )
    for goal in ("dataset-descriptor", "dataset_descriptor"):
        published, pin = reviewed_section(makefile, goal)
        entries[goal] = Verified(verify_actions(goal, descriptor, published, pin), entries[command].paths)
    for goal in ("all", "main"):
        published, pin = reviewed_section(makefile, goal)
        entries[goal] = Verified(verify_actions(goal, baseline, published, pin), evaluation.paths)
    bundle = help_bundle.options()
    command = help_bundle.ENTRY
    entries[command] = Verified(
        verify_actions(
            command,
            bundle,
            help_bundle.section(bundle),
            "a755e7f7b89eaa54d46e8e3a76396ed4da27e6014b341b1c0e93a60656a0331f",
        ),
        frozenset({"Scripts/zenodo_bundle.py", "Scripts/help_bundle.py", "Scripts/zenodo_roots.py"}),
    )
    for goal in ("zenodo-bundle-all", "zenodo-bundle-dataset"):
        published, pin = reviewed_section(makefile, goal)
        entries[goal] = Verified(verify_actions(goal, bundle, published, pin), entries[command].paths)
    command = help_publication.ENTRY
    entries[command] = Verified(
        verify_actions(
            command,
            publisher,
            help_publication.section(publisher),
            "54ea1d799824b4f8498e36743a998209b288d32736ad44f8b69a8b7807a66658",
        ),
        frozenset({"Scripts/zenodo_publish.py", "Scripts/help_publication.py", "Scripts/cli_publication_flags.py"}),
    )
    goal = "zenodo-publish"
    published, pin = reviewed_section(makefile, goal)
    entries[goal] = Verified(verify_actions(goal, publisher, published, pin), entries[command].paths)
    entries["download_datasets"] = _download(makefile, current)
    for command, arguments, approved, paths, targets in (
        (
            help_reproduction.ENTRY,
            help_reproduction.options(reproduction.build_parser(help_reproduction.ENTRY)),
            "fc080c9e78eb788cc944f4e7ebfc193d5794c5f2dfdf7ef96d5d6f6c4072be1d",
            {"Scripts/reproduction.py", "Scripts/help_reproduction.py"},
            (reproduction.CREATE, reproduction.VERIFY),
        ),
        (
            help_benchmark.ENTRY,
            help_benchmark.options(benchmark_options.build_parser(help_benchmark.ENTRY)),
            "36c7de23fa8db7d4a0d6ef4154be64416121aef139ddf75ce5ec1fc9aef71573",
            {"Scripts/benchmark_pipeline.py", "utils/benchmark_options.py", "Scripts/help_benchmark.py"},
            ("benchmark-pipeline",),
        ),
    ):
        section = arguments.parser.format_help().rstrip("\n").partition("\nArgument details\n")[2]
        entries[command] = Verified(
            verify_actions(command, arguments, section, approved),
            frozenset(paths | {"utils/provenance_options.py"}),
        )
        for goal in targets:
            published, pin = reviewed_section(makefile, goal)
            entries[goal] = Verified(verify_actions(goal, arguments, published, pin), entries[command].paths)
    return compare_sources(previous, current, entries)
