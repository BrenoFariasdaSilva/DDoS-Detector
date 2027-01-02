"""Build the generated portion of the isolated Make help dispatcher."""

from collections.abc import Callable, Iterable
from functools import partial

from Scripts import help_maintenance_pages, help_quality
from Scripts.help_bot_page import bot
from Scripts.help_bundle import combined, individual
from Scripts.help_conversion import conversion
from Scripts.help_coverage import coverage_check
from Scripts.help_description import description, description_alias
from Scripts.help_documentation import documentation_check
from Scripts.help_download import dataset_download
from Scripts.help_evaluation import default_evaluation, evaluation
from Scripts.help_feature_search import feature_search
from Scripts.help_literals import encode_pages, page_reference
from Scripts.help_optimization import optimization
from Scripts.help_pages import Operation, render_page
from Scripts.help_publication import publication
from Scripts.help_reproduction_pages import benchmark, reviewer
from Scripts.help_selection import elimination, projection, selection
from Scripts.help_setup import clean, dependencies, dev_dependencies, experiment_dependencies, services_setup
from Scripts.help_stacking_pages import stacking, stacking_full
from Scripts.help_wgangp_page import wgangp

# Admit a factory only after reviewing the public text and argument evidence.
OPERATIONS: dict[str, Callable[[], Operation]] = {
    "comments_standardizer": partial(help_maintenance_pages.operation, "comments_standardizer"),
    "configuration_sections_standardizer": partial(
        help_maintenance_pages.operation, "configuration_sections_standardizer"
    ),
    "function_order_validator": partial(help_maintenance_pages.operation, "function_order_validator"),
    "function_size_reporter": partial(help_maintenance_pages.operation, "function_size_reporter"),
    "functions_committer": partial(help_maintenance_pages.operation, "functions_committer"),
    "imports_placement": partial(help_maintenance_pages.operation, "imports_placement"),
    "imports_scanner": partial(help_maintenance_pages.operation, "imports_scanner"),
    "readme_committer": partial(help_maintenance_pages.operation, "readme_committer"),
    "standalone_comments_cleaner": partial(help_maintenance_pages.operation, "standalone_comments_cleaner"),
    "unused_functions_finder": partial(help_maintenance_pages.operation, "unused_functions_finder"),
    "all": default_evaluation,
    "benchmark-pipeline": benchmark,
    "reproduction-package": partial(reviewer, "reproduction-package"),
    "reproduction-verify": partial(reviewer, "reproduction-verify"),
    "clean": clean,
    "check-docstrings": documentation_check,
    "check-build": help_quality.check_build,
    "check-dependencies": help_quality.check_dependencies,
    "check-format": help_quality.check_format,
    "check-lint": help_quality.check_lint,
    "check-syntax": help_quality.check_syntax,
    "check-types": help_quality.check_types,
    "fix-style": help_quality.fix_style,
    "generate_requirements": help_quality.generate_requirements,
    "check-help": coverage_check,
    "dataset-descriptor": description_alias,
    "dataset_converter": conversion,
    "dataset_descriptor": description,
    "dependencies": dependencies,
    "dev-dependencies": dev_dependencies,
    "download_datasets": dataset_download,
    "experiment-dependencies": experiment_dependencies,
    "extratrees": selection,
    "genetic_algorithm": feature_search,
    "hyperparameters_optimization": optimization,
    "main": evaluation,
    "pca": projection,
    "rfe": elimination,
    "services-setup": services_setup,
    "stacking": stacking,
    "stacking-full": stacking_full,
    "telegram_bot": bot,
    "wgangp": wgangp,
    "zenodo-bundle-all": combined,
    "zenodo-bundle-dataset": individual,
    "zenodo-publish": publication,
}

_BEGIN = b"# Begin generated operation help\n"
_END = b"# End generated operation help\n"


def dispatch(records: Iterable[tuple[str, Operation]]) -> bytes:
    """Build literal pages and static selectors, rejecting duplicate or stale records."""
    pages = [(target, render_page(target, operation)) for target, operation in records]
    definitions = encode_pages(pages)
    if _BEGIN in definitions or _END in definitions:
        raise ValueError("reserved help marker")
    selectors = "".join(f"ifeq ($(HELP_PAGE),{name})\n{page_reference(name)}\nendif\n" for name, _ in sorted(pages))
    return _BEGIN + definitions + selectors.encode() + _END


def generated_region() -> bytes:
    """Render the reviewed registry for insertion into the Makefile.

    To regenerate, write these bytes to a temporary file with Python 3.12
    and replace only the region including both markers. Inspect the diff
    and run the dispatcher and Make help tests before committing.
    """
    return dispatch((target, factory()) for target, factory in OPERATIONS.items())


def verify_dispatch(source: bytes) -> None:
    """Require exactly one matching generated region including its selectors."""
    if source.count(_BEGIN) != 1 or source.count(_END) != 1 or b"\n" + generated_region() not in source:
        raise ValueError("stale Make help dispatcher")
