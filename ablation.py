"""Standalone results-only ablation analysis. No experimental runtime is initialized."""

import json
import os
import shlex
import sys
from argparse import Namespace
from zipfile import BadZipFile

import yaml


def execute(options: Namespace) -> int:
    """Run selected studies or inspect available datasets and measured dimensions."""
    from utils.ablation.observations import SCORES
    from utils.ablation.runner import process, sources
    from utils.ablation.studies import STUDIES

    from utils.ablation.snapshots.retention import ACTIONS

    if options.mode in ("resources", "resource-history"):
        from utils.ablation.resources.history import inspect as inspect_resources

        return inspect_resources(options)
    if options.mode in (*ACTIONS, "snapshots", "storage", "verify"):
        from utils.ablation.snapshots.commands import inspect

        return inspect(options)
    if not options.enabled or (options.after_workflow and not options.config["after_workflow"]):
        return 0
    if options.mode == "list-studies":
        print(*STUDIES, sep="\n")
        return 0
    if options.mode == "analyze":
        from utils.ablation.incremental import refresh

        summaries = refresh(options)
        for summary in summaries:
            availability = summary.pop("availability")
            if not options.quiet:
                print(json.dumps(summary))
            if options.verbose:
                print(json.dumps(availability), file=sys.stderr)
        if not summaries and not options.quiet:
            print("No result artifacts found.")
        return 0
    reports = []
    found = False
    for dataset, artifacts in sources(options):
        found = True
        if options.mode in {"dry-run", "list-datasets"}:
            print(dataset, len(artifacts), "candidate files")
            continue
        reports.append(process(dataset, artifacts, options))
    for report in reports:
        dataset = report.dataset
        if options.mode == "list-metrics":
            print(dataset, sorted(k for k in SCORES if any(r.row[k] is not None for r in report.results)))
        elif options.mode == "list-classifiers":
            print(dataset, sorted({r.row["model_name"] for r in report.results}))
        elif options.mode == "coverage-only":
            print(json.dumps(report.coverage["Run_Coverage"]))
        elif options.mode == "missing-only":
            print(json.dumps(report.coverage["Missing_Experiments"]))
        if options.verbose:
            print(json.dumps(report.analysis.availability), file=sys.stderr)
    if not found and not options.quiet:
        print("No result artifacts found.")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Return a diagnostic exit code for invalid inputs and unsafe archives."""
    from utils.ablation.configuration import resolve

    try:
        return execute(resolve(argv))
    except (ValueError, OSError, BadZipFile, yaml.YAMLError) as error:
        print(f"ablation: {error}", file=sys.stderr)
        return 2


def make_main() -> int:
    """Parse quoted Make arguments as data, preserving spaces and literal metacharacters."""
    try:
        args = shlex.split(os.environ.get("ARGS", ""))
    except ValueError as error:
        print(f"ablation: {error}", file=sys.stderr)
        return 2
    return main([*sys.argv[1:], *args])


if __name__ == "__main__":
    raise SystemExit(main())
