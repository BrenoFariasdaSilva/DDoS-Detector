"""Standalone results-only ablation analysis. No experimental runtime is initialized."""

import json
import sys
from argparse import Namespace
from pathlib import Path
from zipfile import BadZipFile

import yaml


def execute(options: Namespace) -> int:
    """Run selected studies or inspect available datasets and measured dimensions."""
    from utils.ablation.observations import SCORES
    from utils.ablation.runner import combine, process, sources
    from utils.ablation.studies import STUDIES

    if not options.enabled:
        return 0
    if options.mode == "list-studies":
        print(*STUDIES, sep="\n")
        return 0
    reports = []
    found = False
    for dataset, artifacts in sources(options):
        found = True
        if options.mode in {"dry-run", "list-datasets"}:
            print(dataset, len(artifacts), "candidate files")
            continue
        reports.append(process(dataset, artifacts, options))
    combine(reports)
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
        elif not options.quiet:
            print(
                json.dumps(
                    dict(
                        dataset=dataset,
                        observations=len(report.results),
                        studies={k: len(v) for k, v in report.analysis.tables.items()},
                    )
                )
            )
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


def postprocess(config: str | None) -> int:
    """Opt into the same standalone analysis after a successful workflow."""
    path = Path(config or "config.yaml")
    if not path.is_file():
        return 0
    shared = yaml.safe_load(path.read_text(encoding="utf-8"))
    if (
        isinstance(shared, dict)
        and isinstance(shared.get("ablation"), dict)
        and shared["ablation"].get("after_workflow") is True
    ):
        return main(["--config", str(path)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
