"""Inspect a real results archive without extracting dataset samples."""

import argparse
import collections
import csv
import json
import zipfile
from pathlib import Path

from Dashboards.catalog import classify
from Dashboards.readers import MAX_BYTES, parse_artifact_table


def audit_archive(path: Path) -> dict:
    """Classify archive members and parse bounded result CSV samples."""
    counts: collections.Counter[str] = collections.Counter()
    validated: collections.Counter[str] = collections.Counter()
    errors = []
    coverage: collections.Counter[str] = collections.Counter()
    remaining = 64 * 1024 * 1024

    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            if member.is_dir():
                continue

            classified = classify(member.filename)

            if classified is None:
                continue

            producer, _, kind = classified
            counts[producer] += 1

            if kind not in {"csv", "json"}:
                coverage[f"{producer}/{kind}/not-parsed"] += 1
                continue
            if member.file_size > MAX_BYTES:
                coverage[f"{producer}/{kind}/oversized"] += 1
                continue
            if member.file_size > remaining:
                coverage[f"{producer}/{kind}/budget-excluded"] += 1
                continue

            remaining -= member.file_size

            try:
                with archive.open(member) as stream:
                    content = stream.read(MAX_BYTES + 1)

                if len(content) > MAX_BYTES:
                    continue

                if kind == "csv":
                    table = parse_artifact_table(content, member.filename)
                    coverage[f"{producer}/{kind}/{'preview' if table.truncated else 'syntax-validated'}"] += 1
                    validated[producer] += 1
                else:
                    json.loads(content.decode("utf-8-sig"))
                    coverage[f"{producer}/{kind}/syntax-validated"] += 1

            except (OSError, ValueError, csv.Error) as error:
                coverage[f"{producer}/{kind}/invalid"] += 1
                errors.append((member.filename, str(error)))

    return {
        "recognized_artifacts": dict(counts),
        "validated_csv_samples": dict(validated),
        "coverage": dict(coverage),
        "errors": errors,
    }


def main() -> None:
    """Print explicit archive coverage and validation outcomes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    arguments = parser.parse_args()

    report = audit_archive(arguments.archive)

    for key, value in report.items():
        print(f"{key}: {value}")

    if not report["validated_csv_samples"]:
        raise SystemExit("No recognized result CSV could be validated.")

    if report["errors"]:
        raise SystemExit("Result archive validation reported invalid CSVs.")


if __name__ == "__main__":
    main()
