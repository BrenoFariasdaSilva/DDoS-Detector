"""Inspect a real results archive without extracting dataset samples."""

import argparse
import csv
import collections
import zipfile
from pathlib import Path

from results_dashboard.catalog import classify
from results_dashboard.readers import MAX_BYTES, parse_artifact_table


def audit_archive(path: Path) -> dict:
    """Classify archive members and parse bounded result CSV samples."""
    counts = collections.Counter()
    validated = collections.Counter()
    errors = []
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

            if (
                kind != "csv"
                or validated[producer] >= 3
                or member.file_size > MAX_BYTES
                or member.file_size > remaining
            ):
                continue

            remaining -= member.file_size

            try:
                with archive.open(member) as stream:
                    content = stream.read(MAX_BYTES + 1)

                if len(content) > MAX_BYTES:
                    continue

                parse_artifact_table(content, member.filename)
                validated[producer] += 1

            except (OSError, ValueError, csv.Error) as error:
                errors.append((member.filename, str(error)))

    return {
        "recognized_artifacts": dict(counts),
        "validated_csv_samples": dict(validated),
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
