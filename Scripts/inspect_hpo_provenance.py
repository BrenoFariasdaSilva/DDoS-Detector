#!/usr/bin/env python3
"""Read-only inspection of HPO dataset/selector fingerprints, not an attestation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.hpo_features import ARTIFACTS, file_digest, prepare_dataset  # noqa: E402 - direct-script path bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', required=True, type=Path)
    parser.add_argument('--strategy', required=True, choices=ARTIFACTS)
    parser.add_argument('--artifact', type=Path)
    args = parser.parse_args()
    data = prepare_dataset(args.csv)
    path = args.artifact or args.csv.parent / 'Feature_Analysis' / ARTIFACTS[args.strategy]
    print(
        json.dumps(
            {
                'dataset_identity': data.identity,
                'strategy': args.strategy,
                'artifact_path': str(path),
                'artifact_sha256': file_digest(path) if path.is_file() else None,
            },
            indent=2,
        )
    )
    print(
        'WARNING: These fingerprints do not establish historical selector training or test exclusion. No attestation'
        ' was created.',
        file=sys.stderr,
    )


if __name__ == '__main__':
    main()
