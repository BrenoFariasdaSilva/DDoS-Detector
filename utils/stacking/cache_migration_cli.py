"""Explicit preview, conversion, verification and rollback of legacy Stacking CSVs."""

import argparse
import json
from pathlib import Path
import sys
import yaml


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--dataset-path')
    result.add_argument('--config', default=str(Path(__file__).resolve().parents[2] / 'config.yaml'))
    result.add_argument('--experiment-runs', nargs='+', type=int)
    modes = result.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_const', dest='mode', const='preview')
    modes.add_argument('--apply', action='store_const', dest='mode', const='apply')
    modes.add_argument('--verify-only', action='store_const', dest='mode', const='verify')
    modes.add_argument('--rollback', type=Path)
    result.set_defaults(mode='preview')
    result.add_argument('--expect-total', type=int)
    result.add_argument('--expect-augmented', type=int)
    result.add_argument('--format', choices=('summary', 'json'), default='summary')
    return result


def load_config(path):
    from utils.stacking.cache_runtime import default_config

    config = default_config()
    loaded = yaml.safe_load(Path(path).read_text()) or {}
    for key, value in loaded.items():
        config[key] = {**config.get(key, {}), **value} if isinstance(value, dict) else value
    return config


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        from utils.stacking.cache_migration import migrate_dataset, rollback

        if args.rollback:
            report = rollback(args.rollback)
            okay = True
        else:
            if not args.dataset_path or not Path(args.dataset_path).exists():
                raise ValueError('--dataset-path must name an existing dataset')
            if args.experiment_runs and any(run < 1 for run in args.experiment_runs):
                raise ValueError('experiment runs must be positive')
            config = load_config(args.config)
            report = migrate_dataset(
                args.dataset_path,
                config,
                mode=args.mode,
                runs=args.experiment_runs,
                expect_total=args.expect_total,
                expect_augmented=args.expect_augmented,
            )
            okay = bool(report['runs']) and not report['summary']['conflicts']
            if args.mode == 'verify' and report['summary']['migration_required']:
                okay = False
        if args.format == 'json':
            print(json.dumps(report, sort_keys=True))
        else:
            for row in report.get('runs', []):
                print(
                    f"Run {row['run']}: {row['unique_records']} distinct results, {row['augmented_records']} augmented,"
                    f" {row['conflicts']} conflicts"
                )
            print(json.dumps(report.get('summary', report), sort_keys=True))
            if report.get('backup_directory'):
                print(f"Permanent backups: {report['backup_directory']}")
        return 0 if okay else 1
    except Exception as error:
        print(json.dumps({'error': str(error)}), file=sys.stderr)
        return 2
