"""Explicit lossless conversion of saved Stacking CSV results to the legacy schema.

Only this utility removes old files. Normal cache reads never convert storage.
Backups and a rollback manifest are retained permanently outside cache discovery.
"""

from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import copy
import csv
import io
import json
import re
import sys
import uuid

from utils.atomic_file import atomic_write
from utils.filesystem_sync import flush_and_sync, sync_directory
from utils.stacking import canonical_cache
from utils.stacking.cache_identity import validated_rows, result_variant, measurement_values
from utils.stacking.cache_schema import REMOVED_COLUMNS


def _checksum(data):
    return sha256(data).hexdigest()


def _write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def publish(staged):
        with open(staged, 'wb') as stream:
            stream.write(data)
            flush_and_sync(stream)

    atomic_write(str(path), publish)
    sync_directory(path.parent)


@contextmanager
def writer_guard(paths):
    """Exclude registered executions and live CSV writers for the whole transaction."""
    with ExitStack() as stack:
        import psutil

        repo = Path(__file__).resolve().parents[2]
        for process in psutil.process_iter(['pid', 'cmdline', 'cwd']):
            try:
                info = process.info
                command = info['cmdline'] or []
                if info['pid'] == psutil.Process().pid or '--cache-recovery-only' in command:
                    continue
                scripts = [Path(arg) for arg in command if Path(arg).name in {'stacking.py', 'main.py'}]
                if (
                    scripts
                    and info['cwd']
                    and any(
                        (script if script.is_absolute() else Path(info['cwd']) / script).resolve().parent == repo
                        for script in scripts
                    )
                ):
                    raise RuntimeError(f"Active experiment writer PID {info['pid']}; cancel it before conversion")
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if sys.platform == 'linux':
            from utils.boot_registry import Registry, host_identity, state_path, bind_state_root
            from utils.boot_recovery import check_output_ownership

            repo = Path(__file__).resolve().parents[2]
            host = host_identity()
            state = state_path(repo, host)
            bind_state_root(state, host, create=False)
            if state.exists():
                registry = Registry(state, repo, host, create=False)
                stack.enter_context(registry.lock('admission', blocking=False))
                check_output_ownership(
                    registry,
                    {
                        'run_id': uuid.uuid4().hex,
                        'context': {'output_claims': sorted({str(Path(path).parent.resolve()) for path in paths})},
                    },
                )
        import fcntl

        # Include absent canonical destinations: cooperating writers use the same lock.
        for path in sorted(set(map(str, paths))):
            lock = Path(path + '.lock')
            lock.parent.mkdir(parents=True, exist_ok=True)
            stream = stack.enter_context(lock.open('a+b'))
            try:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f'Active cache writer: {path}') from error
        yield


def _read(path, config, runtime, run):
    data = path.read_bytes()
    reader = csv.DictReader(io.StringIO(data.decode('utf-8-sig'), newline=''))
    columns = [name.strip() for name in reader.fieldnames or []]
    if len(set(columns)) != len(columns):
        raise ValueError(f'Duplicate CSV columns: {path}')
    reader.fieldnames = columns
    from utils.stacking.cache_schema import validate_columns

    validate_columns(columns, runtime.get_cache_results_csv_columns(config), str(path))
    raw = list(reader)
    if not raw or any(None in row for row in raw):
        raise ValueError(f'Invalid or empty CSV: {path}')
    frame = runtime.pd.read_csv(io.BytesIO(data), float_precision='round_trip')
    frame = runtime.normalize_stacking_metric_columns(frame)
    checked = validated_rows(frame, run, runtime, str(path))
    if len(checked) != len(raw):
        raise ValueError(f'Conversion refuses invalid result rows: {path}')
    normalized = runtime.normalize_cache_dataframe(
        checked, config=config, expected_experiment_run=run, source_path=str(path)
    )
    # Preserve original strings, including floating point and timing measurements.
    aliases = {
        'precision': 'weighted_precision',
        'recall': 'weighted_recall',
        'f1_score': 'weighted_f1_score',
        'top_features': 'features_list',
    }
    for row in raw:
        for old, new in aliases.items():
            if row.get(old) and row.get(new):
                left, right = row[old], row[new]
                if old == 'top_features':
                    equivalent = json.loads(left) == json.loads(right)
                else:
                    equivalent = float(left) == float(right)
                if not equivalent:
                    raise ValueError(f'Conflicting scientific columns {old}/{new}: {path}')
            if old in row and not row.get(new):
                row[new] = row[old]
    columns = list(dict.fromkeys(aliases.get(name, name) for name in columns if name not in REMOVED_COLUMNS))
    for row in raw:
        for old in aliases:
            row.pop(old, None)
        for field in REMOVED_COLUMNS:
            row.pop(field, None)
    return data, columns, list(zip(raw, normalized.to_dict('records'), strict=True))


def _csv_bytes(columns, rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=columns, lineterminator='\n')
    writer.writeheader()
    writer.writerows({name: row.get(name, '') for name in columns} for row in rows)
    return stream.getvalue().encode('utf-8')


def _plan(reference, config, runs, runtime):
    first = canonical_cache.cache_path(reference, config, runtime, experiment_run=1)
    if runs is None:
        runs = {1}
        directories = {first.parent}
        if first.parent.parent.is_dir():
            for directory in first.parent.parent.rglob(first.parent.name):
                relative = directory.relative_to(first.parent.parent)
                if all(part.startswith(('Synthetic-v1-', 'HPO-v1-', 'HPO-legacy-')) for part in relative.parts[:-1]):
                    directories.add(directory)
        for directory in directories:
            if not directory.is_dir():
                continue
            for path in directory.glob('*.csv*'):
                match = re.search(r'_Run_(\d+)\.csv', path.name)
                if match and path.name.startswith(first.name.rsplit('_Run_', 1)[0]):
                    runs.add(int(match[1]))
        runs = sorted(runs)
    plans = []
    for run in runs:
        current = copy.deepcopy(config)
        current.setdefault('stacking', {})['experiment_run'] = run
        primary = canonical_cache.cache_path(reference, current, runtime)
        sources = [
            (path, kind) for path, kind in canonical_cache.source_paths(reference, current, runtime) if path.is_file()
        ]
        if not sources:
            continue
        originals: dict[str, bytes] = {}
        columns: list[str] = []
        representatives: dict[tuple, tuple[dict, str]] = {}
        conflicts: dict[tuple, list[dict]] = {}
        physical = 0
        for path, _ in sources:
            data, fields, pairs = _read(path, current, runtime, run)
            originals[str(path)] = data
            columns = list(dict.fromkeys([*columns, *fields]))
            physical += len(pairs)
            for raw, row in pairs:
                identity = (runtime.build_cache_identity_from_row(row), result_variant(row)[:-1])
                measurements = json.dumps(measurement_values(row), sort_keys=True, allow_nan=False)
                previous = representatives.get(identity)
                if previous is None:
                    representatives[identity] = (raw, measurements)
                elif previous[1] != measurements:
                    conflicts.setdefault(identity, [previous[0]]).append(raw)
        rows = [raw for raw, _ in representatives.values()]
        data = _csv_bytes(columns, rows)
        targets = {str(primary): data, str(primary) + '.bak': data}
        # Remove obsolete snapshots only after permanent backup and durable publication.
        removals = set(originals) - set(targets)
        changed = any(originals.get(path) != value for path, value in targets.items()) or bool(removals)
        plans.append(
            {
                'run': run,
                'primary': str(primary),
                'originals': originals,
                'targets': targets,
                'removals': removals,
                'columns': columns,
                'rows': rows,
                'conflict_rows': [row for group in conflicts.values() for row in group],
                'conflicts': len(conflicts),
                'physical_records': physical,
                'unique_records': len(rows),
                'augmented_records': sum(row.get('experiment_mode') != 'original_only' for row in rows),
                'migration_required': changed,
            }
        )
    return plans


def _backup(plans):
    root = Path(plans[0]['primary']).parent.parent / 'Legacy_Cache_Backups'
    directory = root / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ') + '-' + uuid.uuid4().hex[:8])
    directory.mkdir(parents=True)
    manifest: dict[str, list] = {'files': [], 'created': [], 'conflicts': []}
    for plan in plans:
        for path, data in plan['originals'].items():
            name = f'{len(manifest["files"]):04d}-{Path(path).name}'
            _write(directory / name, data)
            manifest['files'].append(
                {
                    'path': path,
                    'backup': name,
                    'sha256': _checksum(data),
                    'rows': len(list(csv.DictReader(io.StringIO(data.decode('utf-8-sig'))))),
                }
            )
        manifest['created'].extend(path for path in plan['targets'] if path not in plan['originals'])
        if plan['conflict_rows']:
            name = f'conflicts-run-{plan["run"]}.csv'
            _write(directory / name, _csv_bytes(plan['columns'], plan['conflict_rows']))
            manifest['conflicts'].append(name)
    _write(directory / 'manifest.json', json.dumps(manifest, indent=2, sort_keys=True).encode())
    return directory


def rollback(directory):
    """Restore every original byte and remove only destinations created by conversion."""
    directory = Path(directory).resolve()
    manifest = json.loads((directory / 'manifest.json').read_text())
    originals = {}
    for entry in manifest['files']:
        data = (directory / entry['backup']).read_bytes()
        if _checksum(data) != entry['sha256']:
            raise ValueError(f'Backup checksum mismatch: {entry["backup"]}')
        originals[entry['path']] = data
    with writer_guard([*originals, *manifest['created']]):
        for path, data in originals.items():
            _write(path, data)
        for path in manifest['created']:
            Path(path).unlink(missing_ok=True)
            sync_directory(Path(path).parent)
    return {'restored_files': len(originals), 'backup_directory': str(directory)}


def migrate_dataset(
    reference, config, *, mode='preview', runs=None, runtime=None, expect_total=None, expect_augmented=None
):
    """Preview, explicitly apply, or verify; never train or edit scientific values."""
    if mode not in {'preview', 'apply', 'verify'}:
        raise ValueError('Expected preview, apply, or verify')
    if runtime is None:
        from utils.stacking.cache_runtime import CacheRuntime

        runtime = CacheRuntime(config)
    plans = _plan(reference, config, runs, runtime)

    def check_counts(candidate):
        for field, expected in [('unique_records', expect_total), ('augmented_records', expect_augmented)]:
            actual = sum(plan[field] for plan in candidate)
            if expected is not None and actual != expected:
                raise ValueError(f'Expected {field}={expected}, observed {actual}')

    check_counts(plans)
    report = {'dataset': reference, 'mode': mode, 'runs': [], 'backup_directory': None}
    if mode == 'apply' and any(plan['migration_required'] or plan['conflicts'] for plan in plans):
        paths = [path for plan in plans for path in {*plan['originals'], *plan['targets']}]
        with writer_guard(paths):
            # Recheck the entire inventory, including destinations absent at preview.
            latest = _plan(reference, config, runs, runtime)
            if [plan['originals'] for plan in latest] != [plan['originals'] for plan in plans]:
                raise RuntimeError('Cache changed since preview; retry after stopping writers')
            plans = latest
            check_counts(plans)
            directory = _backup(plans)
            report['backup_directory'] = str(directory)
            if not any(plan['conflicts'] for plan in plans):
                try:
                    for plan in plans:
                        for path, data in plan['targets'].items():
                            _write(path, data)
                        for path in plan['removals']:
                            Path(path).unlink()
                            sync_directory(Path(path).parent)
                    verified = _plan(reference, config, runs, runtime)
                    if any(plan['migration_required'] or plan['conflicts'] for plan in verified):
                        raise RuntimeError('Post-conversion verification failed')
                    if [(p['run'], p['rows']) for p in verified] != [(p['run'], p['rows']) for p in plans]:
                        raise RuntimeError('Scientific rows changed during conversion')
                except BaseException:
                    # All bytes were permanently backed up before the first replace.
                    for plan in plans:
                        for path, data in plan['originals'].items():
                            _write(path, data)
                        for path in set(plan['targets']) - set(plan['originals']):
                            Path(path).unlink(missing_ok=True)
                    raise
    for plan in plans:
        report['runs'].append(
            {
                name: plan[name]
                for name in (
                    'run',
                    'primary',
                    'physical_records',
                    'unique_records',
                    'augmented_records',
                    'conflicts',
                    'migration_required',
                )
            }
        )
    report['summary'] = {
        'unique_records': sum(plan['unique_records'] for plan in plans),
        'augmented_records': sum(plan['augmented_records'] for plan in plans),
        'conflicts': sum(plan['conflicts'] for plan in plans),
        'migration_required': any(plan['migration_required'] for plan in plans),
        'scientific_values_modified': 0,
    }
    return report
