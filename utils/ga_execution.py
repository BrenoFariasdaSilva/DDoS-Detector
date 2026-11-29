"""Deterministic GA evaluation scheduling and durable, identity-scoped storage."""
from collections import defaultdict
from contextlib import closing
from concurrent.futures import as_completed
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sqlite3
import shutil
import tempfile

import numpy as np


def file_digest(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else _digest_stream(stream)


def _digest_stream(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def identity(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def array_digest(array):
    array = np.asarray(array)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    if array.dtype.hasobject:
        raise ValueError('GA cache requires numeric or fixed-width label arrays')
    for start in range(0, len(array), 65536):
        digest.update(np.ascontiguousarray(array[start:start + 65536]).tobytes())
    return digest.hexdigest()


def atomic_pickle(path, value, protocol=pickle.HIGHEST_PROTOCOL):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            pickle.dump(value, stream, protocol=protocol)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        if os.name == 'posix':
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class FitnessStore:
    """Only the coordinator writes; every completed result is committed separately."""
    def __init__(self, path):
        self.connection = sqlite3.connect(path, timeout=60)
        self.connection.execute('PRAGMA synchronous=FULL')
        self.connection.execute('CREATE TABLE IF NOT EXISTS fitness (mask TEXT PRIMARY KEY, metrics TEXT NOT NULL)')
        self.connection.commit()

    @staticmethod
    def key(mask):
        return ''.join(str(int(bit)) for bit in mask)

    def get(self, mask):
        row = self.connection.execute('SELECT metrics FROM fitness WHERE mask=?', (self.key(mask),)).fetchone()
        if row is None:
            return None
        result = tuple(json.loads(row[0]))
        if len(result) != 13 or result[-1] != sum(mask) or not all(np.isfinite(result)):
            raise ValueError('Invalid cached GA fitness; inspect cache before continuing')
        return result

    def put(self, mask, metrics):
        values = tuple(float(x) for x in metrics)
        if len(values) != 13 or values[-1] != sum(mask) or not all(np.isfinite(values)):
            raise ValueError('Invalid GA fitness result')
        with self.connection:
            self.connection.execute('INSERT OR REPLACE INTO fitness VALUES (?, ?)', (self.key(mask), json.dumps(values, allow_nan=False)))

    def close(self):
        self.connection.close()


def hybrid_jobs(budget, active):
    """A conservative per-fit allocation; every active mask gets at least one job."""
    if budget < 1 or not 1 <= active <= budget:
        raise ValueError('Invalid GA hybrid CPU budget or active mask count')
    return budget // active


def evaluate_batch(masks, evaluate, cached, save, completed, executor=None, pending_changed=None, *, reserved=None):
    """Deduplicate before submission; report completion order, return original order."""
    positions = defaultdict(list)
    for index, mask in enumerate(masks):
        positions[tuple(int(bit) for bit in mask)].append(index)
    results = [None] * len(masks)
    pending = []

    def finish(mask, metrics, recovered):
        if not recovered:
            save(mask, metrics)
        fit = (metrics[3], -int(metrics[12]))
        for index in positions[mask]:
            results[index] = fit
        completed(mask, fit, len(positions[mask]), recovered)

    for mask in positions:
        result = cached(mask)
        if result is None:
            pending.append(mask)
        else:
            finish(mask, result, True)
    remaining = len(pending)
    if pending_changed is not None:
        pending_changed(remaining)

    def computed(mask, metrics):
        nonlocal remaining
        finish(mask, metrics, False)
        remaining -= 1
        if pending_changed is not None:
            pending_changed(remaining)

    if reserved is not None:
        with closing(reserved(pending)) as results_iter:
            for mask, metrics in results_iter:
                computed(mask, metrics)
    elif executor is None:
        for mask in pending:
            computed(mask, evaluate(mask))
    else:
        futures = {executor.submit(evaluate, mask): mask for mask in pending}
        try:
            for future in as_completed(futures):
                computed(futures[future], future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results


# Exact source snapshot supported by this one-time migration. The previous
# release hashed the complete source texts (with universal newline handling).
V2_SOURCE_DIGESTS = {
    'genetic_algorithm.py': 'ae0c0388beecd456111eb12f29fb428dc20ce2a9b0f063d76d7a2ceac0dedb98',
    'utils/ga_execution.py': '6faa6b98646550daca9dcdc217d889aa6801f1b6c4f44a958278defce013ae17',
}


# Exact supplied hybrid snapshot (971e168a1bac213a5c0130ac174ad17166850290).
HYBRID_SOURCE_DIGESTS = {
    'genetic_algorithm.py': '13779fdbe2649b628b0b58bbf9abc7ea7493327a40ade01e5e95277420a09373',
    'utils/ga_execution.py': '3453d8b632f2ac212bec0d1476764add595c306675334142afcb76f91ebbc3e5',
}


def verified_hybrid_sources(folder):
    texts = []
    for name, digest in HYBRID_SOURCE_DIGESTS.items():
        text = (Path(folder) / name).read_text(encoding='utf-8')
        if hashlib.sha256(text.encode('utf-8')).hexdigest() != digest:
            raise RuntimeError(f'Unsupported GA hybrid migration source: {name}')
        texts.append(text)
    return texts


def verified_v2_sources(folder):
    texts = []
    for name, digest in V2_SOURCE_DIGESTS.items():
        text = (Path(folder) / name).read_text(encoding='utf-8')
        if hashlib.sha256(text.encode('utf-8')).hexdigest() != digest:
            raise RuntimeError(f'Unsupported GA migration source: {name}; no recovery data changed')
        texts.append(text)
    return texts


def run_state_id(run_id, csv_path, pop_size, generations, cxpb, mutpb, run, folds):
    key = f'v2|{run_id}|{Path(csv_path).resolve()}|pop{pop_size}|gens{generations}|cx{cxpb}|mut{mutpb}|run{run}|folds{folds}'
    return hashlib.sha256(key.encode('utf-8')).hexdigest()


def _publish_copy(source, destination):
    """Called under the sweep lock. Never overwrite existing recovery data."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        if file_digest(source) != file_digest(destination):
            raise RuntimeError(f'Migration destination already differs: {destination}')
        return
    fd, temporary = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp', dir=destination.parent)
    try:
        with os.fdopen(fd, 'wb') as stream, source.open('rb') as original:
            shutil.copyfileobj(original, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _validated_fitness_rows(path, n_features):
    # A backup produced by SQLite's online backup API, not a raw live DB copy.
    with closing(sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True, timeout=60)) as db:
        if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise RuntimeError(f'Invalid GA SQLite backup: {path}')
        rows = db.execute('SELECT mask, metrics FROM fitness ORDER BY mask').fetchall()
        for mask, encoded in rows:
            values = json.loads(encoded)
            if (len(mask) != n_features or set(mask) - {'0', '1'} or len(values) != 13
                    or values[-1] != mask.count('1') or not all(np.isfinite(values))):
                raise RuntimeError(f'Invalid GA fitness entry: {mask}')
        return rows


HISTORY_KEYS = {'best_f1', 'best_features', 'avg_f1', 'avg_features', 'pareto_size', 'hypervolume', 'diversity'}


def validate_hybrid_checkpoint(path, pop, generations, n_features):
    """Validate the approved hybrid pickle schema without mutating global RNGs.

    Only use trusted local experiment snapshots; pickle is not an untrusted
    interchange format. Generation zero legitimately has invalid individuals.
    """
    with Path(path).open('rb') as stream:
        payload = pickle.load(stream)
    random.Random().setstate(payload['random_state'])
    np.random.RandomState().set_state(payload['numpy_state'])

    def bits_ok(bits):
        return len(bits) == n_features and all(bit in (0, 1) for bit in bits)

    def individual_ok(pair, valid):
        bits, fit = pair
        return bits_ok(bits) and ((not valid and len(fit) == 0) or
               (len(fit) == 2 and all(np.isfinite(fit)) and fit[1] == -sum(bits)))

    def history_ok(history, gen):
        return (gen == 0 and not history) or (set(history) == HISTORY_KEYS and
            all(len(values) == gen and all(np.isfinite(values)) for values in history.values()))

    if str(path).endswith('_gen.pkl'):
        gen = payload['gen']
        ok = (isinstance(gen, int) and 0 <= gen <= generations and len(payload['population']) == pop
              and all(individual_ok(ind, gen > 0) for ind in payload['population'])
              and ((gen == 0 and payload['hof'] is None) or
                   (payload['hof'] is not None and individual_ok(payload['hof'], True)))
              and history_ok(payload['history'], gen))
    else:
        gen = payload['gens_ran']
        ok = (isinstance(gen, int) and 1 <= gen <= generations and bits_ok(payload['best_ind'])
              and len(payload['metrics']) == 13 and all(np.isfinite(payload['metrics']))
              and len(payload['best_features']) == sum(payload['best_ind'])
              and history_ok(payload['history_data'], gen))
    if not ok:
        raise RuntimeError(f'Invalid hybrid recovery checkpoint: {path}')
    return gen


def read_hybrid_manifest(backup):
    backup = Path(backup)
    record = json.loads((backup / 'recovery.json').read_text(encoding='utf-8'))
    if record.get('schema') != 'ga-hybrid-snapshot-v1':
        raise RuntimeError('Unsupported hybrid recovery manifest schema')
    return record


def verify_snapshot_file(backup, relative, manifest):
    path = Path(backup) / relative
    if manifest['files'].get(relative) != file_digest(path):
        raise RuntimeError(f'Hybrid snapshot checksum mismatch: {relative}')
    return path


def migrate_v2_recovery(backup, state_dir, old_fitness, new_fitness, old_run, new_run,
                        csv_path, min_pop, max_pop, generations, cxpb, mutpb, runs, folds, n_features, *, migration_kind="v2"):
    """Copy matching v2 recovery data into the current source identity, under lock.

    The caller derives both identities from the actual dataset and scientific
    settings. Source backups remain untouched. The marker is published last;
    interrupted migrations may retry identical files, never overwrite progress.
    """
    if migration_kind not in ('v2', 'hybrid'):
        raise ValueError('Unknown GA migration kind')
    if migration_kind == 'hybrid':
        verified_hybrid_sources(backup)
    backup, state_dir = Path(backup), Path(state_dir)
    source = backup / 'ga_progress'
    old_db = source / f'fitness-{old_fitness}.sqlite3'
    new_db = state_dir / f'fitness-{new_fitness}.sqlite3'
    marker = state_dir / f'migration-{new_run}.pkl'
    record = {'old_fitness': old_fitness, 'new_fitness': new_fitness,
              'old_run': old_run, 'new_run': new_run}
    if migration_kind == 'hybrid':
        record['migration_kind'] = migration_kind
    expected_states = []
    state_populations = {}
    for pop in range(min_pop, max_pop + 1):
        for run in range(1, runs + 1):
            args = (csv_path, pop, generations, cxpb, mutpb, run, folds)
            old_id, new_id = run_state_id(old_run, *args), run_state_id(new_run, *args)
            for suffix in ('_gen.pkl', '_run.pkl'):
                expected_states.append((source / (old_id + suffix), state_dir / (new_id + suffix)))
                state_populations[old_id + suffix] = pop
    if marker.exists():
        with marker.open('rb') as stream:
            if pickle.load(stream) != record:
                raise RuntimeError('GA migration marker mismatch')
        if not new_db.is_file() or not any(dst.is_file() for _, dst in expected_states):
            raise RuntimeError('Migrated GA database or checkpoints missing; restore from backup before continuing')
        # On subsequent invocations, newer checkpoints and cache rows win.
        print(f'[GA] Compatible {migration_kind} recovery migration already completed', flush=True)
        return
    if not old_db.is_file():
        raise RuntimeError(f'No matching {migration_kind} fitness cache: {old_db}. Dataset, packages or scientific settings differ.')
    rows = _validated_fitness_rows(old_db, n_features)
    copies = [(src, dst) for src, dst in expected_states if src.is_file()]
    if any(dst.exists() and not src.is_file() for src, dst in expected_states):
        raise RuntimeError('Unexpected checkpoint in new namespace; refusing to mix independent sweeps')
    if not copies:
        raise RuntimeError(f'No matching {migration_kind} generation/run checkpoints; refusing to restart from scratch')
    if migration_kind == 'hybrid':
        manifest = read_hybrid_manifest(backup)
        if (manifest['fitness_id'], manifest['run_id'], manifest['source_sha256']) != (old_fitness, old_run, file_digest(csv_path)):
            raise RuntimeError('Hybrid manifest does not match dataset and scientific identity')
        verify_snapshot_file(backup, 'ga_progress/' + old_db.name, manifest)
        if manifest['mask_count'] != len(rows):
            raise RuntimeError('Hybrid snapshot fitness count differs')
        for src, _ in copies:
            verify_snapshot_file(backup, 'ga_progress/' + src.name, manifest)
            validate_hybrid_checkpoint(src, state_populations[src.name], generations, n_features)
        actual_names = {src.name for src, _ in copies}
        expected_names = {Path(name).name for name in manifest['files'] if name.startswith('ga_progress/') and name.endswith(('_gen.pkl', '_run.pkl'))}
        if actual_names != expected_names:
            raise RuntimeError('Hybrid snapshot checkpoint manifest differs')
    # Validate all conflicts before writing. A partial retry is safe only when
    # the target has not advanced beyond the frozen source backup.
    for src, dst in copies:
        if dst.exists() and file_digest(src) != file_digest(dst):
            raise RuntimeError(f'Conflicting GA checkpoint: {dst}')
    if new_db.exists():
        if _validated_fitness_rows(new_db, n_features) != rows:
            raise RuntimeError(f'Conflicting GA fitness database: {new_db}')
    else:
        _publish_copy(old_db, new_db)
    for src, dst in copies:
        _publish_copy(src, dst)
    atomic_pickle(marker, record)
    print(f'[GA] Migrated {len(rows)} cached masks and {len(copies)} checkpoints from {migration_kind}; originals preserved', flush=True)
