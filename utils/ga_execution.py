"""Deterministic GA evaluation scheduling and durable, identity-scoped storage."""

import ast
from collections import defaultdict
from contextlib import closing
from concurrent.futures import as_completed
import hashlib
import gzip
import json
import os
from pathlib import Path
import pickle
import random
import sqlite3
import shutil
import tempfile

import numpy as np
from utils.artifact_integrity import sha256_stream
from utils.filesystem_sync import flush_and_sync, sync_directory


def file_digest(path):
    with open(path, 'rb') as stream:
        return (
            hashlib.file_digest(stream, 'sha256').hexdigest()
            if hasattr(hashlib, 'file_digest')
            else _digest_stream(stream)
        )


def _digest_stream(stream):
    return sha256_stream(stream, digest=hashlib.sha256())


def identity(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


# acff536 source snapshots, captured before the semantic identity transition.
RAW_V3_SOURCE_DIGESTS = (
    'ac2a97211e668b50e5144b095fdee4813d22f0ddb26f09823390e31b6cd59259',
    'd20ab2f043680e98689dd8023f24cb77afa61bff65e696a8b929aaceda6ccf5d',
    '1d96a7508bbfd85d2140c8877c665daf6a862b51bff267d2cf7316208475e6f0',
)
GA_SOURCE_NAMES = ('genetic_algorithm.py', 'utils/ga_execution.py', 'utils/ga_performance.py')
IDENTITY_FUNCTIONS = {
    'genetic_algorithm.py': {
        'ga_identity_for_sources',
        'ga_software_identity',
        'ga_v2_software_identity',
        'ga_recovery_source',
    },
    'utils/ga_execution.py': {
        'semantic_sources',
        'legacy_raw_v3_sources',
        'migrate_v2_recovery',
        '_publish_copy',
        '_publish_database',
    },
}
IDENTITY_CONSTANTS = {
    'RAW_V3_SOURCE_DIGESTS',
    'GA_SOURCE_NAMES',
    'IDENTITY_FUNCTIONS',
    'IDENTITY_CONSTANTS',
    'RAW_V3_SEMANTIC_DIGESTS',
    'RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS',
    'RAW_V3_PLUMBING_DIGESTS',
    'TYPING_SOURCE_SEMANTIC_DIGESTS',
}
RAW_V3_PLUMBING_DIGESTS = {
    'bcb01cfe820228daa71d63b28961b0a222c5bba7457688c5cd208cc32458ee0d',
    '8fe29efaf86dfbac36008cd28b6900ceabf32ca196a02b0f6a8bdf178614607c',
}
RAW_V3_SEMANTIC_DIGESTS = (
    'ga-ast-v1',
    '88ab7c8596123268080824a5cecc38c26a65da7ff12a87241e2790a20de8198e',
    '0d5a32f16a3123f9805ebf6e153949d6b8b0ed0b73eb07ee97c984eb4d9112e7',
    '0081b72803dbe72e1ab547f2ae28bd8aa5419797caa1b8ef1e84ae8e787bc3f5',
)
RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS = (
    'ga-ast-v1',
    'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    'c7d2d2c451f1d098ad9226d6748628f5767baa5d6b76afdf884ffdd7f5fce93e',
    '0081b72803dbe72e1ab547f2ae28bd8aa5419797caa1b8ef1e84ae8e787bc3f5',
)


# Exact reviewed typing, OOM supervision and notification edits preserve scientific/cache identity.
# Any further executable AST change falls outside this finite compatibility map.
TYPING_SOURCE_SEMANTIC_DIGESTS = {
    # Shared parser and offline help preserve Training-v1 only. Legacy preprocessing remains incompatible.
    (
        'genetic_algorithm.py',
        'cbc777da0e6a68466b33e6beb65cd89e0e2cd025d7ed8e76e83900cd1706b54c',
    ): 'd950a329bfc0338001d4e694736bba27fe18587544f7d69790175eb552cb2e26',
    # Only split lookup accepts both historical spellings of the unused null stacking target.
    (
        'genetic_algorithm.py',
        'd8fdba8d6056b84a6bf59343519ad9e39e09948a98888d4b19b7aa91bbedc253',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    # Winner reporting, labeled summary exports and completion sound leave fitness and checkpoints unchanged.
    (
        'genetic_algorithm.py',
        'e2221bdaf13f52f107c8820a9aa9f8f714b822c462b436ee3246b26793e32a77',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    # GA admission now acquires the same sweep lock before preparation; evaluation and persisted state are unchanged.
    (
        'genetic_algorithm.py',
        '427bbbbcb553d24bff5b5b49487d7e41532821ee7aa381c6d0d41bc582513004',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    (
        'genetic_algorithm.py',
        '73ec00f497335f4e949e06fdc5ccb52e791ca5ccd827def26f4e524bb1dd96a7',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    (
        'genetic_algorithm.py',
        '97047b4ab485ab13c441d8db6535344fb7bb08f8ba20551ec2b8cb14d8d0beb8',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    (
        'genetic_algorithm.py',
        '9d1d3220739c58bf0fd084c62f5a98c2ff17a3695654f34d49bd19b5040d468b',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    (
        'genetic_algorithm.py',
        'e697877b7cf9bda1fbf15658bc1cb41aff11f1bb9c88f659be1872d1100e3578',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    (
        'genetic_algorithm.py',
        'efe1575ac493b3ba415d780521cbd2b9b215cd856fe4a22a636eca117b19cfb5',
    ): 'd9a341126b931283f62a2c2be1dc48a42f6b8abba3f8fd004960c827308cb952',
    (
        'utils/ga_performance.py',
        'e1a01c819efc459aa84649386d61a5d6e11ca9ed74bf4a354c6965802123748e',
    ): '0081b72803dbe72e1ab547f2ae28bd8aa5419797caa1b8ef1e84ae8e787bc3f5',
}


def semantic_sources(sources):
    """Versioned AST identity; exclude only identity/migration plumbing and inert docstrings."""
    digests = []
    for name, source in zip(GA_SOURCE_NAMES, sources, strict=True):
        tree = ast.parse(source, filename=name)
        if name == 'genetic_algorithm.py':
            run = next(
                node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_population_sweep'
            )
            removed = set()
            for node in ast.walk(run):
                body = getattr(node, 'body', None)
                if not isinstance(body, list):
                    continue
                kept = []
                for statement in body:
                    if isinstance(statement, ast.If):
                        test = statement.test.values[0] if isinstance(statement.test, ast.BoolOp) else statement.test
                        if (
                            isinstance(test, ast.Compare)
                            and isinstance(test.left, ast.Name)
                            and test.left.id == 'migration_kind'
                            and len(test.comparators) == 1
                            and isinstance(test.comparators[0], ast.Constant)
                            and test.comparators[0].value == 'raw-v3'
                        ):
                            digest = hashlib.sha256(ast.dump(statement, include_attributes=False).encode()).hexdigest()
                            if digest not in RAW_V3_PLUMBING_DIGESTS:
                                raise RuntimeError('Unverified GA migration wiring; version the semantic identity')
                            removed.add(digest)
                            continue
                    kept.append(statement)
                setattr(node, 'body', kept)
            if removed and removed != RAW_V3_PLUMBING_DIGESTS:
                raise RuntimeError('Incomplete GA migration wiring; version the semantic identity')
        excluded = IDENTITY_FUNCTIONS.get(name, set())
        tree.body = [
            node
            for node in tree.body
            if not (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name in excluded
                or isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id in IDENTITY_CONSTANTS for target in node.targets)
            )
        ]
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body.pop(0)
            if (
                name == 'genetic_algorithm.py'
                and isinstance(node, ast.ImportFrom)
                and node.module == 'utils.ga_execution'
            ):
                node.names = [
                    alias
                    for alias in node.names
                    if alias.name
                    not in {'semantic_sources', 'legacy_raw_v3_sources', 'RAW_V3_COMPATIBLE_SEMANTIC_DIGESTS'}
                ]
        # Plumbing imports exist only to implement this identity transition.
        if name == 'utils/ga_execution.py':
            tree.body = [
                node
                for node in tree.body
                if not (
                    isinstance(node, ast.Import)
                    and all(alias.name in {'ast', 'gzip'} and alias.asname is None for alias in node.names)
                )
            ]
        digest = hashlib.sha256(ast.dump(tree, include_attributes=False).encode()).hexdigest()
        digests.append(TYPING_SOURCE_SEMANTIC_DIGESTS.get((name, digest), digest))
    return ('ga-ast-v1', *digests)


def legacy_raw_v3_sources():
    """Read only the exact, bundled pre-transition source snapshot."""
    with gzip.open(Path(__file__).with_name('ga_legacy_raw_v3.json.gz'), 'rt', encoding='utf-8') as stream:
        texts = json.load(stream)
    if set(texts) != set(GA_SOURCE_NAMES):
        raise RuntimeError('Invalid bundled GA legacy source manifest')
    sources = tuple(texts[name] for name in GA_SOURCE_NAMES)
    if tuple(hashlib.sha256(source.encode()).hexdigest() for source in sources) != RAW_V3_SOURCE_DIGESTS:
        raise RuntimeError('Invalid bundled GA legacy source digest')
    if semantic_sources(sources) != RAW_V3_SEMANTIC_DIGESTS:
        raise RuntimeError('Invalid bundled GA legacy semantic digest')
    return sources


def array_digest(array):
    array = np.asarray(array)
    digest = hashlib.sha256(str((array.shape, array.dtype.str)).encode())
    if array.dtype.hasobject:
        raise ValueError('GA cache requires numeric or fixed-width label arrays')
    for start in range(0, len(array), 65536):
        digest.update(np.ascontiguousarray(array[start : start + 65536]).tobytes())
    return digest.hexdigest()


def atomic_pickle(path, value, protocol=pickle.HIGHEST_PROTOCOL):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + '.', suffix='.tmp', dir=path.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            pickle.dump(value, stream, protocol=protocol)
            flush_and_sync(stream, os_module=os)
        os.replace(temporary, path)
        if os.name == 'posix':
            sync_directory(path.parent, os_module=os)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class FitnessStore:
    """Only the coordinator writes; every completed result is committed separately."""

    def __init__(self, path):
        connection = sqlite3.connect(path, timeout=60)
        try:
            connection.execute('PRAGMA synchronous=FULL')
            connection.execute('CREATE TABLE IF NOT EXISTS fitness (mask TEXT PRIMARY KEY, metrics TEXT NOT NULL)')
            connection.commit()
        except BaseException:
            connection.close()
            raise
        self.connection = connection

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
            self.connection.execute(
                'INSERT OR REPLACE INTO fitness VALUES (?, ?)', (self.key(mask), json.dumps(values, allow_nan=False))
            )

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
    results = [None] * len(masks)  # type: list[tuple[float, int] | None]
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
    key = (
        f'v2|{run_id}|{Path(csv_path).resolve()}|pop{pop_size}|gens{generations}'
        f'|cx{cxpb}|mut{mutpb}|run{run}|folds{folds}'
    )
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
        if os.name == 'posix':
            sync_directory(destination.parent, os_module=os)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _publish_database(source, destination, rows, n_features):
    """Publish a consistent SQLite snapshot, including any committed WAL pages."""
    fd, temporary = tempfile.mkstemp(prefix=destination.name + '.', suffix='.tmp', dir=destination.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(Path(source).resolve().as_uri() + '?mode=ro', uri=True, timeout=60)) as original:
            with closing(sqlite3.connect(temporary, timeout=60)) as snapshot:
                original.backup(snapshot)
        if _validated_fitness_rows(temporary, n_features) != rows:
            raise RuntimeError('GA fitness source changed during SQLite snapshot')
        with open(temporary, 'rb') as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        if os.name == 'posix':
            sync_directory(destination.parent, os_module=os)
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
            if (
                len(mask) != n_features
                or set(mask) - {'0', '1'}
                or len(values) != 13
                or values[-1] != mask.count('1')
                or not all(np.isfinite(values))
            ):
                raise RuntimeError(f'Invalid GA fitness entry: {mask}')
        return rows


HISTORY_KEYS = {'best_f1', 'best_features', 'avg_f1', 'avg_features', 'pareto_size', 'hypervolume', 'diversity'}


def validate_hybrid_checkpoint(
    path, pop, generations, n_features, *, allow_nan_history=False, allow_incomplete_population=False
):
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
        return bits_ok(bits) and (
            ((not valid or allow_incomplete_population) and len(fit) == 0)
            or (len(fit) == 2 and all(np.isfinite(fit)) and fit[1] == -sum(bits))
        )

    def history_ok(history, gen):
        return (gen == 0 and not history) or (
            set(history) == HISTORY_KEYS
            and all(
                len(values) == gen
                and all(np.isfinite(value) or (allow_nan_history and np.isnan(value)) for value in values)
                for values in history.values()
            )
        )

    if str(path).endswith('_gen.pkl'):
        gen = payload['gen']
        ok = (
            isinstance(gen, int)
            and 0 <= gen <= generations
            and len(payload['population']) == pop
            and all(individual_ok(ind, gen > 0) for ind in payload['population'])
            and (
                ((gen == 0 or allow_incomplete_population) and payload['hof'] is None)
                or (payload['hof'] is not None and individual_ok(payload['hof'], True))
            )
            and history_ok(payload['history'], gen)
        )
    else:
        gen = payload['gens_ran']
        ok = (
            isinstance(gen, int)
            and 1 <= gen <= generations
            and bits_ok(payload['best_ind'])
            and len(payload['metrics']) == 13
            and all(np.isfinite(payload['metrics']))
            and len(payload['best_features']) == sum(payload['best_ind'])
            and history_ok(payload['history_data'], gen)
        )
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


def migrate_v2_recovery(
    backup,
    state_dir,
    old_fitness,
    new_fitness,
    old_run,
    new_run,
    csv_path,
    min_pop,
    max_pop,
    generations,
    cxpb,
    mutpb,
    runs,
    folds,
    n_features,
    *,
    migration_kind="v2",
):
    """Copy matching v2 recovery data into the current source identity, under lock.

    The caller derives both identities from the actual dataset and scientific
    settings. Source backups remain untouched. The marker is published last;
    interrupted migrations may retry identical files, never overwrite progress.
    """
    if migration_kind not in ('v2', 'hybrid', 'raw-v3'):
        raise ValueError('Unknown GA migration kind')
    if migration_kind == 'hybrid':
        verified_hybrid_sources(backup)
    backup, state_dir = Path(backup), Path(state_dir)
    source = backup / 'ga_progress'
    old_db = source / f'fitness-{old_fitness}.sqlite3'
    new_db = state_dir / f'fitness-{new_fitness}.sqlite3'
    marker = state_dir / f'migration-{new_run}.pkl'
    record = {'old_fitness': old_fitness, 'new_fitness': new_fitness, 'old_run': old_run, 'new_run': new_run}
    if migration_kind != 'v2':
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
    if migration_kind == 'raw-v3' and old_db.is_file():
        record['source_fitness_rows'] = identity(_validated_fitness_rows(old_db, n_features))
        record['source_checkpoints'] = {src.name: file_digest(src) for src, _ in expected_states if src.is_file()}
    elif migration_kind == 'raw-v3':
        record['source_checkpoints'] = {src.name: file_digest(src) for src, _ in expected_states if src.is_file()}
    if marker.exists():
        with marker.open('rb') as stream:
            if pickle.load(stream) != record:
                raise RuntimeError('GA migration marker mismatch')
        if (old_db.is_file() and not new_db.is_file()) or (
            migration_kind != 'raw-v3' and not any(dst.is_file() for _, dst in expected_states)
        ):
            raise RuntimeError('Migrated GA database or checkpoints missing; restore from backup before continuing')
        target_rows = dict(_validated_fitness_rows(new_db, n_features)) if old_db.is_file() else {}
        if migration_kind == 'raw-v3':
            if old_db.is_file() and any(
                target_rows.get(mask) != value for mask, value in _validated_fitness_rows(old_db, n_features)
            ):
                raise RuntimeError('Migrated GA fitness rows differ from the preserved legacy source')
            for src, dst in expected_states:
                if (
                    src.is_file()
                    and not dst.is_file()
                    and not (
                        dst.name.endswith('_gen.pkl')
                        and dst.with_name(dst.name.replace('_gen.pkl', '_run.pkl')).is_file()
                    )
                ):
                    raise RuntimeError(f'Migrated GA checkpoint missing: {dst}')
        # On subsequent invocations, newer checkpoints and cache rows win.
        print(f'[GA] Compatible {migration_kind} recovery migration already completed', flush=True)
        return
    if not old_db.is_file() and migration_kind != 'raw-v3':
        raise RuntimeError(
            f'No matching {migration_kind} fitness cache: {old_db}. Dataset, packages or scientific settings differ.'
        )
    rows = _validated_fitness_rows(old_db, n_features) if old_db.is_file() else []
    copies = [(src, dst) for src, dst in expected_states if src.is_file()]
    if any(dst.exists() and not src.is_file() for src, dst in expected_states):
        raise RuntimeError('Unexpected checkpoint in new namespace; refusing to mix independent sweeps')
    if not copies and (migration_kind != 'raw-v3' or not old_db.is_file()):
        raise RuntimeError(f'No matching {migration_kind} generation/run checkpoints; refusing to restart from scratch')
    if migration_kind == 'raw-v3':
        for src, _ in copies:
            validate_hybrid_checkpoint(
                src,
                state_populations[src.name],
                generations,
                n_features,
                allow_nan_history=True,
                allow_incomplete_population=True,
            )
    if migration_kind == 'hybrid':
        manifest = read_hybrid_manifest(backup)
        if (manifest['fitness_id'], manifest['run_id'], manifest['source_sha256']) != (
            old_fitness,
            old_run,
            file_digest(csv_path),
        ):
            raise RuntimeError('Hybrid manifest does not match dataset and scientific identity')
        verify_snapshot_file(backup, 'ga_progress/' + old_db.name, manifest)
        if manifest['mask_count'] != len(rows):
            raise RuntimeError('Hybrid snapshot fitness count differs')
        for src, _ in copies:
            verify_snapshot_file(backup, 'ga_progress/' + src.name, manifest)
            validate_hybrid_checkpoint(src, state_populations[src.name], generations, n_features)
        actual_names = {src.name for src, _ in copies}
        expected_names = {
            Path(name).name
            for name in manifest['files']
            if name.startswith('ga_progress/') and name.endswith(('_gen.pkl', '_run.pkl'))
        }
        if actual_names != expected_names:
            raise RuntimeError('Hybrid snapshot checkpoint manifest differs')
    # Validate all conflicts before writing. A partial retry is safe only when
    # the target has not advanced beyond the frozen source backup.
    for src, dst in copies:
        if dst.exists() and file_digest(src) != file_digest(dst):
            raise RuntimeError(f'Conflicting GA checkpoint: {dst}')
    if old_db.is_file() and new_db.exists():
        target_rows = dict(_validated_fitness_rows(new_db, n_features))
        source_rows = dict(rows)
        if any(target_rows[mask] != value for mask, value in rows if mask in target_rows):
            raise RuntimeError(f'Conflicting GA fitness database: {new_db}')
        if migration_kind != 'raw-v3' and target_rows != source_rows:
            raise RuntimeError(f'Conflicting GA fitness database: {new_db}')
        if migration_kind == 'raw-v3':
            with closing(sqlite3.connect(new_db, timeout=60)) as db:
                with db:
                    db.executemany(
                        'INSERT INTO fitness VALUES (?, ?)',
                        [(mask, value) for mask, value in rows if mask not in target_rows],
                    )
    elif old_db.is_file():
        if migration_kind == 'raw-v3':
            _publish_database(old_db, new_db, rows, n_features)
        else:
            _publish_copy(old_db, new_db)
    for src, dst in copies:
        _publish_copy(src, dst)
    atomic_pickle(marker, record)
    print(
        f'[GA] Migrated {len(rows)} cached masks and {len(copies)} checkpoints from {migration_kind}; originals'
        ' preserved',
        flush=True,
    )
