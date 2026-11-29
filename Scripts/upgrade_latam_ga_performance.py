#!/usr/bin/env python3
"""Delta-only staged GA upgrade. No git pull, package install, or broad signals.

Preflight is read-only with respect to repository and recovery files. Backup
requires a verified running old coordinator. Upgrade requires controlled full
training-partition reports and the complete pinned-dependency GA test suite.
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import signal
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time

BASELINE = '971e168a1bac213a5c0130ac174ad17166850290'  # Approved production recovery source.
APPLICATION_BASELINE = 'c10379685ac3db8c8ef1ecdb0cc90838ea6790a5'  # Exact supplied archive and patch base.
OLD = {'genetic_algorithm.py': '13779fdbe2649b628b0b58bbf9abc7ea7493327a40ade01e5e95277420a09373',
       'utils/ga_execution.py': '3453d8b632f2ac212bec0d1476764add595c306675334142afcb76f91ebbc3e5'}
NEW = {'genetic_algorithm.py': 'f9cd214043df37ee367187a2b8a7693d3fa918f0d952b503953fe6003c6f3bda',
       'utils/ga_execution.py': 'b3e2c28057eeecebc05721a5708703fbc92bcba1abd38428b76185948309de4e',
       'utils/ga_performance.py': '1d96a7508bbfd85d2140c8877c665daf6a862b51bff267d2cf7316208475e6f0'}
REPO = Path('/home/brenofarias/DDoS-Detector')
BASE = REPO / 'Datasets/LATAM DDoS IoT/Converted'
CSV = BASE / 'balanced_dataset_ddos.csv'
CFG = BASE / 'config.latam.yaml'
RESULTS = BASE / 'Feature_Analysis/Genetic_Algorithm'
STATE = RESULTS / 'ga_progress'
NAME = 'DDoSDetector-GA-LATAM'
LOG = REPO / 'Logs' / (NAME + '.log')
BACKUPS = Path.home() / 'DDoS-Detector-LATAM-Backups'
SCHEMA = 'TotPkts,TotBytes,Seq,Dur,Mean,Sum,Min,Max,SrcPkts,DstPkts,SrcBytes,DstBytes,Rate,SrcRate,DstRate,Category'
ALLOWED = {*NEW, 'README.md', 'tests/test_ga_execution.py', 'tests/test_ga_performance.py',
           '.github/workflows/ga-execution.yml', 'Scripts/benchmark_ga_execution.py',
           'Scripts/run_ga_existing_browser.py', 'Scripts/profile_ga_primitives.py', 'Scripts/upgrade_latam_ga_performance.sh',
           'Scripts/upgrade_latam_ga_performance.py'}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def git(*args):
    return subprocess.check_output(['git', '-C', str(REPO), *args])


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def text_hash(data):
    return hashlib.sha256(data.decode('utf-8').replace('\r\n', '\n').encode('utf-8')).hexdigest()


def stage(ref, folder, expected):
    ref = git('rev-parse', '--verify', ref + '^{commit}').decode().strip()
    for name, checksum in expected.items():
        require(text_hash(git('show', f'{ref}:{name}')) == checksum, f'Unapproved {ref}:{name}')
    folder.mkdir()
    # Archive a local, verified commit. Never switch branches or touch live source.
    with tempfile.TemporaryFile() as stream:
        subprocess.run(['git', '-C', str(REPO), 'archive', '--format=tar', ref], stdout=stream, check=True)
        stream.seek(0)
        subprocess.run(['tar', '-xf', '-', '-C', str(folder)], stdin=stream, check=True)
    for name, checksum in expected.items():
        require(text_hash((folder / name).read_bytes()) == checksum, f'Corrupt staged {name}')
    return ref


def matches_process_title(cmdline):
    """Accept exact process titles with trailing NUL padding."""
    return (
        bool(cmdline)
        and cmdline[0] == NAME
        and all(arg == '' for arg in cmdline[1:])
    )


def inspect_group(pid, db, previous_start=None, *, terminate=False):
    import psutil
    root = psutil.Process(pid)
    started = root.create_time()
    require(previous_start is None or started == previous_start, 'GA PID was reused')
    require(root.uids().real == os.getuid() and root.status() != psutil.STATUS_ZOMBIE,
            'GA coordinator owner/status differs')
    require(matches_process_title(root.cmdline()) and root.cwd() == str(REPO), 'Not the exact LATAM GA coordinator')
    require(os.getpgid(pid) == os.getsid(pid) == pid and os.getpgrp() != pid, 'GA is not an isolated session')
    expected = db.stat()
    found = False
    for fd in Path(f'/proc/{pid}/fd').iterdir():
        try:
            actual = fd.stat()
        except FileNotFoundError:
            continue
        found |= (actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino)
    require(found, 'Coordinator does not hold the approved recovery SQLite database')
    descendants = {p.pid for p in root.children(recursive=True)} | {pid}
    for proc in psutil.process_iter(['pid', 'cmdline', 'status', 'uids']):
        try:
            if proc.info['status'] == psutil.STATUS_ZOMBIE:
                continue
            group = os.getpgid(proc.pid)
            cmd = proc.info['cmdline'] or []
            if matches_process_title(cmd) and group != pid:
                raise RuntimeError(f'Another LATAM GA group exists: {proc.pid}')
            if group == pid:
                require(proc.pid in descendants and os.getsid(proc.pid) == pid
                        and proc.info['uids'].real == os.getuid()
                        and 'wgangp' not in ' '.join(cmd).lower(), f'Unexpected GA group member {proc.pid}')
        except (ProcessLookupError, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    print(f'[GA] Verified coordinator={pid} session={pid} start={started}', flush=True)
    if terminate:
        # Recheck the root immediately before the only signal in the script.
        require(root.create_time() == started and matches_process_title(root.cmdline())
                and os.getpgid(pid) == os.getsid(pid) == pid, 'GA coordinator changed')
        os.killpg(pid, signal.SIGTERM)
    return started


def group_alive(pid):
    import psutil
    for proc in psutil.process_iter(['status']):
        try:
            if proc.info['status'] != psutil.STATUS_ZOMBIE and os.getpgid(proc.pid) == pid:
                return True
        except (ProcessLookupError, psutil.NoSuchProcess):
            continue
    return False


def no_other_ga():
    import psutil
    for proc in psutil.process_iter(['cmdline', 'status']):
        if proc.info['status'] != psutil.STATUS_ZOMBIE and matches_process_title(proc.info['cmdline']):
            raise RuntimeError(f'Another LATAM GA process remains: {proc.pid}')


def expected_recovery(ga, old_stage, budget):
    import yaml
    with CFG.open() as stream:
        config = yaml.safe_load(stream)
    require(isinstance(config, dict), 'Invalid LATAM YAML configuration')
    ga.CONFIG = ga.deep_merge_dicts(ga.get_default_config(), config)
    ga.CONFIG['execution']['runs'] = 10
    settings = ga.CONFIG['genetic_algorithm']
    settings.update(min_pop=20, max_pop=20, n_generations=200, cxpb=.5, mutpb=.01)
    settings['cross_validation']['n_folds'] = 10
    require(not settings['multiprocessing'].get('migrate_v2_from') and not settings['multiprocessing'].get('migrate_hybrid_from'), 'Remove stale migration settings from LATAM config before review')
    settings['multiprocessing'].update(n_jobs=1, cpu_processes=12, hybrid_cpu_budget=budget,
                                      performance_candidate=True, migrate_hybrid_from=None, migrate_v2_from=None)
    settings['resource_monitor']['enabled'] = False
    require(ga.CONFIG['execution']['resume_progress'] and settings['caching']['enabled'], 'Recovery is disabled')
    require(settings['progress']['state_dir_name'] == 'ga_progress', 'Unexpected recovery state directory')
    require(not ga.CONFIG['execution']['skip_train_if_model_exists'], 'Config would skip GA training')
    with CSV.open() as stream:
        require(stream.readline().rstrip('\r\n') == SCHEMA, 'Unexpected LATAM CSV schema')
    old_software = ga.ga_identity_for_sources([(old_stage / name).read_text(encoding='utf-8') for name in OLD])
    source_sha = ga.file_digest(CSV)
    d = ga.CONFIG['dataset']
    fraction = max(d['min_test_fraction'], min(d['max_test_fraction'], d['test_size']))
    old_split = ga.identity(source_sha, d, fraction, old_software)
    split = CSV.with_name(f'{CSV.stem}_cache_test{fraction}_{old_split}.pkl')
    require(split.is_file(), f'Exact approved preprocessing snapshot missing: {split}')
    with split.open('rb') as stream:
        data = pickle.load(stream)[:5]
    X, Xtest, y, ytest, features = data
    require(X.shape == (1895719, 15) and Xtest.shape == (473930, 15)
            and y.shape == (1895719,) and ytest.shape == (473930,) and len(features) == 15,
            'Prepared LATAM arrays do not match expected dimensions')
    fit, run_base = ga.ga_sweep_identity(data, str(CSV), old_software)
    run = ga.identity(run_base, 20, 20, 10, 200, .5, .01)
    new_fit, new_run_base = ga.ga_sweep_identity(data, str(CSV))
    new_run = ga.identity(new_run_base, 20, 20, 10, 200, .5, .01)
    db = STATE / f'fitness-{fit}.sqlite3'
    require(db.is_file(), 'No exact baseline fitness database')
    names = [ga.run_state_id(run, str(CSV), 20, 200, .5, .01, r, 10) + suffix
             for r in range(1, 11) for suffix in ('_gen.pkl', '_run.pkl')]
    new_names = [ga.run_state_id(new_run, str(CSV), 20, 200, .5, .01, r, 10) + suffix
                 for r in range(1, 11) for suffix in ('_gen.pkl', '_run.pkl')]
    metadata = dict(schema='ga-hybrid-snapshot-v1', software=old_software, fitness_id=fit, run_id=run,
                    run_base=run_base, source_sha256=source_sha, config_sha256=digest(CFG),
                    new_software=ga.ga_software_identity(), new_fitness_id=new_fit, new_run_id=new_run)
    return data, split, db, names, new_names, metadata


def checked_rows(db):
    from utils.ga_execution import _validated_fitness_rows
    return _validated_fitness_rows(db, 15)


def check_checkpoints(names):
    from utils.ga_execution import validate_hybrid_checkpoint
    present = []
    for name in names:
        path = STATE / name
        if path.is_file():
            try:
                validate_hybrid_checkpoint(path, 20, 200, 15)
                present.append(name)
            except FileNotFoundError:
                if name.endswith('_run.pkl'):
                    raise
    require(present, 'No matching baseline generation/completed-run checkpoints')
    return present


def snapshot(old_stage, split, db, names, metadata, label):
    from utils.ga_execution import validate_hybrid_checkpoint
    BACKUPS.mkdir(mode=0o700, exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix=f'GA-{label}-', dir=BACKUPS))
    for sub in ('utils', 'ga_progress', 'preprocessed'):
        (dest / sub).mkdir()
    for name in OLD:
        shutil.copy2(old_stage / name, dest / name)
    shutil.copy2(CFG, dest / 'config.latam.yaml')
    if (REPO / 'config.yaml').is_file():
        shutil.copy2(REPO / 'config.yaml', dest / 'config.yaml')
    shutil.copy2(split, dest / 'preprocessed' / split.name)
    # Copy generation files before completed-run files, then SQLite. Atomic
    # checkpoint replacement means each opened file is a complete pickle.
    for suffix in ('_gen.pkl', '_run.pkl'):
        for name in (n for n in names if n.endswith(suffix)):
            try:
                shutil.copy2(STATE / name, dest / 'ga_progress' / name)
            except FileNotFoundError:
                if suffix == '_run.pkl' and (STATE / name).exists():
                    raise
    copied = sorted((dest / 'ga_progress').glob('*_*.pkl'))
    require(copied, 'Backup captured no matching checkpoints')
    for path in copied:
        validate_hybrid_checkpoint(path, 20, 200, 15)
    target = dest / 'ga_progress' / db.name
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro', uri=True, timeout=60)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
    count = len(checked_rows(target))
    if LOG.is_file():
        shutil.copy2(LOG, dest / LOG.name)
    if (RESULTS / 'Genetic_Algorithm_Results.csv').is_file():
        shutil.copy2(RESULTS / 'Genetic_Algorithm_Results.csv', dest / 'Genetic_Algorithm_Results.csv')
    record = dict(metadata, mask_count=count, files={str(p.relative_to(dest)): digest(p) for p in dest.rglob('*') if p.is_file()})
    require(record['files']['config.latam.yaml'] == metadata['config_sha256'] and digest(CFG) == metadata['config_sha256'], 'Configuration changed during backup')
    require(digest(CSV) == metadata['source_sha256'], 'Dataset changed during backup')
    (dest / 'recovery.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'[BACKUP] {dest} masks={count} checkpoints={len(copied)}', flush=True)
    return dest, count


def migrate(ga, backup, state, metadata):
    from utils.ga_execution import migrate_v2_recovery
    migrate_v2_recovery(backup, state, metadata['fitness_id'], metadata['new_fitness_id'],
                        metadata['run_id'], metadata['new_run_id'], str(CSV), 20, 20, 200, .5, .01,
                        10, 10, 15, migration_kind='hybrid')


def check_reports(ga, directory, data, metadata, budget):
    from utils.ga_execution import array_digest
    reports = []
    for filename in ('baseline16.json', 'candidate16.json', 'candidate20.json'):
        text = (directory / filename).read_text().splitlines()
        reports.append(json.loads(next(line for line in reversed(text) if line.startswith('{'))))
    a, b, c = reports
    for report, software, requested, candidate in zip(reports, (metadata['software'], metadata['new_software'], metadata['new_software']), (16,16,20), (False,True,True)):
        require(report['source'] == software and report['budget'] == requested and report['candidate'] is candidate,
                'Benchmark source/budget does not match')
        require(report['X'] == array_digest(data[0]) and report['y'] == array_digest(data[2]), 'Benchmark did not use exact full prepared training arrays')
        require(report['workers'] == 12 and report['warmups'] >= 1 and report['repeats'] >= 3
                and len(report['total_seconds']) == report['repeats']
                and all(v > 0 for v in report['total_seconds']) and all(v == requested for v in report['effective_budgets'])
                and len(report['effective_budgets']) == report['repeats'] and report['effective_workers'] == [12] * report['repeats'],
                'Benchmark repetitions/effective resources differ')
        masks = report['masks'].split(',')
        require(len(set(masks)) >= 12 and all(len(m) == 15 and set(m) <= {'0','1'} and '1' in m for m in masks)
                and len(report['fitness']) == len(masks) and all(len(v) == 13 for v in report['fitness']), 'Insufficient fixed masks for benchmark')
        require(report['early_stop_folds'] == ga.CONFIG['genetic_algorithm']['early_stop']['folds']
                and report['early_stop_acc'] == ga.CONFIG['genetic_algorithm']['early_stop']['acc_threshold'], 'Benchmark early-stop settings differ')
    require(a['masks'] == b['masks'] == c['masks'] and a['fitness'] == b['fitness'] == c['fitness'], 'Controlled fitness mismatch')
    times = [statistics.median(r['total_seconds']) for r in reports]
    require(times[1] < times[0], 'Candidate budget 16 did not improve controlled median')
    if budget == 20:
        require(times[2] < times[1], 'Budget 20 did not improve controlled median over 16')
    print(f'[GA] Controlled full-array medians: {times}', flush=True)


def launch(stage_path, budget, backup=None):
    no_other_ga()
    if (REPO / '.env').is_file():
        shutil.copy2(REPO / '.env', stage_path / '.env')
    launcher = stage_path / 'Scripts' / 'run_ga_existing_browser.py'
    require(launcher.is_file(), 'No-install launcher missing')
    args = [sys.executable, '-u', str(launcher), '--process-name', NAME, '--config', str(CFG),
            '--csv-path', str(CSV), '--runs', '10', '--n-generations', '200', '--min-pop', '20', '--max-pop', '20',
            '--cxpb', '.5', '--mutpb', '.01', '--cv-folds', '10', '--cpu-processes', '12', '--n-jobs', '1',
            '--hybrid-cpu-budget', str(budget), '--no-monitor', '--verbose', '--results_dir', str(RESULTS),
            '--results_filename', 'Genetic_Algorithm_Results.csv']
    if backup is not None:
        args += ['--ga-performance-candidate', '--migrate-ga-hybrid-from', str(backup)]
    LOG.parent.mkdir(exist_ok=True)
    if LOG.exists():
        archived = LOG.with_name(LOG.name + '.' + time.strftime('%Y%m%d-%H%M%S') + f'.{os.getpid()}')
        require(not archived.exists(), 'Log archive destination exists')
        LOG.rename(archived)
    with LOG.open('xb') as stream:
        process = subprocess.Popen(args, cwd=REPO, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    print(f'[GA] Detached PID={process.pid}; source={stage_path}; log={LOG}', flush=True)
    for _ in range(180):
        require(process.poll() is None, f'GA exited during startup; inspect {LOG}')
        with LOG.open('rb') as stream:
            stream.seek(max(0, LOG.stat().st_size - 2*1024*1024))
            tail = stream.read().decode(errors='replace')
        if ('Recovered generation' in tail or 'Recovered completed run' in tail) and 'Mask workers=' in tail:
            print('[GA] Startup and recovery observed in log', flush=True)
            return
        time.sleep(2)
    raise RuntimeError(f'Recovery not observed yet; PID {process.pid} was NOT signalled; inspect {LOG} before taking action')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--preflight', action='store_true')
    mode.add_argument('--backup-only', action='store_true')
    mode.add_argument('--upgrade', action='store_true')
    mode.add_argument('--rollback', action='store_true')
    parser.add_argument('--pid', type=int)
    parser.add_argument('--target', default='origin/main')
    parser.add_argument('--budget', type=int, choices=(16,20), default=16)
    parser.add_argument('--reports', type=Path)
    parser.add_argument('--approve', action='store_true', help='Explicitly approve upgrade after reviewing exact equivalence, RAM and concurrent WGAN-GP impact')
    args = parser.parse_args()
    require(sys.platform.startswith('linux') and os.getuid() != 0 and REPO.is_dir(), 'Run as GA owner on delta')
    require(CSV.is_file() and CFG.is_file() and STATE.is_dir(), 'LATAM inputs/recovery unavailable')
    if args.upgrade:
        require(args.approve and args.reports is not None, 'Upgrade blocked: reviewed reports and --approve required')
    if args.rollback:
        require(args.approve and args.budget == 16, 'Rollback requires --approve and the original budget 16')
    else:
        require(args.pid is not None and args.pid > 1, 'Explicit coordinator --pid required')
    # Temp staging is outside live tree and discarded on preflight/backup exit.
    with tempfile.TemporaryDirectory(prefix='ga-stage-') as temp:
        root = Path(temp)
        old_stage, candidate = root / 'old', root / 'candidate'
        stage(BASELINE, old_stage, OLD)
        target = stage(args.target, candidate, NEW)
        require(git('merge-base', APPLICATION_BASELINE, target).decode().strip() == APPLICATION_BASELINE,
                'Target does not descend from the reviewed application baseline')
        changed = set(git('diff', '--name-only', APPLICATION_BASELINE, target).decode().splitlines())
        require(changed <= ALLOWED, f'Unrelated target changes: {changed - ALLOWED}')
        sys.path.insert(0, str(candidate))
        import genetic_algorithm as ga
        from filelock import FileLock
        from utils.ga_performance import cpu_quota_limit
        available = cpu_quota_limit(len(os.sched_getaffinity(0)))
        require(available >= args.budget, 'Requested budget exceeds available CPU quota/affinity')
        data, split, db, names, new_names, metadata = expected_recovery(ga, old_stage, args.budget)
        print(f'[GA] baseline={metadata["fitness_id"]}; candidate={metadata["new_fitness_id"]}', flush=True)
        if args.rollback:
            no_other_ga()
            with FileLock(str(STATE / 'ga-sweep.lock'), timeout=0):
                checked_rows(db); check_checkpoints(names)
                BACKUPS.mkdir(mode=0o700, exist_ok=True)
                saved = Path(tempfile.mkdtemp(prefix='GA-rollback-source-', dir=BACKUPS)) / 'source'
                shutil.copytree(old_stage, saved)
                shutil.copy2(candidate / 'Scripts/run_ga_existing_browser.py', saved / 'Scripts/run_ga_existing_browser.py')
            launch(saved, 16)
            return
        started = inspect_group(args.pid, db)
        count = len(checked_rows(db)); present = check_checkpoints(names)
        print(f'[GA] Baseline cached masks={count}; checkpoint files={len(present)}', flush=True)
        if args.preflight:
            print('[GA] Read-only preflight passed. No production files changed; no process signalled.', flush=True)
            return
        if args.backup_only:
            snapshot(old_stage, split, db, names, metadata, 'live')
            return
        require(not (STATE / f'fitness-{metadata["new_fitness_id"]}.sqlite3').exists()
                and not (STATE / f'migration-{metadata["new_run_id"]}.pkl').exists()
                and not any((STATE / n).exists() for n in new_names), 'New identity already has progress; manual review required before stopping old GA')
        check_reports(ga, args.reports, data, metadata, args.budget)
        # Full test suite under same venv, in separate source directory.
        result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-p', 'test_ga*.py', '-v'], cwd=candidate,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        print(result.stdout, flush=True)
        require(result.returncode == 0 and 'skipped=' not in result.stdout and ' ... skipped ' not in result.stdout, 'Pinned GA suite did not fully pass')
        live, live_count = snapshot(old_stage, split, db, names, metadata, 'live')
        with tempfile.TemporaryDirectory(prefix='migration-check-', dir=root) as check:
            migrate(ga, live, Path(check), metadata)
        require(digest(CFG) == metadata['config_sha256'] and digest(CSV) == metadata['source_sha256'], 'Configuration or dataset changed')
        # Preserve source outside live repository, so replacement workers cannot
        # import code modified by a subsequent git pull on the main checkout.
        saved = Path(tempfile.mkdtemp(prefix='GA-candidate-source-', dir=BACKUPS)) / 'source'
        shutil.copytree(candidate, saved)
        inspect_group(args.pid, db, started, terminate=True)
        for _ in range(60):
            if not group_alive(args.pid):
                break
            time.sleep(1)
        require(not group_alive(args.pid), 'GA group still alive; no SIGKILL sent')
        no_other_ga()
        with FileLock(str(STATE / 'ga-sweep.lock'), timeout=0):
            final, final_count = snapshot(old_stage, split, db, names, metadata, 'stopped')
            require(final_count >= live_count, 'Stopped snapshot lost cached masks')
            migrate(ga, final, STATE, metadata)
        launch(saved, args.budget, final)


if __name__ == '__main__':
    main()
