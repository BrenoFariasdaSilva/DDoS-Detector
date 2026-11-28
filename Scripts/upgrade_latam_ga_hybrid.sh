#!/usr/bin/env bash
# Run on delta, as the GA owner. This standalone script can be copied before git pull.
set -Eeuo pipefail
umask 077
cd /home/brenofarias/DDoS-Detector
REPO="$PWD"
PY="$REPO/venv/bin/python3"
BASE="$REPO/Datasets/LATAM DDoS IoT/Converted"
CSV="$BASE/balanced_dataset_ddos.csv"
CFG="$BASE/config.latam.yaml"
RESULTS="$BASE/Feature_Analysis/Genetic_Algorithm"
STATE="$RESULTS/ga_progress"
NAME=DDoSDetector-GA-LATAM
LOG="$REPO/Logs/$NAME.log"
EXPECTED='TotPkts,TotBytes,Seq,Dur,Mean,Sum,Min,Max,SrcPkts,DstPkts,SrcBytes,DstBytes,Rate,SrcRate,DstRate,Category'
BACKUP_ROOT="$HOME/DDoS-Detector-LATAM-Backups"
export REPO PY BASE CSV CFG RESULTS STATE NAME LOG
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
[[ -x "$PY" && -s "$CSV" && -s "$CFG" && -d "$STATE" ]] || fail 'Required GA files unavailable'
[[ "$(head -n 1 "$CSV" | tr -d '\r')" == "$EXPECTED" ]] || fail 'Unexpected LATAM schema'
[[ $# -ge 1 ]] || fail 'Usage: --backup-only or --upgrade COORDINATOR_PID'
OLD_GA=ae0c0388beecd456111eb12f29fb428dc20ce2a9b0f063d76d7a2ceac0dedb98
OLD_UTIL=6faa6b98646550daca9dcdc217d889aa6801f1b6c4f44a958278defce013ae17
NEW_GA=13779fdbe2649b628b0b58bbf9abc7ea7493327a40ade01e5e95277420a09373
NEW_UTIL=3453d8b632f2ac212bec0d1476764add595c306675334142afcb76f91ebbc3e5
hash_text() { "$PY" -c 'import hashlib,sys; print(hashlib.sha256(sys.stdin.read().replace("\r\n", "\n").encode("utf-8")).hexdigest())'; }
[[ "$(hash_text < genetic_algorithm.py)" == "$OLD_GA" && "$(hash_text < utils/ga_execution.py)" == "$OLD_UTIL" ]] || fail 'Server GA source is not the approved v2 baseline. Do not stop or migrate until reviewed.'

snapshot() {
    local dest="$1"
    "$PY" - "$dest" <<'PY'
import json, os, pickle, shutil, sqlite3, sys
from pathlib import Path
from contextlib import closing
from importlib.metadata import version
import genetic_algorithm as ga

repo = Path(os.environ['REPO']); csv = Path(os.environ['CSV']); cfg = Path(os.environ['CFG'])
state = Path(os.environ['STATE']); results = Path(os.environ['RESULTS']); dest = Path(sys.argv[1])
sys.argv = ['genetic_algorithm.py', '--config', str(cfg), '--csv-path', str(csv),
            '--runs', '10', '--n-generations', '200', '--min-pop', '20', '--max-pop', '20',
            '--cxpb', '0.5', '--mutpb', '0.01', '--cv-folds', '10', '--n-jobs', '1',
            '--cpu-processes', '6', '--no-monitor', '--results_dir', str(results),
            '--results_filename', 'Genetic_Algorithm_Results.csv', '--verbose']
ga.CONFIG = ga.initialize_config(str(cfg), ga.parse_cli_args())
if not (ga.CONFIG['execution']['resume_progress'] and ga.CONFIG['genetic_algorithm']['caching']['enabled']):
    raise RuntimeError('Expected durable GA recovery is disabled')
d = ga.CONFIG['dataset']; fraction = max(d['min_test_fraction'], min(d['max_test_fraction'], d['test_size']))
software = ga.ga_software_identity()
source_digest = ga.file_digest(csv)
split_id = ga.identity(source_digest, d, fraction, software)
split = csv.with_name(f'{csv.stem}_cache_test{fraction}_{split_id}.pkl')
if not split.is_file():
    raise RuntimeError(f'Exact v2 preprocessing cache missing: {split}; do not stop GA')
with split.open('rb') as stream:
    data = pickle.load(stream)[:5]
fit, run = ga.ga_sweep_identity(data, str(csv))
run = ga.identity(run, 20, 20, 10, 200, .5, .01)
ga.GA_RUN_ID = run
expected_db = state / f'fitness-{fit}.sqlite3'
expected_states = [Path(p) for r in range(1, 11) for p in ga.state_file_paths(str(results), ga.compute_state_id(str(csv), 20, 200, .5, .01, r, 10))]
if not expected_db.is_file() or not any(p.is_file() for p in expected_states):
    raise RuntimeError('Exact v2 DB/checkpoint identity not found; do not restart from scratch')
(dest / 'ga_progress').mkdir(); (dest / 'utils').mkdir(); (dest / 'preprocessed').mkdir()
for name in ('genetic_algorithm.py', 'utils/ga_execution.py'):
    shutil.copy2(repo / name, dest / name)
shutil.copy2(cfg, dest / 'config.latam.yaml')
shutil.copy2(split, dest / 'preprocessed' / split.name)
# Copy generation checkpoints first, then completed runs, then database snapshots.
# A generation may vanish as its completed run is atomically published.
for suffix in ('_gen.pkl', '_run.pkl'):
    for path in sorted(state.glob('*' + suffix)):
        try:
            shutil.copy2(path, dest / 'ga_progress' / path.name)
        except FileNotFoundError:
            if suffix == '_run.pkl':
                raise
for path in sorted(state.glob('fitness-*.sqlite3')):
    target = dest / 'ga_progress' / path.name
    with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True, timeout=60)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
        if dst.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
            raise RuntimeError(f'Invalid backup: {target}')
        count = dst.execute('SELECT COUNT(*) FROM fitness').fetchone()[0]
        print(f'[BACKUP] {path.name}: {count} cached masks', flush=True)
if not (dest / 'ga_progress' / expected_db.name).is_file() or not any((dest / 'ga_progress' / p.name).is_file() for p in expected_states):
    raise RuntimeError('Backup did not capture exact recovery state; retry without deleting anything')
for name in ('Genetic_Algorithm_Results.csv',):
    if (results / name).is_file():
        shutil.copy2(results / name, dest / name)
if Path(os.environ['LOG']).is_file():
    shutil.copy2(os.environ['LOG'], dest / 'DDoSDetector-GA-LATAM.log')
meta = {'software': software, 'fitness_id': fit, 'run_id': run, 'source_sha256': source_digest,
        'python': sys.version, 'packages': {k: version(k) for k in ('numpy','pandas','scikit-learn','scipy','deap','joblib','threadpoolctl')}}
(dest / 'recovery.json').write_text(json.dumps(meta, indent=2) + '\n')
print(f'[BACKUP] Verified matching recovery snapshot: {dest}', flush=True)
PY
}

mkdir -p "$BACKUP_ROOT"
if [[ "$1" == --backup-only && $# -eq 1 ]]; then
    BACKUP=$(mktemp -d "$BACKUP_ROOT/GA-live-XXXXXXXX")
    snapshot "$BACKUP"
    exit 0
fi
[[ "$1" == --upgrade && $# -eq 2 && "$2" =~ ^[1-9][0-9]*$ ]] || fail 'Usage: --upgrade COORDINATOR_PID'
PID="$2"
# Confirm update availability before stopping the running GA; no package changes.
[[ "$(git branch --show-current)" == main ]] || fail 'Expected server branch main'
git diff --quiet && git diff --cached --quiet || fail 'Tracked server modifications must be reviewed before upgrade'
git fetch origin main
TARGET=$(git rev-parse FETCH_HEAD)
git merge-base --is-ancestor HEAD "$TARGET" || fail 'Server branch diverged; refusing to stop GA'
[[ "$(git show "$TARGET:genetic_algorithm.py" | hash_text)" == "$NEW_GA" && "$(git show "$TARGET:utils/ga_execution.py" | hash_text)" == "$NEW_UTIL" ]] || fail 'Expected hybrid patch not pushed to origin/main'
while IFS= read -r path; do
    case "$path" in
        genetic_algorithm.py|utils/ga_execution.py|tests/test_ga_execution.py|README.md|Scripts/upgrade_latam_ga_hybrid.sh|.github/workflows/ga-execution.yml) ;;
        *) fail "Unrelated upstream file change ($path); review first to protect WGAN-GP" ;;
    esac
done < <(git diff --name-only HEAD "$TARGET")

# Check PID, ownership, isolated session and process-group ancestry twice.
# No pkill, no broad process-name match, no WGAN signal.
verify_group() {
    "$PY" - "$PID" "$1" <<'PY'
import os, signal, subprocess, sys
pid = int(sys.argv[1]); action = sys.argv[2]; name = os.environ['NAME']
rows = {}
for line in subprocess.check_output(['ps','-eo','pid=,ppid=,pgid=,sid=,uid=,stat=,args='], text=True).splitlines():
    parts = line.split(None, 6)
    if len(parts) >= 6:
        p, parent, group, session, uid = map(int, parts[:5]); rows[p] = (parent, group, session, uid, parts[5], parts[6] if len(parts) == 7 else '')
root = rows.get(pid)
if root is None or root[1:4] != (pid,pid,os.getuid()) or root[5] != name or root[4].startswith('Z') or os.getpgrp() == pid:
    raise RuntimeError('PID is not the live isolated LATAM GA coordinator; no signal sent')
for p, row in rows.items():
    if row[5] == name and not row[4].startswith('Z') and row[1] != pid:
        raise RuntimeError(f'Another independent LATAM GA is running: PID {p}')
    if row[1] != pid or row[4].startswith('Z'):
        continue
    if row[2:4] != (pid,os.getuid()) or 'WGANGP' in row[5].upper() or 'wgangp' in row[5].lower():
        raise RuntimeError(f'Unexpected process in GA group: {p} {row[5]}')
    current = p; seen = set()
    while current != pid and current in rows and current not in seen:
        seen.add(current); current = rows[current][0]
    if current != pid:
        raise RuntimeError(f'Non-descendant in GA process group: {p}')
    print(f'[GA GROUP] PID={p} {row[5]}')
if action == 'stop':
    os.killpg(pid, signal.SIGTERM)
    print(f'[GA] SIGTERM sent to isolated process group {pid}', flush=True)
PY
}
verify_group check
LIVE=$(mktemp -d "$BACKUP_ROOT/GA-live-XXXXXXXX")
snapshot "$LIVE"
verify_group stop
for i in $(seq 1 60); do
    if ! ps -eo pgid=,stat= | awk -v g="$PID" '$1==g && $2 !~ /^Z/ {found=1} END {exit !found}'; then break; fi
    sleep 1
done
if ps -eo pgid=,stat= | awk -v g="$PID" '$1==g && $2 !~ /^Z/ {found=1} END {exit !found}'; then
    fail "GA group $PID still alive; no SIGKILL sent. Live backup: $LIVE"
fi
if pgrep -u "$(id -u)" -fx "$NAME" >/dev/null; then fail 'A LATAM GA process is still running'; fi
FINAL=$(mktemp -d "$BACKUP_ROOT/GA-stopped-XXXXXXXX")
snapshot "$FINAL"
printf '[GA] Final recovery backup: %s\n' "$FINAL"
git merge --ff-only "$TARGET"
[[ "$(hash_text < genetic_algorithm.py)" == "$NEW_GA" && "$(hash_text < utils/ga_execution.py)" == "$NEW_UTIL" ]] || fail 'Post-update source verification failed'
# Do not run pip or make dependencies: preserve the exact venv used by both experiments.
"$PY" -c 'import genetic_algorithm'
MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PY" -m unittest discover -s tests -p test_ga_execution.py -v
if pgrep -u "$(id -u)" -fx "$NAME" >/dev/null; then fail 'A LATAM GA process started during update'; fi
mkdir -p "$REPO/Logs"
# Preserve the old log (already copied into both snapshots). Use a new log, no mixed writers.
if [[ -f "$LOG" ]]; then mv "$LOG" "$LOG.v2-$(date +%Y%m%d-%H%M%S)"; fi
printf '[GA] Starting hybrid execution; source backup=%s\n' "$FINAL"
nohup setsid -f "$PY" -u ./genetic_algorithm.py \
    --process-name "$NAME" --config "$CFG" --csv-path "$CSV" \
    --runs 10 --n-generations 200 --min-pop 20 --max-pop 20 --cxpb 0.5 --mutpb 0.01 \
    --cv-folds 10 --n-jobs 1 --cpu-processes 10 --hybrid-cpu-budget 10 --no-monitor \
    --migrate-ga-v2-from "$FINAL" --results_dir "$RESULTS" \
    --results_filename Genetic_Algorithm_Results.csv --verbose </dev/null >"$LOG" 2>&1
# tail is only a viewer; Ctrl+C does not stop the detached experiment.
exec tail -F -n +1 "$LOG"
