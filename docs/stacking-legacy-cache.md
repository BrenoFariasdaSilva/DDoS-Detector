# Legacy Stacking result cache and production cutover

Completed experiments are recovered from their saved configuration and results.
Normal execution, resume and `--cache-recovery-only` use the same matcher. Dataset,
run, recorded seed, classifier, hyperparameter mode, effective estimator inputs,
ordered features, augmentation mode/ratio, sample counts and evaluation method
must agree wherever recorded. Missing historical metadata does not require a new
fit. Changing an exclusion rule changes the requested workload, never stored rows.

The canonical store is `<dataset>/Stacking/Cache_Results/*_Run_N.csv` with an
identical `.csv.bak`. There are no result provenance/status/schema columns or
trust flags. Feature-array, fitted-transformer, generator and model-artifact input
checks remain independent of result caching. Older namespace snapshots can be
read until explicit conversion consolidates them. Startup never converts files.

## Explicit conversion

`migrate_stacking_cache.py` defaults to read-only preview. `--apply` checks
registered unfinished output claims under the existing admission lock, checks
local experiment processes and takes CSV writer locks. Stop every experiment
writer first, including other checkouts and manual processes. Ownership conflicts
are resolved with supported boot-recovery commands, never registry deletion.

Every original CSV and backup discovered for this cache family is copied byte for
byte to a permanent timestamped `Stacking/Legacy_Cache_Backups/<timestamp>/`
directory. `manifest.json` records original paths, SHA-256 checksums and row
counts. Conversion compares complete scientific identity and all recorded metrics
and timings; equivalent copies collapse to one result. Original numeric strings
and hyperparameter payloads are preserved. Legacy metric columns are renamed to
their existing weighted names. Removed metadata is discarded without interpretation.

Conflicting measurements produce `conflicts-run-N.csv` in the backup directory.
All original files remain untouched, and the command exits unsuccessfully. Resolve
the reported scientific conflict before retrying; no result is chosen silently.
Invalid scientific rows and contradictory metric aliases also stop conversion.

All new files are published by atomic replacement. Both canonical files contain
the same complete rows. Older namespace/dated copies are removed only after the
permanent backup is durable. A caught publication failure restores originals.
A machine failure between separate file replacements can leave an incomplete
cutover; stop writers and use the durable manifest to roll back before retrying.
Verification checks the schema, complete result counts, duplicates and backup
consistency. A second successful application makes no changes.

Rollback restores every original byte and removes only destinations created by
conversion. Keep the permanent backup directory:

```bash
./venv/bin/python migrate_stacking_cache.py \
  --rollback /absolute/path/to/Stacking/Legacy_Cache_Backups/TIMESTAMP
```

## SSH delivery commands

These commands are for the owner to run on the server. Development does not imply
SSH access or verification of the actual production CSVs. The local regression
fixture has 236 rows in Run 1 (72 equivalent duplicate copies), consolidating to
164/95/99/99/13 = 470 results, including 61 augmented at 25% and 11 at 50%.
Actual counts and configuration matches must be checked below.

First inspect and cancel the previous registered execution. Cancellation with
`--terminate` signals only verified owned processes; it preserves registry history.
Inspect status again and wait for owned process cleanup before proceeding.

```bash
cd /home/a2300516/DDoS-Detector || exit 1
./venv/bin/python -m utils.boot_recovery status --repo "$PWD"
./venv/bin/python -m utils.boot_recovery cancel --repo "$PWD" \
  --run-id fd295e8fd747493c8b8d112866024d8f --terminate
./venv/bin/python -m utils.boot_recovery status --repo "$PWD"
```

Update without discarding local work. If the worktree is dirty or the update
cannot fast-forward, resolve that state before continuing.

```bash
test -z "$(git status --porcelain)" || { git status --short; exit 1; }
git fetch origin --prune
git switch main
git merge --ff-only origin/main
```

Preview, apply, then verify the exact five-run historical counts. Each command
must succeed before proceeding. The expected-count arguments also gate mutation
against the guarded source inventory.

```bash
./venv/bin/python -B -W error migrate_stacking_cache.py \
  --dataset-path ./Datasets/CICDDoS2019/01-12/ --experiment-runs 1 2 3 4 5 \
  --dry-run --expect-total 470 --expect-augmented 72 --format json

./venv/bin/python -B -W error migrate_stacking_cache.py \
  --dataset-path ./Datasets/CICDDoS2019/01-12/ --experiment-runs 1 2 3 4 5 \
  --apply --expect-total 470 --expect-augmented 72 --format json

./venv/bin/python -B -W error migrate_stacking_cache.py \
  --dataset-path ./Datasets/CICDDoS2019/01-12/ --experiment-runs 1 2 3 4 5 \
  --verify-only --expect-total 470 --expect-augmented 72 --format json
```

Use the actual configured models and selector/HPO artifacts to check recovery.
The common argument array below preserves the requested feature sets, five runs,
original and augmented training modes, and all four configured augmentation ratios
(`config.yaml`: 0.25, 0.5, 0.75, 1.0). Confirm those ratios in configuration before
launch. Run the unrestricted diagnostic first; with matching saved configurations
and no other configured exclusions it should recover all 470. The augmented-only
policy then skips originals while leaving every row stored. Expected production
recovery is 72 augmented results when all their saved configurations are eligible.
If a selector, model configuration or HPO choice differs, inspect the reported
pending work before launch.

```bash
COMMON=(
  --verbose --combined-files --disable-stacking --disable-automl
  --enable-augmentation --test-augmentation --enable-feature-selection
  --enable-hyperparameters --dataset-file-format csv --augmentation-file-format csv
  --enable-memory-watcher --dataset-path ./Datasets/CICDDoS2019/01-12/
  --feature-sets full,pca,rfe,ga,extra_trees --experiment-runs 5
  --n-jobs 1 --feature-extraction-n-jobs 1
  --feature-set-workers full=0,pca=0,rfe=0,ga=0,extra_trees=0
  --disable-model-recovery --disable-explainability --sort-pending-by-elapsed-time
)
EXCLUSIONS='0||svm||extra_trees&random_forest||pca&gradient_boosting||full&lstm||pca&lstm||optimized&ft_transformer||optimized&tabular_resnet||optimized&resnet18||optimized&autoencoder||optimized&lstm'

./venv/bin/python -B -W error stacking.py "${COMMON[@]}" \
  --cache-recovery-only --cache-recovery-format json > /tmp/stacking-all-recovery.json
./venv/bin/python -B -W error stacking.py "${COMMON[@]}" \
  --skip-combination "$EXCLUSIONS" --cache-recovery-only \
  --cache-recovery-format json > /tmp/stacking-augmented-recovery.json
./venv/bin/python - <<'PY'
import json
from pathlib import Path
all_results = json.loads(Path('/tmp/stacking-all-recovery.json').read_text())
augmented = json.loads(Path('/tmp/stacking-augmented-recovery.json').read_text())
assert all_results['totals']['recovered'] == 470, all_results['totals']
assert augmented['totals']['recovered'] == 72, augmented['totals']
assert sum(r['status'] == 'recovered' and r['augmentation_ratio'] == .25 for r in augmented['details']) == 61
assert sum(r['status'] == 'recovered' and r['augmentation_ratio'] == .5 for r in augmented['details']) == 11
print('Recovered all 470 historical results and all 72 eligible augmented results')
PY
```

Launch only after verification succeeds. This bypasses no ownership protections:
`utils.service_setup run-experiment` is the same supported runner used by Make.
It retains boot/OOM supervision according to configuration. The quoted array
passes the exact exclusion expression as one argument. Run in Bash:

```bash
PROCESS_NAME='DDoSDetector-StackingFull-CIC0112-AugOnly-NoModelRecovery'
mkdir -p Logs
LOG_FILE="Logs/${PROCESS_NAME}.log"
PYTHONUNBUFFERED=1 nohup ./venv/bin/python -m utils.service_setup run-experiment \
  ./stacking.py "${COMMON[@]}" --process-name "$PROCESS_NAME" \
  --skip-combination "$EXCLUSIONS" </dev/null >>"$LOG_FILE" 2>&1 &
LAUNCH_PID=$!
sleep 2
kill -0 "$LAUNCH_PID" || { wait "$LAUNCH_PID"; exit 1; }
tail -F "$LOG_FILE"
```

Do not run preview, conversion or rollback concurrently with this execution.
