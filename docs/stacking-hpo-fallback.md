# Dataset-scoped HPO selection and completed historical recovery

The combined-files planner previously rejected all file-specific HPO artifacts,
including explicitly configured paths. The normal execution path and recovery-only
planner now share the same resolver and feature-scoped estimator maps.

## Selection policy

1. Prefer a scientifically compatible combined-dataset artifact.
2. Otherwise prefer a compatible dataset-level artifact.
3. Otherwise transfer valid parameters from a constituent file of the same dataset.

Within a scope, prefer the matching ordered feature representation. PCA also
requires the ordered input basis and compatible transformer policy. Transfer
rejects feature-position-specific constraints and oversized integer max_features.
Distinct equally ranked parameter configurations are reported as ambiguous; CV
scores from different files are never compared. Equivalent parameter candidates
are resolved by source filename, artifact path and canonical row digest, in that
order. Filesystem and CSV ordering cannot change the selection.

By default both Hyperparameter_Optimization/Hyperparameter_Optimization_Results.csv
and Classifiers_Hyperparameters/Hyperparameter_Optimization_Results.csv are
inspected. An explicit stacking.hpo_results_path is exclusive. The exact policy
requires verified combined identity and matching ordered representation; the
default exact_or_single policy allows the documented same-dataset transfer.
Configured hpo_experiment_ids remain authoritative.

Dataset paths use complete normalized components below Datasets, supporting
relocation across machines while distinguishing dataset partitions. Conflicting
path/file metadata is rejected. Old exports have incomplete scientific evidence:
their parameters are transferred, and are never described as independently
optimized on the combined population. Modern file artifacts retain the existing
source-byte, split, selector, ordered-feature, software, CV and sequence checks.
There is currently no native combined HPO producer; a combined artifact must carry
explicit compatible scientific context and population/representation evidence.
A scope label alone does not establish compatibility.

New result provenance includes source artifact and row digest, dataset, file,
scope, feature representation, actual parameters and parameter digest, experiment
ID when available, and selection policy. Existing migrated provenance and metrics
are preserved. No cache directory, trust flag or repair command is introduced.

## Completed variants

An authorized completed optimized row can supply its own recorded effective
parameters for recovery. It must still pass the normal run, dataset, feature,
population, methodology and provenance matcher. It cannot supply parameters to
future tasks or satisfy a current task with different parameters. Normal combined
execution retains completed configurations for final export. Defaults remain
independent.

Diagnostics distinguish planned_recovered from additional historical_variants.
recovered includes both. Thus eligible = planned_recovered + pending + unresolved + incompatible_tasks.
additional historical variants do not reduce pending current experiments.
The recovery-only command performs no fitting, prediction, metric recomputation,
cache writes or output-directory creation. It streams the selected input files to
verify current content identities and reports missing historical evidence separately.

## Local historical validation

The original local artifacts contained 481 rows. Validation copied their primary
CSVs and feature/HPO artifacts into a temporary dataset tree, omitted only the 11
incomplete XGBoost records already removed by the owner in production, and used
the existing migration on those copies to model production schema v2. No original
artifact or production server was modified. The older defect and corrected
resolver were measured on the same isolated 470-record population.

| Run | Current historical records | Previous recovery | Measured corrected recovery |
|---|---:|---:|---:|
| 1 | 164 | 131 | 164 |
| 2 | 95 | 58 | 95 |
| 3 | 99 | 61 | 99 |
| 4 | 99 | 61 | 99 |
| 5 | 13 | 13 | 13 |
| Total | 470 | 324 | 470 |

With the recorded HPO artifact present, all 146 optimized records match the
selected parameters, with no additional historical variants. Without an external
HPO source, the same 146 remain recoverable as completed historical variants.
Repeated runs select identical source metadata and counts. A byte snapshot before
and after diagnostics verifies read-only behavior.

| Plan | Canonical per run | Skipped per run | Eligible per run | Recovered total, 5 runs | Pending total, 5 runs |
|---|---:|---:|---:|---:|---:|
| Unrestricted | 550 | 0 | 550 | 470 | 2280 |
| Original production skip rules | 550 | 154 | 396 | 72 | 1908 |

The unrestricted correction restores 200 optimized combinations per run (1000
across five runs). The production rules retain 152 of those per run (760 total).
All 72 preserved augmented-training records are recovered in run 1; pending counts
are 324, 396, 396, 396 and 396. No original-only task is eligible under those rules.
Counts describe these artifacts and the current configuration, never constants
in the planner. Actual production remains unverified; the same results are
expected there given the supplied unchanged scientific inputs.

## Production SSH commands

Run these yourself on the production server after the PR is merged. They are
provided for execution by the owner; development never connects to that server.

### A. Update without discarding local changes

```bash
cd /home/a2300516/DDoS-Detector || exit 1
if [ -n "$(git status --porcelain)" ]; then
  git status --short
  printf '%s\n' 'Local changes preserved. Resolve them before updating.'
else
  git fetch origin --prune && git switch main && git merge --ff-only origin/main
fi
```

Proceed only after the update succeeds. Divergent local commits are preserved;
fast-forward failure requires resolving that divergence, not resetting it.

### B. Read-only existing cache integrity

```bash
./venv/bin/python -B -W error migrate_stacking_cache.py \
  --dataset-path ./Datasets/CICDDoS2019/01-12/ \
  --config config.yaml \
  --verify-only
```

Expected primary records: 470. No additional migration is expected.

### C. Unrestricted read-only HPO recovery

```bash
./venv/bin/python -B -W error stacking.py \
  --verbose --combined-files --disable-stacking \
  --enable-augmentation --test-augmentation \
  --enable-feature-selection --enable-hyperparameters --disable-automl \
  --dataset-file-format=csv --augmentation-file-format=csv \
  --enable-memory-watcher \
  --process-name DDoSDetector-StackingFull-CIC0112-AugOnly-NoModelRecovery \
  --dataset-path ./Datasets/CICDDoS2019/01-12/ \
  --feature-sets full,pca,rfe,ga,extra_trees \
  --n-jobs 1 --feature-extraction-n-jobs 1 \
  --feature-set-workers full=0,pca=0,rfe=0,ga=0,extra_trees=0 \
  --experiment-runs 5 \
  --disable-model-recovery --disable-explainability \
  --sort-pending-by-elapsed-time \
  --cache-recovery-only
```

With default legacy trust, compatible historical results count as recovered
without claiming independent input verification. Expected recovery by run is
164/164, 95/95, 99/99, 99/99 and 13/13, with 2,280 ordinary pending
combinations for the unrestricted plan. The 72 Run 1 augmented results are
`legacy_trusted` when their historical input fingerprints are unavailable.
Set `stacking.trust_legacy_cache: false` for an explicit strict diagnostic.
Verify the actual unresolved and incompatible counts before restarting training.

### D. Read-only production plan with unchanged skip rules

```bash
./venv/bin/python -B -W error stacking.py \
  --verbose --combined-files --disable-stacking \
  --enable-augmentation --test-augmentation \
  --enable-feature-selection --enable-hyperparameters --disable-automl \
  --dataset-file-format=csv --augmentation-file-format=csv \
  --enable-memory-watcher \
  --process-name DDoSDetector-StackingFull-CIC0112-AugOnly-NoModelRecovery \
  --dataset-path ./Datasets/CICDDoS2019/01-12/ \
  --feature-sets full,pca,rfe,ga,extra_trees \
  --n-jobs 1 --feature-extraction-n-jobs 1 \
  --feature-set-workers full=0,pca=0,rfe=0,ga=0,extra_trees=0 \
  --experiment-runs 5 \
  --disable-model-recovery --disable-explainability \
  --sort-pending-by-elapsed-time \
  --cache-recovery-only \
  --skip-combination "0||svm||extra_trees&random_forest||pca&gradient_boosting||full&lstm||pca&lstm||optimized&ft_transformer||optimized&tabular_resnet||optimized&resnet18||optimized&autoencoder||optimized&lstm"
```

Expected: 550 canonical, 154 skipped, 396 eligible per run; 72 recovered and
1908 pending across five runs. Inspect the dynamically reported values before
resuming, especially if artifacts or configuration have changed.

### E. Resume normal production

```bash
clear; bash -lc 'cd /home/a2300516/DDoS-Detector || exit 1; PROCESS_NAME="DDoSDetector-StackingFull-CIC0112-AugOnly-NoModelRecovery"; LOG_FILE="${PROCESS_NAME}.log"; make DETACH=True LOG_FILE="$LOG_FILE" stacking-full ARGS="--process-name $PROCESS_NAME --dataset-path ./Datasets/CICDDoS2019/01-12/ --feature-sets full,pca,rfe,ga,extra_trees --n-jobs 1 --feature-extraction-n-jobs 1 --feature-set-workers full=0,pca=0,rfe=0,ga=0,extra_trees=0 --experiment-runs 5 --enable-augmentation --test-augmentation --disable-model-recovery --disable-explainability --sort-pending-by-elapsed-time --skip-combination \"0||svm||extra_trees&random_forest||pca&gradient_boosting||full&lstm||pca&lstm||optimized&ft_transformer||optimized&tabular_resnet||optimized&resnet18||optimized&autoencoder||optimized&lstm\"" || exit $?; exec tail -F -n +1 "Logs/$LOG_FILE"'
```

The 11 removed records remain ordinary pending experiments when their combinations
are eligible. There is no dedicated incomplete-result repair subsystem.
